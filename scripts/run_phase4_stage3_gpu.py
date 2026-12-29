#!/usr/bin/env python3
"""Phase 4 Stage 3 GPU Runner:
  1. Q spectral anatomy across 5 crystals (seed 42) for MACE-MH-1 and MACE-MP-0b3.
  2. Exact DFT displaced supercell force evaluations for:
     (a) Target showcase on mp-1201 (Frozen, LoRA 100/500, Distill 100/500, ACAF-OL 100/500,
         CL-Static 100, RD-CL-Fast-P10 500)
     (b) Cross-crystal unseen phonon preservation from seq1 seed-42 5-crystal checkpoints
         AND single-crystal mp-2160 500-step models on 5 unseen phonon crystals
         (mp-1201, mp-19941, mp-9566, mp-9919, mp-2612).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(ROOT / "scripts")
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from phase4_common import (
    LOCKED_BETA,
    LOCKED_GAMMA,
    LOCKED_MAX_RESTORE_RATIO,
    LOCKED_P_RES,
    SPECTRUM_CRYSTALS,
    UNSEEN_PHONON_CRYSTALS,
    atomic_write_json,
    compute_q_spectrum_stats,
)

OUT_DIR = ROOT / "results/phase4/stage3"
PH_DIR = OUT_DIR / "phonon_forces"
CKPT_DIR = ROOT / "results/phase4/block2c_seq/checkpoints"


def _train_mace_model(ctx: dict, *, method: str, steps: int, seed: int, device: str):
    from mace.tools.torch_geometric import Batch
    from acaf.adapters import LoRAHandle, flatten_params
    from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
    from acaf.anchors import MACEBatchEvaluator
    from acaf.baselines import anchor_mse_minibatch_loss
    from acaf.optimizer import ACAFConfig, ACAFOptimizer
    from run_afss_sprint import _train_loss_on_batch

    torch.manual_seed(seed)
    if method == "frozen":
        # Zero-shot reference of the 10 ps MD suite: the raw backbone, no adaptation.
        model = copy.deepcopy(ctx["raw_model"]).to(device)
        model.eval()
        return model, MACEBatchEvaluator(model, ctx["raw_calc"])
    is_acaf = method in ("acaf_ol", "cl_static_b050_p50", "rd_cl_fast_p10")
    if method == "equitrain_l2tsp":
        # Expanded L2-TSP exactly as in run_phase2._run_single_spec (last-layer training of the raw model, lr 1e-4, lambda 1e-4).
        from acaf.adapters import freeze_for_equitrain_l2tsp
        model = copy.deepcopy(ctx["raw_model"]).to(device)
        model.eval()
        handle = freeze_for_equitrain_l2tsp(model)
        ev = MACEBatchEvaluator(model, ctx["raw_calc"])
        lr = 1e-4
    else:
        model = copy.deepcopy(ctx["lora_model"]).to(device)
        model.eval()
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        handle = LoRAHandle(
            model=model,
            trainable_params=trainable,
            phi_0=flatten_params([p.detach().clone() for _, p in trainable]),
            rank=4,
            alpha=4.0,
            freeze_lora_a=False,
            total_params=sum(p.numel() for p in model.parameters()),
            trainable_count=sum(p.numel() for _, p in trainable),
        )
        ev = MACEBatchEvaluator(model, ctx["lora_calc"])
        lr = 5e-4
    probes = None
    if is_acaf:
        probes = AFSSProbes.from_mace_frames(
            ctx["anchor_a"],
            ev,
            AFSSConfig(strategy="f_structblock", k_energy=8, k_force=128, alpha_f=1.0, fd_step=1e-3, n_blocks=8, chunk_size=16, seed=seed + 100),
        )
        mode = "incremental" if method == "acaf_ol" else "restore"
        opt = ACAFOptimizer(
            handle.params,
            handle.phi_0,
            lr=lr,
            config=ACAFConfig(
                gamma_tilde=LOCKED_GAMMA,
                mode=mode,
                restore_beta=(0.0 if mode == "incremental" else LOCKED_BETA),
                max_restore_ratio=LOCKED_MAX_RESTORE_RATIO,
                already_normalized=True,
            ),
        )
        pg_holder = opt.base_optimizer.param_groups
    else:
        opt_adam = torch.optim.AdamW(handle.params, lr=lr, weight_decay=0.0)
        pg_holder = opt_adam.param_groups

    if method == "rd_cl_fast_p10":
        refresh = {1, 50, 100, 150, 200, 250, 300, 350, 400, 450}
    elif method == "acaf_ol" and steps == 500:
        refresh = {1, 100, 200, 300, 400}
    else:
        refresh = {1}

    rng_mb = np.random.default_rng(seed + 940)
    for step in range(1, steps + 1):
        for pg in pg_holder:
            pg["lr"] = (0.1 * lr) if step == 1 else lr
        tb, er, fr = ctx["train_batches"][(step - 1) % len(ctx["train_batches"])]
        if is_acaf:
            opt.zero_grad()
            loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
            loss.backward()
            opt.step()
            if step in refresh:
                assert probes is not None
                if method == "rd_cl_fast_p10" and step > 1:
                    e_cur_pa, f_cur = probes.evaluate_current_exact_ef()
                    probes.update_residual_directed_probes(e_cur_pa, f_cur, rand_mode="single_orth", rand_seed=seed + 100 + step)
                    jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32)
                    r_true = probes.evaluate_exact_normalized_residual(e_cur_pa=e_cur_pa, f_cur=f_cur)
                    opt.set_jacobian(jac, true_residual=r_true)
                elif method == "cl_static_b050_p50":
                    jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32)
                    r_true = probes.evaluate_exact_normalized_residual()
                    opt.set_jacobian(jac, true_residual=r_true)
                else:
                    jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32)
                    opt.set_jacobian(jac)
            elif method == "cl_static_b050_p50" and step < steps and step % LOCKED_P_RES == 0:
                assert probes is not None
                r_true = probes.evaluate_exact_normalized_residual()
                opt.r_hat = r_true.to(device=opt.jac.J.device, dtype=torch.float64)
        elif method == "anchor_mse_mb":
            opt_adam.zero_grad()
            loss_t = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
            mb_idx = rng_mb.choice(len(ctx["anchor_graphs"]), size=4, replace=False).tolist()
            mb_b = Batch.from_data_list([ctx["anchor_graphs"][i] for i in mb_idx]).to(device).to_dict()
            mb_b["positions"] = mb_b["positions"].to(torch.float32)
            t_e = torch.tensor([ctx["anchor_e_flat"][i] for i in mb_idx], device=device, dtype=torch.float32)
            t_f = torch.cat([ctx["anchor_f_per_frame"][i] for i in mb_idx], dim=0)
            loss = loss_t + 0.05 * anchor_mse_minibatch_loss(ev, mb_b, t_e, t_f, force_weight=10.0)
            loss.backward()
            opt_adam.step()
        else:
            opt_adam.zero_grad()
            loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
            if method == "equitrain_l2tsp":
                from acaf.baselines import l2_tsp_penalty

                loss = loss + 1e-4 * l2_tsp_penalty(handle.params, handle.phi_0)
            loss.backward()
            opt_adam.step()
    return model, ev


def run_all(device: str = "cuda") -> None:
    from acaf.adapters import LoRAHandle, flatten_params, freeze_and_inject_lora, freeze_for_equitrain_l2tsp_official, load_mace_model
    from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
    from acaf.anchors import MACEBatchEvaluator
    from acaf.data_utils import read_frames
    from run_afss_sprint import _train_loss_on_batch
    from run_phase2 import _prepare_task_seed_context
    from run_phase2_physics import _evaluate_dft_phonon_displacements

    manifest = json.loads((ROOT / "manifests/equitrain53_phase2.json").read_text())
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    seed = 42
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PH_DIR.mkdir(parents=True, exist_ok=True)

    # --- Part 1: 5-crystal Q spectral anatomy for MACE-MH-1 and MACE-MP-0b3 ---
    spec_results: dict = {"seed": seed, "crystals": SPECTRUM_CRYSTALS, "backbones": {}}
    anc_frames = [mptrj_all[i] for i in manifest["source_splits"][str(seed)]["anchor_indices"]]
    for bname, bpath, head in [
        ("mace-mh-1", ROOT / manifest["frozen_protocol"]["backbone_path"], "omat_pbe"),
        ("mace-mp-0b3", ROOT / "backbones/mace-mp-0b3/mace-mp-0b3-medium.model", "default"),
    ]:
        spec_results["backbones"][bname] = {"head": head, "crystals": {}}
        for tname in SPECTRUM_CRYSTALS:
            tinfo = manifest["tasks"][tname]
            tr_all = read_frames(ROOT / tinfo["train_path"], slice_str=tinfo["train_slice"], drop_isolated=True)
            rng = np.random.default_rng(seed)
            tr_idx = sorted(rng.choice(len(tr_all), size=8, replace=False).tolist())
            tr_frames = [tr_all[i] for i in tr_idx]

            raw_m, raw_c = load_mace_model(bpath, device=device, dtype="float32", head=head)
            torch.manual_seed(42)
            freeze_and_inject_lora(raw_m, rank=4, alpha=4.0)
            raw_m.eval()
            trainable = [(n, p) for n, p in raw_m.named_parameters() if p.requires_grad]
            handle = LoRAHandle(
                model=raw_m, trainable_params=trainable,
                phi_0=flatten_params([p.detach().clone() for _, p in trainable]),
                rank=4, alpha=4.0, freeze_lora_a=False,
                total_params=sum(p.numel() for p in raw_m.parameters()),
                trainable_count=sum(p.numel() for _, p in trainable),
            )
            ev = MACEBatchEvaluator(raw_m, raw_c)
            with torch.no_grad():
                e0 = ev.predict_energies(ev.collate(tr_frames)).cpu().numpy()
            shift = float(np.mean((np.array([a.get_potential_energy() for a in tr_frames]) - e0) / np.array([len(a) for a in tr_frames])))

            opt = torch.optim.AdamW(handle.params, lr=5e-5, weight_decay=0.0)
            sub = tr_frames[:4]
            tb = ev.collate(sub)
            er = torch.tensor([a.get_potential_energy() for a in sub], device=device, dtype=torch.float32)
            fr = torch.tensor(np.concatenate([a.get_forces() for a in sub], axis=0), device=device, dtype=torch.float32)
            opt.zero_grad()
            _train_loss_on_batch(ev, tb, er, fr, shift, force_weight=10.0).backward()
            opt.step()

            probes = AFSSProbes.from_mace_frames(
                anc_frames, ev,
                AFSSConfig(strategy="f_structblock", k_energy=8, k_force=128, alpha_f=1.0, fd_step=1e-3, n_blocks=8, chunk_size=16, seed=seed + 100),
            )
            jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32)
            st = compute_q_spectrum_stats(jac.J, 8, 128)
            st["zero_col_fraction"] = float(jac.zero_col_fraction)
            st["trainable_params"] = int(handle.trainable_count)
            spec_results["backbones"][bname]["crystals"][tname] = st
            print(f"[3-spec {bname:11s} {tname:10s}] eff_rank(Q)={st['Q']['effective_rank']:.1f} eff_rank(QF)={st['Q_F']['effective_rank']:.1f} ang={st['principal_angles_QE_QF']['median_deg']:.1f}", flush=True)
            del raw_m, ev, probes, jac
            torch.cuda.empty_cache()

    atomic_write_json(OUT_DIR / "q_spectrum_mace.json", spec_results)

    # --- Part 2: DFT phonon displaced supercell forces ---
    raw_model, raw_calc = load_mace_model(ROOT / manifest["frozen_protocol"]["backbone_path"], device=device, dtype="float32", head="omat_pbe")
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    summary: dict = {"target_mp1201": {}, "unseen_from_mp2160": {}, "unseen_from_seq1": {}}

    # 2a. Frozen on all 5 unseen phonon crystals (including mp-1201).
    frz_m = copy.deepcopy(raw_model).to(device)
    frz_m.eval()
    frz_ev = MACEBatchEvaluator(frz_m, raw_calc)
    for ph_c in UNSEEN_PHONON_CRYSTALS:
        ypath = ROOT / f"data/equitrain53/phonons/dft/{ph_c}/phonopy.yaml"
        sp = PH_DIR / f"frozen_{ph_c}.npz"
        m = _evaluate_dft_phonon_displacements(frz_ev, ypath, save_path=sp)
        print(f"[3-ph frozen {ph_c}] force_MAE={m['dft_phonon_force_mae_mev_a']:.2f} meV/A", flush=True)
        if ph_c == "mp-1201":
            summary["target_mp1201"]["frozen"] = m
        summary["unseen_from_mp2160"].setdefault("frozen", {})[ph_c] = m
        summary["unseen_from_seq1"].setdefault("frozen", {})[ph_c] = m
    del frz_m, frz_ev
    torch.cuda.empty_cache()

    # 2b. Target improvement showcase on mp-1201 (seed 42).
    ctx_1201 = _prepare_task_seed_context(
        manifest=manifest, task_info=manifest["tasks"]["mp-1201"], budget=8, seed=seed,
        raw_model=raw_model, raw_calc=raw_calc, lora_model=lora_model, lora_calc=raw_calc,
        mptrj_all=mptrj_all, device=device,
    )
    y_1201 = ROOT / "data/equitrain53/phonons/dft/mp-1201/phonopy.yaml"
    for label, meth, st in [
        ("lora_S100", "lora", 100),
        ("anchor_mse_mb_S100", "anchor_mse_mb", 100),
        ("acaf_ol_S100", "acaf_ol", 100),
        ("cl_static_b050_p50_S100", "cl_static_b050_p50", 100),
        ("lora_S500", "lora", 500),
        ("anchor_mse_mb_S500", "anchor_mse_mb", 500),
        ("acaf_ol_S500", "acaf_ol", 500),
        ("rd_cl_fast_p10_S500", "rd_cl_fast_p10", 500),
    ]:
        mdl, ev = _train_mace_model(ctx_1201, method=meth, steps=st, seed=seed, device=device)
        m = _evaluate_dft_phonon_displacements(ev, y_1201, save_path=PH_DIR / f"target_mp1201_{label}.npz")
        summary["target_mp1201"][label] = m
        print(f"[3-ph target mp-1201 {label:25s}] force_MAE={m['dft_phonon_force_mae_mev_a']:.2f} meV/A", flush=True)
        del mdl, ev
        torch.cuda.empty_cache()

    # 2c. Single-crystal mp-2160 (500 steps, seed 42) -> 5 unseen phonon crystals.
    ctx_2160 = _prepare_task_seed_context(
        manifest=manifest, task_info=manifest["tasks"]["mp-2160"], budget=8, seed=seed,
        raw_model=raw_model, raw_calc=raw_calc, lora_model=lora_model, lora_calc=raw_calc,
        mptrj_all=mptrj_all, device=device,
    )
    for label, meth in [
        ("lora_S500", "lora"),
        ("anchor_mse_mb_S500", "anchor_mse_mb"),
        ("acaf_ol_S500", "acaf_ol"),
        ("rd_cl_fast_p10_S500", "rd_cl_fast_p10"),
    ]:
        mdl, ev = _train_mace_model(ctx_2160, method=meth, steps=500, seed=seed, device=device)
        summary["unseen_from_mp2160"][label] = {}
        for ph_c in UNSEEN_PHONON_CRYSTALS:
            ypath = ROOT / f"data/equitrain53/phonons/dft/{ph_c}/phonopy.yaml"
            m = _evaluate_dft_phonon_displacements(ev, ypath, save_path=PH_DIR / f"mp2160_{label}_on_{ph_c}.npz")
            summary["unseen_from_mp2160"][label][ph_c] = m
            print(f"[3-ph mp2160->{ph_c:8s} {label:20s}] force_MAE={m['dft_phonon_force_mae_mev_a']:.2f} meV/A", flush=True)
        del mdl, ev
        torch.cuda.empty_cache()

    # 2d. 5-crystal sequential seq1 checkpoints (seed 42) -> 5 unseen phonon crystals.
    for meth in ("lora", "official_l2_tsp", "anchor_mse_mb", "acaf_ol_p5", "rd_cl_hybrid_p5", "rd_cl_fast_p10"):
        cp = CKPT_DIR / f"seq1_seed42_{meth}.pt"
        if not cp.exists():
            print(f"[WARN] Missing checkpoint {cp}", flush=True)
            continue
        blob = torch.load(cp, map_location="cpu", weights_only=False)
        t_sd = blob["trainable_state"]
        if meth == "official_l2_tsp":
            mdl = copy.deepcopy(raw_model).to(device)
            freeze_for_equitrain_l2tsp_official(mdl)
        else:
            mdl = copy.deepcopy(lora_model).to(device)
        with torch.no_grad():
            pmap = dict(mdl.named_parameters())
            for name, tensor in t_sd.items():
                pmap[name].copy_(tensor.to(device=device, dtype=pmap[name].dtype))
        mdl.eval()
        ev = MACEBatchEvaluator(mdl, raw_calc)
        summary["unseen_from_seq1"][meth] = {}
        for ph_c in UNSEEN_PHONON_CRYSTALS:
            ypath = ROOT / f"data/equitrain53/phonons/dft/{ph_c}/phonopy.yaml"
            m = _evaluate_dft_phonon_displacements(ev, ypath, save_path=PH_DIR / f"seq1_{meth}_on_{ph_c}.npz")
            summary["unseen_from_seq1"][meth][ph_c] = m
            print(f"[3-ph seq1->{ph_c:8s} {meth:18s}] force_MAE={m['dft_phonon_force_mae_mev_a']:.2f} meV/A", flush=True)
        del mdl, ev
        torch.cuda.empty_cache()

    atomic_write_json(OUT_DIR / "phonon_forces_summary.json", summary)
    print(f"Saved {OUT_DIR / 'phonon_forces_summary.json'}", flush=True)


def run_only_seq1_distill(device: str = "cuda") -> None:
    from acaf.adapters import freeze_and_inject_lora, load_mace_model
    from acaf.anchors import MACEBatchEvaluator
    from run_phase2_physics import _evaluate_dft_phonon_displacements

    manifest = json.loads((ROOT / "manifests/equitrain53_phase2.json").read_text())
    raw_model, raw_calc = load_mace_model(ROOT / manifest["frozen_protocol"]["backbone_path"], device=device, dtype="float32", head="omat_pbe")
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    cp = CKPT_DIR / "seq1_seed42_anchor_mse_mb.pt"
    if not cp.exists():
        raise FileNotFoundError(f"Missing fixed checkpoint: {cp}")
    blob = torch.load(cp, map_location="cpu", weights_only=False)
    t_sd = blob["trainable_state"]
    mdl = copy.deepcopy(lora_model).to(device)
    with torch.no_grad():
        pmap = dict(mdl.named_parameters())
        for name, tensor in t_sd.items():
            pmap[name].copy_(tensor.to(device=device, dtype=pmap[name].dtype))
    mdl.eval()
    ev = MACEBatchEvaluator(mdl, raw_calc)

    sum_path = OUT_DIR / "phonon_forces_summary.json"
    summary = json.loads(sum_path.read_text())
    summary["unseen_from_seq1"]["anchor_mse_mb"] = {}
    for ph_c in UNSEEN_PHONON_CRYSTALS:
        ypath = ROOT / f"data/equitrain53/phonons/dft/{ph_c}/phonopy.yaml"
        m = _evaluate_dft_phonon_displacements(ev, ypath, save_path=PH_DIR / f"seq1_anchor_mse_mb_on_{ph_c}.npz")
        summary["unseen_from_seq1"]["anchor_mse_mb"][ph_c] = m
        print(f"[3-ph-fix seq1->{ph_c:8s} anchor_mse_mb     ] force_MAE={m['dft_phonon_force_mae_mev_a']:.2f} meV/A", flush=True)
    atomic_write_json(sum_path, summary)
    print(f"Updated {sum_path}", flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--only-seq1-distill", action="store_true")
    args = p.parse_args()
    if args.only_seq1_distill:
        run_only_seq1_distill("cuda")
    else:
        run_all("cuda")
