#!/usr/bin/env python3
"""Phase 4 Block 2C: 5-Crystal Sequential Continual Adaptation (M0 -> C1 -> C2 -> C3 -> C4 -> C5).

3 disjoint 5-crystal sequences (15 locked crystals, strictly disjoint from physics_subset)
x seeds 42..44, K=8, 100 steps/crystal (500 cumulative steps).
Fixed 64 MPtrj bulk anchors (phi_0 teacher cache) shared across all 6 methods:
  lora, official_l2_tsp, anchor_mse_mb, acaf_ol_p5, rd_cl_hybrid_p5, rd_cl_fast_p10.
Saves final Step-500 checkpoints for seq1 seed 42 for Stage 3 unseen phonon evaluation.

Additional options (all default-off): method ``cl_rot_fast_p10`` (Rot-P10, the random-probe control of the reverse runs, run
forward with the same protocol), ``--methods`` filter, ``--limit`` (smoke test) and ``--split-rule crystal --tag NAME``:
the locked protocol draws the 8 training frames of the j-th *visited* crystal with seed + 17 j ("stage" rule), so a crystal
sees different frames in the forward and reverse orderings; the "crystal" rule uses the crystal's forward index instead and
writes to results/phase4/supplementary/seq_fixedsplit/<tag>/runs as a fixed-split control (main results stay stage-indexed).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(ROOT / "scripts")
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from phase4_common import (
    LOCKED_BETA,
    LOCKED_GAMMA,
    LOCKED_MAX_RESTORE_RATIO,
    SEQUENTIAL_SEQUENCES,
    atomic_write_json,
    evaluate_mptrj_dft,
    is_ok_json,
)

OUT_DIR = ROOT / "results/phase4/block2c_seq"
RUNS_DIR = OUT_DIR / "runs"
CKPT_DIR = OUT_DIR / "checkpoints"
SUPP_DIR = ROOT / "results/phase4/supplementary/seq_fixedsplit"
SEEDS = (42, 43, 44)
METHODS = (
    "lora",
    "official_l2_tsp",
    "anchor_mse_mb",
    "acaf_ol_p5",
    "rd_cl_hybrid_p5",
    "rd_cl_fast_p10",
    "cl_rot_fast_p10",
)
# Forward visiting order of all sequential crystals: the fixed ("crystal") split rule indexes the training-frame seed by position here.
CANONICAL_ORDER = [c for cs in SEQUENTIAL_SEQUENCES.values() for c in cs]
assert len(set(CANONICAL_ORDER)) == len(CANONICAL_ORDER)


def crystal_split_seed(seed: int, stage: int, crystal: str, split_rule: str) -> int:
    if split_rule == "stage":
        return seed + stage * 17
    if split_rule == "crystal":
        return seed + 17 * CANONICAL_ORDER.index(crystal)
    raise ValueError(f"Unknown split rule {split_rule!r}")


def runs_dir_for_tag(tag: str | None) -> Path:
    return RUNS_DIR if tag is None else SUPP_DIR / tag / "runs"


def _prepare_crystal_data(tinfo: dict, seed: int, frz_ev, device: str, micro_bs: int = 4) -> dict:
    import torch
    from acaf.data_utils import read_frames

    tr_all = read_frames(ROOT / tinfo["train_path"], slice_str=tinfo["train_slice"], drop_isolated=True)
    te_frames = read_frames(ROOT / tinfo["test_path"], slice_str=tinfo["test_slice"], drop_isolated=True)
    rng = np.random.default_rng(seed)
    tr_idx = sorted(rng.choice(len(tr_all), size=8, replace=False).tolist())
    tr_frames = [tr_all[i] for i in tr_idx]
    mean_atoms = float(np.mean([len(a) for a in tr_frames]))
    bs = 2 if mean_atoms > 180.0 else micro_bs
    eval_bs = 1 if max(len(a) for a in te_frames) > 180 else 4

    with torch.no_grad():
        tb_all = frz_ev.collate(tr_frames)
        e0 = frz_ev.predict_energies(tb_all).cpu().numpy()
    e_ref = np.array([a.get_potential_energy() for a in tr_frames], dtype=np.float64)
    n_at = np.array([len(a) for a in tr_frames], dtype=np.float64)
    shift_pa = float(np.mean((e_ref - e0) / n_at))

    tr_batches = []
    for i in range(0, len(tr_frames), bs):
        sub = tr_frames[i : i + bs]
        tb = frz_ev.collate(sub)
        er = torch.tensor([a.get_potential_energy() for a in sub], device=device, dtype=torch.float32)
        fr = torch.tensor(np.concatenate([a.get_forces() for a in sub], axis=0), device=device, dtype=torch.float32)
        tr_batches.append((tb, er, fr))

    return {
        "name": tinfo["name"],
        "train_batches": tr_batches,
        "test_frames": te_frames,
        "eval_batch_size": eval_bs,
        "shift_per_atom": shift_pa,
    }


def _run_sequence(
    *,
    seq_name: str,
    crystals: list[str],
    seed: int,
    method: str,
    manifest: dict,
    mptrj_all: list,
    raw_model,
    raw_calc,
    lora_model,
    device: str,
    split_rule: str = "stage",
    tag: str | None = None,
) -> dict:
    import torch
    from mace.tools.torch_geometric import Batch
    from acaf.adapters import LoRAHandle, flatten_params, freeze_for_equitrain_l2tsp_official
    from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
    from acaf.anchors import MACEBatchEvaluator
    from acaf.baselines import anchor_mse_minibatch_loss, l2_tsp_penalty
    from acaf.optimizer import ACAFConfig, ACAFOptimizer
    from acaf.telemetry import query_gpu_competing_procs
    from run_afss_sprint import _train_loss_on_batch
    from run_phase2 import _eval_anchor_drift, _evaluate_domain, _evaluate_forgetting

    base_meta = {
        "seq": seq_name,
        "crystals": crystals,
        "seed": seed,
        "method": method,
        "steps_per_crystal": 100,
        "total_steps": 500,
        "split_rule": split_rule,
        "tag": tag,
    }
    model = None
    try:
        src = manifest["source_splits"][str(seed)]
        anchor_a = [mptrj_all[i] for i in src["anchor_indices"]]
        holdout_frames = [mptrj_all[i] for i in src["holdout_indices"]]

        # Prepare frozen teacher references + crystal data.
        frz_m = copy.deepcopy(raw_model).to(device)
        frz_m.eval()
        frz_ev = MACEBatchEvaluator(frz_m, raw_calc)
        dft_before = evaluate_mptrj_dft(frz_ev, holdout_frames, batch_size=8)

        holdout_batches = [frz_ev.collate(holdout_frames[i : i + 8]) for i in range(0, len(holdout_frames), 8)]
        teacher_e_pa, teacher_f = [], []
        for hb in holdout_batches:
            eh, fh = frz_ev.predict_energies_and_forces(hb, create_graph=False, training=False)
            cnts = frz_ev.atom_counts(hb).cpu().numpy()
            teacher_e_pa.append(eh.detach().cpu().numpy() / cnts)
            teacher_f.append(fh.detach().cpu().numpy())

        anchor_batches = [frz_ev.collate(anchor_a[i : i + 16]) for i in range(0, len(anchor_a), 16)]
        anchor_teacher_e_pa, anchor_teacher_f = [], []
        for ab in anchor_batches:
            ea, fa = frz_ev.predict_energies_and_forces(ab, create_graph=False, training=False)
            cnts = frz_ev.atom_counts(ab).cpu().numpy()
            anchor_teacher_e_pa.append(ea.detach().cpu().numpy() / cnts)
            anchor_teacher_f.append(fa.detach().cpu().numpy())

        anchor_graphs = [frz_ev.to_atomic_data(a) for a in anchor_a]
        anchor_e_flat = []
        anchor_f_per_frame = []
        for ab in anchor_batches:
            ea, fa = frz_ev.predict_energies_and_forces(ab, create_graph=False, training=False)
            cnts = frz_ev.atom_counts(ab).cpu().numpy()
            anchor_e_flat.extend((ea.detach().cpu().numpy() / cnts).tolist())
            off = 0
            for c in cnts:
                anchor_f_per_frame.append(fa[off : off + int(c)].detach().clone())
                off += int(c)

        c_data = [
            _prepare_crystal_data(manifest["tasks"][c], crystal_split_seed(seed, j, c, split_rule), frz_ev, device=device)
            for j, c in enumerate(crystals)
        ]
        # Zero-shot scores on each crystal for reference.
        zs_scores = [
            _evaluate_domain(frz_ev, cd["test_frames"], shift_per_atom=cd["shift_per_atom"], batch_size=cd["eval_batch_size"])
            for cd in c_data
        ]
        del frz_m, frz_ev
        torch.cuda.empty_cache()

        # Instantiate trainable model for this method.
        torch.manual_seed(seed)
        if method == "official_l2_tsp":
            model = copy.deepcopy(raw_model).to(device)
            handle = freeze_for_equitrain_l2tsp_official(model)
            lr = 1e-4
        else:
            model = copy.deepcopy(lora_model).to(device)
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
            lr = 5e-4

        model.eval()
        ev = MACEBatchEvaluator(model, raw_calc)
        is_acaf = method in ("acaf_ol_p5", "rd_cl_hybrid_p5", "rd_cl_fast_p10", "cl_rot_fast_p10")
        probes = None
        if is_acaf:
            probes = AFSSProbes.from_mace_frames(
                anchor_a,
                ev,
                AFSSConfig(
                    strategy="f_structblock",
                    k_energy=8,
                    k_force=128,
                    alpha_f=1.0,
                    fd_step=1e-3,
                    n_blocks=8,
                    chunk_size=16,
                    seed=seed + 100,
                ),
            )

        cached_jac = None
        cached_rhat = None
        rng_mb = np.random.default_rng(seed + 940)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        gpu_s = query_gpu_competing_procs(device)
        t0 = time.perf_counter()
        n_builds = 0
        n_syncs = 0
        jac_t = 0.0
        sync_t = 0.0

        stages: list[dict] = []
        # diagonal[j] = E/F on crystal j immediately after stage j completes.
        diag_e: list[float] = []
        diag_f: list[float] = []

        for j, cd in enumerate(c_data):
            if is_acaf:
                mode = "incremental" if method == "acaf_ol_p5" else "restore"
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
                if cached_jac is not None:
                    opt.jac = cached_jac
                    opt.r_hat = cached_rhat.clone() if cached_rhat is not None else None
                pg_holder = opt.base_optimizer.param_groups
            else:
                opt_adam = torch.optim.AdamW(handle.params, lr=lr, weight_decay=0.0)
                pg_holder = opt_adam.param_groups

            for local_step in range(1, 101):
                global_step = j * 100 + local_step
                cur_lr = (0.1 * lr) if local_step == 1 else lr
                for pg in pg_holder:
                    pg["lr"] = cur_lr
                tb, er, fr = cd["train_batches"][(local_step - 1) % len(cd["train_batches"])]

                if is_acaf:
                    opt.zero_grad()
                    loss = _train_loss_on_batch(ev, tb, er, fr, cd["shift_per_atom"], force_weight=10.0)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at stage {j+1} step {local_step}")
                    loss.backward()
                    opt.step()

                    # P5 schedules rebuild at every stage start; P10 schedules (RD-P10, Rot-P10) also refresh at the mid-stage step.
                    do_build = (local_step == 1) or (method in ("rd_cl_fast_p10", "cl_rot_fast_p10") and local_step == 50)
                    if do_build:
                        assert probes is not None
                        if method == "acaf_ol_p5":
                            jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32)
                            opt.set_jacobian(jac_r)
                        elif global_step == 1:
                            jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32)
                            ts0 = time.perf_counter()
                            r_true = probes.evaluate_exact_normalized_residual()
                            sync_t += time.perf_counter() - ts0
                            n_syncs += 1
                            opt.set_jacobian(jac_r, true_residual=r_true)
                        else:
                            # Rot-P10 is the isomorphic random-probe control (fresh orthogonal directions, no residual alignment).
                            rmode = "block8" if method == "rd_cl_hybrid_p5" else "single_orth"
                            ts0 = time.perf_counter()
                            e_cur_pa, f_cur = probes.evaluate_current_exact_ef()
                            sync_t += time.perf_counter() - ts0
                            n_syncs += 1
                            probes.update_residual_directed_probes(
                                e_cur_pa,
                                f_cur,
                                rand_mode=rmode,
                                rand_seed=seed + 100 + global_step,
                                use_residual_directions=(method != "cl_rot_fast_p10"),
                            )
                            jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32)
                            r_true = probes.evaluate_exact_normalized_residual(e_cur_pa=e_cur_pa, f_cur=f_cur)
                            opt.set_jacobian(jac_r, true_residual=r_true)
                        jac_t += jac_r.build_time_s
                        n_builds += 1
                    elif method == "rd_cl_hybrid_p5" and local_step == 50 and opt.jac is not None:
                        assert probes is not None
                        ts0 = time.perf_counter()
                        r_true = probes.evaluate_exact_normalized_residual()
                        sync_t += time.perf_counter() - ts0
                        n_syncs += 1
                        opt.r_hat = r_true.to(device=opt.jac.J.device, dtype=torch.float64)
                elif method == "anchor_mse_mb":
                    opt_adam.zero_grad()
                    loss_t = _train_loss_on_batch(ev, tb, er, fr, cd["shift_per_atom"], force_weight=10.0)
                    mb_idx = rng_mb.choice(len(anchor_graphs), size=4, replace=False).tolist()
                    mb_b = Batch.from_data_list([anchor_graphs[i] for i in mb_idx]).to(device).to_dict()
                    mb_b["positions"] = mb_b["positions"].to(torch.float32)
                    t_e = torch.tensor([anchor_e_flat[i] for i in mb_idx], device=device, dtype=torch.float32)
                    t_f = torch.cat([anchor_f_per_frame[i] for i in mb_idx], dim=0)
                    loss = loss_t + 0.05 * anchor_mse_minibatch_loss(ev, mb_b, t_e, t_f, force_weight=10.0)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at stage {j+1} step {local_step}")
                    loss.backward()
                    opt_adam.step()
                else:
                    opt_adam.zero_grad()
                    loss = _train_loss_on_batch(ev, tb, er, fr, cd["shift_per_atom"], force_weight=10.0)
                    if method == "official_l2_tsp":
                        loss = loss + 1e-4 * l2_tsp_penalty(handle.params, handle.phi_0)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at stage {j+1} step {local_step}")
                    loss.backward()
                    opt_adam.step()

            if is_acaf:
                cached_jac = opt.jac
                cached_rhat = opt.r_hat.detach().clone() if opt.r_hat is not None else None

            # Evaluate current crystal C_j, all earlier crystals C_0..C_{j-1}, MPtrj drift, and MPtrj DFT.
            eval_crystals = []
            for k in range(j + 1):
                ck = c_data[k]
                mk = _evaluate_domain(ev, ck["test_frames"], shift_per_atom=ck["shift_per_atom"], batch_size=ck["eval_batch_size"])
                eval_crystals.append({"crystal": ck["name"], **mk})
            diag_e.append(eval_crystals[j]["e_mae_mev_atom"])
            diag_f.append(eval_crystals[j]["f_mae_mev_a"])

            bwt_e_list = [eval_crystals[k]["e_mae_mev_atom"] - diag_e[k] for k in range(j)]
            bwt_f_list = [eval_crystals[k]["f_mae_mev_a"] - diag_f[k] for k in range(j)]
            hold_m = _evaluate_forgetting(ev, holdout_batches, teacher_e_pa, teacher_f)
            anc_m = _eval_anchor_drift(ev, anchor_batches, anchor_teacher_e_pa, anchor_teacher_f)
            dft_now = evaluate_mptrj_dft(ev, holdout_frames, batch_size=8)

            stages.append(
                {
                    "stage": j + 1,
                    "crystal": cd["name"],
                    "zero_shot_e": zs_scores[j]["e_mae_mev_atom"],
                    "zero_shot_f": zs_scores[j]["f_mae_mev_a"],
                    "current_e_mae": eval_crystals[j]["e_mae_mev_atom"],
                    "current_f_mae": eval_crystals[j]["f_mae_mev_a"],
                    "backward_forgetting_e_mean": float(np.mean(bwt_e_list)) if bwt_e_list else 0.0,
                    "backward_forgetting_f_mean": float(np.mean(bwt_f_list)) if bwt_f_list else 0.0,
                    "per_crystal_eval": eval_crystals,
                    **hold_m,
                    **anc_m,
                    "mptrj_dft_e_before": dft_before["mptrj_dft_e_mae_mev_atom"],
                    "mptrj_dft_f_before": dft_before["mptrj_dft_f_mae_mev_a"],
                    "mptrj_dft_e_after": dft_now["mptrj_dft_e_mae_mev_atom"],
                    "mptrj_dft_f_after": dft_now["mptrj_dft_f_mae_mev_a"],
                    "mptrj_dft_e_change": dft_now["mptrj_dft_e_mae_mev_atom"] - dft_before["mptrj_dft_e_mae_mev_atom"],
                    "mptrj_dft_f_change": dft_now["mptrj_dft_f_mae_mev_a"] - dft_before["mptrj_dft_f_mae_mev_a"],
                }
            )

        torch.cuda.synchronize(device)
        wall_s = time.perf_counter() - t0
        gpu_e = query_gpu_competing_procs(device)
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

        # Save final checkpoint for seq1 seed 42 for Stage 3 unseen phonon showcase (locked protocol runs only).
        ckpt_path = None
        if seq_name == "seq1" and seed == 42 and tag is None:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            cp = CKPT_DIR / f"seq1_seed42_{method}.pt"
            trainable_sd = {n: p.detach().cpu().clone() for n, p in handle.trainable_params}
            torch.save({"method": method, "seq": seq_name, "seed": seed, "trainable_state": trainable_sd}, cp)
            ckpt_path = str(cp.relative_to(ROOT))

        return {
            **base_meta,
            "status": "ok",
            "stages": stages,
            "final_bwt_e": stages[-1]["backward_forgetting_e_mean"],
            "final_bwt_f": stages[-1]["backward_forgetting_f_mean"],
            "final_drift_e": stages[-1]["holdout_e_drift_mae_mev_atom"],
            "final_drift_f": stages[-1]["holdout_f_drift_mae_mev_a"],
            "final_anc_f": stages[-1]["anchor_f_drift_rmse_mev_a"],
            "final_dft_e_change": stages[-1]["mptrj_dft_e_change"],
            "final_dft_f_change": stages[-1]["mptrj_dft_f_change"],
            "mean_current_e": float(np.mean([st["current_e_mae"] for st in stages])),
            "mean_current_f": float(np.mean([st["current_f_mae"] for st in stages])),
            "n_jac_builds": n_builds,
            "n_residual_syncs": n_syncs,
            "jac_build_time_s": float(jac_t),
            "residual_sync_time_s": float(sync_t),
            "wall_time_s": float(wall_s),
            "peak_vram_mb": peak_mb,
            "checkpoint_path": ckpt_path,
            "competing_gpu_procs": int(max(gpu_s["competing_gpu_procs"], gpu_e["competing_gpu_procs"])),
        }
    except Exception as exc:
        return {
            **base_meta,
            "status": "nan_or_failed",
            "error": str(exc),
            "traceback": traceback.format_exc()[-1000:],
        }
    finally:
        if model is not None:
            del model
        torch.cuda.empty_cache()


def run_shard(
    shard_idx: int,
    num_shards: int,
    device: str,
    methods: list[str] | None = None,
    split_rule: str = "stage",
    tag: str | None = None,
    limit: int | None = None,
) -> None:
    import torch
    from acaf.adapters import freeze_and_inject_lora, load_mace_model
    from acaf.data_utils import read_frames

    # The locked (untagged) directory only ever receives stage-rule runs; any other rule is written under a supplementary tag.
    assert tag is not None or split_rule == "stage", "non-default split rules require --tag"
    method_list = list(methods) if methods else list(METHODS)
    unknown = [m for m in method_list if m not in METHODS]
    assert not unknown, unknown

    manifest = json.loads((ROOT / "manifests/equitrain53_phase2.json").read_text())
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    runs_dir = runs_dir_for_tag(tag)
    runs_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (seq_name, crystals, seed, method)
        for seq_name, crystals in SEQUENTIAL_SEQUENCES.items()
        for seed in SEEDS
        for method in method_list
    ]
    my_jobs = [j for i, j in enumerate(jobs) if (i % num_shards) == shard_idx]
    pending = []
    for seq_name, crystals, seed, method in my_jobs:
        fp = runs_dir / f"{seq_name}_seed{seed}_{method}.json"
        if is_ok_json(fp, seq=seq_name, seed=seed, method=method):
            continue
        pending.append((seq_name, crystals, seed, method, fp))
    if limit is not None:
        pending = pending[:limit]

    print(f"[2C shard {shard_idx}/{num_shards} split={split_rule} tag={tag}] Active jobs: {len(pending)}/{len(my_jobs)} -> {runs_dir}", flush=True)
    if not pending:
        return

    bpath = ROOT / manifest["frozen_protocol"]["backbone_path"]
    raw_model, raw_calc = load_mace_model(bpath, device=device, dtype="float32", head="omat_pbe")
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    for seq_name, crystals, seed, method, fp in pending:
        res = _run_sequence(
            seq_name=seq_name,
            crystals=crystals,
            seed=seed,
            method=method,
            manifest=manifest,
            mptrj_all=mptrj_all,
            raw_model=raw_model,
            raw_calc=raw_calc,
            lora_model=lora_model,
            device=device,
            split_rule=split_rule,
            tag=tag,
        )
        atomic_write_json(fp, res)
        if res["status"] == "ok":
            print(
                f"[2C {seq_name} s={seed} {method:16s}] "
                f"curE={res['mean_current_e']:6.2f} curF={res['mean_current_f']:5.2f} | "
                f"BWT_E={res['final_bwt_e']:+6.2f} BWT_F={res['final_bwt_f']:+5.2f} | "
                f"dE={res['final_drift_e']:5.2f} dF={res['final_drift_f']:5.2f} | "
                f"dftΔF={res['final_dft_f_change']:+5.2f} t={res['wall_time_s']:5.1f}s",
                flush=True,
            )
        else:
            print(f"[FAILED] {fp.name}: {res.get('error')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--methods", nargs="*", default=None, help="subset of METHODS (default: all)")
    p.add_argument("--split-rule", choices=["stage", "crystal"], default="stage")
    p.add_argument("--tag", default=None, help="write to results/phase4/supplementary/seq_fixedsplit/<tag>/runs (required for --split-rule crystal)")
    p.add_argument("--limit", type=int, default=None, help="run only the first N pending jobs of this shard (smoke test)")
    args = p.parse_args()
    run_shard(args.shard_idx, args.num_shards, args.device, args.methods, args.split_rule, args.tag, args.limit)


if __name__ == "__main__":
    main()
