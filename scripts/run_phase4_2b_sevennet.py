#!/usr/bin/env python3
"""Phase 4 Block 2B (SevenNet-0) + Stage 3 SevenNet-0 Q-spectrum (run under .venv-gnn/bin/python)."""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(ROOT / "scripts")
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from acaf.afss import compute_afss_jacobian
from acaf.backbones.backbone_sevenn import SevenNetBB
from acaf.data_utils import read_frames
from acaf.optimizer import ACAFConfig, ACAFOptimizer
from acaf.telemetry import CostTracker, query_gpu_competing_procs
from phase4_common import (
    CROSS_BACKBONE_FIVE_SEED_TASKS,
    LOCKED_BETA,
    LOCKED_GAMMA,
    LOCKED_MAX_RESTORE_RATIO,
    LOCKED_P_RES,
    SPECTRUM_CRYSTALS,
    atomic_write_json,
    compute_q_spectrum_stats,
    is_ok_json,
)
from run_phase2_cross_backbone import (
    SevenNetBatchEvaluator,
    _build_sevenn_probes,
    _eval_domain_sevenn,
    _eval_forgetting_sevenn,
    _select_sevenn_adapter_params,
)

OUT_DIR = ROOT / "results/phase4/block2b_100/runs_sevennet_20"
SPEC_OUT = ROOT / "results/phase4/stage3/q_spectrum_sevennet.json"


def run_sevennet_all(device: str = "cuda") -> None:
    manifest = json.loads((ROOT / "manifests/equitrain53_phase2.json").read_text())
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    tasks = list(manifest["subsets"]["budget_subset"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_bb = SevenNetBB()
    base_state = {k: v.detach().cpu().clone() for k, v in base_bb.model.state_dict().items()}

    # 1. Run locked cl_static_b050_p50 across exact matched seeds (64 runs).
    for task_name in tasks:
        tinfo = manifest["tasks"][task_name]
        tr_all = read_frames(ROOT / tinfo["train_path"], slice_str=tinfo["train_slice"], drop_isolated=True)
        te_frames = read_frames(ROOT / tinfo["test_path"], slice_str=tinfo["test_slice"], drop_isolated=True)
        t_seeds = [42, 43, 44, 45, 46] if task_name in CROSS_BACKBONE_FIVE_SEED_TASKS else [42, 43, 44]

        for seed in t_seeds:
            out_fp = OUT_DIR / f"{task_name}_B8_S100_seed{seed}_cl_static_b050_p50.json"
            if is_ok_json(out_fp, task=task_name, seed=seed, method="cl_static_b050_p50"):
                continue

            rng = np.random.default_rng(seed)
            tr_idx = sorted(rng.choice(len(tr_all), size=8, replace=False).tolist())
            train_frames = [tr_all[i] for i in tr_idx]
            src_split = manifest["source_splits"][str(seed)]
            anchor_a = [mptrj_all[i] for i in src_split["anchor_indices"]]
            holdout_frames = [mptrj_all[i] for i in src_split["holdout_indices"]]

            base_bb.model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
            ref_ev = SevenNetBatchEvaluator(base_bb)
            tb_check = ref_ev.collate(train_frames[:2])
            with torch.no_grad():
                _ = ref_ev.predict_energies(tb_check)
                e_tr_frz = ref_ev.predict_energies(ref_ev.collate(train_frames)).cpu().numpy()
            shift_pa = float(
                np.mean(
                    (np.array([a.get_potential_energy() for a in train_frames]) - e_tr_frz)
                    / np.array([len(a) for a in train_frames])
                )
            )
            zs_test = _eval_domain_sevenn(ref_ev, te_frames, shift_pa)

            h_batches = [ref_ev.collate(holdout_frames[i : i + 8]) for i in range(0, len(holdout_frames), 8)]
            t_e_pa, t_f = [], []
            for hb in h_batches:
                eh, fh = ref_ev.predict_energies_and_forces(hb, create_graph=False, training=False)
                cnts = ref_ev.atom_counts(hb).cpu().numpy()
                t_e_pa.append(eh.detach().cpu().numpy() / cnts)
                t_f.append(fh.detach().cpu().numpy())

            tr_batches = []
            for i in range(0, 8, 4):
                sub = train_frames[i : i + 4]
                tb = ref_ev.collate(sub)
                er = torch.tensor([a.get_potential_energy() for a in sub], device=device, dtype=torch.float32)
                fr = torch.tensor(np.concatenate([a.get_forces() for a in sub], axis=0), device=device, dtype=torch.float32)
                tr_batches.append((tb, er, fr))

            try:
                torch.manual_seed(seed)
                base_bb.model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
                handle = _select_sevenn_adapter_params(base_bb.model)
                tracker = CostTracker(enabled=False)
                ev = SevenNetBatchEvaluator(base_bb, cost_tracker=tracker)
                probes = _build_sevenn_probes(anchor_a, ev, seed + 100)
                lr = 5e-4
                opt = ACAFOptimizer(
                    handle.params,
                    handle.phi_0,
                    lr=lr,
                    config=ACAFConfig(
                        gamma_tilde=LOCKED_GAMMA,
                        mode="restore",
                        restore_beta=LOCKED_BETA,
                        max_restore_ratio=LOCKED_MAX_RESTORE_RATIO,
                        already_normalized=True,
                    ),
                )

                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                gpu_s = query_gpu_competing_procs(device)
                tracker.enabled = True
                t0 = time.perf_counter()
                jac_t = 0.0
                sync_t = 0.0
                n_syncs = 0

                for step in range(1, 101):
                    for pg in opt.base_optimizer.param_groups:
                        pg["lr"] = (0.1 * lr) if step == 1 else lr
                    tb, er, fr = tr_batches[(step - 1) % len(tr_batches)]
                    opt.zero_grad()
                    ep, fp = ev.predict_energies_and_forces(tb, create_graph=True, training=True)
                    cnts = ev.atom_counts(tb).to(dtype=ep.dtype)
                    loss = torch.mean(((ep + shift_pa * cnts - er) / cnts) ** 2) + 10.0 * torch.mean((fp - fr) ** 2)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at step {step}")
                    loss.backward()
                    tracker.record_backward(1)
                    opt.step()

                    if step == 1:
                        jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                        jac_t += jac.build_time_s
                        ts0 = time.perf_counter()
                        r_true = probes.evaluate_exact_normalized_residual()
                        sync_t += time.perf_counter() - ts0
                        n_syncs += 1
                        opt.set_jacobian(jac, true_residual=r_true)
                    elif step == LOCKED_P_RES:
                        ts0 = time.perf_counter()
                        r_true = probes.evaluate_exact_normalized_residual()
                        sync_t += time.perf_counter() - ts0
                        n_syncs += 1
                        opt.r_hat = r_true.to(device=opt.jac.J.device, dtype=torch.float64)

                torch.cuda.synchronize(device)
                wall_s = time.perf_counter() - t0
                tracker.enabled = False
                gpu_e = query_gpu_competing_procs(device)
                peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

                te_m = _eval_domain_sevenn(ev, te_frames, shift_pa)
                ho_m = _eval_forgetting_sevenn(ev, h_batches, t_e_pa, t_f)
                for k, v in {**te_m, **ho_m}.items():
                    if not math.isfinite(float(v)):
                        raise FloatingPointError(f"Non-finite {k}={v}")

                res = {
                    "backbone": "sevennet-0",
                    "task": task_name,
                    "split": tinfo["split"],
                    "seed": seed,
                    "method": "cl_static_b050_p50",
                    "status": "ok",
                    "zero_shot_e": zs_test["e_mae_mev_atom"],
                    "zero_shot_f": zs_test["f_mae_mev_a"],
                    **te_m,
                    **ho_m,
                    "target_e_gain": zs_test["e_mae_mev_atom"] - te_m["e_mae_mev_atom"],
                    "target_f_gain": zs_test["f_mae_mev_a"] - te_m["f_mae_mev_a"],
                    "jac_build_time_s": float(jac_t),
                    "n_jac_builds": 1,
                    "n_residual_syncs": n_syncs,
                    "residual_sync_time_s": float(sync_t),
                    "wall_time_s": float(wall_s),
                    "peak_vram_mb": peak_mb,
                    **tracker.to_dict(),
                    "competing_gpu_procs": int(max(gpu_s["competing_gpu_procs"], gpu_e["competing_gpu_procs"])),
                }
            except Exception as exc:
                res = {
                    "backbone": "sevennet-0",
                    "task": task_name,
                    "seed": seed,
                    "method": "cl_static_b050_p50",
                    "status": "nan_or_failed",
                    "error": str(exc),
                    "traceback": traceback.format_exc()[-1000:],
                }
            atomic_write_json(out_fp, res)
            if res["status"] == "ok":
                print(
                    f"[2B-7N {task_name:11s} s={seed}] tE={res['e_mae_mev_atom']:6.3f} tF={res['f_mae_mev_a']:6.2f} "
                    f"dE={res['holdout_e_drift_mae_mev_atom']:5.2f} dF={res['holdout_f_drift_mae_mev_a']:5.2f} "
                    f"t={res['wall_time_s']:4.1f}s",
                    flush=True,
                )
            else:
                print(f"[FAILED] {out_fp.name}: {res.get('error')}", flush=True)

    # 2. Stage 3 SevenNet-0 Q spectral anatomy across 5 crystals (seed 42).
    spec_out: dict = {"backbone": "sevennet-0", "seed": 42, "crystals": {}}
    seed = 42
    anc_idx = manifest["source_splits"][str(seed)]["anchor_indices"]
    anchor_a = [mptrj_all[i] for i in anc_idx]
    for task_name in SPECTRUM_CRYSTALS:
        tinfo = manifest["tasks"][task_name]
        tr_all = read_frames(ROOT / tinfo["train_path"], slice_str=tinfo["train_slice"], drop_isolated=True)
        rng = np.random.default_rng(seed)
        tr_idx = sorted(rng.choice(len(tr_all), size=8, replace=False).tolist())
        train_frames = [tr_all[i] for i in tr_idx]

        base_bb.model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        handle = _select_sevenn_adapter_params(base_bb.model)
        ev = SevenNetBatchEvaluator(base_bb)
        with torch.no_grad():
            _ = ev.predict_energies(ev.collate(train_frames[:2]))
            e0 = ev.predict_energies(ev.collate(train_frames)).cpu().numpy()
        shift_pa = float(np.mean((np.array([a.get_potential_energy() for a in train_frames]) - e0) / np.array([len(a) for a in train_frames])))

        # Exact unified Step-1 0.1*eta warm-start.
        opt = torch.optim.AdamW(handle.params, lr=5e-5, weight_decay=0.0)
        sub = train_frames[:4]
        tb = ev.collate(sub)
        er = torch.tensor([a.get_potential_energy() for a in sub], device=device, dtype=torch.float32)
        fr = torch.tensor(np.concatenate([a.get_forces() for a in sub], axis=0), device=device, dtype=torch.float32)
        opt.zero_grad()
        ep, fp = ev.predict_energies_and_forces(tb, create_graph=True, training=True)
        cnts = ev.atom_counts(tb).to(dtype=ep.dtype)
        loss = torch.mean(((ep + shift_pa * cnts - er) / cnts) ** 2) + 10.0 * torch.mean((fp - fr) ** 2)
        loss.backward()
        opt.step()

        probes = _build_sevenn_probes(anchor_a, ev, seed + 100)
        jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32)
        stats = compute_q_spectrum_stats(jac.J, 8, 128)
        stats["zero_col_fraction"] = float(jac.zero_col_fraction)
        stats["trainable_params"] = int(handle.trainable_count)
        spec_out["crystals"][task_name] = stats
        print(
            f"[3-7N-spec {task_name:11s}] eff_rank(Q)={stats['Q']['effective_rank']:.1f}/136 "
            f"eff_rank(QF)={stats['Q_F']['effective_rank']:.1f}/128 "
            f"ang={stats['principal_angles_QE_QF']['median_deg']:.1f}deg",
            flush=True,
        )
        del probes, jac
        torch.cuda.empty_cache()

    atomic_write_json(SPEC_OUT, spec_out)
    print(f"Saved {SPEC_OUT}", flush=True)


if __name__ == "__main__":
    run_sevennet_all("cuda")
