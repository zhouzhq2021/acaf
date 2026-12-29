#!/usr/bin/env python3
"""Phase 2 FINAL FROZEN Execution Runner (Batches dry_run, 2A, 2B_budget, 2B_ablation)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from acaf.adapters import (
    LoRAHandle,
    flatten_params,
    freeze_and_inject_lora,
    freeze_for_equitrain_l2tsp,
    freeze_for_equitrain_l2tsp_official,
    load_mace_model,
)
from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
from acaf.anchors import MACEBatchEvaluator
from acaf.baselines import agem_project_grads, anchor_mse_minibatch_loss, l2_tsp_penalty, ogd_preadam_project_grads
from acaf.data_utils import read_frames
from acaf.optimizer import ACAFConfig, ACAFOptimizer
from acaf.telemetry import CostTracker, query_gpu_competing_procs
from run_afss_sprint import _evaluate_domain, _evaluate_forgetting, _train_loss_on_batch

ROOT = Path(__file__).resolve().parents[1]


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def _batch_specs(batch_name: str, budgets_override: Sequence[int] | None = None) -> list[dict]:
    if batch_name == "dry_run":
        return [
            {"budget": 8, "steps": 100, "method": "zero_shot", "kind": "zero_shot"},
            {"budget": 8, "steps": 100, "method": "full_ft", "kind": "full_ft", "lr": 1e-4},
            {"budget": 8, "steps": 100, "method": "lora", "kind": "lora", "lr": 5e-4},
            {"budget": 8, "steps": 100, "method": "equitrain_l2tsp", "kind": "equitrain_l2tsp", "lr": 1e-4, "l2_lambda": 1e-4},
            {"budget": 8, "steps": 100, "method": "anchor_mse_mb", "kind": "anchor_mse_mb", "lr": 5e-4, "m_anchor": 4, "mu": 0.05},
            {"budget": 8, "steps": 100, "method": "agem", "kind": "agem", "lr": 5e-4, "m_anchor": 4},
            {"budget": 8, "steps": 100, "method": "ogd_preadam", "kind": "ogd_preadam", "lr": 5e-4, "refresh_schedule": "warm_1build_lr01"},
            {"budget": 8, "steps": 100, "method": "acaf_afss", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_structblock", "refresh_schedule": "warm_1build_lr01"},
        ]
    if batch_name == "2A":
        return [
            {"budget": 8, "steps": 100, "method": "zero_shot", "kind": "zero_shot"},
            {"budget": 8, "steps": 100, "method": "full_ft", "kind": "full_ft", "lr": 1e-4},
            {"budget": 8, "steps": 100, "method": "lora", "kind": "lora", "lr": 5e-4},
            {"budget": 8, "steps": 100, "method": "equitrain_l2tsp", "kind": "equitrain_l2tsp", "lr": 1e-4, "l2_lambda": 1e-4},
            {"budget": 8, "steps": 100, "method": "anchor_mse_mb", "kind": "anchor_mse_mb", "lr": 5e-4, "m_anchor": 4, "mu": 0.05},
            {"budget": 8, "steps": 100, "method": "acaf_afss", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_structblock", "refresh_schedule": "warm_1build_lr01"},
        ]
    if batch_name == "2B_budget":
        specs: list[dict] = []
        budgets_list = list(budgets_override) if budgets_override is not None else [4, 16, 32]
        for b in budgets_list:
            specs.extend(
                [
                    {"budget": b, "steps": 100, "method": "zero_shot", "kind": "zero_shot"},
                    {"budget": b, "steps": 100, "method": "lora", "kind": "lora", "lr": 5e-4},
                    {"budget": b, "steps": 100, "method": "equitrain_l2tsp", "kind": "equitrain_l2tsp", "lr": 1e-4, "l2_lambda": 1e-4},
                    {"budget": b, "steps": 100, "method": "anchor_mse_mb", "kind": "anchor_mse_mb", "lr": 5e-4, "m_anchor": 4, "mu": 0.05},
                    {"budget": b, "steps": 100, "method": "acaf_afss", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_structblock", "refresh_schedule": "warm_1build_lr01"},
                    # The closed-loop variant on the same engine (beta = 0.5, P_res = 50, one build).
                    {
                        "budget": b, "steps": 100, "method": "cl_static_b050_p50", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_structblock",
                        "gamma_tilde": 200.0, "refresh_steps": [1], "acaf_mode": "restore", "probe_refresh_mode": "fixed",
                        "restore_beta": 0.5, "max_restore_ratio": None, "residual_sync_interval": 50,
                    },
                ]
            )
        return specs
    if batch_name == "2B_ablation":
        specs = [
            {"budget": 8, "steps": 100, "method": "agem", "kind": "agem", "lr": 5e-4, "m_anchor": 4},
            {"budget": 8, "steps": 100, "method": "ogd_preadam", "kind": "ogd_preadam", "lr": 5e-4, "refresh_schedule": "warm_1build_lr01"},
            {"budget": 8, "steps": 100, "method": "equitrain_l2tsp_lam1e-3", "kind": "equitrain_l2tsp", "lr": 1e-4, "l2_lambda": 1e-3},
            {"budget": 8, "steps": 100, "method": "anchor_mse_mb_mu0.1", "kind": "anchor_mse_mb", "lr": 5e-4, "m_anchor": 4, "mu": 0.10},
            {"budget": 8, "steps": 100, "method": "acaf_f_aligned", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_aligned", "refresh_schedule": "warm_1build_lr01"},
        ]
        for st in (300, 500):
            specs.extend(
                [
                    {"budget": 8, "steps": st, "method": "lora", "kind": "lora", "lr": 5e-4},
                    {"budget": 8, "steps": st, "method": "anchor_mse_mb", "kind": "anchor_mse_mb", "lr": 5e-4, "m_anchor": 4, "mu": 0.05},
                    {"budget": 8, "steps": st, "method": "acaf_afss", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_structblock", "refresh_schedule": "warm_2builds_lr01"},
                ]
            )
        return specs
    if batch_name == "25_official_l2tsp":
        return [{"budget": 8, "steps": 100, "method": "official_l2_tsp", "kind": "official_l2_tsp", "lr": 1e-4, "l2_lambda": 1e-4}]
    if batch_name == "25_official_l2tsp_abl":
        return [{"budget": 8, "steps": 100, "method": "official_l2_tsp_lam1e-3", "kind": "official_l2_tsp", "lr": 1e-4, "l2_lambda": 1e-3}]
    raise ValueError(f"Unknown batch {batch_name!r}")


def _prepare_task_seed_context(
    *,
    manifest: dict,
    task_info: dict,
    budget: int,
    seed: int,
    raw_model: torch.nn.Module,
    raw_calc,
    lora_model: torch.nn.Module,
    lora_calc,
    mptrj_all: list,
    device: str,
    anchor_indices: list[int] | None = None,
    holdout_indices: list[int] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    tr_frames_all = read_frames(ROOT / task_info["train_path"], slice_str=task_info["train_slice"], drop_isolated=True)
    te_frames = read_frames(ROOT / task_info["test_path"], slice_str=task_info["test_slice"], drop_isolated=True)

    tr_idx = sorted(rng.choice(len(tr_frames_all), size=budget, replace=False).tolist())
    train_frames = [tr_frames_all[i] for i in tr_idx]

    # Anchor and holdout sets come from the manifest (drawn per seed at manifest-build time) unless a caller passes explicit
    # index lists into the same MPtrj pool, e.g. the element-stratified anchor control.
    src_split = manifest["source_splits"][str(seed)]
    anchor_idx = list(src_split["anchor_indices"]) if anchor_indices is None else [int(i) for i in anchor_indices]
    holdout_idx = list(src_split["holdout_indices"]) if holdout_indices is None else [int(i) for i in holdout_indices]
    anchor_a = [mptrj_all[i] for i in anchor_idx]
    holdout_frames = [mptrj_all[i] for i in holdout_idx]
    assert len(set(anchor_idx) & set(holdout_idx)) == 0

    base_ev = MACEBatchEvaluator(copy.deepcopy(raw_model).to(device), raw_calc)

    e_tr_parts = []
    with torch.no_grad():
        for i in range(0, len(train_frames), 8):
            b = base_ev.collate(train_frames[i : i + 8])
            e_tr_parts.append(base_ev.predict_energies(b).cpu().numpy())
    e_tr_frozen = np.concatenate(e_tr_parts, axis=0)
    e_tr_refs = np.array([a.get_potential_energy() for a in train_frames], dtype=np.float64)
    n_tr_atoms = np.array([len(a) for a in train_frames], dtype=np.float64)
    shift_per_atom = float(np.mean((e_tr_refs - e_tr_frozen) / n_tr_atoms))

    eval_bs = 4 if task_info["mean_atoms_per_frame"] > 180.0 else 8
    zero_shot_test = _evaluate_domain(base_ev, te_frames, shift_per_atom=shift_per_atom, batch_size=eval_bs)

    holdout_batches = [base_ev.collate(holdout_frames[i : i + 8]) for i in range(0, len(holdout_frames), 8)]
    teacher_e_pa: list[np.ndarray] = []
    teacher_f: list[np.ndarray] = []
    for hb in holdout_batches:
        eh, fh = base_ev.predict_energies_and_forces(hb, create_graph=False, training=False)
        cnts = base_ev.atom_counts(hb).cpu().numpy()
        teacher_e_pa.append(eh.detach().cpu().numpy() / cnts)
        teacher_f.append(fh.detach().cpu().numpy())

    anchor_batches = [base_ev.collate(anchor_a[i : i + 16]) for i in range(0, len(anchor_a), 16)]
    anchor_teacher_e_pa: list[np.ndarray] = []
    anchor_teacher_f: list[np.ndarray] = []
    anchor_e_flat: list[float] = []
    anchor_f_per_frame: list[torch.Tensor] = []
    for ab in anchor_batches:
        ea, fa = base_ev.predict_energies_and_forces(ab, create_graph=False, training=False)
        cnts = base_ev.atom_counts(ab).cpu().numpy()
        anchor_teacher_e_pa.append(ea.detach().cpu().numpy() / cnts)
        anchor_teacher_f.append(fa.detach().cpu().numpy())
        anchor_e_flat.extend((ea.detach().cpu().numpy() / cnts).tolist())
        ptr = ab["ptr"]
        for i in range(len(cnts)):
            anchor_f_per_frame.append(fa[int(ptr[i].item()) : int(ptr[i + 1].item())].detach().clone())

    anchor_graphs = [base_ev.to_atomic_data(a) for a in anchor_a]

    micro_bs = 2 if task_info["mean_atoms_per_frame"] > 180.0 else 4
    train_batches = []
    for i in range(0, budget, micro_bs):
        sub = train_frames[i : i + micro_bs]
        tb = base_ev.collate(sub)
        er = torch.tensor([a.get_potential_energy() for a in sub], device=device, dtype=torch.float32)
        fr = torch.tensor(np.concatenate([a.get_forces() for a in sub], axis=0), device=device, dtype=torch.float32)
        train_batches.append((tb, er, fr))

    del base_ev
    torch.cuda.empty_cache()

    return {
        "train_batches": train_batches,
        "test_frames": te_frames,
        "eval_batch_size": eval_bs,
        "anchor_a": anchor_a,
        "anchor_graphs": anchor_graphs,
        "anchor_e_flat": anchor_e_flat,
        "anchor_f_per_frame": anchor_f_per_frame,
        "anchor_batches": anchor_batches,
        "anchor_teacher_e_pa": anchor_teacher_e_pa,
        "anchor_teacher_f": anchor_teacher_f,
        "holdout_batches": holdout_batches,
        "teacher_e_pa": teacher_e_pa,
        "teacher_f": teacher_f,
        "shift_per_atom": shift_per_atom,
        "zero_shot_test": zero_shot_test,
        "raw_model": raw_model,
        "raw_calc": raw_calc,
        "lora_model": lora_model,
        "lora_calc": lora_calc,
        "anchor_indices": anchor_idx,
        "holdout_indices": holdout_idx,
    }


def _eval_anchor_drift(
    ev: MACEBatchEvaluator,
    anchor_batches: list[dict[str, torch.Tensor]],
    teacher_e_pa: list[np.ndarray],
    teacher_f: list[np.ndarray],
) -> dict[str, float]:
    e_errs: list[np.ndarray] = []
    f_errs: list[np.ndarray] = []
    for ab, e0, f0 in zip(anchor_batches, teacher_e_pa, teacher_f):
        e_cur, f_cur = ev.predict_energies_and_forces(ab, create_graph=False, training=False)
        cnts = ev.atom_counts(ab).cpu().numpy()
        e_errs.append(np.abs(e_cur.detach().cpu().numpy() / cnts - e0) * 1000.0)
        f_errs.append(np.abs(f_cur.detach().cpu().numpy() - f0).reshape(-1) * 1000.0)
    all_e = np.concatenate(e_errs)
    all_f = np.concatenate(f_errs)
    return {
        "anchor_e_drift_mae_mev_atom": float(np.mean(all_e)),
        "anchor_f_drift_mae_mev_a": float(np.mean(all_f)),
        "anchor_f_drift_rmse_mev_a": float(np.sqrt(np.mean(all_f ** 2))),
    }


def _run_single_spec(
    ctx: dict,
    task_info: dict,
    spec: dict,
    seed: int,
    device: str = "cuda",
    backbone_name: str = "mace-mh-1",
    head: str | None = "omat_pbe",
) -> dict:
    from mace.tools.torch_geometric import Batch

    method = spec["method"]
    kind = spec["kind"]
    budget = int(spec["budget"])
    steps = int(spec["steps"])
    zs_e = float(ctx["zero_shot_test"]["e_mae_mev_atom"])
    zs_f = float(ctx["zero_shot_test"]["f_mae_mev_a"])

    base_meta = {
        "backbone": backbone_name,
        "head": head,
        "task": task_info["name"],
        "split": task_info["split"],
        "task_regime": task_info["task_regime"],
        "budget": budget,
        "steps": steps,
        "seed": seed,
        "method": method,
        "kind": kind,
        "zero_shot_e": zs_e,
        "zero_shot_f": zs_f,
    }

    if kind == "zero_shot":
        return {
            **base_meta,
            "status": "ok",
            **ctx["zero_shot_test"],
            "target_e_gain": 0.0,
            "target_f_gain": 0.0,
            "holdout_e_drift_mae_mev_atom": 0.0,
            "holdout_f_drift_mae_mev_a": 0.0,
            "anchor_e_drift_mae_mev_atom": 0.0,
            "anchor_f_drift_mae_mev_a": 0.0,
            "anchor_f_drift_rmse_mev_a": 0.0,
            "jac_build_time_s": 0.0,
            "n_jac_builds": 0,
            "refresh_count": 0,
            "wall_time_s": 0.0,
            "peak_vram_mb": 0.0,
            "n_model_forwards": 0,
            "n_model_backwards": 0,
            "n_force_autograd_passes": 0,
            "total_atom_evals": 0,
            "competing_gpu_procs": 0,
        }

    torch.manual_seed(seed)
    model = None
    try:
        if kind in ("full_ft", "equitrain_l2tsp", "official_l2_tsp"):
            model = copy.deepcopy(ctx["raw_model"]).to(device)
            calc = ctx["raw_calc"]
            if kind == "full_ft":
                for p in model.parameters():
                    p.requires_grad_(True)
                trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
                handle = LoRAHandle(
                    model=model,
                    trainable_params=trainable,
                    phi_0=flatten_params([p.detach().clone() for _, p in trainable]),
                    rank=0,
                    alpha=0.0,
                    freeze_lora_a=False,
                    total_params=sum(p.numel() for p in model.parameters()),
                    trainable_count=sum(p.numel() for _, p in trainable),
                )
            elif kind == "official_l2_tsp":
                handle = freeze_for_equitrain_l2tsp_official(model)
            else:
                handle = freeze_for_equitrain_l2tsp(model)
        else:
            model = copy.deepcopy(ctx["lora_model"]).to(device)
            calc = ctx["lora_calc"]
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

        model.eval()
        tracker = CostTracker(enabled=False)
        ev = MACEBatchEvaluator(model, calc, cost_tracker=tracker)

        lr = float(spec["lr"])
        probes = None
        if kind in ("acaf_afss", "ogd_preadam"):
            probes = AFSSProbes.from_mace_frames(
                ctx["anchor_a"],
                ev,
                AFSSConfig(
                    strategy=spec.get("strategy", "f_structblock"),
                    k_energy=8,
                    k_force=128,
                    alpha_f=1.0,
                    fd_step=1e-3,
                    n_blocks=8,
                    chunk_size=16,
                    seed=seed + 100,
                ),
            )

        acaf_mode = str(spec.get("acaf_mode", "incremental"))
        probe_refresh_mode = str(spec.get("probe_refresh_mode", "fixed"))
        restore_beta = float(spec.get("restore_beta", 0.2))
        max_restore_ratio = spec.get("max_restore_ratio", 1.0)
        residual_sync_interval = spec.get("residual_sync_interval")
        residual_sync_interval_i = int(residual_sync_interval) if residual_sync_interval is not None else None
        n_residual_syncs = 0
        residual_sync_time_total = 0.0
        if kind == "acaf_afss":
            opt = ACAFOptimizer(
                handle.params,
                handle.phi_0,
                lr=lr,
                config=ACAFConfig(
                    gamma_tilde=float(spec.get("gamma_tilde", 200.0)),
                    mode=acaf_mode,
                    restore_beta=restore_beta,
                    max_restore_ratio=None if max_restore_ratio is None else float(max_restore_ratio),
                    already_normalized=True,
                    weight_decay_to_phi0=0.0,
                ),
            )
            pg_holder = opt.base_optimizer.param_groups
        else:
            opt_adam = torch.optim.AdamW(handle.params, lr=lr, weight_decay=0.0)
            pg_holder = opt_adam.param_groups

        refresh_schedule = spec.get("refresh_schedule", "warm_1build_lr01")
        if spec.get("refresh_steps") is not None:
            refresh_steps = {int(s) for s in spec["refresh_steps"]}
        else:
            refresh_steps = {1} if refresh_schedule == "warm_1build_lr01" else {1, max(2, steps // 2)}
        # Optional guard for dense refresh schedules: the step right after a refresh (other than the step-1 build, which
        # already has its own warm-up) uses lr * post_refresh_lr_mult, as the fresh Jacobian and Adam moments disagree most there.
        post_refresh_lr_mult = spec.get("post_refresh_lr_mult")
        guarded_steps = {r + 1 for r in refresh_steps if r > 1} if post_refresh_lr_mult is not None else set()
        adaptive_tau = spec.get("adaptive_tau")
        adaptive_tau_f = float(adaptive_tau) if adaptive_tau is not None else None
        adaptive_check_interval = int(spec.get("adaptive_check_interval", 50))
        adaptive_max_builds = int(spec.get("adaptive_max_builds", 10))
        log_drift_trace = bool(spec.get("log_drift_trace", adaptive_tau_f is not None))
        z_ref: torch.Tensor | None = None
        z0_norm: torch.Tensor | None = None
        adaptive_drift_trace: list[dict] = []
        refresh_steps_triggered: list[int] = []
        jac = None
        jac_build_time_total = 0.0
        n_jac_builds = 0
        jac_zero_col_fractions: list[float] = []
        rng_mb = np.random.default_rng(seed + 940)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        gpu_s = query_gpu_competing_procs(device)
        tracker.enabled = True
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            # Unified Step-1 Warm-up: ALL trainable methods use 0.1 * lr on Step 1 only
            if step in guarded_steps:
                cur_lr = lr * float(post_refresh_lr_mult)
            else:
                cur_lr = (0.1 * lr) if step == 1 else lr
            for pg in pg_holder:
                pg["lr"] = cur_lr

            tb, er, fr = ctx["train_batches"][(step - 1) % len(ctx["train_batches"])]

            if kind == "acaf_afss":
                opt.zero_grad()
                loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
                tracker.record_backward(1)
                opt.step()
                if step in refresh_steps:
                    assert probes is not None
                    if step > 1 and probe_refresh_mode == "rotate":
                        probes.rotate_random_probes(seed + 100 + step)
                        jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                        if acaf_mode == "restore":
                            ts0 = time.perf_counter()
                            r_true = probes.evaluate_exact_normalized_residual()
                            residual_sync_time_total += time.perf_counter() - ts0
                            n_residual_syncs += 1
                            opt.set_jacobian(jac_r, true_residual=r_true)
                        else:
                            opt.set_jacobian(jac_r)
                    elif step > 1 and probe_refresh_mode in ("rd_hybrid", "rd_fast"):
                        ts0 = time.perf_counter()
                        e_cur_pa, f_cur = probes.evaluate_current_exact_ef()
                        residual_sync_time_total += time.perf_counter() - ts0
                        n_residual_syncs += 1
                        probes.update_residual_directed_probes(
                            e_cur_pa,
                            f_cur,
                            rand_mode=("block8" if probe_refresh_mode == "rd_hybrid" else "single_orth"),
                            rand_seed=seed + 100 + step,
                        )
                        jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                        if acaf_mode == "restore":
                            r_true = probes.evaluate_exact_normalized_residual(e_cur_pa=e_cur_pa, f_cur=f_cur)
                            opt.set_jacobian(jac_r, true_residual=r_true)
                        else:
                            opt.set_jacobian(jac_r)
                    else:
                        jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                        if acaf_mode == "restore":
                            ts0 = time.perf_counter()
                            r_true = probes.evaluate_exact_normalized_residual()
                            residual_sync_time_total += time.perf_counter() - ts0
                            n_residual_syncs += 1
                            opt.set_jacobian(jac_r, true_residual=r_true)
                        else:
                            opt.set_jacobian(jac_r)
                    jac_build_time_total += jac_r.build_time_s
                    n_jac_builds += 1
                    jac_zero_col_fractions.append(float(jac_r.zero_col_fraction))
                    refresh_steps_triggered.append(step)
                    if log_drift_trace:
                        with torch.no_grad():
                            ze_r, zf_r = probes.evaluate_raw_probes()
                            z_ref = torch.cat([ze_r, zf_r], dim=0).detach()
                            if z0_norm is None:
                                z0_norm = torch.cat([probes.z_e0, probes.z_f0], dim=0).norm().clamp_min(1e-8)
                elif log_drift_trace and step < steps and (step % adaptive_check_interval == 0) and z_ref is not None and z0_norm is not None:
                    assert probes is not None
                    with torch.no_grad():
                        ze_n, zf_n = probes.evaluate_raw_probes()
                        z_now = torch.cat([ze_n, zf_n], dim=0).detach()
                        rel_drift = float(((z_now - z_ref).norm() / z0_norm).item())
                    triggered = bool(adaptive_tau_f is not None and rel_drift > adaptive_tau_f and n_jac_builds < adaptive_max_builds)
                    adaptive_drift_trace.append({"step": step, "rel_drift": rel_drift, "triggered": triggered})
                    if triggered:
                        jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                        if acaf_mode == "restore":
                            ts0 = time.perf_counter()
                            r_true = probes.evaluate_exact_normalized_residual()
                            residual_sync_time_total += time.perf_counter() - ts0
                            n_residual_syncs += 1
                            opt.set_jacobian(jac_r, true_residual=r_true)
                        else:
                            opt.set_jacobian(jac_r)
                        jac_build_time_total += jac_r.build_time_s
                        n_jac_builds += 1
                        jac_zero_col_fractions.append(float(jac_r.zero_col_fraction))
                        refresh_steps_triggered.append(step)
                        z_ref = z_now
                if (
                    acaf_mode == "restore"
                    and residual_sync_interval_i is not None
                    and opt.jac is not None
                    and step < steps
                    and (step not in refresh_steps)
                    and (step % residual_sync_interval_i == 0)
                    and (step not in refresh_steps_triggered)
                ):
                    assert probes is not None
                    ts0 = time.perf_counter()
                    r_true = probes.evaluate_exact_normalized_residual()
                    residual_sync_time_total += time.perf_counter() - ts0
                    n_residual_syncs += 1
                    opt.r_hat = r_true.to(device=opt.jac.J.device, dtype=torch.float64)
            elif kind == "ogd_preadam":
                opt_adam.zero_grad()
                loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
                tracker.record_backward(1)
                if jac is not None:
                    ogd_preadam_project_grads(handle.params, jac.J, 200.0, gram=jac.gram, already_normalized=True)
                opt_adam.step()
                if step in refresh_steps:
                    assert probes is not None
                    jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                    jac_build_time_total += jac.build_time_s
                    n_jac_builds += 1
                    jac_zero_col_fractions.append(float(jac.zero_col_fraction))
            elif kind == "agem":
                opt_adam.zero_grad()
                loss_t = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
                if not torch.isfinite(loss_t):
                    raise FloatingPointError(f"Non-finite task loss at step {step}")
                g_t = torch.autograd.grad(loss_t, handle.params, retain_graph=False, allow_unused=True)

                mb_idx = rng_mb.choice(len(ctx["anchor_graphs"]), size=int(spec.get("m_anchor", 4)), replace=False).tolist()
                mb_batch = Batch.from_data_list([ctx["anchor_graphs"][i] for i in mb_idx]).to(device).to_dict()
                mb_batch["positions"] = mb_batch["positions"].to(torch.float32)
                t_e = torch.tensor([ctx["anchor_e_flat"][i] for i in mb_idx], device=device, dtype=torch.float32)
                t_f = torch.cat([ctx["anchor_f_per_frame"][i] for i in mb_idx], dim=0)
                loss_r = anchor_mse_minibatch_loss(ev, mb_batch, t_e, t_f, force_weight=10.0)
                g_r = torch.autograd.grad(loss_r, handle.params, retain_graph=False, allow_unused=True)
                tracker.record_backward(2)

                g_proj, _ = agem_project_grads(g_t, g_r, handle.params)
                for p, gp in zip(handle.params, g_proj):
                    p.grad = gp
                opt_adam.step()
            elif kind == "anchor_mse_mb":
                opt_adam.zero_grad()
                loss_t = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
                mb_idx = rng_mb.choice(len(ctx["anchor_graphs"]), size=int(spec.get("m_anchor", 4)), replace=False).tolist()
                mb_batch = Batch.from_data_list([ctx["anchor_graphs"][i] for i in mb_idx]).to(device).to_dict()
                mb_batch["positions"] = mb_batch["positions"].to(torch.float32)
                t_e = torch.tensor([ctx["anchor_e_flat"][i] for i in mb_idx], device=device, dtype=torch.float32)
                t_f = torch.cat([ctx["anchor_f_per_frame"][i] for i in mb_idx], dim=0)
                loss_d = float(spec["mu"]) * anchor_mse_minibatch_loss(ev, mb_batch, t_e, t_f, force_weight=10.0)
                loss = loss_t + loss_d
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
                tracker.record_backward(1)
                opt_adam.step()
            else:
                opt_adam.zero_grad()
                loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
                if kind in ("equitrain_l2tsp", "official_l2_tsp"):
                    loss = loss + float(spec["l2_lambda"]) * l2_tsp_penalty(handle.params, handle.phi_0)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
                tracker.record_backward(1)
                opt_adam.step()

        torch.cuda.synchronize(device)
        wall_time_s = time.perf_counter() - t0
        tracker.enabled = False
        gpu_e = query_gpu_competing_procs(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

        test_m = _evaluate_domain(ev, ctx["test_frames"], shift_per_atom=ctx["shift_per_atom"], batch_size=ctx["eval_batch_size"])
        hold_m = _evaluate_forgetting(ev, ctx["holdout_batches"], ctx["teacher_e_pa"], ctx["teacher_f"])
        anc_m = _eval_anchor_drift(ev, ctx["anchor_batches"], ctx["anchor_teacher_e_pa"], ctx["anchor_teacher_f"])

        for k, v in {**test_m, **hold_m, **anc_m}.items():
            if not math.isfinite(float(v)):
                raise FloatingPointError(f"Non-finite metric {k}={v}")

        res_payload = {
            **base_meta,
            "status": "ok",
            "trainable_params": int(handle.trainable_count),
            "total_params": int(handle.total_params),
            **test_m,
            **hold_m,
            **anc_m,
            "target_e_gain": zs_e - float(test_m["e_mae_mev_atom"]),
            "target_f_gain": zs_f - float(test_m["f_mae_mev_a"]),
            "jac_build_time_s": float(jac_build_time_total),
            "n_jac_builds": int(n_jac_builds),
            "refresh_count": int(max(0, n_jac_builds - 1)),
            "jac_zero_col_fractions": jac_zero_col_fractions,
            "wall_time_s": float(wall_time_s),
            "peak_vram_mb": peak_vram_mb,
            **tracker.to_dict(),
            "competing_gpu_procs": int(max(gpu_s["competing_gpu_procs"], gpu_e["competing_gpu_procs"])),
        }
        if kind == "acaf_afss":
            res_payload["gamma_tilde"] = float(spec.get("gamma_tilde", 200.0))
            res_payload["acaf_mode"] = acaf_mode
            res_payload["probe_refresh_mode"] = probe_refresh_mode
            res_payload["restore_beta"] = restore_beta
            res_payload["max_restore_ratio"] = None if max_restore_ratio is None else float(max_restore_ratio)
            res_payload["residual_sync_interval"] = residual_sync_interval_i
            res_payload["n_residual_syncs"] = int(n_residual_syncs)
            res_payload["residual_sync_time_s"] = float(residual_sync_time_total)
            res_payload["post_refresh_lr_mult"] = None if post_refresh_lr_mult is None else float(post_refresh_lr_mult)
        if adaptive_tau_f is not None:
            res_payload["adaptive_tau"] = adaptive_tau_f
        if log_drift_trace:
            res_payload["adaptive_drift_trace"] = adaptive_drift_trace
            res_payload["refresh_steps_triggered"] = refresh_steps_triggered
        return res_payload
    except Exception as exc:
        return {
            **base_meta,
            "status": "nan_or_failed",
            "error": str(exc),
            "traceback": traceback.format_exc()[-1000:],
            "refresh_count": 0,
            "n_model_forwards": 0,
            "n_model_backwards": 0,
            "n_force_autograd_passes": 0,
            "total_atom_evals": 0,
            "competing_gpu_procs": 0,
        }
    finally:
        if model is not None:
            del model
        torch.cuda.empty_cache()


def run_batch(
    *,
    manifest_path: Path,
    batch_name: str,
    out_dir: Path,
    seeds: list[int],
    tasks_override: list[str] | None,
    shard_idx: int,
    num_shards: int,
    backbone_path_override: Path | None = None,
    backbone_name: str = "mace-mh-1",
    head: str | None = "omat_pbe",
    budgets_override: list[int] | None = None,
    flat_out_dir: bool = False,
    device: str = "cuda",
    only_methods: list[str] | None = None,
) -> None:
    manifest = json.loads(manifest_path.read_text())
    backbone_path = backbone_path_override.resolve() if backbone_path_override is not None else (ROOT / manifest["frozen_protocol"]["backbone_path"])
    mptrj_path = ROOT / manifest["frozen_protocol"]["mptrj_path"]
    mptrj_all = read_frames(mptrj_path, slice_str=":", drop_isolated=False)

    if tasks_override:
        task_names = tasks_override
    elif batch_name == "dry_run":
        locked = list(manifest["subsets"].get("locked_test", []))
        if len(locked) >= 2:
            task_names = locked[:2]
        elif all(t in manifest["tasks"] for t in ("ice_polymorphs", "nacl_water")):
            task_names = ["ice_polymorphs", "nacl_water"]
        else:
            task_names = list(manifest["tasks"].keys())[:2]
    elif batch_name == "2A":
        task_names = list(manifest["subsets"]["locked_test"])
    elif batch_name == "2B_budget":
        task_names = list(manifest["subsets"]["budget_subset"])
    elif batch_name == "2B_ablation":
        task_names = list(manifest["subsets"]["ablation_subset"])
    elif batch_name == "25_official_l2tsp":
        task_names = list(manifest["subsets"]["locked_test"])
    elif batch_name == "25_official_l2tsp_abl":
        task_names = list(manifest["subsets"]["ablation_subset"])
    else:
        raise ValueError(f"Unknown batch {batch_name!r}")

    sharded_tasks = [t for i, t in enumerate(task_names) if (i % num_shards) == shard_idx]
    if not sharded_tasks:
        print(f"[shard {shard_idx}/{num_shards}] No tasks assigned.")
        return

    resolved_budgets = budgets_override
    if batch_name == "2B_budget" and resolved_budgets is None:
        max_avail = min(int(manifest["tasks"][t]["n_train_frames"]) for t in task_names)
        resolved_budgets = [2, 4, 12, 16] if max_avail < 32 else [4, 16, 32]

    raw_model, raw_calc = load_mace_model(backbone_path, device=device, dtype="float32", head=head)
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    specs = _batch_specs(batch_name, budgets_override=resolved_budgets)
    if only_methods:
        # Run a subset of the batch's methods only (e.g. the closed-loop budget curve); existing files of the
        # other methods are left untouched.
        missing = sorted(set(only_methods) - {sp["method"] for sp in specs})
        assert not missing, f"methods {missing} are not part of batch {batch_name!r}"
        specs = [sp for sp in specs if sp["method"] in set(only_methods)]
    batch_dir = out_dir if flat_out_dir else (out_dir / batch_name)
    batch_dir.mkdir(parents=True, exist_ok=True)

    for task_name in sharded_tasks:
        task_info = manifest["tasks"][task_name]
        by_budget: dict[int, list[dict]] = {}
        for sp in specs:
            by_budget.setdefault(int(sp["budget"]), []).append(sp)

        for budget, b_specs in by_budget.items():
            for seed in seeds:
                # Check if all output files for this (task, budget, seed) already exist with status=="ok"
                pending = []
                for sp in b_specs:
                    fname = f"{task_name}_B{budget}_S{sp['steps']}_seed{seed}_{sp['method']}.json"
                    fpath = batch_dir / fname
                    if fpath.exists():
                        try:
                            existing = json.loads(fpath.read_text())
                            if existing.get("status") == "ok":
                                print(f"[skip] {fname}")
                                continue
                        except Exception:
                            pass
                    pending.append((sp, fpath))

                if not pending:
                    continue

                ctx = _prepare_task_seed_context(
                    manifest=manifest,
                    task_info=task_info,
                    budget=budget,
                    seed=seed,
                    raw_model=raw_model,
                    raw_calc=raw_calc,
                    lora_model=lora_model,
                    lora_calc=raw_calc,
                    mptrj_all=mptrj_all,
                    device=device,
                )
                for sp, fpath in pending:
                    res = _run_single_spec(
                        ctx,
                        task_info,
                        sp,
                        seed,
                        device=device,
                        backbone_name=backbone_name,
                        head=head,
                    )
                    _atomic_write_json(fpath, res)
                    if res["status"] == "ok":
                        print(
                            f"[{batch_name} {task_name:18s} B={budget:2d} S={sp['steps']:3d} s={seed} {sp['method']:22s}] "
                            f"tE={res['e_mae_mev_atom']:.2f}({res['target_e_gain']:+.2f}) "
                            f"tF={res['f_mae_mev_a']:.2f}({res['target_f_gain']:+.2f}) | "
                            f"fgE={res['holdout_e_drift_mae_mev_atom']:.2f} fgF={res['holdout_f_drift_mae_mev_a']:.2f} | "
                            f"wall={res['wall_time_s']:.1f}s"
                        )
                    else:
                        print(f"[FAILED] {fpath.name}: {res.get('error')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--batch",
        required=True,
        choices=["dry_run", "2A", "2B_budget", "2B_ablation", "25_official_l2tsp", "25_official_l2tsp_abl"],
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/phase2")
    parser.add_argument("--flat-out-dir", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--backbone-path", type=Path, default=None)
    parser.add_argument("--backbone-name", default="mace-mh-1")
    parser.add_argument("--head", default="omat_pbe")
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--only-methods", nargs="+", default=None, help="run only these method keys of the batch (default: all)")
    args = parser.parse_args()

    head_val = None if args.head in ("none", "None", "default", "") else args.head
    run_batch(
        manifest_path=args.manifest,
        batch_name=args.batch,
        out_dir=args.out_dir,
        seeds=args.seeds,
        tasks_override=args.tasks,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        backbone_path_override=args.backbone_path,
        backbone_name=args.backbone_name,
        head=head_val,
        budgets_override=args.budgets,
        flat_out_dir=args.flat_out_dir,
        only_methods=args.only_methods,
    )


if __name__ == "__main__":
    main()
