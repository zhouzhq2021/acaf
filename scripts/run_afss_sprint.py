#!/usr/bin/env python3
"""Phase 1.5 Adaptive Force-Space Sketching (AFSS) Sprint runner."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from ase import Atoms
from ase.io import read

from acaf.adapters import freeze_and_inject_lora, load_mace_model
from acaf.afss import (
    AFSSConfig,
    AFSSProbes,
    AFSSStrategy,
    afss_anchor_mse_backward,
    compute_afss_jacobian,
)
from acaf.anchors import MACEBatchEvaluator, select_anchors
from acaf.baselines import l2_tsp_penalty
from acaf.optimizer import ACAFConfig, ACAFOptimizer
from acaf.telemetry import CostTracker, query_gpu_competing_procs

ROOT = Path(__file__).resolve().parents[1]
BACKBONE_PATH = ROOT / "backbones/mace-mh-1/mace-mh-1.model"
MPTRJ_PATH = ROOT / "data/mptrj_holdout/test.extxyz"


def run_fd_check(out_path: Path, device: str = "cuda") -> dict:
    """Verify single-sided reuse-baseline FD vs exact 2nd-order autograd on MACE-MH-1."""
    frames_8 = list(read(str(MPTRJ_PATH), index=":8"))
    frames_64 = list(read(str(MPTRJ_PATH), index=":64"))
    h_values = [5e-4, 1e-3, 2e-3, 5e-3]

    accuracy_rows: dict[str, list[dict]] = {}
    for dtype_str in ("float64", "float32"):
        torch_dtype = torch.float64 if dtype_str == "float64" else torch.float32
        model, calc = load_mace_model(BACKBONE_PATH, device=device, dtype=dtype_str, head="omat_pbe")
        handle = freeze_and_inject_lora(model, rank=4, alpha=4.0)
        with torch.no_grad():
            for name, p in handle.trainable_params:
                if "lora_B" in name:
                    p.add_(1e-3)
        ev = MACEBatchEvaluator(model, calc)

        # Build exact mixed 2nd-order autograd Jacobian on the same 8 probes
        base_probes = AFSSProbes.from_mace_frames(
            frames_8,
            ev,
            AFSSConfig(strategy="f_random", k_energy=0, k_force=4, fd_step=1e-3, chunk_size=8, seed=42),
        )
        batch_8 = ev.collate(frames_8)
        _, f_exact = ev.predict_energies_and_forces(batch_8, create_graph=True, training=False)
        ptr = batch_8["ptr"]
        f_per_frame = [f_exact[int(ptr[m].item()) : int(ptr[m + 1].item())] for m in range(len(frames_8))]

        exact_rows = []
        for spec in base_probes.force_specs:
            terms = []
            for pos_i, m in enumerate(spec.active_indices):
                terms.append(
                    spec.weights[pos_i] * torch.sum(f_per_frame[m] * spec.u_per_frame[m]) / spec.denom_per_frame[m]
                )
            scalar = torch.sum(torch.stack(terms))
            grads = torch.autograd.grad(scalar, handle.params, retain_graph=True, allow_unused=True)
            flat = torch.cat(
                [
                    (torch.zeros(p.numel(), device=p.device, dtype=torch.float64) if g is None else g.detach().reshape(-1).to(torch.float64))
                    for g, p in zip(grads, handle.params)
                ]
            )
            exact_rows.append(flat)
        j_exact = torch.stack(exact_rows, dim=0)
        tr_ex = float(torch.sum(j_exact * j_exact).item() / len(exact_rows))
        j_exact_normed = j_exact / ((tr_ex + 1e-12) ** 0.5)

        dtype_list = []
        for h in h_values:
            probes_h = AFSSProbes.from_mace_frames(
                frames_8,
                ev,
                AFSSConfig(strategy="f_random", k_energy=0, k_force=4, fd_step=h, chunk_size=8, seed=42),
            )
            jac_h = compute_afss_jacobian(probes_h, handle.params, out_dtype=torch_dtype)
            j_fd = jac_h.J.to(torch.float64)
            rel_err = float(((j_fd - j_exact_normed).norm() / j_exact_normed.norm()).item())
            cos_sim = float(
                torch.nn.functional.cosine_similarity(j_fd.reshape(-1), j_exact_normed.reshape(-1), dim=0).item()
            )
            dtype_list.append({"h": h, "jac_rel_err": rel_err, "jac_cos_sim": cos_sim})
            print(f"[fd_check {dtype_str}] h={h:.0e} jac_rel_err={rel_err:.4e} cos_sim={cos_sim:.6f}")
        accuracy_rows[dtype_str] = dtype_list
        del model, calc
        torch.cuda.empty_cache()

    # Timing & speedup benchmark on M=64 anchors (k_E=8, k_F=32) in FP32
    model, calc = load_mace_model(BACKBONE_PATH, device=device, dtype="float32", head="omat_pbe")
    handle = freeze_and_inject_lora(model, rank=4, alpha=4.0)
    with torch.no_grad():
        for name, p in handle.trainable_params:
            if "lora_B" in name:
                p.add_(1e-3)
    ev = MACEBatchEvaluator(model, calc)

    timing_rows = []
    for strategy in ("f_random", "f_structblock", "f_species", "f_aligned"):
        for k_f in (32,) if strategy != "f_random" else (32, 128):
            probes_64 = AFSSProbes.from_mace_frames(
                frames_64,
                ev,
                AFSSConfig(strategy=strategy, k_energy=8, k_force=k_f, fd_step=1e-3, chunk_size=16, seed=42),
            )
            jac = compute_afss_jacobian(probes_64, handle.params, out_dtype=torch.float32)
            timing_rows.append(
                {
                    "strategy": strategy,
                    "k_f": k_f,
                    "build_time_s": jac.build_time_s,
                    "peak_vram_mb": jac.peak_vram_mb,
                    "cond": jac.cond,
                }
            )
            print(f"[fd_check M=64] {strategy:13s} k_F={k_f:3d} time={jac.build_time_s:.2f}s vram={jac.peak_vram_mb:.0f}MB cond={jac.cond:.1f}")

    # Direct central-FD timing comparison on k_F=32 f_random
    probes_c = AFSSProbes.from_mace_frames(
        frames_64,
        ev,
        AFSSConfig(strategy="f_random", k_energy=8, k_force=32, fd_step=1e-3, chunk_size=16, seed=42),
    )
    torch.cuda.synchronize(device)
    t_c0 = time.perf_counter()
    h = 1e-3
    for spec in probes_c.force_specs:
        act = spec.active_indices
        denoms = torch.tensor([spec.denom_per_frame[m] for m in act], device=device, dtype=torch.float32)
        coeffs = spec.weights / (2.0 * h * denoms)
        for pos in range(0, len(act), 16):
            sub = act[pos : pos + 16]
            sub_c = coeffs[pos : pos + len(sub)]
            ep = probes_c.eval_energy_subset_fn(sub, [h * spec.u_per_frame[m] for m in sub]).reshape(-1)
            em = probes_c.eval_energy_subset_fn(sub, [-h * spec.u_per_frame[m] for m in sub]).reshape(-1)
            torch.autograd.grad(-torch.sum(sub_c * (ep - em)), handle.params, allow_unused=True)
    torch.cuda.synchronize(device)
    central_time_s = time.perf_counter() - t_c0
    reuse_time_s = next(r["build_time_s"] for r in timing_rows if r["strategy"] == "f_random" and r["k_f"] == 32)
    speedup = central_time_s / max(reuse_time_s, 1e-6)
    print(f"[fd_check speedup] central={central_time_s:.2f}s vs reuse_baseline={reuse_time_s:.2f}s ({speedup:.2f}x)")

    payload = {
        "accuracy": accuracy_rows,
        "m64_timing": timing_rows,
        "central_fd_k32_time_s": central_time_s,
        "reuse_fd_k32_time_s": reuse_time_s,
        "speedup": speedup,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    return payload


def _evaluate_domain(
    ev: MACEBatchEvaluator,
    frames: Sequence[Atoms],
    *,
    shift_per_atom: float = 0.0,
    batch_size: int = 8,
) -> dict[str, float]:
    e_errs: list[float] = []
    f_errs: list[float] = []
    for i in range(0, len(frames), batch_size):
        sub = frames[i : i + batch_size]
        batch = ev.collate(sub)
        e_pred, f_pred = ev.predict_energies_and_forces(batch, create_graph=False, training=False)
        e_pred_np = e_pred.detach().cpu().numpy()
        f_pred_np = f_pred.detach().cpu().numpy()
        offset = 0
        for j, atoms in enumerate(sub):
            n_at = len(atoms)
            e_ref = float(atoms.get_potential_energy())
            f_ref = np.asarray(atoms.get_forces(), dtype=np.float64)
            e_p = float(e_pred_np[j]) + shift_per_atom * n_at
            e_errs.append(abs(e_p - e_ref) / n_at * 1000.0)
            f_p = f_pred_np[offset : offset + n_at]
            f_errs.extend(np.abs(f_p - f_ref).reshape(-1) * 1000.0)
            offset += n_at
    return {
        "e_mae_mev_atom": float(np.mean(e_errs)),
        "f_mae_mev_a": float(np.mean(f_errs)),
    }


def _evaluate_forgetting(
    ev: MACEBatchEvaluator,
    holdout_batches: list[dict[str, torch.Tensor]],
    teacher_e_per_atom: list[np.ndarray],
    teacher_forces: list[np.ndarray],
) -> dict[str, float]:
    e_drifts: list[float] = []
    f_drifts: list[float] = []
    for batch, e0, f0 in zip(holdout_batches, teacher_e_per_atom, teacher_forces):
        e_cur, f_cur = ev.predict_energies_and_forces(batch, create_graph=False, training=False)
        counts = ev.atom_counts(batch).cpu().numpy()
        e_pa = e_cur.detach().cpu().numpy() / counts
        e_drifts.extend((np.abs(e_pa - e0) * 1000.0).tolist())
        f_drifts.extend((np.abs(f_cur.detach().cpu().numpy() - f0).reshape(-1) * 1000.0).tolist())
    return {
        "holdout_e_drift_mae_mev_atom": float(np.mean(e_drifts)),
        "holdout_f_drift_mae_mev_a": float(np.mean(f_drifts)),
    }


def _train_loss_on_batch(
    ev: MACEBatchEvaluator,
    batch: dict[str, torch.Tensor],
    e_refs: torch.Tensor,
    f_refs: torch.Tensor,
    shift_per_atom: float,
    force_weight: float = 10.0,
) -> torch.Tensor:
    e_pred, f_pred = ev.predict_energies_and_forces(batch, create_graph=True, training=True)
    counts = ev.atom_counts(batch).to(dtype=e_pred.dtype)
    e_shifted = e_pred + shift_per_atom * counts
    loss_e = torch.mean(((e_shifted - e_refs) / counts) ** 2)
    loss_f = torch.mean((f_pred - f_refs) ** 2)
    return loss_e + force_weight * loss_f


def _prepare_seed_context(
    seed: int,
    domain: str,
    budget: int = 8,
    n_source_anchors: int = 64,
    device: str = "cuda",
) -> dict:
    rng = np.random.default_rng(seed)
    train_pool = list(read(str(ROOT / "data" / domain / "train.extxyz"), index=":"))
    test_frames = list(read(str(ROOT / "data" / domain / "test.extxyz"), index=":"))[:200]

    train_idx = sorted(rng.choice(len(train_pool), size=budget, replace=False).tolist())
    train_frames = [train_pool[i] for i in train_idx]

    anchor_a, _ = select_anchors(
        MPTRJ_PATH,
        None,
        n_source=n_source_anchors,
        n_target=0,
        seed=seed,
        excluded_train_frames=train_frames,
    )
    anchor_a_sigs = {(tuple(a.get_atomic_numbers().tolist()), np.round(a.positions, 5).tobytes()) for a in anchor_a}
    mptrj_all = list(read(str(MPTRJ_PATH), index=":"))
    holdout_frames = [
        a for a in mptrj_all
        if (tuple(a.get_atomic_numbers().tolist()), np.round(a.positions, 5).tobytes()) not in anchor_a_sigs
    ]

    base_model, calc = load_mace_model(BACKBONE_PATH, device=device, dtype="float32", head="omat_pbe")
    base_ev = MACEBatchEvaluator(base_model, calc)

    e_tr_parts = []
    with torch.no_grad():
        for i in range(0, len(train_frames), 8):
            tb_sub = base_ev.collate(train_frames[i : i + 8])
            e_tr_parts.append(base_ev.predict_energies(tb_sub).cpu().numpy())
    e_tr_frozen = np.concatenate(e_tr_parts, axis=0)
    e_tr_refs = np.array([a.get_potential_energy() for a in train_frames])
    n_tr_atoms = np.array([len(a) for a in train_frames])
    shift_per_atom = float(np.mean((e_tr_refs - e_tr_frozen) / n_tr_atoms))

    zero_shot_test = _evaluate_domain(base_ev, test_frames, shift_per_atom=shift_per_atom)

    holdout_batches = [base_ev.collate(holdout_frames[i : i + 8]) for i in range(0, len(holdout_frames), 8)]
    teacher_e_pa: list[np.ndarray] = []
    teacher_f: list[np.ndarray] = []
    for hb in holdout_batches:
        e_h, f_h = base_ev.predict_energies_and_forces(hb, create_graph=False, training=False)
        counts = base_ev.atom_counts(hb).cpu().numpy()
        teacher_e_pa.append(e_h.detach().cpu().numpy() / counts)
        teacher_f.append(f_h.detach().cpu().numpy())

    torch.manual_seed(seed)
    freeze_and_inject_lora(base_model, rank=4, alpha=4.0)
    base_model.to("cpu")

    train_batches = []
    for i in range(0, budget, 4):
        sub = train_frames[i : i + 4]
        tb = base_ev.collate(sub)
        er = torch.tensor([a.get_potential_energy() for a in sub], device=device, dtype=torch.float32)
        fr = torch.tensor(np.concatenate([a.get_forces() for a in sub], axis=0), device=device, dtype=torch.float32)
        train_batches.append((tb, er, fr))

    torch.cuda.empty_cache()

    return {
        "train_frames": train_frames,
        "train_batches": train_batches,
        "test_frames": test_frames,
        "anchor_a": anchor_a,
        "holdout_frames": holdout_frames,
        "holdout_batches": holdout_batches,
        "teacher_e_pa": teacher_e_pa,
        "teacher_f": teacher_f,
        "shift_per_atom": shift_per_atom,
        "zero_shot_test": zero_shot_test,
        "base_lora_model": base_model,
        "calc_template": calc,
    }


def _run_config(
    ctx: dict,
    *,
    tag: str,
    kind: str,
    seed: int,
    strategy: AFSSStrategy = "f_random",
    k_energy: int = 8,
    k_force: int = 32,
    alpha_f: float = 1.0,
    fd_step: float = 1e-3,
    steps: int = 100,
    lr: float = 5e-4,
    gamma_tilde: float = 200.0,
    anchor_mse_mu: float = 0.05,
    l2_weight: float = 1e-3,
    refresh_schedule: str = "current",
    log_step1_drift: bool = False,
    device: str = "cuda",
) -> dict:
    if kind == "zero_shot":
        return {
            "tag": tag,
            **ctx["zero_shot_test"],
            "holdout_e_drift_mae_mev_atom": 0.0,
            "holdout_f_drift_mae_mev_a": 0.0,
            "anchor_e_drift_mae_mev_atom": 0.0,
            "anchor_e_drift_rmse_mev_atom": 0.0,
            "anchor_f_drift_mae_mev_a": 0.0,
            "anchor_f_drift_rmse_mev_a": 0.0,
            "anchor_f_sketch_drift_rms": 0.0,
            "jac_build_time_s": 0.0,
            "n_jac_builds": 0,
            "refresh_count": 0,
            "refresh_schedule": refresh_schedule,
            "jac_zero_col_fractions": [],
            "n_model_forwards": 0,
            "n_model_backwards": 0,
            "n_force_autograd_passes": 0,
            "total_atom_evals": 0,
            "competing_gpu_procs": {"start": 0, "end": 0, "max": 0},
            "step_time_s": 0.0,
            "wall_time_s": 0.0,
            "peak_vram_mb": 0.0,
        }

    torch.manual_seed(seed)
    model = copy.deepcopy(ctx["base_lora_model"]).to(device)
    model.eval()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    from acaf.adapters import LoRAHandle, flatten_params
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
    tracker = CostTracker(enabled=False)
    ev = MACEBatchEvaluator(model, ctx["calc_template"], cost_tracker=tracker)

    probes = AFSSProbes.from_mace_frames(
        ctx["anchor_a"],
        ev,
        AFSSConfig(
            strategy=strategy,
            k_energy=k_energy,
            k_force=k_force,
            alpha_f=alpha_f,
            fd_step=fd_step,
            n_blocks=8,
            chunk_size=16,
            seed=seed + 100,
        ),
    )
    holdout_batches = ctx["holdout_batches"]

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    gpu_start = query_gpu_competing_procs(device)
    tracker.enabled = True
    t_start = time.perf_counter()

    jac_build_time_total = 0.0
    n_jac_builds = 0
    jac_fwd_calls = 0
    jac_bwd_calls = 0
    jac_zero_col_fractions: list[float] = []

    if refresh_schedule == "current":
        build_at_step0 = True
        refresh_steps = {1, 5, 45, 85}
        step1_lr_mult = 1.0
    elif refresh_schedule == "warm_1build":
        build_at_step0 = False
        refresh_steps = {1}
        step1_lr_mult = 1.0
    elif refresh_schedule == "warm_2builds":
        build_at_step0 = False
        refresh_steps = {1, 50}
        step1_lr_mult = 1.0
    elif refresh_schedule == "warm_1build_lr01":
        build_at_step0 = False
        refresh_steps = {1}
        step1_lr_mult = 0.1
    elif refresh_schedule == "warm_2builds_lr01":
        build_at_step0 = False
        refresh_steps = {1, 50}
        step1_lr_mult = 0.1
    else:
        raise ValueError(f"Unknown refresh_schedule {refresh_schedule!r}")

    step1_drift_metrics: dict[str, float] = {}
    diag_pause_time_s = 0.0

    if kind == "acaf":
        opt = ACAFOptimizer(
            handle.params,
            handle.phi_0,
            lr=lr,
            config=ACAFConfig(
                gamma_tilde=gamma_tilde,
                mode="incremental",
                already_normalized=True,
                weight_decay_to_phi0=0.0,
            ),
        )
        if build_at_step0:
            jac0 = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
            opt.set_jacobian(jac0)
            jac_build_time_total += jac0.build_time_s
            n_jac_builds += 1
            jac_fwd_calls += jac0.fwd_calls
            jac_bwd_calls += jac0.bwd_calls
            jac_zero_col_fractions.append(float(jac0.zero_col_fraction))
    else:
        opt_adam = torch.optim.AdamW(handle.params, lr=lr, weight_decay=0.0)

    train_step_times: list[float] = []
    for step in range(1, steps + 1):
        tb, er, fr = ctx["train_batches"][(step - 1) % len(ctx["train_batches"])]

        t_step0 = time.perf_counter()
        if kind == "acaf":
            if step == 1 and step1_lr_mult != 1.0:
                for pg in opt.base_optimizer.param_groups:
                    pg["lr"] = lr * step1_lr_mult
            elif step == 2 and step1_lr_mult != 1.0:
                for pg in opt.base_optimizer.param_groups:
                    pg["lr"] = lr

            opt.zero_grad()
            loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"])
            loss.backward()
            tracker.record_backward(1)
            opt.step()
            torch.cuda.synchronize(device)
            train_step_times.append(time.perf_counter() - t_step0)
            if log_step1_drift and step == 1:
                t_diag0 = time.perf_counter()
                with tracker.paused():
                    anc_s1 = probes.evaluate_drift()
                    hold_s1 = _evaluate_forgetting(ev, holdout_batches, ctx["teacher_e_pa"], ctx["teacher_f"])
                step1_drift_metrics = {
                    "anchor_e_drift_step1_mae_mev_atom": anc_s1["anchor_e_drift_mae_mev_atom"],
                    "anchor_f_drift_step1_mae_mev_a": anc_s1["anchor_f_drift_mae_mev_a"],
                    "anchor_f_drift_step1_rmse_mev_a": anc_s1["anchor_f_drift_rmse_mev_a"],
                    "holdout_e_drift_step1_mae_mev_atom": hold_s1["holdout_e_drift_mae_mev_atom"],
                    "holdout_f_drift_step1_mae_mev_a": hold_s1["holdout_f_drift_mae_mev_a"],
                }
                torch.cuda.synchronize(device)
                diag_pause_time_s += time.perf_counter() - t_diag0
            if step in refresh_steps:
                jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                opt.set_jacobian(jac_r)
                jac_build_time_total += jac_r.build_time_s
                n_jac_builds += 1
                jac_fwd_calls += jac_r.fwd_calls
                jac_bwd_calls += jac_r.bwd_calls
                jac_zero_col_fractions.append(float(jac_r.zero_col_fraction))
        else:
            opt_adam.zero_grad()
            loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"])
            if kind == "l2_tsp":
                loss = loss + l2_weight * l2_tsp_penalty(handle.params, handle.phi_0)
            loss.backward()
            tracker.record_backward(1)
            if kind == "anchor_mse":
                afss_anchor_mse_backward(probes, anchor_mse_mu, alpha_f=alpha_f, cost_tracker=tracker)
            opt_adam.step()
            torch.cuda.synchronize(device)
            train_step_times.append(time.perf_counter() - t_step0)

    torch.cuda.synchronize(device)
    wall_time_s = max(0.0, (time.perf_counter() - t_start) - diag_pause_time_s)
    tracker.enabled = False
    gpu_end = query_gpu_competing_procs(device)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    test_metrics = _evaluate_domain(ev, ctx["test_frames"], shift_per_atom=ctx["shift_per_atom"])
    holdout_metrics = _evaluate_forgetting(ev, holdout_batches, ctx["teacher_e_pa"], ctx["teacher_f"])
    anchor_drift = probes.evaluate_drift()

    del model
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "kind": kind,
        "strategy": strategy,
        "k_energy": k_energy,
        "k_force": k_force,
        "alpha_f": alpha_f,
        "fd_step": fd_step,
        **test_metrics,
        **holdout_metrics,
        **anchor_drift,
        **step1_drift_metrics,
        "jac_build_time_s": jac_build_time_total,
        "n_jac_builds": n_jac_builds,
        "refresh_count": max(0, n_jac_builds - 1),
        "refresh_schedule": refresh_schedule,
        "jac_zero_col_fractions": jac_zero_col_fractions,
        "jac_fwd_calls": jac_fwd_calls,
        "jac_bwd_calls": jac_bwd_calls,
        **tracker.to_dict(),
        "competing_gpu_procs": {
            "start": int(gpu_start["competing_gpu_procs"]),
            "end": int(gpu_end["competing_gpu_procs"]),
            "max": int(max(gpu_start["competing_gpu_procs"], gpu_end["competing_gpu_procs"])),
        },
        "gpu_telemetry": {"start": gpu_start, "end": gpu_end},
        "step_time_s": float(np.mean(train_step_times)),
        "wall_time_s": wall_time_s,
        "peak_vram_mb": peak_vram_mb,
    }


def _step1_specs() -> list[dict]:
    specs: list[dict] = [
        {"tag": "zero_shot", "kind": "zero_shot"},
        {"tag": "lora", "kind": "lora"},
        {"tag": "l2_tsp", "kind": "l2_tsp"},
        {"tag": "anchor_mse", "kind": "anchor_mse", "strategy": "f_random", "k_force": 32, "alpha_f": 1.0},
    ]
    for strat in ("f_random", "f_structblock", "f_species", "f_aligned"):
        for k_f in (16, 32, 64, 128):
            specs.append(
                {
                    "tag": f"{strat}_kf{k_f}_af1.0",
                    "kind": "acaf",
                    "strategy": strat,
                    "k_force": k_f,
                    "alpha_f": 1.0,
                }
            )
        for af in (0.5, 2.0):
            specs.append(
                {
                    "tag": f"{strat}_kf32_af{af}",
                    "kind": "acaf",
                    "strategy": strat,
                    "k_force": 32,
                    "alpha_f": af,
                }
            )
    return specs


def run_step1(
    *,
    seeds: list[int],
    out_dir: Path,
    fd_step: float = 1e-3,
    refresh_schedule: str = "current",
    tags_filter: set[str] | None = None,
    device: str = "cuda",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = _step1_specs()
    if tags_filter is not None:
        specs = [s for s in specs if s["tag"] in tags_filter]

    for seed in seeds:
        ctx = _prepare_seed_context(seed, "tompa_lpsc", budget=8, n_source_anchors=64, device=device)
        for sp in specs:
            tag = sp["tag"]
            out_file = out_dir / f"tompa_lpsc_seed{seed}_{tag}.json"
            if out_file.exists():
                print(f"[skip] {out_file.name}")
                continue
            res = _run_config(
                ctx,
                tag=tag,
                kind=sp["kind"],
                seed=seed,
                strategy=sp.get("strategy", "f_random"),
                k_energy=8,
                k_force=sp.get("k_force", 32),
                alpha_f=sp.get("alpha_f", 1.0),
                fd_step=fd_step,
                refresh_schedule=refresh_schedule,
                device=device,
            )
            res["seed"] = seed
            res["domain"] = "tompa_lpsc"
            out_file.write_text(json.dumps(res, indent=2))
            print(
                f"[step1 s={seed} {tag:28s}] "
                f"tE={res['e_mae_mev_atom']:.2f} tF={res['f_mae_mev_a']:.2f} | "
                f"fgE={res['holdout_e_drift_mae_mev_atom']:.2f} fgF={res['holdout_f_drift_mae_mev_a']:.2f} | "
                f"ancFRMSE={res['anchor_f_drift_rmse_mev_a']:.2f} skRMS={res['anchor_f_sketch_drift_rms']:.3f} | "
                f"jac={res['jac_build_time_s']:.1f}s wall={res['wall_time_s']:.1f}s vram={res['peak_vram_mb']:.0f}MB"
            )


def run_step2(
    *,
    seeds: list[int],
    domains: list[str],
    out_dir: Path,
    strategy: AFSSStrategy,
    k_force: int,
    alpha_f: float,
    fd_step: float = 1e-3,
    refresh_schedule: str = "current",
    device: str = "cuda",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        {"tag": "zero_shot", "kind": "zero_shot"},
        {"tag": "lora", "kind": "lora"},
        {"tag": "l2_tsp", "kind": "l2_tsp"},
        {"tag": "anchor_mse", "kind": "anchor_mse", "strategy": strategy, "k_force": k_force, "alpha_f": alpha_f},
        {"tag": f"acaf_{strategy}_kf{k_force}_af{alpha_f}", "kind": "acaf", "strategy": strategy, "k_force": k_force, "alpha_f": alpha_f},
        {"tag": f"acaf_f_aligned_kf{k_force}_af{alpha_f}", "kind": "acaf", "strategy": "f_aligned", "k_force": k_force, "alpha_f": alpha_f},
    ]
    for domain in domains:
        for seed in seeds:
            ctx = _prepare_seed_context(seed, domain, budget=8, n_source_anchors=64, device=device)
            for sp in specs:
                tag = sp["tag"]
                out_file = out_dir / f"{domain}_seed{seed}_{tag}.json"
                if out_file.exists():
                    print(f"[skip] {out_file.name}")
                    continue
                res = _run_config(
                    ctx,
                    tag=tag,
                    kind=sp["kind"],
                    seed=seed,
                    strategy=sp.get("strategy", strategy),
                    k_energy=8,
                    k_force=sp.get("k_force", k_force),
                    alpha_f=sp.get("alpha_f", alpha_f),
                    fd_step=fd_step,
                    refresh_schedule=refresh_schedule,
                    device=device,
                )
                res["seed"] = seed
                res["domain"] = domain
                out_file.write_text(json.dumps(res, indent=2))
                print(
                    f"[step2 {domain:18s} s={seed} {tag:28s}] "
                    f"tE={res['e_mae_mev_atom']:.2f} tF={res['f_mae_mev_a']:.2f} | "
                    f"fgE={res['holdout_e_drift_mae_mev_atom']:.2f} fgF={res['holdout_f_drift_mae_mev_a']:.2f} | "
                    f"wall={res['wall_time_s']:.1f}s vram={res['peak_vram_mb']:.0f}MB"
                )


def aggregate_dir(in_dir: Path, out_file: Path, *, group_by_domain: bool = False) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted(in_dir.glob("*.json"))]
    metric_keys = [
        "e_mae_mev_atom",
        "f_mae_mev_a",
        "holdout_e_drift_mae_mev_atom",
        "holdout_f_drift_mae_mev_a",
        "anchor_e_drift_mae_mev_atom",
        "anchor_f_drift_mae_mev_a",
        "anchor_f_drift_rmse_mev_a",
        "anchor_f_sketch_drift_rms",
        "jac_build_time_s",
        "refresh_count",
        "n_model_forwards",
        "n_model_backwards",
        "total_atom_evals",
        "step_time_s",
        "wall_time_s",
        "peak_vram_mb",
    ]
    if not group_by_domain:
        by_tag: dict[str, list[dict]] = {}
        for r in rows:
            by_tag.setdefault(r["tag"], []).append(r)
        summary = {}
        for tag, items in by_tag.items():
            summary[tag] = {"n_seeds": len(items), "seeds": sorted(r["seed"] for r in items)}
            for k in metric_keys:
                vals = [float(r[k]) for r in items if k in r]
                summary[tag][k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }
    else:
        by_dom_tag: dict[str, dict[str, list[dict]]] = {}
        for r in rows:
            by_dom_tag.setdefault(r["domain"], {}).setdefault(r["tag"], []).append(r)
        summary = {}
        for dom, tag_map in by_dom_tag.items():
            summary[dom] = {}
            for tag, items in tag_map.items():
                summary[dom][tag] = {"n_seeds": len(items), "seeds": sorted(r["seed"] for r in items)}
                for k in metric_keys:
                    vals = [float(r[k]) for r in items if k in r]
                    summary[dom][tag][k] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    }

    out_file.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fd = sub.add_parser("fd_check")
    p_fd.add_argument("--out", type=Path, default=ROOT / "results/phase1_5_afss/fd_check.json")

    p_s1 = sub.add_parser("step1")
    p_s1.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p_s1.add_argument("--fd-step", type=float, default=1e-3)
    p_s1.add_argument("--refresh-schedule", type=str, default="current", choices=["current", "warm_1build", "warm_2builds", "warm_1build_lr01", "warm_2builds_lr01"])
    p_s1.add_argument("--tags", type=str, nargs="*", default=None)
    p_s1.add_argument("--out-dir", type=Path, default=ROOT / "results/phase1_5_afss/step1")

    p_s2 = sub.add_parser("step2")
    p_s2.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p_s2.add_argument("--domains", nargs="+", default=["tompa_lpsc", "mahpe_na_polyanion", "hea_bcc"])
    p_s2.add_argument("--strategy", required=True)
    p_s2.add_argument("--k-force", type=int, required=True)
    p_s2.add_argument("--alpha-f", type=float, default=1.0)
    p_s2.add_argument("--fd-step", type=float, default=1e-3)
    p_s2.add_argument("--refresh-schedule", type=str, default="current", choices=["current", "warm_1build", "warm_2builds", "warm_1build_lr01", "warm_2builds_lr01"])
    p_s2.add_argument("--out-dir", type=Path, default=ROOT / "results/phase1_5_afss/step2")

    p_ag1 = sub.add_parser("agg1")
    p_ag1.add_argument("--in-dir", type=Path, default=ROOT / "results/phase1_5_afss/step1")
    p_ag1.add_argument("--out", type=Path, default=ROOT / "results/phase1_5_afss/step1_summary.json")

    p_ag2 = sub.add_parser("agg2")
    p_ag2.add_argument("--in-dir", type=Path, default=ROOT / "results/phase1_5_afss/step2")
    p_ag2.add_argument("--out", type=Path, default=ROOT / "results/phase1_5_afss/step2_summary.json")

    args = parser.parse_args()
    if args.cmd == "fd_check":
        run_fd_check(args.out)
    elif args.cmd == "step1":
        run_step1(
            seeds=args.seeds,
            out_dir=args.out_dir,
            fd_step=args.fd_step,
            refresh_schedule=args.refresh_schedule,
            tags_filter=set(args.tags) if args.tags else None,
        )
    elif args.cmd == "step2":
        run_step2(
            seeds=args.seeds,
            domains=args.domains,
            out_dir=args.out_dir,
            strategy=args.strategy,
            k_force=args.k_force,
            alpha_f=args.alpha_f,
            fd_step=args.fd_step,
            refresh_schedule=args.refresh_schedule,
        )
    elif args.cmd == "agg1":
        aggregate_dir(args.in_dir, args.out, group_by_domain=False)
    elif args.cmd == "agg2":
        aggregate_dir(args.in_dir, args.out, group_by_domain=True)


if __name__ == "__main__":
    main()
