#!/usr/bin/env python3
"""Phase 4 Block 2A: 500-step locked 20-crystal mechanistic ladder + 500-step DFT source error.

Evaluates 9 specs per (crystal, seed) on `budget_subset` (20 crystals x seeds 42..44 = 540 runs):
  - 6 closed-loop ladder variants: cl_static_b050_p50, cl_p5_b050_p50, cl_rot_p5,
    rd_cl_hybrid_p5, rd_cl_fast_p5, rd_cl_fast_p10
  - 3 archived baselines re-run for exact 500-step DFT-referenced MPtrj source evaluation:
    lora, anchor_mse_mb (mu=0.05), acaf_ol_p5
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
    LOCKED_P_RES,
    atomic_write_json,
    evaluate_mptrj_dft,
    is_ok_json,
)

OUT_DIR = ROOT / "results/phase4/block2a_500/runs"
SEEDS = (42, 43, 44)


def make_specs() -> list[dict]:
    base_cl = {
        "budget": 8,
        "steps": 500,
        "kind": "acaf_afss",
        "lr": 5e-4,
        "strategy": "f_structblock",
        "gamma_tilde": LOCKED_GAMMA,
        "acaf_mode": "restore",
        "restore_beta": LOCKED_BETA,
        "max_restore_ratio": LOCKED_MAX_RESTORE_RATIO,
        "residual_sync_interval": LOCKED_P_RES,
    }
    return [
        {"budget": 8, "steps": 500, "method": "lora", "kind": "lora", "lr": 5e-4},
        {"budget": 8, "steps": 500, "method": "anchor_mse_mb", "kind": "anchor_mse_mb", "lr": 5e-4, "m_anchor": 4, "mu": 0.05},
        {"budget": 8, "steps": 500, "method": "acaf_ol_p5", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_structblock", "gamma_tilde": LOCKED_GAMMA, "refresh_steps": [1, 100, 200, 300, 400], "acaf_mode": "incremental", "probe_refresh_mode": "fixed", "max_restore_ratio": None},
        {**base_cl, "method": "cl_static_b050_p50", "refresh_steps": [1], "probe_refresh_mode": "fixed"},
        {**base_cl, "method": "cl_p5_b050_p50", "refresh_steps": [1, 100, 200, 300, 400], "probe_refresh_mode": "fixed"},
        {**base_cl, "method": "cl_rot_p5", "refresh_steps": [1, 100, 200, 300, 400], "probe_refresh_mode": "rotate"},
        {**base_cl, "method": "rd_cl_hybrid_p5", "refresh_steps": [1, 100, 200, 300, 400], "probe_refresh_mode": "rd_hybrid"},
        {**base_cl, "method": "rd_cl_fast_p5", "refresh_steps": [1, 100, 200, 300, 400], "probe_refresh_mode": "rd_fast"},
        {**base_cl, "method": "rd_cl_fast_p10", "refresh_steps": [1, 50, 100, 150, 200, 250, 300, 350, 400, 450], "probe_refresh_mode": "rd_fast"},
    ]


def run_spec_with_dft(
    ctx: dict,
    tinfo: dict,
    spec: dict,
    seed: int,
    holdout_frames: list,
    dft_before: dict,
    device: str,
    extra_eval=None,
) -> dict:
    """Run one spec; ``extra_eval(ev, ctx, spec, seed) -> dict`` (optional) is called with the trained model's evaluator
    after the standard evaluations and its JSON-serializable result is merged into the payload."""
    import torch
    from mace.tools.torch_geometric import Batch
    from acaf.adapters import LoRAHandle, flatten_params
    from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
    from acaf.anchors import MACEBatchEvaluator
    from acaf.baselines import anchor_mse_minibatch_loss
    from acaf.optimizer import ACAFConfig, ACAFOptimizer
    from acaf.telemetry import CostTracker, query_gpu_competing_procs
    from run_afss_sprint import _train_loss_on_batch
    from run_phase2 import _eval_anchor_drift, _evaluate_domain, _evaluate_forgetting

    method = spec["method"]
    kind = spec["kind"]
    steps = int(spec["steps"])
    zs_e = float(ctx["zero_shot_test"]["e_mae_mev_atom"])
    zs_f = float(ctx["zero_shot_test"]["f_mae_mev_a"])

    base_meta = {
        "backbone": "mace-mh-1",
        "head": "omat_pbe",
        "task": tinfo["name"],
        "split": tinfo["split"],
        "budget": int(spec["budget"]),
        "steps": steps,
        "seed": seed,
        "method": method,
        "kind": kind,
        "zero_shot_e": zs_e,
        "zero_shot_f": zs_f,
    }

    torch.manual_seed(seed)
    model = None
    try:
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
        tracker = CostTracker(enabled=False)
        ev = MACEBatchEvaluator(model, ctx["lora_calc"], cost_tracker=tracker)

        lr = float(spec["lr"])
        probes = None
        if kind == "acaf_afss":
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
        restore_beta = float(spec.get("restore_beta", 0.0))
        max_restore_ratio = spec.get("max_restore_ratio", None)
        p_res = spec.get("residual_sync_interval")
        p_res_i = int(p_res) if p_res is not None else None
        refresh_steps = {int(s) for s in spec.get("refresh_steps", [1])}
        # Same optional post-refresh guard as run_phase2._run_single_spec (step after a refresh beyond the step-1 build).
        post_refresh_lr_mult = spec.get("post_refresh_lr_mult")
        guarded_steps = {r + 1 for r in refresh_steps if r > 1} if post_refresh_lr_mult is not None else set()

        if kind == "acaf_afss":
            opt = ACAFOptimizer(
                handle.params,
                handle.phi_0,
                lr=lr,
                config=ACAFConfig(
                    gamma_tilde=float(spec.get("gamma_tilde", LOCKED_GAMMA)),
                    mode=acaf_mode,
                    restore_beta=restore_beta,
                    max_restore_ratio=None if max_restore_ratio is None else float(max_restore_ratio),
                    already_normalized=True,
                ),
            )
            pg_holder = opt.base_optimizer.param_groups
        else:
            opt_adam = torch.optim.AdamW(handle.params, lr=lr, weight_decay=0.0)
            pg_holder = opt_adam.param_groups

        jac_build_time_total = 0.0
        n_jac_builds = 0
        n_residual_syncs = 0
        residual_sync_time_total = 0.0
        rng_mb = np.random.default_rng(seed + 940)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        gpu_s = query_gpu_competing_procs(device)
        tracker.enabled = True
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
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
                    elif step > 1 and probe_refresh_mode in ("rd_hybrid", "rd_fast", "rot_fast"):
                        ts0 = time.perf_counter()
                        e_cur_pa, f_cur = probes.evaluate_current_exact_ef()
                        residual_sync_time_total += time.perf_counter() - ts0
                        n_residual_syncs += 1
                        probes.update_residual_directed_probes(
                            e_cur_pa,
                            f_cur,
                            rand_mode=("block8" if probe_refresh_mode == "rd_hybrid" else "single_orth"),
                            rand_seed=seed + 100 + step,
                            use_residual_directions=(probe_refresh_mode != "rot_fast"),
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
                elif (
                    acaf_mode == "restore"
                    and p_res_i is not None
                    and opt.jac is not None
                    and step < steps
                    and (step % p_res_i == 0)
                ):
                    assert probes is not None
                    ts0 = time.perf_counter()
                    r_true = probes.evaluate_exact_normalized_residual()
                    residual_sync_time_total += time.perf_counter() - ts0
                    n_residual_syncs += 1
                    opt.r_hat = r_true.to(device=opt.jac.J.device, dtype=torch.float64)
            elif kind == "anchor_mse_mb":
                opt_adam.zero_grad()
                loss_t = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
                mb_idx = rng_mb.choice(len(ctx["anchor_graphs"]), size=int(spec.get("m_anchor", 4)), replace=False).tolist()
                mb_batch = Batch.from_data_list([ctx["anchor_graphs"][i] for i in mb_idx]).to(device).to_dict()
                mb_batch["positions"] = mb_batch["positions"].to(torch.float32)
                t_e = torch.tensor([ctx["anchor_e_flat"][i] for i in mb_idx], device=device, dtype=torch.float32)
                t_f = torch.cat([ctx["anchor_f_per_frame"][i] for i in mb_idx], dim=0)
                loss = loss_t + float(spec["mu"]) * anchor_mse_minibatch_loss(ev, mb_batch, t_e, t_f, force_weight=10.0)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                loss.backward()
                tracker.record_backward(1)
                opt_adam.step()
            else:
                opt_adam.zero_grad()
                loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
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
        dft_after = evaluate_mptrj_dft(ev, holdout_frames, batch_size=8)
        # Optional caller-supplied evaluation (e.g. cross-crystal evaluation of the adapted model) while the model still exists.
        extra = extra_eval(ev, ctx, spec, seed) if extra_eval is not None else {}

        for k, v in {**test_m, **hold_m, **anc_m, **dft_after}.items():
            if not math.isfinite(float(v)):
                raise FloatingPointError(f"Non-finite metric {k}={v}")

        payload = {
            **base_meta,
            "status": "ok",
            **test_m,
            **hold_m,
            **anc_m,
            **extra,
            "target_e_gain": zs_e - float(test_m["e_mae_mev_atom"]),
            "target_f_gain": zs_f - float(test_m["f_mae_mev_a"]),
            "mptrj_dft_e_before": float(dft_before["mptrj_dft_e_mae_mev_atom"]),
            "mptrj_dft_f_before": float(dft_before["mptrj_dft_f_mae_mev_a"]),
            "mptrj_dft_e_after": float(dft_after["mptrj_dft_e_mae_mev_atom"]),
            "mptrj_dft_f_after": float(dft_after["mptrj_dft_f_mae_mev_a"]),
            "mptrj_dft_e_change": float(dft_after["mptrj_dft_e_mae_mev_atom"]) - float(dft_before["mptrj_dft_e_mae_mev_atom"]),
            "mptrj_dft_f_change": float(dft_after["mptrj_dft_f_mae_mev_a"]) - float(dft_before["mptrj_dft_f_mae_mev_a"]),
            "mptrj_dft_n_frames": int(dft_after["mptrj_dft_n_frames"]),
            "mptrj_dft_n_force_components": int(dft_after["mptrj_dft_n_force_components"]),
            "jac_build_time_s": float(jac_build_time_total),
            "n_jac_builds": int(n_jac_builds),
            "n_residual_syncs": int(n_residual_syncs),
            "residual_sync_time_s": float(residual_sync_time_total),
            "wall_time_s": float(wall_time_s),
            "peak_vram_mb": peak_vram_mb,
            **tracker.to_dict(),
            "competing_gpu_procs": int(max(gpu_s["competing_gpu_procs"], gpu_e["competing_gpu_procs"])),
        }
        if kind == "acaf_afss":
            payload["gamma_tilde"] = float(spec.get("gamma_tilde", LOCKED_GAMMA))
            payload["acaf_mode"] = acaf_mode
            payload["probe_refresh_mode"] = probe_refresh_mode
            payload["restore_beta"] = restore_beta
            payload["max_restore_ratio"] = None if max_restore_ratio is None else float(max_restore_ratio)
            payload["residual_sync_interval"] = p_res_i
            payload["post_refresh_lr_mult"] = None if post_refresh_lr_mult is None else float(post_refresh_lr_mult)
        return payload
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


def run_shard(shard_idx: int, num_shards: int, device: str) -> None:
    import torch
    from acaf.adapters import freeze_and_inject_lora, load_mace_model
    from acaf.anchors import MACEBatchEvaluator
    from acaf.data_utils import read_frames
    from run_phase2 import _prepare_task_seed_context

    manifest = json.loads((ROOT / "manifests/equitrain53_phase2.json").read_text())
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    tasks = list(manifest["subsets"]["budget_subset"])
    specs = make_specs()
    jobs = [(t, s) for t in tasks for s in SEEDS]
    my_jobs = [j for i, j in enumerate(jobs) if (i % num_shards) == shard_idx]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    active = []
    for task_name, seed in my_jobs:
        pending = []
        for sp in specs:
            fp = OUT_DIR / f"{task_name}_S500_seed{seed}_{sp['method']}.json"
            if is_ok_json(fp, task=task_name, steps=500, seed=seed, method=sp["method"]):
                continue
            pending.append((sp, fp))
        if pending:
            active.append((task_name, seed, pending))

    print(f"[2A shard {shard_idx}/{num_shards}] Active jobs: {len(active)}/{len(my_jobs)}", flush=True)
    if not active:
        return

    backbone_path = ROOT / manifest["frozen_protocol"]["backbone_path"]
    raw_model, raw_calc = load_mace_model(backbone_path, device=device, dtype="float32", head="omat_pbe")
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    # Cache frozen MPtrj DFT baseline per seed (identical across all crystals for a given seed).
    dft_before_cache: dict[int, dict[str, float]] = {}

    for task_name, seed, pending in active:
        tinfo = manifest["tasks"][task_name]
        holdout_idx = manifest["source_splits"][str(seed)]["holdout_indices"]
        holdout_frames = [mptrj_all[i] for i in holdout_idx]
        if seed not in dft_before_cache:
            frz_m = copy.deepcopy(raw_model).to(device)
            frz_m.eval()
            frz_ev = MACEBatchEvaluator(frz_m, raw_calc)
            dft_before_cache[seed] = evaluate_mptrj_dft(frz_ev, holdout_frames, batch_size=8)
            print(f"[DFT frozen seed={seed}] E={dft_before_cache[seed]['mptrj_dft_e_mae_mev_atom']:.4f} meV/at, F={dft_before_cache[seed]['mptrj_dft_f_mae_mev_a']:.4f} meV/A", flush=True)
            del frz_m, frz_ev
            torch.cuda.empty_cache()

        ctx = _prepare_task_seed_context(
            manifest=manifest,
            task_info=tinfo,
            budget=8,
            seed=seed,
            raw_model=raw_model,
            raw_calc=raw_calc,
            lora_model=lora_model,
            lora_calc=raw_calc,
            mptrj_all=mptrj_all,
            device=device,
        )
        for sp, fp in pending:
            res = run_spec_with_dft(ctx, tinfo, sp, seed, holdout_frames, dft_before_cache[seed], device=device)
            atomic_write_json(fp, res)
            if res.get("status") == "ok":
                print(
                    f"[2A {task_name:11s} s={seed} {sp['method']:18s}] "
                    f"tE={res['e_mae_mev_atom']:6.3f} tF={res['f_mae_mev_a']:6.2f} | "
                    f"dE={res['holdout_e_drift_mae_mev_atom']:5.2f} dF={res['holdout_f_drift_mae_mev_a']:5.2f} "
                    f"anc={res['anchor_f_drift_rmse_mev_a']:5.2f} | "
                    f"dftΔE={res['mptrj_dft_e_change']:+5.2f} dftΔF={res['mptrj_dft_f_change']:+5.2f} "
                    f"t={res['wall_time_s']:5.1f}s",
                    flush=True,
                )
            else:
                print(f"[FAILED] {fp.name}: {res.get('error')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    run_shard(args.shard_idx, args.num_shards, args.device)


if __name__ == "__main__":
    main()
