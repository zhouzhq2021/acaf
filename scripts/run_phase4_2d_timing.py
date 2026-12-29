#!/usr/bin/env python3
"""Phase 4 Block 2D: Isolated Single-GPU Timing (RTX 4090 D, competing_gpu_procs == 0).

Matches scripts/run_clean_timing_v2.py protocol verbatim:
  - 6 timing crystals (8..168 atoms)
  - 12 warm-up steps
  - 3 randomized repeats
  - CUDA event breakdown: t_setup_s, t_jac_init_s, t_sync_s, t_train_s, t_refresh_s, t_total_s
  - PyTorch max_memory_allocated()
Timed configs:
  - cl_static_b050_p50: (100, 300, 500)
  - rd_cl_hybrid_p5:    (500,)
  - rd_cl_fast_p5:      (300, 500)
  - rd_cl_fast_p10:     (500,)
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

from acaf.adapters import LoRAHandle, flatten_params, freeze_and_inject_lora, load_mace_model
from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
from acaf.anchors import MACEBatchEvaluator
from acaf.data_utils import read_frames
from acaf.optimizer import ACAFConfig, ACAFOptimizer
from acaf.telemetry import CostTracker, query_gpu_competing_procs
from phase4_common import LOCKED_BETA, LOCKED_GAMMA, LOCKED_MAX_RESTORE_RATIO, LOCKED_P_RES, atomic_write_json
from run_afss_sprint import _train_loss_on_batch
from run_clean_timing_v2 import TIMING_CRYSTALS, _gpu_warmup
from run_phase2 import _prepare_task_seed_context

OUT_DIR = ROOT / "results/phase4/block2d_timing"
RUNS_DIR = OUT_DIR / "runs"

CONFIG_HORIZONS: list[tuple[str, int]] = [
    ("cl_static_b050_p50", 100),
    ("cl_static_b050_p50", 300),
    ("cl_static_b050_p50", 500),
    ("rd_cl_hybrid_p5", 500),
    ("rd_cl_fast_p5", 300),
    ("rd_cl_fast_p5", 500),
    ("rd_cl_fast_p10", 500),
]


def _refresh_steps_for(method: str, steps: int) -> set[int]:
    if method == "cl_static_b050_p50":
        return {1}
    if method == "rd_cl_fast_p10":
        return set([1] + list(range(50, steps, 50)))
    # 5-build schedule scaled proportionally for 300/500.
    stride = 100 if steps == 500 else 60
    return set([1] + list(range(stride, steps, stride)))


def _time_one(ctx: dict, task_name: str, method: str, steps: int, repeat: int, device: str) -> dict:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    gpu_s = query_gpu_competing_procs(device)
    if not gpu_s["is_clean"]:
        raise RuntimeError(f"GPU contention before run ({task_name}, {method}, S={steps}): {gpu_s}")

    def _ev():
        return torch.cuda.Event(enable_timing=True)

    e_setup_s, e_setup_e = _ev(), _ev()
    e_total_s, e_total_e = _ev(), _ev()
    e_setup_s.record()

    torch.manual_seed(42)
    tracker = CostTracker(enabled=True)
    model = copy.deepcopy(ctx["lora_model"]).to(device)
    model.eval()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    handle = LoRAHandle(
        model=model, trainable_params=trainable,
        phi_0=flatten_params([p.detach().clone() for _, p in trainable]),
        rank=4, alpha=4.0, freeze_lora_a=False,
        total_params=sum(p.numel() for p in model.parameters()),
        trainable_count=sum(p.numel() for _, p in trainable),
    )
    ev = MACEBatchEvaluator(model, ctx["lora_calc"], cost_tracker=tracker)
    probes = AFSSProbes.from_mace_frames(
        ctx["anchor_a"], ev,
        AFSSConfig(strategy="f_structblock", k_energy=8, k_force=128, alpha_f=1.0, fd_step=1e-3, n_blocks=8, chunk_size=16, seed=142),
    )
    opt = ACAFOptimizer(
        handle.params, handle.phi_0, lr=5e-4,
        config=ACAFConfig(
            gamma_tilde=LOCKED_GAMMA,
            mode="restore",
            restore_beta=LOCKED_BETA,
            max_restore_ratio=LOCKED_MAX_RESTORE_RATIO,
            already_normalized=True,
        ),
    )
    e_setup_e.record()
    e_total_s.record()

    refresh_steps = _refresh_steps_for(method, steps)
    jac_init_ms = 0.0
    refresh_ms = 0.0
    sync_ms = 0.0
    train_ms = 0.0
    n_builds = 0
    n_syncs = 0

    for step in range(1, steps + 1):
        for pg in opt.base_optimizer.param_groups:
            pg["lr"] = 5e-5 if step == 1 else 5e-4
        tb, er, fr = ctx["train_batches"][(step - 1) % len(ctx["train_batches"])]

        es, ee = _ev(), _ev()
        es.record()
        opt.zero_grad()
        loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
        loss.backward()
        tracker.record_backward(1)
        opt.step()
        ee.record()
        torch.cuda.synchronize(device)
        train_ms += es.elapsed_time(ee)

        if step in refresh_steps:
            if step == 1:
                ej0, ej1 = _ev(), _ev()
                ej0.record()
                jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                ej1.record()
                es0, es1 = _ev(), _ev()
                es0.record()
                r_true = probes.evaluate_exact_normalized_residual()
                es1.record()
                opt.set_jacobian(jac, true_residual=r_true)
                torch.cuda.synchronize(device)
                jac_init_ms += ej0.elapsed_time(ej1)
                sync_ms += es0.elapsed_time(es1)
                n_builds += 1
                n_syncs += 1
            else:
                es0, es1 = _ev(), _ev()
                es0.record()
                e_cur_pa, f_cur = probes.evaluate_current_exact_ef()
                es1.record()
                er0, er1 = _ev(), _ev()
                er0.record()
                rmode = "block8" if method == "rd_cl_hybrid_p5" else "single_orth"
                probes.update_residual_directed_probes(e_cur_pa, f_cur, rand_mode=rmode, rand_seed=142 + step)
                jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                r_true = probes.evaluate_exact_normalized_residual(e_cur_pa=e_cur_pa, f_cur=f_cur)
                opt.set_jacobian(jac, true_residual=r_true)
                er1.record()
                torch.cuda.synchronize(device)
                sync_ms += es0.elapsed_time(es1)
                refresh_ms += er0.elapsed_time(er1)
                n_builds += 1
                n_syncs += 1
        elif step < steps and step % LOCKED_P_RES == 0:
            es0, es1 = _ev(), _ev()
            es0.record()
            r_true = probes.evaluate_exact_normalized_residual()
            es1.record()
            opt.r_hat = r_true.to(device=opt.jac.J.device, dtype=torch.float64)
            torch.cuda.synchronize(device)
            sync_ms += es0.elapsed_time(es1)
            n_syncs += 1

    e_total_e.record()
    torch.cuda.synchronize(device)
    gpu_e = query_gpu_competing_procs(device)
    if not gpu_e["is_clean"]:
        raise RuntimeError(f"GPU contention detected during run ({task_name}, {method}, S={steps}): {gpu_e}")

    t_setup = e_setup_s.elapsed_time(e_setup_e) / 1000.0
    t_loop = e_total_s.elapsed_time(e_total_e) / 1000.0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    del model, ev, probes, opt
    torch.cuda.empty_cache()

    return {
        "task": task_name,
        "method": method,
        "steps": steps,
        "repeat": repeat,
        "status": "ok",
        "t_setup_s": t_setup,
        "t_jac_init_s": jac_init_ms / 1000.0,
        "t_refresh_s": refresh_ms / 1000.0,
        "t_sync_s": sync_ms / 1000.0,
        "t_train_s": train_ms / 1000.0,
        "t_total_s": t_setup + t_loop,
        "peak_vram_mb": peak_mb,
        "n_jac_builds": n_builds,
        "n_residual_syncs": n_syncs,
        "competing_gpu_procs": 0,
        **tracker.to_dict(),
    }


def main() -> None:
    device = "cuda"
    manifest = json.loads((ROOT / "manifests/equitrain53_phase2.json").read_text())
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    raw_model, raw_calc = load_mace_model(ROOT / manifest["frozen_protocol"]["backbone_path"], device=device, dtype="float32", head="omat_pbe")
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    for task_name in TIMING_CRYSTALS:
        tinfo = manifest["tasks"][task_name]
        ctx = _prepare_task_seed_context(
            manifest=manifest, task_info=tinfo, budget=8, seed=42,
            raw_model=raw_model, raw_calc=raw_calc, lora_model=lora_model, lora_calc=raw_calc,
            mptrj_all=mptrj_all, device=device,
        )
        _gpu_warmup(ctx, warmup_steps=12, device=device)

        for repeat in range(3):
            order = list(CONFIG_HORIZONS)
            rng.shuffle(order)
            for method, steps in order:
                fp = RUNS_DIR / f"{task_name}_{method}_S{steps}_rep{repeat}.json"
                if fp.exists():
                    continue
                res = _time_one(ctx, task_name, method, steps, repeat, device=device)
                res["n_atoms"] = int(tinfo["max_atoms"])
                atomic_write_json(fp, res)
                print(
                    f"[2D {task_name:11s} N={tinfo['max_atoms']:3d} r={repeat} {method:18s} S{steps}] "
                    f"tot={res['t_total_s']:6.2f}s (setup={res['t_setup_s']:.2f} jac0={res['t_jac_init_s']:.2f} "
                    f"ref={res['t_refresh_s']:.2f} sync={res['t_sync_s']:.2f} trn={res['t_train_s']:.2f}) "
                    f"VRAM={res['peak_vram_mb']:.0f}MiB",
                    flush=True,
                )

    print("All isolated timing runs completed.", flush=True)


if __name__ == "__main__":
    main()
