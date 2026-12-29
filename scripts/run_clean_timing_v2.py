#!/usr/bin/env python3
"""Task 4: Strict End-to-End Clean-GPU Timing v2 (true 100/300/500-step wall-clock, 12-step warmup, median & IQR)."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from acaf.adapters import (
    LoRAHandle,
    flatten_params,
    freeze_and_inject_lora,
    freeze_for_equitrain_l2tsp_official,
    load_mace_model,
)
from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
from acaf.anchors import MACEBatchEvaluator
from acaf.baselines import anchor_mse_minibatch_loss, l2_tsp_penalty
from acaf.data_utils import read_frames
from acaf.optimizer import ACAFConfig, ACAFOptimizer
from acaf.telemetry import CostTracker, query_gpu_competing_procs
from run_afss_sprint import _train_loss_on_batch
from run_phase2 import _atomic_write_json, _prepare_task_seed_context

ROOT = Path(__file__).resolve().parents[1]

TIMING_CRYSTALS = ["mp-1079541", "mp-1217291", "mp-1883", "mp-27947", "mp-1317", "mp-19941"]
TIMING_METHODS = [
    "full_ft",
    "lora",
    "official_l2_tsp",
    "anchor_mse_mb",
    "acaf_warm_1build_lr01",
    "acaf_warm_2builds_lr01",
    "acaf_periodic_5",
]
HORIZONS = [100, 300, 500]


def _gpu_warmup(ctx: dict, *, warmup_steps: int = 12, device: str = "cuda") -> None:
    """Run >=10 full forward+backward warmup steps (including anchor graph pass) to stabilize JIT & clocks."""
    from mace.tools.torch_geometric import Batch

    model = copy.deepcopy(ctx["lora_model"]).to(device)
    model.eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=0.0)
    ev = MACEBatchEvaluator(model, ctx["lora_calc"])
    for s in range(warmup_steps):
        opt.zero_grad()
        tb, er, fr = ctx["train_batches"][s % len(ctx["train_batches"])]
        loss_t = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
        mb_idx = list(range(4))
        mb_b = Batch.from_data_list([ctx["anchor_graphs"][i] for i in mb_idx]).to(device).to_dict()
        mb_b["positions"] = mb_b["positions"].to(torch.float32)
        mb_e = torch.tensor([ctx["anchor_e_flat"][i] for i in mb_idx], device=device, dtype=torch.float32)
        mb_f = torch.cat([ctx["anchor_f_per_frame"][i] for i in mb_idx], dim=0)
        loss = loss_t + 0.05 * anchor_mse_minibatch_loss(ev, mb_b, mb_e, mb_f, force_weight=10.0)
        loss.backward()
        opt.step()
    torch.cuda.synchronize(device)
    del model, opt
    torch.cuda.empty_cache()


def _time_single_e2e(
    *,
    ctx: dict,
    task_name: str,
    method: str,
    steps: int,
    repeat: int,
    seed: int = 42,
    device: str = "cuda",
) -> dict:
    from mace.tools.torch_geometric import Batch

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    gpu_start = query_gpu_competing_procs(device)
    if not gpu_start["is_clean"]:
        raise RuntimeError(f"Contention detected before run ({task_name}, {method}, S={steps}): {gpu_start}")

    ev_init_s = torch.cuda.Event(enable_timing=True)
    ev_init_e = torch.cuda.Event(enable_timing=True)
    ev_init_s.record()

    torch.manual_seed(seed)
    tracker = CostTracker(enabled=True)
    if method == "full_ft":
        model = copy.deepcopy(ctx["raw_model"]).to(device)
        calc = ctx["raw_calc"]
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
        lr = 1e-4
    elif method == "official_l2_tsp":
        model = copy.deepcopy(ctx["raw_model"]).to(device)
        calc = ctx["raw_calc"]
        handle = freeze_for_equitrain_l2tsp_official(model)
        lr = 1e-4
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
        lr = 5e-4

    model.eval()
    ev = MACEBatchEvaluator(model, calc, cost_tracker=tracker)

    is_acaf = method in ("acaf_warm_1build_lr01", "acaf_warm_2builds_lr01", "acaf_periodic_5")
    probes = None
    if is_acaf:
        probes = AFSSProbes.from_mace_frames(
            ctx["anchor_a"],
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
        opt = ACAFOptimizer(
            handle.params,
            handle.phi_0,
            lr=lr,
            config=ACAFConfig(gamma_tilde=200.0, mode="incremental", already_normalized=True, weight_decay_to_phi0=0.0),
        )
        pg_holder = opt.base_optimizer.param_groups
    else:
        opt_adam = torch.optim.AdamW(handle.params, lr=lr, weight_decay=0.0)
        pg_holder = opt_adam.param_groups

    ev_init_e.record()
    torch.cuda.synchronize(device)
    t_init_s = float(ev_init_s.elapsed_time(ev_init_e) / 1000.0)

    if method == "acaf_warm_1build_lr01":
        acaf_refresh_steps = {1}
    elif method == "acaf_warm_2builds_lr01":
        acaf_refresh_steps = {1, max(2, steps // 2)}
    elif method == "acaf_periodic_5":
        acaf_refresh_steps = {1, 100, 200, 300, 400}
    else:
        acaf_refresh_steps = set()
    t_jacobian_s = 0.0
    t_refresh_s = 0.0
    t_training_s = 0.0
    n_jac_builds = 0
    rng_mb = np.random.default_rng(seed + 940)

    for step in range(1, steps + 1):
        cur_lr = (0.1 * lr) if step == 1 else lr
        for pg in pg_holder:
            pg["lr"] = cur_lr
        tb, er, fr = ctx["train_batches"][(step - 1) % len(ctx["train_batches"])]

        ev_st_s = torch.cuda.Event(enable_timing=True)
        ev_st_e = torch.cuda.Event(enable_timing=True)
        ev_st_s.record()

        if is_acaf:
            opt.zero_grad()
            loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
            loss.backward()
            tracker.record_backward(1)
            opt.step()
        elif method == "anchor_mse_mb":
            opt_adam.zero_grad()
            loss_t = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
            mb_idx = rng_mb.choice(len(ctx["anchor_graphs"]), size=4, replace=False).tolist()
            mb_b = Batch.from_data_list([ctx["anchor_graphs"][i] for i in mb_idx]).to(device).to_dict()
            mb_b["positions"] = mb_b["positions"].to(torch.float32)
            mb_e = torch.tensor([ctx["anchor_e_flat"][i] for i in mb_idx], device=device, dtype=torch.float32)
            mb_f = torch.cat([ctx["anchor_f_per_frame"][i] for i in mb_idx], dim=0)
            loss = loss_t + 0.05 * anchor_mse_minibatch_loss(ev, mb_b, mb_e, mb_f, force_weight=10.0)
            loss.backward()
            tracker.record_backward(1)
            opt_adam.step()
        else:
            opt_adam.zero_grad()
            loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
            if method == "official_l2_tsp":
                loss = loss + 1e-4 * l2_tsp_penalty(handle.params, handle.phi_0)
            loss.backward()
            tracker.record_backward(1)
            opt_adam.step()

        ev_st_e.record()
        torch.cuda.synchronize(device)
        t_training_s += float(ev_st_s.elapsed_time(ev_st_e) / 1000.0)

        if is_acaf and step in acaf_refresh_steps:
            assert probes is not None
            ev_j_s = torch.cuda.Event(enable_timing=True)
            ev_j_e = torch.cuda.Event(enable_timing=True)
            ev_j_s.record()
            jac_r = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
            opt.set_jacobian(jac_r)
            ev_j_e.record()
            torch.cuda.synchronize(device)
            dt_j = float(ev_j_s.elapsed_time(ev_j_e) / 1000.0)
            if step == 1:
                t_jacobian_s += dt_j
            else:
                t_refresh_s += dt_j
            n_jac_builds += 1

    tracker.enabled = False
    gpu_end = query_gpu_competing_procs(device)
    if not gpu_end["is_clean"]:
        raise RuntimeError(f"Contention detected at end of run ({task_name}, {method}, S={steps}): {gpu_end}")

    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    t_total_s = t_init_s + t_jacobian_s + t_training_s + t_refresh_s

    del model
    torch.cuda.empty_cache()

    return {
        "domain": task_name,
        "method": method,
        "steps": steps,
        "repeat": repeat,
        "seed": seed,
        "t_init_s": t_init_s,
        "t_jacobian_s": t_jacobian_s,
        "t_training_s": t_training_s,
        "t_refresh_s": t_refresh_s,
        "t_total_s": t_total_s,
        "step_time_ms": (t_training_s / float(steps)) * 1000.0,
        "n_jac_builds": n_jac_builds,
        "refresh_count": max(0, n_jac_builds - 1),
        "peak_vram_mb": peak_vram_mb,
        **tracker.to_dict(),
        "competing_gpu_procs": int(max(gpu_start["competing_gpu_procs"], gpu_end["competing_gpu_procs"])),
    }


def _aggregate_v2(records: list[dict], domain_info: dict) -> dict:
    metrics = [
        "t_total_s",
        "t_init_s",
        "t_jacobian_s",
        "t_training_s",
        "t_refresh_s",
        "step_time_ms",
        "peak_vram_mb",
        "total_atom_evals",
        "n_model_forwards",
        "n_model_backwards",
    ]
    summary: dict = {}
    sanity_checks: list[dict] = []

    for dom, info in domain_info.items():
        summary[dom] = {"info": info, "horizons": {}}
        for st in HORIZONS:
            h_dict: dict = {}
            for m in TIMING_METHODS:
                sub = [r for r in records if r["domain"] == dom and int(r["steps"]) == st and r["method"] == m]
                if not sub:
                    continue
                entry = {"n_repeats": len(sub), "max_competing_gpu_procs": max(int(r["competing_gpu_procs"]) for r in sub)}
                for k in metrics:
                    vals = np.array([float(r[k]) for r in sub], dtype=np.float64)
                    q25, med, q75 = np.percentile(vals, [25, 50, 75])
                    entry[k] = {
                        "median": float(med),
                        "iqr": float(q75 - q25),
                        "q25": float(q25),
                        "q75": float(q75),
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    }
                h_dict[m] = entry
            if "lora" in h_dict and "acaf_warm_1build_lr01" in h_dict:
                lora_ms = h_dict["lora"]["step_time_ms"]["median"]
                acaf_ms = h_dict["acaf_warm_1build_lr01"]["step_time_ms"]["median"]
                ratio = acaf_ms / max(lora_ms, 1e-9)
                sanity_checks.append(
                    {
                        "domain": dom,
                        "steps": st,
                        "lora_step_ms_median": lora_ms,
                        "acaf_step_ms_median": acaf_ms,
                        "acaf_over_lora_step_ratio": ratio,
                        "passed": bool(ratio >= 0.95),
                    }
                )
            summary[dom]["horizons"][str(st)] = h_dict
    return {"summary": summary, "sanity_checks": sanity_checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/equitrain53_phase2.json")
    parser.add_argument("--crystals", nargs="+", default=TIMING_CRYSTALS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "results/phase2_equitrain53/clean_timing_v2_runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results/phase2_equitrain53/clean_timing_v2_summary.json")
    args = parser.parse_args()

    pre_info = query_gpu_competing_procs("cuda", pre_cuda_init=True)
    print(f"[clean_timing_v2 strict pre-check] {pre_info}")
    if not pre_info["is_clean"]:
        raise RuntimeError(f"ABORTING clean_timing_v2: target GPU is NOT idle/clean: {pre_info}")

    device = "cuda"
    manifest = json.loads(args.manifest.read_text())
    backbone_path = ROOT / manifest["frozen_protocol"]["backbone_path"]
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    raw_model, raw_calc = load_mace_model(backbone_path, device=device, dtype="float32", head="omat_pbe")
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    domain_info: dict[str, dict] = {}

    for dom in args.crystals:
        tinfo = manifest["tasks"][dom]
        ctx = _prepare_task_seed_context(
            manifest=manifest,
            task_info=tinfo,
            budget=8,
            seed=args.seed,
            raw_model=raw_model,
            raw_calc=raw_calc,
            lora_model=lora_model,
            lora_calc=raw_calc,
            mptrj_all=mptrj_all,
            device=device,
        )
        domain_info[dom] = {
            "mean_atoms_per_frame": float(tinfo["mean_atoms_per_frame"]),
            "n_train_frames_budget": 8,
        }

        for st in HORIZONS:
            for rep in range(args.repeats):
                rng = np.random.default_rng(1000 + rep * 17 + st)
                order = [m for m in TIMING_METHODS if (st == 500 or m != "acaf_periodic_5")]
                rng.shuffle(order)

                # Check if all 6 methods for this (dom, st, rep) are already cached cleanly
                pending = []
                for m in order:
                    fpath = args.runs_dir / f"{dom}_S{st}_rep{rep}_{m}.json"
                    if fpath.exists():
                        rec = json.loads(fpath.read_text())
                        if int(rec.get("competing_gpu_procs", 1)) == 0:
                            all_records.append(rec)
                            print(f"[skip] {fpath.name}")
                            continue
                    pending.append((m, fpath))

                if not pending:
                    continue

                # Run >=12 full forward+backward warmup steps before each timed repeat block
                _gpu_warmup(ctx, warmup_steps=args.warmup_steps, device=device)

                print(f"[timing_v2 {dom:11s} S={st:3d} rep={rep}] order={[m for m, _ in pending]}")
                for m, fpath in pending:
                    rec = _time_single_e2e(ctx=ctx, task_name=dom, method=m, steps=st, repeat=rep, seed=args.seed, device=device)
                    _atomic_write_json(fpath, rec)
                    all_records.append(rec)
                    print(
                        f"  [{dom:11s} S={st:3d} r={rep} {m:21s}] "
                        f"total={rec['t_total_s']:6.2f}s (init={rec['t_init_s']:.2f} jac={rec['t_jacobian_s']:.2f} "
                        f"tr={rec['t_training_s']:.2f} ref={rec['t_refresh_s']:.2f}) "
                        f"step={rec['step_time_ms']:6.1f}ms vram={rec['peak_vram_mb']:5.0f}MB comp={rec['competing_gpu_procs']}"
                    )

    agg = _aggregate_v2(all_records, domain_info)
    payload = {
        "schema": "clean_timing_v2_summary",
        "pre_check": pre_info,
        "crystals": args.crystals,
        "horizons": HORIZONS,
        "methods": TIMING_METHODS,
        "repeats": args.repeats,
        "warmup_steps": args.warmup_steps,
        "n_records": len(all_records),
        "max_competing_gpu_procs": max(int(r["competing_gpu_procs"]) for r in all_records),
        **agg,
        "records": all_records,
    }
    _atomic_write_json(args.out, payload)
    print(f"Saved clean_timing_v2 summary ({len(all_records)} records) -> {args.out}")


if __name__ == "__main__":
    main()
