#!/usr/bin/env python3
"""10 ps NVE/NVT molecular dynamics for the six Main-Table-6 methods on the eight physics crystals.

The archived suite (run_phase2_physics.py / run_acaf_cl_md.py) rolled out 1 ps (1000 steps of 1 fs) without discarding an
equilibration segment. Here every method (Frozen, LoRA, Expanded L2-TSP, Distillation, ACAF-OL (1b), ACAF-CL (1b)) is trained
with run_phase4_stage3_gpu._train_mace_model (K = 8, 100 steps, seed 42) and rolled out for 10 000 steps; the drift is fitted and
the temperature averaged over steps 2001..10000 (2 ps discarded), with the whole-trajectory values kept for comparison.
Outputs: results/phase4/supplementary/md10ps/runs/{task}_B8_seed42_{method}_md10ps.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import traceback
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import numpy as np
import torch

from acaf.adapters import freeze_and_inject_lora, load_mace_model
from acaf.data_utils import read_frames
from run_phase2 import _prepare_task_seed_context
from run_phase2_physics import AdaptedMACECalculator, _run_nve, _run_nvt

ROOT = Path(__file__).resolve().parents[1]
OUT_RUNS = ROOT / "results/phase4/supplementary/md10ps/runs"
# Method keys of Main Table 6, in table order.
METHODS = ("frozen", "lora", "equitrain_l2tsp", "anchor_mse_mb", "acaf_ol", "cl_static_b050_p50")


def _run_one(ctx: dict, task_info: dict, method: str, *, seed: int, steps: int, eq_frame, md_steps: int, equil_steps: int, device: str) -> dict:
    from run_phase4_stage3_gpu import _train_mace_model

    model = None
    try:
        model, ev = _train_mace_model(ctx, method=method, steps=steps, seed=seed, device=device)
        ase_calc = AdaptedMACECalculator(ev, ctx["shift_per_atom"])
        nve_res = _run_nve(eq_frame, ase_calc, md_steps, equil_steps=equil_steps)
        nvt_res = _run_nvt(eq_frame, ase_calc, md_steps, equil_steps=equil_steps)
        return {
            "task": task_info["name"], "split": task_info["split"], "method": method, "seed": seed, "steps": steps,
            "md_steps": md_steps, "equil_steps": equil_steps, "dt_fs": 1.0, "temp_k": 300.0, "status": "ok",
            "suite": "md10ps", **nve_res, **nvt_res,
        }
    except Exception as exc:
        return {"task": task_info["name"], "method": method, "seed": seed, "status": "failed", "error": str(exc), "traceback": traceback.format_exc()[-1000:]}
    finally:
        if model is not None:
            del model
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/equitrain53_phase2.json")
    parser.add_argument("--tasks", nargs="*", default=None, help="default: physics_subset")
    parser.add_argument("--methods", nargs="*", default=list(METHODS))
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--md-steps", type=int, default=10000)
    parser.add_argument("--equil-steps", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=None, help="run only the first N pending (task, method) cells (smoke test)")
    parser.add_argument("--out-dir", type=Path, default=OUT_RUNS)
    args = parser.parse_args()
    device = "cuda"
    assert not [m for m in args.methods if m not in METHODS], args.methods

    manifest = json.loads(args.manifest.read_text())
    backbone_path = ROOT / manifest["frozen_protocol"]["backbone_path"]
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    tasks = list(args.tasks or manifest["subsets"]["physics_subset"])
    tasks = [t for i, t in enumerate(tasks) if (i % args.num_shards) == args.shard_idx]

    def _done(t: str, m: str) -> bool:
        fp = args.out_dir / f"{t}_B{args.budget}_seed{args.seed}_{m}_md10ps.json"
        if not fp.exists():
            return False
        try:
            d = json.loads(fp.read_text())
        except Exception:
            return False
        # A cell counts as done only for the requested protocol (a short smoke-test rollout is redone at full length).
        return d.get("status") == "ok" and int(d.get("md_steps", -1)) == args.md_steps and int(d.get("equil_steps", -1)) == args.equil_steps

    cells = [(t, m) for t in tasks for m in args.methods if not _done(t, m)]
    if args.limit is not None:
        cells = cells[: args.limit]
    print(f"[R4-md10ps shard {args.shard_idx}/{args.num_shards}] pending cells: {len(cells)} over tasks {tasks}", flush=True)
    if not cells:
        return

    raw_model, raw_calc = load_mace_model(backbone_path, device=device, dtype="float32", head="omat_pbe")
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    done_tasks = []
    for task_name, method in cells:
        task_info = manifest["tasks"][task_name]
        if task_name not in done_tasks:
            ctx = _prepare_task_seed_context(
                manifest=manifest, task_info=task_info, budget=args.budget, seed=args.seed, raw_model=raw_model, raw_calc=raw_calc,
                lora_model=lora_model, lora_calc=raw_calc, mptrj_all=mptrj_all, device=device,
            )
            # Same starting structure as the archived 1 ps suite: the test frame with the smallest maximum force component.
            ctx["_eq_frame"] = min(ctx["test_frames"], key=lambda a: float(np.max(np.abs(a.get_forces()))))
            done_tasks.append(task_name)
        res = _run_one(
            ctx, task_info, method, seed=args.seed, steps=args.steps, eq_frame=ctx["_eq_frame"], md_steps=args.md_steps,
            equil_steps=args.equil_steps, device=device,
        )
        out_file = args.out_dir / f"{task_name}_B{args.budget}_seed{args.seed}_{method}_md10ps.json"
        tmp = out_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=2))
        os.replace(tmp, out_file)
        print(
            f"[R4-md10ps {task_name:10s} {method:18s}] nve_ok={res.get('nve_ok')} drift(10ps)={res.get('nve_drift_mev_atom_ps', float('nan')):.6f} "
            f"drift(post-eq)={res.get('nve_equil_drift_mev_atom_ps', float('nan')):.6f} nvt_ok={res.get('nvt_survived')} "
            f"T(post-eq)={res.get('nvt_equil_temp_mean_k', float('nan')):.1f}±{res.get('nvt_equil_temp_std_k', float('nan')):.1f} "
            f"mind={res.get('nvt_min_dist_a', float('nan')):.2f} status={res['status']} {res.get('error', '')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
