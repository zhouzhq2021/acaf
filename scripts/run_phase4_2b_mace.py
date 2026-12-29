#!/usr/bin/env python3
"""Phase 4 Block 2B (MACE):
  1. mh1_53:   53 locked crystals x 5 seeds (42..46), 100 steps, cl_static_b050_p50 (265 runs)
               with in-memory MPtrj DFT source evaluation.
  2. dft_20:   20 budget_subset crystals x 5 seeds (42..46), 100 steps, lora / anchor_mse_mb /
               acaf_ol_1b (300 runs) with exact MPtrj DFT source evaluation (upgrading Table S10).
  3. mp0b3_20: 20 budget_subset crystals, matched seeds (64 runs), 100 steps, MACE-MP-0b3,
               cl_static_b050_p50 (zero retuning).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = str(ROOT / "scripts")
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from phase4_common import (
    CROSS_BACKBONE_FIVE_SEED_TASKS,
    LOCKED_BETA,
    LOCKED_GAMMA,
    LOCKED_MAX_RESTORE_RATIO,
    LOCKED_P_RES,
    atomic_write_json,
    evaluate_mptrj_dft,
    is_ok_json,
)
from run_phase4_2a_500 import run_spec_with_dft

BASE_OUT = ROOT / "results/phase4/block2b_100"
OUT_MH1_53 = BASE_OUT / "runs_mh1_53"
OUT_DFT_20 = BASE_OUT / "runs_dft_20_s5"
OUT_MP0B3 = BASE_OUT / "runs_mp0b3_20"


def _cl_static_spec() -> dict:
    return {
        "budget": 8,
        "steps": 100,
        "method": "cl_static_b050_p50",
        "kind": "acaf_afss",
        "lr": 5e-4,
        "strategy": "f_structblock",
        "gamma_tilde": LOCKED_GAMMA,
        "refresh_steps": [1],
        "acaf_mode": "restore",
        "probe_refresh_mode": "fixed",
        "restore_beta": LOCKED_BETA,
        "max_restore_ratio": LOCKED_MAX_RESTORE_RATIO,
        "residual_sync_interval": LOCKED_P_RES,
    }


def _baseline_specs_100() -> list[dict]:
    return [
        {"budget": 8, "steps": 100, "method": "lora", "kind": "lora", "lr": 5e-4},
        {"budget": 8, "steps": 100, "method": "anchor_mse_mb", "kind": "anchor_mse_mb", "lr": 5e-4, "m_anchor": 4, "mu": 0.05},
        {"budget": 8, "steps": 100, "method": "acaf_ol_1b", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_structblock", "gamma_tilde": LOCKED_GAMMA, "refresh_steps": [1], "acaf_mode": "incremental", "probe_refresh_mode": "fixed", "max_restore_ratio": None},
    ]


def run_shard(shard_idx: int, num_shards: int, device: str) -> None:
    import torch
    from acaf.adapters import freeze_and_inject_lora, load_mace_model
    from acaf.anchors import MACEBatchEvaluator
    from acaf.data_utils import read_frames
    from run_phase2 import _prepare_task_seed_context

    manifest = json.loads((ROOT / "manifests/equitrain53_phase2.json").read_text())
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    locked_53 = sorted(manifest["subsets"]["locked_test"], key=lambda x: int(x[3:]))
    budget_20 = list(manifest["subsets"]["budget_subset"])
    budget_20_set = set(budget_20)
    seeds_5 = [42, 43, 44, 45, 46]

    OUT_MH1_53.mkdir(parents=True, exist_ok=True)
    OUT_DFT_20.mkdir(parents=True, exist_ok=True)
    OUT_MP0B3.mkdir(parents=True, exist_ok=True)

    # --- Part A: MACE-MH-1 (53 crystals x 5 seeds cl_static + 20 crystals x 5 seeds baselines DFT) ---
    mh1_jobs = [(t, s) for t in locked_53 for s in seeds_5]
    my_mh1 = [j for i, j in enumerate(mh1_jobs) if (i % num_shards) == shard_idx]
    cl_sp = _cl_static_spec()
    base_sps = _baseline_specs_100()

    active_mh1 = []
    for t, s in my_mh1:
        pending = []
        fp_cl = OUT_MH1_53 / f"{t}_S100_seed{s}_cl_static_b050_p50.json"
        if not is_ok_json(fp_cl, task=t, steps=100, seed=s, method="cl_static_b050_p50"):
            pending.append((cl_sp, fp_cl))
        if t in budget_20_set:
            for sp in base_sps:
                fp_b = OUT_DFT_20 / f"{t}_S100_seed{s}_{sp['method']}.json"
                if not is_ok_json(fp_b, task=t, steps=100, seed=s, method=sp["method"]):
                    pending.append((sp, fp_b))
        if pending:
            active_mh1.append((t, s, pending))

    print(f"[2B-MACE shard {shard_idx}/{num_shards}] MH-1 active jobs: {len(active_mh1)}/{len(my_mh1)}", flush=True)
    if active_mh1:
        bpath = ROOT / manifest["frozen_protocol"]["backbone_path"]
        raw_model, raw_calc = load_mace_model(bpath, device=device, dtype="float32", head="omat_pbe")
        raw_model.to("cpu")
        lora_model = copy.deepcopy(raw_model).to(device)
        torch.manual_seed(42)
        freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
        lora_model.to("cpu")
        dft_cache: dict[int, dict[str, float]] = {}

        for t, s, pending in active_mh1:
            tinfo = manifest["tasks"][t]
            h_frames = [mptrj_all[i] for i in manifest["source_splits"][str(s)]["holdout_indices"]]
            if s not in dft_cache:
                frz_m = copy.deepcopy(raw_model).to(device)
                frz_m.eval()
                frz_ev = MACEBatchEvaluator(frz_m, raw_calc)
                dft_cache[s] = evaluate_mptrj_dft(frz_ev, h_frames, batch_size=8)
                print(f"[2B DFT frozen MH-1 seed={s}] E={dft_cache[s]['mptrj_dft_e_mae_mev_atom']:.4f}, F={dft_cache[s]['mptrj_dft_f_mae_mev_a']:.4f}", flush=True)
                del frz_m, frz_ev
                torch.cuda.empty_cache()

            ctx = _prepare_task_seed_context(
                manifest=manifest,
                task_info=tinfo,
                budget=8,
                seed=s,
                raw_model=raw_model,
                raw_calc=raw_calc,
                lora_model=lora_model,
                lora_calc=raw_calc,
                mptrj_all=mptrj_all,
                device=device,
            )
            for sp, fp in pending:
                res = run_spec_with_dft(ctx, tinfo, sp, s, h_frames, dft_cache[s], device=device)
                atomic_write_json(fp, res)
                if res.get("status") == "ok":
                    print(
                        f"[2B-MH1 {t:11s} s={s} {sp['method']:18s}] "
                        f"tE={res['e_mae_mev_atom']:6.3f} tF={res['f_mae_mev_a']:6.2f} "
                        f"dE={res['holdout_e_drift_mae_mev_atom']:5.2f} dF={res['holdout_f_drift_mae_mev_a']:5.2f} "
                        f"dftΔF={res['mptrj_dft_f_change']:+5.2f} t={res['wall_time_s']:4.1f}s",
                        flush=True,
                    )
                else:
                    print(f"[FAILED] {fp.name}: {res.get('error')}", flush=True)
        del raw_model, lora_model
        torch.cuda.empty_cache()

    # --- Part B: MACE-MP-0b3 (20 crystals, exact matched seeds: 5 on 2 crystals, 3 on 18 = 64 runs) ---
    mp_jobs = []
    for t in budget_20:
        t_seeds = [42, 43, 44, 45, 46] if t in CROSS_BACKBONE_FIVE_SEED_TASKS else [42, 43, 44]
        for s in t_seeds:
            mp_jobs.append((t, s))
    my_mp = [j for i, j in enumerate(mp_jobs) if (i % num_shards) == shard_idx]
    active_mp = []
    for t, s in my_mp:
        fp = OUT_MP0B3 / f"{t}_S100_seed{s}_cl_static_b050_p50.json"
        if not is_ok_json(fp, task=t, steps=100, seed=s, method="cl_static_b050_p50"):
            active_mp.append((t, s, fp))

    print(f"[2B-MACE shard {shard_idx}/{num_shards}] MP-0b3 active jobs: {len(active_mp)}/{len(my_mp)}", flush=True)
    if active_mp:
        bpath = ROOT / "backbones/mace-mp-0b3/mace-mp-0b3-medium.model"
        raw_model, raw_calc = load_mace_model(bpath, device=device, dtype="float32", head="default")
        raw_model.to("cpu")
        lora_model = copy.deepcopy(raw_model).to(device)
        torch.manual_seed(42)
        freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
        lora_model.to("cpu")
        dft_cache = {}

        for t, s, fp in active_mp:
            tinfo = manifest["tasks"][t]
            h_frames = [mptrj_all[i] for i in manifest["source_splits"][str(s)]["holdout_indices"]]
            if s not in dft_cache:
                frz_m = copy.deepcopy(raw_model).to(device)
                frz_m.eval()
                frz_ev = MACEBatchEvaluator(frz_m, raw_calc)
                dft_cache[s] = evaluate_mptrj_dft(frz_ev, h_frames, batch_size=8)
                del frz_m, frz_ev
                torch.cuda.empty_cache()

            ctx = _prepare_task_seed_context(
                manifest=manifest,
                task_info=tinfo,
                budget=8,
                seed=s,
                raw_model=raw_model,
                raw_calc=raw_calc,
                lora_model=lora_model,
                lora_calc=raw_calc,
                mptrj_all=mptrj_all,
                device=device,
            )
            res = run_spec_with_dft(ctx, tinfo, cl_sp, s, h_frames, dft_cache[s], device=device)
            res["backbone"] = "mace-mp-0b3"
            res["head"] = "default"
            atomic_write_json(fp, res)
            if res.get("status") == "ok":
                print(
                    f"[2B-MP0b3 {t:11s} s={s}] tE={res['e_mae_mev_atom']:6.3f} tF={res['f_mae_mev_a']:6.2f} "
                    f"dE={res['holdout_e_drift_mae_mev_atom']:5.2f} dF={res['holdout_f_drift_mae_mev_a']:5.2f} "
                    f"t={res['wall_time_s']:4.1f}s",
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
