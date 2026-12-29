#!/usr/bin/env python3
"""Batch 2D Cross-Backbone Validation on SevenNet-0 (run under .venv-gnn/bin/python)."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from ase import Atoms

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from acaf.adapters import LoRAHandle, flatten_params
from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
from acaf.backbones.backbone_sevenn import SevenNetBB
from acaf.baselines import anchor_mse_minibatch_loss, l2_tsp_penalty
from acaf.data_utils import read_frames
from acaf.optimizer import ACAFConfig, ACAFOptimizer
from acaf.telemetry import CostTracker, query_gpu_competing_procs

ROOT = Path(__file__).resolve().parents[1]


class SevenNetBatchEvaluator:
    """Batch evaluator wrapping SevenNet-0 with fixed neighbor graphs for AFSS FD probes."""

    def __init__(self, bb: SevenNetBB, cost_tracker: CostTracker | None = None) -> None:
        self.bb = bb
        self.device = torch.device(next(bb.model.parameters()).device)
        self.dtype = next(bb.model.parameters()).dtype
        self.cost_tracker = cost_tracker

    def to_atomic_data(self, atoms: Atoms):
        return self.bb.graphs([atoms])[0]

    def collate(self, frames: Sequence[Atoms]):
        gs = self.bb.graphs(list(frames))
        return self.bb.collate(gs, device=self.device)

    def atom_counts(self, batch) -> torch.Tensor:
        import sevenn._keys as K

        n_graphs = int(batch.num_graphs) if hasattr(batch, "num_graphs") else int(batch[K.BATCH].max().item() + 1)
        return torch.bincount(batch[K.BATCH], minlength=n_graphs)

    def predict_energies(self, batch, pos_offset: torch.Tensor | None = None, training: bool = False) -> torch.Tensor:
        import sevenn._keys as K

        d = copy.copy(batch)
        if pos_offset is not None:
            d[K.POS] = batch[K.POS] + pos_offset.to(device=self.device, dtype=self.dtype)
        e = self.bb.energy(d)
        if self.cost_tracker is not None and self.cost_tracker.enabled:
            self.cost_tracker.record_forward(int(d[K.POS].shape[0]))
        return e

    def predict_energies_and_forces(
        self,
        batch,
        create_graph: bool = False,
        training: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import sevenn._keys as K

        d = copy.copy(batch)
        pos = batch[K.POS].detach().clone().requires_grad_(True)
        d[K.POS] = pos
        e = self.bb.energy(d)
        grad = torch.autograd.grad(
            e.sum(),
            pos,
            create_graph=create_graph,
            retain_graph=create_graph,
            allow_unused=False,
        )[0]
        if self.cost_tracker is not None and self.cost_tracker.enabled:
            self.cost_tracker.record_forward(int(pos.shape[0]))
            self.cost_tracker.record_force_autograd(1)
        return e, -grad


def _build_sevenn_probes(frames: Sequence[Atoms], ev: SevenNetBatchEvaluator, seed: int) -> AFSSProbes:
    import sevenn._keys as K
    from torch_geometric.data import Batch

    graphs = [ev.to_atomic_data(a) for a in frames]
    batch_cache: dict[tuple[int, ...], object] = {}

    def _get_batch(indices: Sequence[int]):
        key = tuple(indices)
        if key in batch_cache:
            return batch_cache[key]
        b = ev.bb.collate([graphs[i] for i in indices], device=ev.device)
        if len(batch_cache) < 256:
            batch_cache[key] = b
        return b

    def _eval_energy(indices: Sequence[int], offsets: Sequence[torch.Tensor] | None) -> torch.Tensor:
        b = _get_batch(indices)
        pos_off = None if offsets is None else torch.cat(list(offsets), dim=0)
        return ev.predict_energies(b, pos_offset=pos_off, training=False)

    def _eval_forces(indices: Sequence[int]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b = _get_batch(indices)
        e_sub, f_cat = ev.predict_energies_and_forces(b, create_graph=False, training=False)
        cnts = ev.atom_counts(b).tolist()
        f_list = []
        off = 0
        for c in cnts:
            f_list.append(f_cat[off : off + int(c)])
            off += int(c)
        return e_sub, f_list

    return AFSSProbes(
        n_anchors=len(frames),
        atom_counts=[len(a) for a in frames],
        atomic_numbers_list=[a.get_atomic_numbers().tolist() for a in frames],
        eval_energy_subset_fn=_eval_energy,
        eval_exact_forces_subset_fn=_eval_forces,
        config=AFSSConfig(strategy="f_structblock", k_energy=8, k_force=128, alpha_f=1.0, fd_step=1e-3, n_blocks=8, chunk_size=16, seed=seed),
        device=ev.device,
        dtype=ev.dtype,
    )


def _select_sevenn_adapter_params(model: torch.nn.Module) -> LoRAHandle:
    prefixes = ("4_", "reduce_input_to_hidden", "reduce_hidden_to_energy")
    trainable: list[tuple[str, torch.nn.Parameter]] = []
    for name, p in model.named_parameters():
        keep = name.startswith(prefixes)
        p.requires_grad_(keep)
        if keep:
            trainable.append((name, p))
    return LoRAHandle(
        model=model,
        trainable_params=trainable,
        phi_0=flatten_params([p.detach().clone() for _, p in trainable]),
        rank=0,
        alpha=0.0,
        freeze_lora_a=False,
        total_params=sum(p.numel() for p in model.parameters()),
        trainable_count=sum(p.numel() for _, p in trainable),
    )


def _eval_domain_sevenn(ev: SevenNetBatchEvaluator, frames: Sequence[Atoms], shift_pa: float, bs: int = 8) -> dict[str, float]:
    e_errs: list[float] = []
    f_errs: list[float] = []
    for i in range(0, len(frames), bs):
        sub = frames[i : i + bs]
        b = ev.collate(sub)
        ep, fp = ev.predict_energies_and_forces(b, create_graph=False, training=False)
        ep_np = ep.detach().cpu().numpy()
        fp_np = fp.detach().cpu().numpy()
        off = 0
        for j, a in enumerate(sub):
            n = len(a)
            e_errs.append(abs(float(ep_np[j]) + shift_pa * n - float(a.get_potential_energy())) / n * 1000.0)
            f_errs.extend(np.abs(fp_np[off : off + n] - np.asarray(a.get_forces())).reshape(-1) * 1000.0)
            off += n
    return {"e_mae_mev_atom": float(np.mean(e_errs)), "f_mae_mev_a": float(np.mean(f_errs))}


def _eval_forgetting_sevenn(ev: SevenNetBatchEvaluator, h_batches: list, t_e: list[np.ndarray], t_f: list[np.ndarray]) -> dict[str, float]:
    e_d: list[float] = []
    f_d: list[float] = []
    for b, e0, f0 in zip(h_batches, t_e, t_f):
        ec, fc = ev.predict_energies_and_forces(b, create_graph=False, training=False)
        cnts = ev.atom_counts(b).cpu().numpy()
        e_d.extend((np.abs(ec.detach().cpu().numpy() / cnts - e0) * 1000.0).tolist())
        f_d.extend((np.abs(fc.detach().cpu().numpy() - f0).reshape(-1) * 1000.0).tolist())
    return {"holdout_e_drift_mae_mev_atom": float(np.mean(e_d)), "holdout_f_drift_mae_mev_a": float(np.mean(f_d))}


def run_sevennet(manifest_path: Path, tasks_override: list[str] | None, seeds: list[int], out_dir: Path) -> None:
    import sevenn._keys as K

    manifest = json.loads(manifest_path.read_text())
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    tasks = tasks_override if tasks_override else list(manifest["subsets"]["backbone_subset"])
    out_dir.mkdir(parents=True, exist_ok=True)

    base_bb = SevenNetBB()
    base_state = {k: v.detach().cpu().clone() for k, v in base_bb.model.state_dict().items()}
    device = "cuda"

    for task_name in tasks:
        tinfo = manifest["tasks"][task_name]
        tr_all = read_frames(ROOT / tinfo["train_path"], slice_str=tinfo["train_slice"], drop_isolated=True)
        te_frames = read_frames(ROOT / tinfo["test_path"], slice_str=tinfo["test_slice"], drop_isolated=True)

        for seed in seeds:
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
                _ = ref_ev.predict_energies(tb_check)  # triggers _checked=True cleanly
            with torch.no_grad():
                e_tr_frz = ref_ev.predict_energies(ref_ev.collate(train_frames)).cpu().numpy()
            shift_pa = float(np.mean((np.array([a.get_potential_energy() for a in train_frames]) - e_tr_frz) / np.array([len(a) for a in train_frames])))
            zs_test = _eval_domain_sevenn(ref_ev, te_frames, shift_pa)

            h_batches = [ref_ev.collate(holdout_frames[i : i + 8]) for i in range(0, len(holdout_frames), 8)]
            t_e_pa, t_f = [], []
            for hb in h_batches:
                eh, fh = ref_ev.predict_energies_and_forces(hb, create_graph=False, training=False)
                cnts = ref_ev.atom_counts(hb).cpu().numpy()
                t_e_pa.append(eh.detach().cpu().numpy() / cnts)
                t_f.append(fh.detach().cpu().numpy())

            anchor_graphs = [ref_ev.to_atomic_data(a) for a in anchor_a]
            anchor_e_pa: list[float] = []
            anchor_f_list: list[torch.Tensor] = []
            for start in range(0, len(anchor_a), 16):
                b_a = ref_ev.collate(anchor_a[start : start + 16])
                ea, fa = ref_ev.predict_energies_and_forces(b_a, create_graph=False, training=False)
                cnts = ref_ev.atom_counts(b_a).cpu().numpy()
                anchor_e_pa.extend((ea.detach().cpu().numpy() / cnts).tolist())
                off = 0
                for c in cnts:
                    anchor_f_list.append(fa[off : off + int(c)].detach().clone())
                    off += int(c)

            tr_batches = []
            for i in range(0, 8, 4):
                sub = train_frames[i : i + 4]
                tb = ref_ev.collate(sub)
                er = torch.tensor([a.get_potential_energy() for a in sub], device=device, dtype=torch.float32)
                fr = torch.tensor(np.concatenate([a.get_forces() for a in sub], axis=0), device=device, dtype=torch.float32)
                tr_batches.append((tb, er, fr))

            for method in ("zero_shot", "ft_adapter", "l2_tsp", "anchor_mse_mb", "acaf_afss"):
                out_file = out_dir / f"{task_name}_B8_S100_seed{seed}_{method}.json"
                if out_file.exists():
                    print(f"[skip] {out_file.name}")
                    continue

                if method == "zero_shot":
                    res = {
                        "backbone": "sevennet-0",
                        "task": task_name,
                        "split": tinfo["split"],
                        "seed": seed,
                        "method": method,
                        "status": "ok",
                        **zs_test,
                        "target_e_gain": 0.0,
                        "target_f_gain": 0.0,
                        "holdout_e_drift_mae_mev_atom": 0.0,
                        "holdout_f_drift_mae_mev_a": 0.0,
                        "wall_time_s": 0.0,
                        "peak_vram_mb": 0.0,
                        "refresh_count": 0,
                        "n_model_forwards": 0,
                        "n_model_backwards": 0,
                        "total_atom_evals": 0,
                        "competing_gpu_procs": 0,
                    }
                else:
                    try:
                        torch.manual_seed(seed)
                        base_bb.model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
                        handle = _select_sevenn_adapter_params(base_bb.model)
                        tracker = CostTracker(enabled=False)
                        ev = SevenNetBatchEvaluator(base_bb, cost_tracker=tracker)
                        probes = _build_sevenn_probes(anchor_a, ev, seed + 100) if method == "acaf_afss" else None
                        lr = 5e-4
                        if method == "acaf_afss":
                            opt = ACAFOptimizer(handle.params, handle.phi_0, lr=lr, config=ACAFConfig(gamma_tilde=200.0, mode="incremental", already_normalized=True))
                            pg_holder = opt.base_optimizer.param_groups
                        else:
                            opt_adam = torch.optim.AdamW(handle.params, lr=lr, weight_decay=0.0)
                            pg_holder = opt_adam.param_groups
                        rng_mb = np.random.default_rng(seed + 940)

                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)
                        gpu_s = query_gpu_competing_procs(device)
                        tracker.enabled = True
                        t0 = time.perf_counter()
                        jac_t = 0.0
                        n_builds = 0

                        for step in range(1, 101):
                            for pg in pg_holder:
                                pg["lr"] = (0.1 * lr) if step == 1 else lr
                            tb, er, fr = tr_batches[(step - 1) % len(tr_batches)]

                            def _task_loss() -> torch.Tensor:
                                ep, fp = ev.predict_energies_and_forces(tb, create_graph=True, training=True)
                                cnts = ev.atom_counts(tb).to(dtype=ep.dtype)
                                le = torch.mean(((ep + shift_pa * cnts - er) / cnts) ** 2)
                                lf = torch.mean((fp - fr) ** 2)
                                return le + 10.0 * lf

                            if method == "acaf_afss":
                                opt.zero_grad()
                                _task_loss().backward()
                                tracker.record_backward(1)
                                opt.step()
                                if step == 1:
                                    assert probes is not None
                                    jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32, cost_tracker=tracker)
                                    opt.set_jacobian(jac)
                                    jac_t += jac.build_time_s
                                    n_builds += 1
                            elif method == "anchor_mse_mb":
                                opt_adam.zero_grad()
                                loss_t = _task_loss()
                                mb_idx = rng_mb.choice(len(anchor_graphs), size=4, replace=False).tolist()
                                mb_b = base_bb.collate([anchor_graphs[i] for i in mb_idx], device=device)
                                mb_e = torch.tensor([anchor_e_pa[i] for i in mb_idx], device=device, dtype=torch.float32)
                                mb_f = torch.cat([anchor_f_list[i] for i in mb_idx], dim=0)
                                loss = loss_t + 0.05 * anchor_mse_minibatch_loss(ev, mb_b, mb_e, mb_f, force_weight=10.0)
                                loss.backward()
                                tracker.record_backward(1)
                                opt_adam.step()
                            else:
                                opt_adam.zero_grad()
                                loss = _task_loss()
                                if method == "l2_tsp":
                                    loss = loss + 1e-4 * l2_tsp_penalty(handle.params, handle.phi_0)
                                loss.backward()
                                tracker.record_backward(1)
                                opt_adam.step()

                        torch.cuda.synchronize(device)
                        wall_s = time.perf_counter() - t0
                        tracker.enabled = False
                        gpu_e = query_gpu_competing_procs(device)
                        vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                        tm = _eval_domain_sevenn(ev, te_frames, shift_pa)
                        hm = _eval_forgetting_sevenn(ev, h_batches, t_e_pa, t_f)
                        res = {
                            "backbone": "sevennet-0",
                            "task": task_name,
                            "split": tinfo["split"],
                            "seed": seed,
                            "method": method,
                            "status": "ok",
                            "trainable_params": int(handle.trainable_count),
                            "total_params": int(handle.total_params),
                            "zero_shot_e": zs_test["e_mae_mev_atom"],
                            "zero_shot_f": zs_test["f_mae_mev_a"],
                            **tm,
                            **hm,
                            "target_e_gain": zs_test["e_mae_mev_atom"] - tm["e_mae_mev_atom"],
                            "target_f_gain": zs_test["f_mae_mev_a"] - tm["f_mae_mev_a"],
                            "jac_build_time_s": jac_t,
                            "n_jac_builds": n_builds,
                            "refresh_count": max(0, n_builds - 1),
                            "wall_time_s": wall_s,
                            "peak_vram_mb": vram_mb,
                            **tracker.to_dict(),
                            "competing_gpu_procs": max(int(gpu_s["competing_gpu_procs"]), int(gpu_e["competing_gpu_procs"])),
                        }
                    except Exception as exc:
                        res = {
                            "backbone": "sevennet-0",
                            "task": task_name,
                            "seed": seed,
                            "method": method,
                            "status": "failed",
                            "error": str(exc),
                            "traceback": traceback.format_exc()[-1000:],
                        }
                tmp = out_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(res, indent=2))
                os.replace(tmp, out_file)
                print(
                    f"[sevennet {task_name:16s} s={seed} {method:14s}] status={res['status']} "
                    f"tE={res.get('e_mae_mev_atom', 0.0):.2f} tF={res.get('f_mae_mev_a', 0.0):.2f} | "
                    f"fgE={res.get('holdout_e_drift_mae_mev_atom', 0.0):.2f} fgF={res.get('holdout_f_drift_mae_mev_a', 0.0):.2f}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/phase2/sevennet")
    args = parser.parse_args()
    run_sevennet(args.manifest, args.tasks, args.seeds, args.out_dir)


if __name__ == "__main__":
    main()
