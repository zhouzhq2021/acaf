#!/usr/bin/env python3
"""Batch 2C Downstream Physics Reliability: NVE energy drift, NVT survival, and harmonic phonons."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", str(Path(tempfile.gettempdir()) / "triton_cache"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path(tempfile.gettempdir()) / "torchinductor_cache"))
if Path("/usr/bin/gcc").is_file():
    os.environ.setdefault("CC", "/usr/bin/gcc")
elif shutil.which("cc"):
    os.environ.setdefault("CC", shutil.which("cc"))

import numpy as np
import torch
import yaml
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from scipy.linalg import eigvalsh

try:
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    HAS_PHONOPY = True
except ImportError:
    HAS_PHONOPY = False

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from acaf.adapters import freeze_and_inject_lora, load_mace_model
from acaf.anchors import MACEBatchEvaluator
from acaf.data_utils import read_frames
from run_phase2 import _prepare_task_seed_context

ROOT = Path(__file__).resolve().parents[1]


class AdaptedMACECalculator(Calculator):
    """ASE Calculator wrapping an in-memory adapted MACE model + scalar shift."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, ev: MACEBatchEvaluator, shift_per_atom: float) -> None:
        super().__init__()
        self.ev = ev
        self.shift_per_atom = float(shift_per_atom)

    def calculate(self, atoms: Atoms | None = None, properties=("energy",), system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        assert atoms is not None
        batch = self.ev.collate([atoms])
        e_t, f_t = self.ev.predict_energies_and_forces(batch, create_graph=False, training=False)
        e_val = float(e_t.detach().cpu().item()) + self.shift_per_atom * len(atoms)
        f_val = f_t.detach().cpu().numpy().astype(np.float64)
        self.results = {"energy": e_val, "forces": f_val}


def _min_interatomic_dist(atoms: Atoms) -> float:
    dists = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dists, np.inf)
    return float(np.min(dists))


def _run_nve(
    atoms_init: Atoms,
    calc: Calculator,
    n_steps: int,
    dt_fs: float = 1.0,
    temp_k: float = 300.0,
    equil_steps: int = 0,
) -> dict:
    """NVE run; with ``equil_steps > 0`` the ``*_equil`` keys additionally describe the post-equilibration segment
    (fit from step ``equil_steps`` on), while the plain keys always cover the whole trajectory."""
    atoms = atoms_init.copy()
    atoms.calc = calc
    rng = np.random.default_rng(42)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp_k, rng=rng)
    e_tot_hist: list[float] = []
    dyn = VelocityVerlet(atoms, timestep=dt_fs * units.fs)

    def _record() -> None:
        etot = (atoms.get_potential_energy() + atoms.get_kinetic_energy()) / len(atoms)
        e_tot_hist.append(float(etot))

    dyn.attach(_record, interval=1)
    _record()
    try:
        dyn.run(n_steps)
        e_arr = np.asarray(e_tot_hist, dtype=np.float64)
        if not np.all(np.isfinite(e_arr)):
            raise FloatingPointError("Non-finite NVE energy")
        t_ps = np.arange(len(e_arr), dtype=np.float64) * (dt_fs / 1000.0)
        slope = float(np.polyfit(t_ps, e_arr, 1)[0]) if len(e_arr) > 2 else 0.0
        max_dev_mev = float(np.max(np.abs(e_arr - e_arr[0])) * 1000.0)
        res = {
            "nve_ok": True,
            "nve_steps": n_steps,
            "nve_drift_mev_atom_ps": abs(slope) * 1000.0,
            "nve_max_dev_mev_atom": max_dev_mev,
        }
        if equil_steps > 0:
            e_post, t_post = e_arr[equil_steps:], t_ps[equil_steps:]
            slope_post = float(np.polyfit(t_post, e_post, 1)[0]) if len(e_post) > 2 else 0.0
            res["nve_equil_steps"] = int(equil_steps)
            res["nve_equil_drift_mev_atom_ps"] = abs(slope_post) * 1000.0
            res["nve_equil_max_dev_mev_atom"] = float(np.max(np.abs(e_post - e_post[0])) * 1000.0)
        return res
    except Exception as exc:
        return {
            "nve_ok": False,
            "nve_steps": len(e_tot_hist),
            "nve_drift_mev_atom_ps": float("nan"),
            "nve_max_dev_mev_atom": float("nan"),
            "nve_error": str(exc),
        }


def _run_nvt(
    atoms_init: Atoms,
    calc: Calculator,
    n_steps: int,
    dt_fs: float = 1.0,
    temp_k: float = 300.0,
    min_dist_thresh: float = 0.7,
    equil_steps: int = 0,
) -> dict:
    """Langevin NVT run (no equilibration discard by default); with ``equil_steps > 0`` the ``*_equil`` keys give the
    mean and SD of the temperature over the post-equilibration steps."""
    atoms = atoms_init.copy()
    atoms.calc = calc
    rng = np.random.default_rng(42)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp_k, rng=rng)
    dyn = Langevin(atoms, timestep=dt_fs * units.fs, temperature_K=temp_k, friction=0.01 / units.fs, rng=rng)

    def _equil_keys(temps: list[float]) -> dict:
        if equil_steps <= 0:
            return {}
        post = np.asarray(temps[equil_steps:], dtype=np.float64)
        if len(post) == 0:
            return {"nvt_equil_steps": int(equil_steps), "nvt_equil_temp_mean_k": float("nan"), "nvt_equil_temp_std_k": float("nan")}
        return {"nvt_equil_steps": int(equil_steps), "nvt_equil_temp_mean_k": float(np.mean(post)), "nvt_equil_temp_std_k": float(np.std(post))}

    survived_steps = 0
    min_d = _min_interatomic_dist(atoms)
    temps: list[float] = []
    try:
        for s in range(1, n_steps + 1):
            dyn.run(1)
            e = float(atoms.get_potential_energy())
            f = np.asarray(atoms.get_forces(), dtype=np.float64)
            if not (math.isfinite(e) and np.all(np.isfinite(f))):
                raise FloatingPointError(f"Non-finite E/F at NVT step {s}")
            d = _min_interatomic_dist(atoms)
            min_d = min(min_d, d)
            if d < min_dist_thresh:
                raise RuntimeError(f"Atomic collapse min_dist={d:.3f}A < {min_dist_thresh}A at step {s}")
            temps.append(float(atoms.get_temperature()))
            survived_steps = s
        return {
            "nvt_survived": True,
            "nvt_survival_steps": survived_steps,
            "nvt_min_dist_a": float(min_d),
            "nvt_temp_mean_k": float(np.mean(temps)),
            **_equil_keys(temps),
        }
    except Exception as exc:
        return {
            "nvt_survived": False,
            "nvt_survival_steps": survived_steps,
            "nvt_min_dist_a": float(min_d),
            "nvt_temp_mean_k": float(np.mean(temps)) if temps else 0.0,
            "nvt_error": str(exc),
            **_equil_keys(temps),
        }


def _compute_phonon_freqs(atoms: Atoms, ev: MACEBatchEvaluator) -> np.ndarray:
    if HAS_PHONOPY:
        ph_atoms = PhonopyAtoms(
            symbols=atoms.get_chemical_symbols(),
            cell=atoms.cell.array,
            scaled_positions=atoms.get_scaled_positions(),
        )
        sc_mat = [[2, 0, 0], [0, 2, 0], [0, 0, 2]] if len(atoms) <= 16 else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        ph = Phonopy(ph_atoms, supercell_matrix=sc_mat, is_symmetry=False)
        ph.generate_displacements(distance=0.01)
        ase_scs = [
            Atoms(symbols=sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
            for sc in ph.supercells_with_displacements
        ]
        forces_list: list[np.ndarray] = []
        for i in range(0, len(ase_scs), 8):
            sub = ase_scs[i : i + 8]
            b = ev.collate(sub)
            _, f_cat = ev.predict_energies_and_forces(b, create_graph=False, training=False)
            ptr = b["ptr"]
            for j in range(len(sub)):
                forces_list.append(
                    f_cat[int(ptr[j].item()) : int(ptr[j + 1].item())].detach().cpu().numpy().astype(np.float64)
                )
        ph.forces = forces_list
        ph.produce_force_constants()
        ph.run_mesh([5, 5, 5])
        return np.asarray(ph.get_mesh_dict()["frequencies"], dtype=np.float64)

    # Exact batched supercell Gamma-point dynamical matrix fallback (for envs without phonopy)
    sc = atoms.repeat((2, 2, 2)) if len(atoms) <= 16 else atoms.copy()
    n_at = len(sc)
    delta = 0.01
    disp_frames: list[Atoms] = []
    pos0 = sc.get_positions()
    for i in range(n_at):
        for alpha in range(3):
            for sign in (1.0, -1.0):
                a_disp = sc.copy()
                p = pos0.copy()
                p[i, alpha] += sign * delta
                a_disp.set_positions(p)
                disp_frames.append(a_disp)

    forces_all: list[np.ndarray] = []
    bs = 8 if n_at >= 64 else 16
    for start in range(0, len(disp_frames), bs):
        sub = disp_frames[start : start + bs]
        b = ev.collate(sub)
        _, f_cat = ev.predict_energies_and_forces(b, create_graph=False, training=False)
        ptr = b["ptr"]
        for j in range(len(sub)):
            forces_all.append(
                f_cat[int(ptr[j].item()) : int(ptr[j + 1].item())].detach().cpu().numpy().astype(np.float64).reshape(-1)
            )

    hessian = np.zeros((3 * n_at, 3 * n_at), dtype=np.float64)
    for idx_mode in range(3 * n_at):
        f_plus = forces_all[2 * idx_mode]
        f_minus = forces_all[2 * idx_mode + 1]
        hessian[:, idx_mode] = -(f_plus - f_minus) / (2.0 * delta)
    hessian = 0.5 * (hessian + hessian.T)

    masses = np.repeat(sc.get_masses(), 3)
    inv_sqrt_m = 1.0 / np.sqrt(masses)
    dyn = (inv_sqrt_m[:, None] * hessian) * inv_sqrt_m[None, :]
    evals = eigvalsh(dyn)
    # 1 sqrt(eV / (A^2 * amu)) = 15.633302 THz
    freqs_thz = np.sign(evals) * np.sqrt(np.abs(evals)) * 15.633302
    return freqs_thz


def _evaluate_dft_phonon_displacements(
    ev: MACEBatchEvaluator,
    dft_phonopy_yaml_path: Path,
    save_path: Path | None = None,
) -> dict:
    """Evaluate predicted forces on Equitrain DFT phonopy displaced supercells."""
    data = yaml.safe_load(dft_phonopy_yaml_path.read_text())
    sc_data = data["supercell"]
    cell = np.asarray(sc_data["lattice"], dtype=np.float64)
    symbols = [str(p["symbol"]) for p in sc_data["points"]]
    scaled = np.asarray([p["coordinates"] for p in sc_data["points"]], dtype=np.float64)
    pos_base = scaled @ cell

    disp_frames: list[Atoms] = []
    dft_forces_list: list[np.ndarray] = []
    for disp in data["displacements"]:
        pos_d = pos_base.copy()
        pos_d[int(disp["atom"]) - 1] += np.asarray(disp["displacement"], dtype=np.float64)
        disp_frames.append(Atoms(symbols=symbols, positions=pos_d, cell=cell, pbc=True))
        dft_forces_list.append(np.asarray(disp["forces"], dtype=np.float64))

    bs = 1 if len(symbols) > 180 else 4
    pred_forces_list: list[np.ndarray] = []
    for start in range(0, len(disp_frames), bs):
        sub = disp_frames[start : start + bs]
        b = ev.collate(sub)
        _, f_cat = ev.predict_energies_and_forces(b, create_graph=False, training=False)
        ptr = b["ptr"]
        for j in range(len(sub)):
            pred_forces_list.append(
                f_cat[int(ptr[j].item()) : int(ptr[j + 1].item())].detach().cpu().numpy().astype(np.float64)
            )

    pred_arr = np.stack(pred_forces_list, axis=0)
    dft_arr = np.stack(dft_forces_list, axis=0)
    diff_mev = (pred_arr - dft_arr) * 1000.0
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_path,
            pred_forces=pred_arr,
            dft_forces=dft_arr,
            dft_phonopy_yaml=str(dft_phonopy_yaml_path),
        )

    return {
        "dft_phonon_n_displacements": int(len(disp_frames)),
        "dft_phonon_supercell_atoms": int(len(symbols)),
        "dft_phonon_force_mae_mev_a": float(np.mean(np.abs(diff_mev))),
        "dft_phonon_force_rmse_mev_a": float(np.sqrt(np.mean(diff_mev ** 2))),
        "dft_phonon_forces_file": str(save_path.resolve().relative_to(ROOT)) if save_path is not None else None,
    }


def run_physics_suite(
    *,
    manifest_path: Path,
    tasks_override: list[str] | None,
    budget: int,
    steps: int,
    seed: int,
    md_steps: int,
    out_dir: Path,
    device: str = "cuda",
) -> None:
    manifest = json.loads(manifest_path.read_text())
    backbone_path = ROOT / manifest["frozen_protocol"]["backbone_path"]
    mptrj_all = read_frames(ROOT / manifest["frozen_protocol"]["mptrj_path"], slice_str=":", drop_isolated=False)
    tasks = tasks_override if tasks_override else list(manifest["subsets"]["physics_subset"])

    raw_model, raw_calc = load_mace_model(backbone_path, device=device, dtype="float32", head="omat_pbe")
    raw_model.to("cpu")
    lora_model = copy.deepcopy(raw_model).to(device)
    torch.manual_seed(42)
    freeze_and_inject_lora(lora_model, rank=4, alpha=4.0)
    lora_model.to("cpu")

    method_specs = [
        {"budget": budget, "steps": steps, "method": "zero_shot", "kind": "zero_shot"},
        {"budget": budget, "steps": steps, "method": "lora", "kind": "lora", "lr": 5e-4},
        {"budget": budget, "steps": steps, "method": "equitrain_l2tsp", "kind": "equitrain_l2tsp", "lr": 1e-4, "l2_lambda": 1e-4},
        {"budget": budget, "steps": steps, "method": "anchor_mse_mb", "kind": "anchor_mse_mb", "lr": 5e-4, "m_anchor": 4, "mu": 0.05},
        {"budget": budget, "steps": steps, "method": "acaf_afss", "kind": "acaf_afss", "lr": 5e-4, "strategy": "f_structblock", "refresh_schedule": "warm_1build_lr01"},
    ]

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for task_name in tasks:
        task_info = manifest["tasks"][task_name]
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
        # Pick lowest-force test frame as equilibrium-like structure for MD + phonon
        eq_frame = min(ctx["test_frames"], key=lambda a: float(np.max(np.abs(a.get_forces()))))

        # Reference teacher phonons (frozen backbone)
        ref_model = copy.deepcopy(raw_model).to(device)
        ref_model.eval()
        ref_ev = MACEBatchEvaluator(ref_model, raw_calc)
        ref_freqs = _compute_phonon_freqs(eq_frame, ref_ev)
        del ref_model
        torch.cuda.empty_cache()

        for sp in method_specs:
            method = sp["method"]
            out_file = out_dir / f"{task_name}_B{budget}_seed{seed}_{method}_physics.json"
            if out_file.exists():
                try:
                    if json.loads(out_file.read_text()).get("status") == "ok":
                        print(f"[skip] {out_file.name}")
                        continue
                except Exception:
                    pass

            # Fine-tune and retain adapted model in memory for physics rollout
            # We import internal training cleanly via helper clone below
            res = _run_adapted_and_eval_physics(
                ctx=ctx,
                task_info=task_info,
                spec=sp,
                seed=seed,
                eq_frame=eq_frame,
                ref_freqs=ref_freqs,
                md_steps=md_steps,
                out_dir=out_dir,
                device=device,
            )
            tmp = out_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(res, indent=2))
            os.replace(tmp, out_file)
            print(
                f"[physics {task_name:18s} {method:16s}] nve_drift={res.get('nve_drift_mev_atom_ps', float('nan')):.2f} "
                f"nvt_ok={res.get('nvt_survived')} phonon_mae={res.get('phonon_freq_mae_thz', float('nan')):.4f} THz"
            )


def _run_adapted_and_eval_physics(
    *,
    ctx: dict,
    task_info: dict,
    spec: dict,
    seed: int,
    eq_frame: Atoms,
    ref_freqs: np.ndarray,
    md_steps: int,
    out_dir: Path,
    device: str,
) -> dict:
    from mace.tools.torch_geometric import Batch
    from acaf.adapters import LoRAHandle, flatten_params, freeze_for_equitrain_l2tsp
    from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
    from acaf.baselines import anchor_mse_minibatch_loss, l2_tsp_penalty
    from acaf.optimizer import ACAFConfig, ACAFOptimizer
    from run_afss_sprint import _train_loss_on_batch

    kind = spec["kind"]
    steps = int(spec["steps"])
    torch.manual_seed(seed)
    model = None
    try:
        if kind == "zero_shot":
            model = copy.deepcopy(ctx["raw_model"]).to(device)
            calc = ctx["raw_calc"]
            ev = MACEBatchEvaluator(model, calc)
        else:
            if kind == "equitrain_l2tsp":
                model = copy.deepcopy(ctx["raw_model"]).to(device)
                calc = ctx["raw_calc"]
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
            ev = MACEBatchEvaluator(model, calc)
            lr = float(spec["lr"])
            probes = None
            if kind == "acaf_afss":
                probes = AFSSProbes.from_mace_frames(
                    ctx["anchor_a"],
                    ev,
                    AFSSConfig(strategy="f_structblock", k_energy=8, k_force=128, alpha_f=1.0, fd_step=1e-3, n_blocks=8, chunk_size=16, seed=seed + 100),
                )
                opt = ACAFOptimizer(handle.params, handle.phi_0, lr=lr, config=ACAFConfig(gamma_tilde=200.0, mode="incremental", already_normalized=True))
                pg_holder = opt.base_optimizer.param_groups
            else:
                opt_adam = torch.optim.AdamW(handle.params, lr=lr, weight_decay=0.0)
                pg_holder = opt_adam.param_groups
            rng_mb = np.random.default_rng(seed + 940)

            for step in range(1, steps + 1):
                cur_lr = (0.1 * lr) if step == 1 else lr
                for pg in pg_holder:
                    pg["lr"] = cur_lr
                tb, er, fr = ctx["train_batches"][(step - 1) % len(ctx["train_batches"])]
                if kind == "acaf_afss":
                    opt.zero_grad()
                    _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0).backward()
                    opt.step()
                    if step == 1:
                        assert probes is not None
                        opt.set_jacobian(compute_afss_jacobian(probes, handle.params, out_dtype=torch.float32))
                elif kind == "anchor_mse_mb":
                    opt_adam.zero_grad()
                    loss_t = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
                    mb_idx = rng_mb.choice(len(ctx["anchor_graphs"]), size=4, replace=False).tolist()
                    mb_batch = Batch.from_data_list([ctx["anchor_graphs"][i] for i in mb_idx]).to(device).to_dict()
                    mb_batch["positions"] = mb_batch["positions"].to(torch.float32)
                    t_e = torch.tensor([ctx["anchor_e_flat"][i] for i in mb_idx], device=device, dtype=torch.float32)
                    t_f = torch.cat([ctx["anchor_f_per_frame"][i] for i in mb_idx], dim=0)
                    loss_d = float(spec["mu"]) * anchor_mse_minibatch_loss(ev, mb_batch, t_e, t_f, force_weight=10.0)
                    (loss_t + loss_d).backward()
                    opt_adam.step()
                else:
                    opt_adam.zero_grad()
                    loss = _train_loss_on_batch(ev, tb, er, fr, ctx["shift_per_atom"], force_weight=10.0)
                    if kind == "equitrain_l2tsp":
                        loss = loss + float(spec["l2_lambda"]) * l2_tsp_penalty(handle.params, handle.phi_0)
                    loss.backward()
                    opt_adam.step()

        ase_calc = AdaptedMACECalculator(ev, ctx["shift_per_atom"])
        nve_res = _run_nve(eq_frame, ase_calc, md_steps)
        nvt_res = _run_nvt(eq_frame, ase_calc, md_steps)
        freqs = _compute_phonon_freqs(eq_frame, ev)
        phonon_mae = float(np.mean(np.abs(freqs - ref_freqs)))
        imag_frac = float(np.mean(freqs < -0.1))

        dft_ph_res: dict = {}
        dft_yaml_rel = task_info.get("dft_phonopy_yaml")
        if dft_yaml_rel:
            dft_yaml_path = ROOT / dft_yaml_rel
            if dft_yaml_path.exists():
                save_npz = out_dir / "phonon_forces" / f"{task_info['name']}_B{int(spec['budget'])}_seed{seed}_{spec['method']}.npz"
                dft_ph_res = _evaluate_dft_phonon_displacements(ev, dft_yaml_path, save_path=save_npz)

        return {
            "task": task_info["name"],
            "split": task_info["split"],
            "method": spec["method"],
            "seed": seed,
            "md_steps": md_steps,
            "status": "ok",
            **nve_res,
            **nvt_res,
            "phonon_freq_mae_thz": phonon_mae,
            "phonon_imag_frac": imag_frac,
            "phonon_ref": "frozen_teacher_zero_shot",
            **dft_ph_res,
        }
    except Exception as exc:
        return {
            "task": task_info["name"],
            "split": task_info["split"],
            "method": spec["method"],
            "seed": seed,
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc()[-1000:],
        }
    finally:
        if model is not None:
            del model
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--md-steps", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/phase2/physics")
    args = parser.parse_args()

    run_physics_suite(
        manifest_path=args.manifest,
        tasks_override=args.tasks,
        budget=args.budget,
        steps=args.steps,
        seed=args.seed,
        md_steps=args.md_steps,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
