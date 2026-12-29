"""Anchor dataset management, teacher caching, and energy/FD-force functional probes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np
import torch
from ase import Atoms
from ase.io import read

from .telemetry import CostTracker


@dataclass
class ProbeConfig:
    """Configuration for random functional anchor probes."""

    k_energy: int = 8
    k_force: int = 8
    fd_step: float = 2e-3
    mode: Literal["energy_only", "force_only", "energy_force"] = "energy_force"
    seed: int = 42
    energy_scale: float | None = None
    force_scale: float | None = None
    per_atom_rms_disp: bool = True

    def active_counts(self) -> tuple[int, int]:
        if self.mode == "energy_only":
            return self.k_energy, 0
        if self.mode == "force_only":
            return 0, self.k_force
        if self.mode == "energy_force":
            return self.k_energy, self.k_force
        raise ValueError(f"Unknown probe mode {self.mode!r}")


class MACEBatchEvaluator:
    """Fast batched MACE evaluator with fixed neighbor graphs for FD perturbations."""

    def __init__(
        self,
        model: torch.nn.Module,
        calc,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.model = model
        self.calc = calc
        self.device = torch.device(calc.device)
        self.dtype = next(model.parameters()).dtype
        self.cost_tracker = cost_tracker

    def to_atomic_data(self, atoms: Atoms):
        """Convert an ASE Atoms frame into an unpadded MACE AtomicData graph."""
        from mace import data as mace_data
        from mace.tools import torch_tools

        self.calc.arrays_keys.update({self.calc.charges_key: "charges"})
        keyspec = mace_data.KeySpecification(
            info_keys=self.calc.info_keys,
            arrays_keys=self.calc.arrays_keys,
        )
        with torch_tools.default_dtype(self.calc.default_dtype):
            config = mace_data.config_from_atoms(
                atoms,
                key_specification=keyspec,
                head_name=self.calc.head,
            )
            return mace_data.AtomicData.from_config(
                config,
                z_table=self.calc.z_table,
                cutoff=self.calc.r_max,
                heads=self.calc.available_heads,
            )

    def collate(self, frames: Sequence[Atoms]) -> dict[str, torch.Tensor]:
        """Batch a sequence of ASE Atoms into one MACE dict on the model device."""
        from mace.tools.torch_geometric import Batch

        data_list = [self.to_atomic_data(a) for a in frames]
        batch = Batch.from_data_list(data_list).to(self.device).to_dict()
        batch["positions"] = batch["positions"].to(self.dtype)
        return batch

    def atom_counts(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Number of atoms per frame in a collated batch."""
        return batch["ptr"][1:] - batch["ptr"][:-1]

    def predict_energies(
        self,
        batch: dict[str, torch.Tensor],
        pos_offset: torch.Tensor | None = None,
        training: bool = False,
    ) -> torch.Tensor:
        """Evaluate per-frame total energies using the batch's fixed neighbor graph."""
        run_batch = dict(batch)
        if pos_offset is not None:
            run_batch["positions"] = batch["positions"] + pos_offset.to(
                device=batch["positions"].device,
                dtype=batch["positions"].dtype,
            )
        out = self.model(
            run_batch,
            training=training,
            compute_force=False,
            compute_stress=False,
        )
        if self.cost_tracker is not None and self.cost_tracker.enabled:
            self.cost_tracker.record_forward(int(run_batch["positions"].shape[0]))
        return out["energy"].reshape(-1)

    def predict_energies_and_forces(
        self,
        batch: dict[str, torch.Tensor],
        create_graph: bool = False,
        training: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate per-frame energies and concatenated atomic forces F = -dE/dR."""
        run_batch = dict(batch)
        positions = batch["positions"].detach().clone().requires_grad_(True)
        run_batch["positions"] = positions
        out = self.model(
            run_batch,
            training=training,
            compute_force=False,
            compute_stress=False,
        )
        energies = out["energy"].reshape(-1)
        grad = torch.autograd.grad(
            energies.sum(),
            positions,
            create_graph=create_graph,
            retain_graph=create_graph,
            allow_unused=False,
        )[0]
        if self.cost_tracker is not None and self.cost_tracker.enabled:
            self.cost_tracker.record_forward(int(positions.shape[0]))
            self.cost_tracker.record_force_autograd(1)
        return energies, -grad


def select_anchors(
    source_path: str | Path,
    target_val_frames: Sequence[Atoms] | None = None,
    n_source: int = 32,
    n_target: int = 32,
    seed: int = 42,
    excluded_train_frames: Sequence[Atoms] | None = None,
) -> tuple[list[Atoms], list[Atoms]]:
    """Select stratified source anchors (Anchor Set A) and non-overlapping target anchors (Set B)."""
    rng = np.random.default_rng(seed)
    source_all = list(read(str(source_path), index=":"))
    if n_source > len(source_all):
        raise ValueError(f"Requested {n_source} source anchors, only {len(source_all)} available")
    src_idx = sorted(rng.choice(len(source_all), size=n_source, replace=False).tolist())
    anchor_a = [source_all[i] for i in src_idx]

    anchor_b: list[Atoms] = []
    if target_val_frames is not None and n_target > 0:
        excluded_sigs = set()
        if excluded_train_frames:
            for a in excluded_train_frames:
                excluded_sigs.add((tuple(a.get_atomic_numbers().tolist()), np.round(a.positions, 5).tobytes()))
        candidates = [
            a for a in target_val_frames
            if (tuple(a.get_atomic_numbers().tolist()), np.round(a.positions, 5).tobytes()) not in excluded_sigs
        ]
        if n_target > len(candidates):
            raise ValueError(f"Requested {n_target} target anchors, only {len(candidates)} non-overlapping frames")
        tgt_idx = sorted(rng.choice(len(candidates), size=n_target, replace=False).tolist())
        anchor_b = [candidates[i] for i in tgt_idx]

    return anchor_a, anchor_b


class AnchorProbes:
    """Low-rank random functional projections over anchor energies and FD forces.

    ``energy_batch_fn(batch, pos_offset)`` must return per-frame total energies
    of shape ``(n_frames_in_batch,)`` given an optional atomic position offset
    tensor matching the batch's concatenated coordinates.
    """

    def __init__(
        self,
        batches: Sequence[object],
        atom_counts_per_batch: Sequence[torch.Tensor],
        energy_batch_fn: Callable[[object, torch.Tensor | None], torch.Tensor],
        config: ProbeConfig,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        exact_force_batch_fn: Callable[[object], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        if not batches:
            raise ValueError("AnchorProbes requires at least one anchor batch")
        self.batches = list(batches)
        self.atom_counts_per_batch = [c.to(device=device, dtype=dtype) for c in atom_counts_per_batch]
        self.energy_batch_fn = energy_batch_fn
        self.exact_force_batch_fn = exact_force_batch_fn
        self.config = config
        self.device = torch.device(device)
        self.dtype = dtype

        self.n_anchors = int(sum(int(c.numel()) for c in self.atom_counts_per_batch))
        self.k_energy, self.k_force = config.active_counts()
        self.k_total = self.k_energy + self.k_force

        gen = torch.Generator(device="cpu").manual_seed(config.seed)
        self.u_dirs: list[torch.Tensor] = []
        for counts in self.atom_counts_per_batch:
            n_total_atoms = int(counts.sum().item())
            raw = torch.randn((n_total_atoms, 3), generator=gen, dtype=dtype)
            # Normalize per frame to per-atom RMS = 1 so every atom moves ~ h regardless of N_m.
            if config.per_atom_rms_disp:
                offset = 0
                normed_parts = []
                for n_at in counts.tolist():
                    n_int = int(n_at)
                    slc = raw[offset : offset + n_int]
                    rms = torch.sqrt(torch.mean(slc.pow(2).sum(dim=-1)).clamp_min(1e-12))
                    normed_parts.append(slc / rms)
                    offset += n_int
                u_batch = torch.cat(normed_parts, dim=0)
            else:
                offset = 0
                normed_parts = []
                for n_at in counts.tolist():
                    n_int = int(n_at)
                    slc = raw[offset : offset + n_int]
                    normed_parts.append(slc / slc.norm().clamp_min(1e-12))
                    offset += n_int
                u_batch = torch.cat(normed_parts, dim=0)
            self.u_dirs.append(u_batch.to(device=self.device, dtype=self.dtype))

        self.s_energy = self._make_projection(self.k_energy, self.n_anchors, gen).to(
            device=self.device, dtype=self.dtype
        )
        self.s_force = self._make_projection(self.k_force, self.n_anchors, gen).to(
            device=self.device, dtype=self.dtype
        )

        # Calibrate frozen teacher probes and unprojected reference outputs.
        with torch.no_grad():
            raw_e, raw_f = self._raw_anchor_vectors(need_energy=True, need_force=(self.k_force > 0))
            self.teacher_e_per_atom = raw_e.detach().clone()
            self.energy_scale = float(
                config.energy_scale
                if config.energy_scale is not None
                else max(float(raw_e.std(unbiased=False).item()), 1e-2)
            )
            if raw_f is not None:
                self.teacher_fd_forces = raw_f.detach().clone()
                self.force_scale = float(
                    config.force_scale
                    if config.force_scale is not None
                    else max(float(torch.sqrt(torch.mean(raw_f.pow(2))).item()), 1e-2)
                )
            else:
                self.teacher_fd_forces = None
                self.force_scale = float(config.force_scale or 1.0)

            self.z_0 = self.evaluate_probes().detach().clone()

        self.teacher_exact_forces: list[torch.Tensor] | None = None
        if exact_force_batch_fn is not None:
            exact_f: list[torch.Tensor] = []
            for batch in self.batches:
                _, f_b = exact_force_batch_fn(batch)
                exact_f.append(f_b.detach().clone())
            self.teacher_exact_forces = exact_f

    @staticmethod
    def _make_projection(k: int, m: int, gen: torch.Generator) -> torch.Tensor:
        if k == 0:
            return torch.empty((0, m), dtype=torch.float32)
        mat = torch.randn((k, m), generator=gen, dtype=torch.float64)
        mat = mat / mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return mat.to(torch.float32)

    def _raw_anchor_vectors(
        self,
        need_energy: bool,
        need_force: bool,
        batch_indices: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        indices = list(range(len(self.batches))) if batch_indices is None else list(batch_indices)
        e_parts: list[torch.Tensor] = []
        f_parts: list[torch.Tensor] = []
        h = float(self.config.fd_step)

        for idx in indices:
            batch = self.batches[idx]
            counts = self.atom_counts_per_batch[idx]
            if need_energy:
                e_tot = self.energy_batch_fn(batch, None).reshape(-1)
                e_parts.append(e_tot / counts)
            if need_force:
                u = self.u_dirs[idx]
                e_plus = self.energy_batch_fn(batch, h * u).reshape(-1)
                e_minus = self.energy_batch_fn(batch, -h * u).reshape(-1)
                denom = (2.0 * h * torch.sqrt(counts)) if self.config.per_atom_rms_disp else (2.0 * h)
                f_parts.append(-(e_plus - e_minus) / denom)

        e_vec = torch.cat(e_parts, dim=0) if need_energy else None
        f_vec = torch.cat(f_parts, dim=0) if need_force else None
        return e_vec, f_vec

    def evaluate_probes(self) -> torch.Tensor:
        """Evaluate all k active functional probes z_A(phi) of shape (k,)."""
        raw_e, raw_f = self._raw_anchor_vectors(
            need_energy=(self.k_energy > 0),
            need_force=(self.k_force > 0),
        )
        parts: list[torch.Tensor] = []
        if raw_e is not None:
            parts.append((self.s_energy @ raw_e) / self.energy_scale)
        if raw_f is not None:
            parts.append((self.s_force @ raw_f) / self.force_scale)
        return torch.cat(parts, dim=0)

    def evaluate_probe_parts_for_batch(
        self,
        batch_idx: int,
        *,
        need_energy: bool,
        need_force: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Evaluate batch contribution to all energy (k_E,) and/or force (k_F,) probes in one forward."""
        start = sum(int(self.atom_counts_per_batch[i].numel()) for i in range(batch_idx))
        n_b = int(self.atom_counts_per_batch[batch_idx].numel())
        stop = start + n_b
        e_vec, f_vec = self._raw_anchor_vectors(
            need_energy=need_energy and (self.k_energy > 0),
            need_force=need_force and (self.k_force > 0),
            batch_indices=[batch_idx],
        )
        z_e = ((self.s_energy[:, start:stop] @ e_vec) / self.energy_scale) if e_vec is not None else None
        z_f = ((self.s_force[:, start:stop] @ f_vec) / self.force_scale) if f_vec is not None else None
        return z_e, z_f

    def evaluate_probe_for_batch(self, probe_idx: int, batch_idx: int) -> torch.Tensor:
        """Evaluate the contribution of a single batch to probe ``probe_idx`` (for chunked autograd)."""
        start = sum(int(self.atom_counts_per_batch[i].numel()) for i in range(batch_idx))
        n_b = int(self.atom_counts_per_batch[batch_idx].numel())
        stop = start + n_b

        if probe_idx < self.k_energy:
            e_vec, _ = self._raw_anchor_vectors(need_energy=True, need_force=False, batch_indices=[batch_idx])
            assert e_vec is not None
            weights = self.s_energy[probe_idx, start:stop]
            return (weights * e_vec).sum() / self.energy_scale

        f_idx = probe_idx - self.k_energy
        _, f_vec = self._raw_anchor_vectors(need_energy=False, need_force=True, batch_indices=[batch_idx])
        assert f_vec is not None
        weights = self.s_force[f_idx, start:stop]
        return (weights * f_vec).sum() / self.force_scale

    def evaluate_unprojected_drift(self) -> dict[str, float]:
        """Measure unprojected anchor energy and exact/FD force drift vs frozen teacher."""
        with torch.no_grad():
            e_now, f_now = self._raw_anchor_vectors(need_energy=True, need_force=(self.teacher_fd_forces is not None))
            assert e_now is not None
            e_diff_mev = (e_now - self.teacher_e_per_atom).abs() * 1000.0
            metrics: dict[str, float] = {
                "anchor_e_drift_mae_mev_atom": float(e_diff_mev.mean().item()),
                "anchor_e_drift_rmse_mev_atom": float(torch.sqrt((e_diff_mev.pow(2)).mean()).item()),
            }
            if f_now is not None and self.teacher_fd_forces is not None:
                fd_diff = (f_now - self.teacher_fd_forces).abs() * 1000.0
                metrics["anchor_fd_f_drift_mae_mev_a"] = float(fd_diff.mean().item())

        if self.exact_force_batch_fn is not None and self.teacher_exact_forces is not None:
            f_diffs: list[torch.Tensor] = []
            for batch, f0 in zip(self.batches, self.teacher_exact_forces):
                _, f_cur = self.exact_force_batch_fn(batch)
                f_diffs.append((f_cur.detach() - f0).abs().reshape(-1) * 1000.0)
            all_f = torch.cat(f_diffs)
            metrics["anchor_f_drift_mae_mev_a"] = float(all_f.mean().item())
            metrics["anchor_f_drift_rmse_mev_a"] = float(torch.sqrt(all_f.pow(2).mean()).item())

        return metrics
