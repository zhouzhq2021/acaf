"""Adaptive Force-Space Sketching (AFSS) probes, reuse-baseline FD Jacobian, and Gram normalization."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import torch
import torch.nn as nn
from ase import Atoms

from .anchors import MACEBatchEvaluator
from .jacobian import JacobianResult
from .telemetry import CostTracker

AFSSStrategy = Literal["f_random", "f_structblock", "f_species", "f_aligned"]


@dataclass
class AFSSConfig:
    """Configuration for Phase 1.5 Adaptive Force-Space Sketching."""

    strategy: AFSSStrategy = "f_structblock"
    k_energy: int = 8
    k_force: int = 32
    alpha_f: float = 1.0
    fd_step: float = 1e-3
    n_blocks: int = 8
    chunk_size: int = 16
    seed: int = 42
    eps: float = 1e-12


@dataclass
class ForceProbeSpec:
    """Specification of one directional finite-difference force probe."""

    active_indices: list[int]
    weights: torch.Tensor
    u_per_frame: dict[int, torch.Tensor]
    denom_per_frame: dict[int, float]
    shared_aligned: bool = False
    single_struct_group: int | None = None


class AFSSProbes:
    """Anchor probes with reuse-baseline forward differences and 4 force-sketching strategies."""

    def __init__(
        self,
        *,
        n_anchors: int,
        atom_counts: Sequence[int],
        atomic_numbers_list: Sequence[Sequence[int]],
        eval_energy_subset_fn: Callable[[Sequence[int], Sequence[torch.Tensor] | None], torch.Tensor],
        eval_exact_forces_subset_fn: Callable[[Sequence[int]], tuple[torch.Tensor, list[torch.Tensor]]],
        config: AFSSConfig,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if n_anchors <= 0:
            raise ValueError("AFSSProbes requires at least one anchor frame")
        self.n_anchors = int(n_anchors)
        self.atom_counts = [int(c) for c in atom_counts]
        self.atomic_numbers_list = [[int(z) for z in zs] for zs in atomic_numbers_list]
        self.eval_energy_subset_fn = eval_energy_subset_fn
        self.eval_exact_forces_subset_fn = eval_exact_forces_subset_fn
        self.config = config
        self.device = torch.device(device)
        self.dtype = dtype

        self.k_energy = int(config.k_energy)
        self.k_force = int(config.k_force)
        self.k_total = self.k_energy + self.k_force

        # Compute frozen teacher per-atom energies and exact forces once.
        teacher_e_list: list[torch.Tensor] = []
        teacher_f_list: list[torch.Tensor] = []
        for start in range(0, self.n_anchors, config.chunk_size):
            idx = list(range(start, min(start + config.chunk_size, self.n_anchors)))
            e_sub, f_sub = self.eval_exact_forces_subset_fn(idx)
            counts_t = torch.tensor(
                [self.atom_counts[m] for m in idx], device=e_sub.device, dtype=e_sub.dtype
            )
            teacher_e_list.append((e_sub.detach() / counts_t).to(device=self.device, dtype=self.dtype))
            for f_m in f_sub:
                teacher_f_list.append(f_m.detach().to(device=self.device, dtype=self.dtype))

        self.teacher_e_per_atom = torch.cat(teacher_e_list, dim=0)
        self.teacher_exact_forces = teacher_f_list

        gen = torch.Generator(device="cpu").manual_seed(config.seed)
        self.s_energy = self._make_unit_rows(self.k_energy, self.n_anchors, gen).to(
            device=self.device, dtype=self.dtype
        )
        self.aligned_u: dict[int, torch.Tensor] | None = None
        self.force_specs = self._build_force_specs(gen)

        # Gram scales updated by compute_afss_jacobian (used for normalized residual checks).
        self.gram_scale_e: float = 1.0
        self.gram_scale_f: float = 1.0
        self.force_block_split: int | None = None
        self.gram_scale_f_res: float = 1.0
        self.gram_scale_f_rand: float = 1.0

        with torch.no_grad():
            z_e0, z_f0 = self.evaluate_raw_probes()
            self.z_e0 = z_e0.detach().clone()
            self.z_f0 = z_f0.detach().clone()
            self.teacher_e_scale = max(float(self.teacher_e_per_atom.std(unbiased=False).item()), 1e-2)
            all_f_rms = float(
                torch.sqrt(
                    torch.mean(torch.cat([f.pow(2).reshape(-1) for f in self.teacher_exact_forces]))
                ).item()
            )
            self.teacher_f_scale = max(all_f_rms, 1e-2)

    @classmethod
    def from_mace_frames(
        cls,
        frames: Sequence[Atoms],
        ev: MACEBatchEvaluator,
        config: AFSSConfig,
    ) -> "AFSSProbes":
        """Construct AFSSProbes backed by cached MACE AtomicData graphs with fixed neighbor lists."""
        graphs = [ev.to_atomic_data(a) for a in frames]
        from mace.tools.torch_geometric import Batch

        batch_cache: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}

        def _get_batch(indices: Sequence[int]) -> dict[str, torch.Tensor]:
            key = tuple(indices)
            cached = batch_cache.get(key)
            if cached is not None:
                return cached
            b = Batch.from_data_list([graphs[i] for i in indices]).to(ev.device).to_dict()
            b["positions"] = b["positions"].to(ev.dtype)
            # Cache contiguous ranges and full-set chunks to keep memory small and speed high.
            if len(batch_cache) < 256:
                batch_cache[key] = b
            return b

        def _eval_energy(indices: Sequence[int], offsets: Sequence[torch.Tensor] | None) -> torch.Tensor:
            batch = _get_batch(indices)
            pos_off = None if offsets is None else torch.cat(list(offsets), dim=0)
            return ev.predict_energies(batch, pos_offset=pos_off, training=False)

        def _eval_forces(indices: Sequence[int]) -> tuple[torch.Tensor, list[torch.Tensor]]:
            batch = _get_batch(indices)
            e_sub, f_cat = ev.predict_energies_and_forces(batch, create_graph=False, training=False)
            ptr = batch["ptr"]
            f_list = [
                f_cat[int(ptr[i].item()) : int(ptr[i + 1].item())]
                for i in range(len(indices))
            ]
            return e_sub, f_list

        return cls(
            n_anchors=len(frames),
            atom_counts=[len(a) for a in frames],
            atomic_numbers_list=[a.get_atomic_numbers().tolist() for a in frames],
            eval_energy_subset_fn=_eval_energy,
            eval_exact_forces_subset_fn=_eval_forces,
            config=config,
            device=ev.device,
            dtype=ev.dtype,
        )

    @staticmethod
    def _make_unit_rows(k: int, m: int, gen: torch.Generator) -> torch.Tensor:
        if k == 0:
            return torch.empty((0, m), dtype=torch.float32)
        mat = torch.randn((k, m), generator=gen, dtype=torch.float64)
        mat = mat / mat.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return mat.to(torch.float32)

    @staticmethod
    def _normalize_rms(tensor: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            rms = torch.sqrt(torch.mean(tensor.pow(2).sum(dim=-1)).clamp_min(1e-12))
            return tensor / rms
        masked = tensor[mask]
        if masked.numel() == 0:
            return torch.zeros_like(tensor)
        rms = torch.sqrt(torch.mean(masked.pow(2).sum(dim=-1)).clamp_min(1e-12))
        out = torch.zeros_like(tensor)
        out[mask] = masked / rms
        return out

    def _build_force_specs(self, gen: torch.Generator) -> list[ForceProbeSpec]:
        k_f = self.k_force
        if k_f == 0:
            return []
        strategy = self.config.strategy
        specs: list[ForceProbeSpec] = []

        if strategy == "f_random":
            w_mat = self._make_unit_rows(k_f, self.n_anchors, gen)
            all_idx = list(range(self.n_anchors))
            for j in range(k_f):
                u_map: dict[int, torch.Tensor] = {}
                denom_map: dict[int, float] = {}
                for m in all_idx:
                    raw = torch.randn((self.atom_counts[m], 3), generator=gen, dtype=self.dtype)
                    u_map[m] = self._normalize_rms(raw).to(self.device)
                    denom_map[m] = float(self.atom_counts[m] ** 0.5)
                specs.append(
                    ForceProbeSpec(
                        active_indices=all_idx,
                        weights=w_mat[j].to(device=self.device, dtype=self.dtype),
                        u_per_frame=u_map,
                        denom_per_frame=denom_map,
                        shared_aligned=False,
                    )
                )
            return specs

        if strategy == "f_structblock":
            g = min(self.config.n_blocks, self.n_anchors)
            blocks = [list(range(i, self.n_anchors, g)) for i in range(g)]
            # Contiguous blocks preserve stratified layout cleanly when ordered.
            block_size = self.n_anchors // g
            rem = self.n_anchors % g
            blocks = []
            cur = 0
            for b in range(g):
                sz = block_size + (1 if b < rem else 0)
                blocks.append(list(range(cur, cur + sz)))
                cur += sz
            for j in range(k_f):
                b_idx = j % g
                act = blocks[b_idx]
                w = self._make_unit_rows(1, len(act), gen).squeeze(0)
                u_map = {}
                denom_map = {}
                for m in act:
                    raw = torch.randn((self.atom_counts[m], 3), generator=gen, dtype=self.dtype)
                    u_map[m] = self._normalize_rms(raw).to(self.device)
                    denom_map[m] = float(self.atom_counts[m] ** 0.5)
                specs.append(
                    ForceProbeSpec(
                        active_indices=act,
                        weights=w.to(device=self.device, dtype=self.dtype),
                        u_per_frame=u_map,
                        denom_per_frame=denom_map,
                        shared_aligned=False,
                    )
                )
            return specs

        if strategy == "f_species":
            counts_by_z: dict[int, int] = {}
            frames_by_z: dict[int, list[int]] = {}
            for m, zs in enumerate(self.atomic_numbers_list):
                seen = set(zs)
                for z in seen:
                    counts_by_z[z] = counts_by_z.get(z, 0) + 1
                    frames_by_z.setdefault(z, []).append(m)
            species_order = sorted(counts_by_z.keys(), key=lambda z: (-counts_by_z[z], z))
            for j in range(k_f):
                z_target = species_order[j % len(species_order)]
                act = frames_by_z[z_target]
                w = self._make_unit_rows(1, len(act), gen).squeeze(0)
                u_map = {}
                denom_map = {}
                for m in act:
                    zs_t = torch.tensor(self.atomic_numbers_list[m], dtype=torch.long)
                    mask = zs_t == z_target
                    raw = torch.randn((self.atom_counts[m], 3), generator=gen, dtype=self.dtype)
                    u_map[m] = self._normalize_rms(raw, mask=mask).to(self.device)
                    denom_map[m] = float(int(mask.sum().item()) ** 0.5)
                specs.append(
                    ForceProbeSpec(
                        active_indices=act,
                        weights=w.to(device=self.device, dtype=self.dtype),
                        u_per_frame=u_map,
                        denom_per_frame=denom_map,
                        shared_aligned=False,
                    )
                )
            return specs

        if strategy == "f_aligned":
            all_idx = list(range(self.n_anchors))
            f0_hat: dict[int, torch.Tensor] = {}
            for m in all_idx:
                f_m = self.teacher_exact_forces[m]
                rms = float(torch.sqrt(torch.mean(f_m.pow(2).sum(dim=-1))).item())
                if rms < 1e-8:
                    raw = torch.randn((self.atom_counts[m], 3), generator=gen, dtype=self.dtype).to(self.device)
                    f0_hat[m] = self._normalize_rms(raw)
                else:
                    f0_hat[m] = f_m / rms
            self.aligned_u = f0_hat

            n_aligned = k_f // 2
            w_mat = self._make_unit_rows(k_f, self.n_anchors, gen)
            for j in range(k_f):
                denom_map = {m: float(self.atom_counts[m] ** 0.5) for m in all_idx}
                if j < n_aligned:
                    specs.append(
                        ForceProbeSpec(
                            active_indices=all_idx,
                            weights=w_mat[j].to(device=self.device, dtype=self.dtype),
                            u_per_frame=f0_hat,
                            denom_per_frame=denom_map,
                            shared_aligned=True,
                        )
                    )
                else:
                    u_orth: dict[int, torch.Tensor] = {}
                    for m in all_idx:
                        v = torch.randn((self.atom_counts[m], 3), generator=gen, dtype=self.dtype).to(self.device)
                        f_hat = f0_hat[m]
                        proj = (v * f_hat).sum() / f_hat.pow(2).sum().clamp_min(1e-12)
                        v_perp = v - proj * f_hat
                        u_orth[m] = self._normalize_rms(v_perp)
                    specs.append(
                        ForceProbeSpec(
                            active_indices=all_idx,
                            weights=w_mat[j].to(device=self.device, dtype=self.dtype),
                            u_per_frame=u_orth,
                            denom_per_frame=denom_map,
                            shared_aligned=False,
                        )
                    )
            return specs

        raise ValueError(f"Unknown AFSS strategy {strategy!r}")

    def _eval_baseline_energies_all(self) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for start in range(0, self.n_anchors, self.config.chunk_size):
            idx = list(range(start, min(start + self.config.chunk_size, self.n_anchors)))
            parts.append(self.eval_energy_subset_fn(idx, None).reshape(-1))
        return torch.cat(parts, dim=0)

    def evaluate_raw_probes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate raw (unnormalized by Gram) z_E (k_E,) and single-sided FD z_F (k_F,)."""
        e_base_all = self._eval_baseline_energies_all()
        counts_t = torch.tensor(self.atom_counts, device=self.device, dtype=self.dtype)
        e_per_atom = e_base_all / counts_t
        z_e = (self.s_energy @ e_per_atom) if self.k_energy > 0 else torch.empty(0, device=self.device, dtype=self.dtype)

        if self.k_force == 0:
            return z_e, torch.empty(0, device=self.device, dtype=self.dtype)

        h = float(self.config.fd_step)
        z_f_list: list[torch.Tensor] = []
        shared_f_vec: torch.Tensor | None = None

        for spec in self.force_specs:
            if spec.shared_aligned:
                if shared_f_vec is None:
                    e_pert_parts: list[torch.Tensor] = []
                    assert self.aligned_u is not None
                    for start in range(0, self.n_anchors, self.config.chunk_size):
                        idx = list(range(start, min(start + self.config.chunk_size, self.n_anchors)))
                        offs = [h * self.aligned_u[m] for m in idx]
                        e_pert_parts.append(self.eval_energy_subset_fn(idx, offs).reshape(-1))
                    e_pert_all = torch.cat(e_pert_parts, dim=0)
                    shared_f_vec = -(e_pert_all - e_base_all) / (h * torch.sqrt(counts_t))
                z_f_list.append(torch.sum(spec.weights * shared_f_vec))
            else:
                e_pert_parts = []
                act = spec.active_indices
                for pos in range(0, len(act), self.config.chunk_size):
                    sub = act[pos : pos + self.config.chunk_size]
                    offs = [h * spec.u_per_frame[m] for m in sub]
                    e_pert_parts.append(self.eval_energy_subset_fn(sub, offs).reshape(-1))
                e_pert = torch.cat(e_pert_parts, dim=0)
                e_base_sub = e_base_all[act]
                denoms = torch.tensor([spec.denom_per_frame[m] for m in act], device=self.device, dtype=self.dtype)
                f_vals = -(e_pert - e_base_sub) / (h * denoms)
                z_f_list.append(torch.sum(spec.weights * f_vals))

        z_f = torch.stack(z_f_list, dim=0)
        return z_e, z_f

    def _recompute_z0_from_teacher(self) -> None:
        """Recompute frozen baseline probe values directly from cached teacher E/F (0 forwards)."""
        if self.k_energy > 0:
            s_e64 = self.s_energy.to(device=self.device, dtype=torch.float64)
            e0_64 = self.teacher_e_per_atom.to(device=self.device, dtype=torch.float64)
            self.z_e0 = (s_e64 @ e0_64).to(dtype=self.dtype).detach().clone()
        else:
            self.z_e0 = torch.empty(0, device=self.device, dtype=self.dtype)

        if self.k_force > 0:
            z_f_vals: list[torch.Tensor] = []
            for spec in self.force_specs:
                vals = torch.stack(
                    [
                        torch.sum(
                            self.teacher_exact_forces[m].to(device=self.device, dtype=torch.float64)
                            * spec.u_per_frame[m].to(device=self.device, dtype=torch.float64)
                        )
                        / float(spec.denom_per_frame[m])
                        for m in spec.active_indices
                    ]
                )
                w64 = spec.weights.to(device=self.device, dtype=torch.float64)
                z_f_vals.append(torch.sum(w64 * vals))
            self.z_f0 = torch.stack(z_f_vals, dim=0).to(dtype=self.dtype).detach().clone()
        else:
            self.z_f0 = torch.empty(0, device=self.device, dtype=self.dtype)

    def _build_block_sparse_force_specs(self, k_f: int, gen: torch.Generator) -> list[ForceProbeSpec]:
        """Build k_f contiguous block-sparse random force probes (F-StructBlock)."""
        if k_f <= 0:
            return []
        g = min(self.config.n_blocks, self.n_anchors)
        block_size = self.n_anchors // g
        rem = self.n_anchors % g
        blocks: list[list[int]] = []
        cur = 0
        for b in range(g):
            sz = block_size + (1 if b < rem else 0)
            blocks.append(list(range(cur, cur + sz)))
            cur += sz
        specs: list[ForceProbeSpec] = []
        for j in range(k_f):
            act = blocks[j % g]
            w = self._make_unit_rows(1, len(act), gen).squeeze(0)
            u_map: dict[int, torch.Tensor] = {}
            denom_map: dict[int, float] = {}
            for m in act:
                raw = torch.randn((self.atom_counts[m], 3), generator=gen, dtype=self.dtype)
                u_map[m] = self._normalize_rms(raw).to(self.device)
                denom_map[m] = float(self.atom_counts[m] ** 0.5)
            specs.append(
                ForceProbeSpec(
                    active_indices=act,
                    weights=w.to(device=self.device, dtype=self.dtype),
                    u_per_frame=u_map,
                    denom_per_frame=denom_map,
                    shared_aligned=False,
                    single_struct_group=None,
                )
            )
        return specs

    def rotate_random_probes(self, new_seed: int) -> None:
        """Re-draw fresh F-StructBlock random probes with new_seed and update z0 from teacher cache."""
        gen = torch.Generator(device="cpu").manual_seed(int(new_seed))
        self.s_energy = self._make_unit_rows(self.k_energy, self.n_anchors, gen).to(
            device=self.device, dtype=self.dtype
        )
        self.aligned_u = None
        self.force_specs = self._build_block_sparse_force_specs(self.k_force, gen)
        self.force_block_split = None
        self._recompute_z0_from_teacher()

    def update_residual_directed_probes(
        self,
        e_cur_pa: torch.Tensor,
        f_cur: Sequence[torch.Tensor],
        *,
        rand_mode: Literal["block8", "single_orth"],
        rand_seed: int,
        use_residual_directions: bool = True,
    ) -> dict[str, float]:
        """Build 3-block probes Q=[Q_E; Q_{F,1}; Q_{F,2}] with optional residual alignment.

        When use_residual_directions=True (RD-CL): Block 1 & 2 align strictly to live residuals.
        When use_residual_directions=False (Rot-Fast isomorphic control): identical 3-block layout,
        normalization, and orthogonalization using fresh random directions only.
        """
        m_total = self.n_anchors
        if self.k_force < m_total:
            raise ValueError(
                f"Residual-directed probes require k_force ({self.k_force}) >= n_anchors ({m_total})"
            )
        gen = torch.Generator(device="cpu").manual_seed(int(rand_seed))
        e0_64 = self.teacher_e_per_atom.to(device=self.device, dtype=torch.float64)
        de = e_cur_pa.to(device=self.device, dtype=torch.float64) - e0_64
        df_list = [
            f_cur[m].to(device=self.device, dtype=torch.float64)
            - self.teacher_exact_forces[m].to(device=self.device, dtype=torch.float64)
            for m in range(m_total)
        ]

        # Block 1: k_E block-residual energy probes (0 extra backward passes).
        s_e64 = torch.zeros((self.k_energy, m_total), device=self.device, dtype=torch.float64)
        if self.k_energy > 0:
            g_e = min(self.k_energy, m_total)
            base_sz = m_total // g_e
            rem_e = m_total % g_e
            cur = 0
            for j in range(g_e):
                sz = base_sz + (1 if j < rem_e else 0)
                act = list(range(cur, cur + sz))
                cur += sz
                de_blk = de[act]
                nrm = float(de_blk.norm().item())
                if use_residual_directions and nrm >= 1e-12:
                    s_e64[j, act] = de_blk / nrm
                else:
                    r_vec = torch.randn(sz, generator=gen, dtype=torch.float64)
                    r_vec = r_vec / r_vec.norm().clamp_min(1e-12)
                    s_e64[j, act] = r_vec.to(self.device)
            for j in range(g_e, self.k_energy):
                r_vec = torch.randn(m_total, generator=gen, dtype=torch.float64)
                r_vec = r_vec / r_vec.norm().clamp_min(1e-12)
                s_e64[j] = r_vec.to(self.device)
        self.s_energy = s_e64.to(dtype=self.dtype)

        # Block 2: M single-structure exact residual force probes (denom = N_m => r_m = rho_m).
        res_specs: list[ForceProbeSpec] = []
        u_res_fp64: list[torch.Tensor] = []
        sum_rho_sq = 0.0
        for m in range(m_total):
            n_m = float(self.atom_counts[m])
            df_m = df_list[m]
            rho_m = float(torch.sqrt(df_m.pow(2).sum() / n_m).item())
            sum_rho_sq += rho_m * rho_m
            if use_residual_directions and rho_m >= 1e-12:
                u_res = df_m / rho_m
            else:
                raw = torch.randn((self.atom_counts[m], 3), generator=gen, dtype=torch.float64).to(self.device)
                u_res = raw / torch.sqrt(raw.pow(2).sum() / n_m).clamp_min(1e-12)
            u_res_fp64.append(u_res)
            res_specs.append(
                ForceProbeSpec(
                    active_indices=[m],
                    weights=torch.ones(1, device=self.device, dtype=self.dtype),
                    u_per_frame={m: u_res.to(dtype=self.dtype)},
                    denom_per_frame={m: n_m},
                    shared_aligned=False,
                    single_struct_group=1,
                )
            )

        # Block 3: k_rand fresh random force probes.
        k_rand = self.k_force - m_total
        rand_specs: list[ForceProbeSpec] = []
        max_abs_dot = 0.0
        if rand_mode == "block8":
            rand_specs = self._build_block_sparse_force_specs(k_rand, gen)
        elif rand_mode == "single_orth":
            for j in range(k_rand):
                m = j % m_total
                n_m = float(self.atom_counts[m])
                u_ref = u_res_fp64[m]
                ref_sq = float((u_ref * u_ref).sum().item())
                u_rand = None
                for _ in range(8):
                    cand = torch.randn((self.atom_counts[m], 3), generator=gen, dtype=torch.float64).to(self.device)
                    # Twice Gram-Schmidt orthogonalization in FP64 for machine-precision orthogonality.
                    for _gs in range(2):
                        proj = float((cand * u_ref).sum().item()) / ref_sq
                        cand = cand - proj * u_ref
                    cand_rms = float(torch.sqrt((cand * cand).sum() / n_m).item())
                    if cand_rms >= 1e-12:
                        u_rand = cand / cand_rms
                        break
                if u_rand is None:
                    raise RuntimeError(f"Failed to draw orthogonal force probe for anchor {m}")
                abs_dot = abs(float((u_rand * u_ref).sum().item()))
                if abs_dot > max_abs_dot:
                    max_abs_dot = abs_dot
                rand_specs.append(
                    ForceProbeSpec(
                        active_indices=[m],
                        weights=torch.ones(1, device=self.device, dtype=self.dtype),
                        u_per_frame={m: u_rand.to(dtype=self.dtype)},
                        denom_per_frame={m: n_m},
                        shared_aligned=False,
                        single_struct_group=2,
                    )
                )
        else:
            raise ValueError(f"Unknown rand_mode: {rand_mode}")

        self.force_specs = res_specs + rand_specs
        self.force_block_split = m_total
        self.aligned_u = None
        self._recompute_z0_from_teacher()

        de_norm_sq = float(de.pow(2).sum().item())
        return {
            "de_norm_sq": de_norm_sq,
            "sum_rho_sq": sum_rho_sq,
            "max_abs_orth_dot": max_abs_dot,
        }

    def evaluate_current_exact_ef(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Evaluate current exact per-atom energies and forces on all anchors (create_graph=False)."""
        e_pa_list: list[torch.Tensor] = []
        f_cur: list[torch.Tensor] = [torch.empty(0)] * self.n_anchors
        for start in range(0, self.n_anchors, self.config.chunk_size):
            idx = list(range(start, min(start + self.config.chunk_size, self.n_anchors)))
            e_sub, f_sub = self.eval_exact_forces_subset_fn(idx)
            counts_t = torch.tensor(
                [self.atom_counts[m] for m in idx], device=e_sub.device, dtype=e_sub.dtype
            )
            e_pa_list.append((e_sub.detach() / counts_t).to(device=self.device, dtype=torch.float64))
            for m, fm in zip(idx, f_sub):
                f_cur[m] = fm.detach().to(device=self.device, dtype=torch.float64)
        return torch.cat(e_pa_list, dim=0), f_cur

    def evaluate_normalized_probes(self) -> torch.Tensor:
        """Evaluate Gram-normalized probe vector matching J_hat scaling."""
        z_e, z_f = self.evaluate_raw_probes()
        parts: list[torch.Tensor] = []
        if self.k_energy > 0:
            parts.append(z_e / self.gram_scale_e)
        if self.k_force > 0:
            af_sqrt = float(self.config.alpha_f) ** 0.5
            if self.force_block_split is None:
                parts.append(af_sqrt * z_f / self.gram_scale_f)
            else:
                s = self.force_block_split
                parts.append(af_sqrt * z_f[:s] / self.gram_scale_f_res)
                if s < self.k_force:
                    parts.append(af_sqrt * z_f[s:] / self.gram_scale_f_rand)
        return torch.cat(parts, dim=0)

    def evaluate_exact_normalized_residual(
        self,
        *,
        e_cur_pa: torch.Tensor | None = None,
        f_cur: Sequence[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Evaluate normalized probe residual z(phi) - z(phi_0) using exact 1st-order forces.

        Uses ``eval_exact_forces_subset_fn`` outside ``torch.no_grad()`` (coordinate
        gradients with ``create_graph=False``; zero second-order parameter autograd)
        and returns a detached FP64 vector aligned with ``J_hat`` row normalization.
        """
        if e_cur_pa is None or f_cur is None:
            e_cur_pa, f_cur = self.evaluate_current_exact_ef()

        parts: list[torch.Tensor] = []
        if self.k_energy > 0:
            de = e_cur_pa.to(device=self.device, dtype=torch.float64) - self.teacher_e_per_atom.to(
                device=self.device, dtype=torch.float64
            )
            r_e = (self.s_energy.to(device=self.device, dtype=torch.float64) @ de) / float(self.gram_scale_e)
            parts.append(r_e)

        if self.k_force > 0:
            df_list = [
                f_cur[m].to(device=self.device, dtype=torch.float64)
                - self.teacher_exact_forces[m].to(device=self.device, dtype=torch.float64)
                for m in range(self.n_anchors)
            ]
            dz_f_list: list[torch.Tensor] = []
            for spec in self.force_specs:
                vals = torch.stack(
                    [
                        torch.sum(df_list[m] * spec.u_per_frame[m].to(device=self.device, dtype=torch.float64))
                        / float(spec.denom_per_frame[m])
                        for m in spec.active_indices
                    ]
                )
                dz_f_list.append(torch.sum(spec.weights.to(device=self.device, dtype=torch.float64) * vals))
            raw_r_f = torch.stack(dz_f_list, dim=0)
            af_sqrt = float(self.config.alpha_f) ** 0.5
            if self.force_block_split is None:
                parts.append(af_sqrt * raw_r_f / float(self.gram_scale_f))
            else:
                s = self.force_block_split
                parts.append(af_sqrt * raw_r_f[:s] / float(self.gram_scale_f_res))
                if s < self.k_force:
                    parts.append(af_sqrt * raw_r_f[s:] / float(self.gram_scale_f_rand))

        return torch.cat(parts, dim=0)

    def evaluate_drift(self) -> dict[str, float]:
        """Compute unprojected anchor E/F RMSE & MAE drift plus sketch drift."""
        with torch.no_grad():
            z_e_now, z_f_now = self.evaluate_raw_probes()
            e_sketch_l2 = float((z_e_now - self.z_e0).norm().item()) if self.k_energy > 0 else 0.0
            f_sketch_diff = (z_f_now - self.z_f0) if self.k_force > 0 else torch.empty(0)
            f_sketch_l2 = float(f_sketch_diff.norm().item()) if self.k_force > 0 else 0.0
            f_sketch_rms = float(torch.sqrt(torch.mean(f_sketch_diff.pow(2))).item()) if self.k_force > 0 else 0.0

        e_errs_mev: list[torch.Tensor] = []
        f_errs_mev: list[torch.Tensor] = []
        for start in range(0, self.n_anchors, self.config.chunk_size):
            idx = list(range(start, min(start + self.config.chunk_size, self.n_anchors)))
            e_sub, f_sub = self.eval_exact_forces_subset_fn(idx)
            counts_t = torch.tensor([self.atom_counts[m] for m in idx], device=e_sub.device, dtype=e_sub.dtype)
            e_pa = (e_sub.detach() / counts_t).to(self.device, self.dtype)
            e_errs_mev.append((e_pa - self.teacher_e_per_atom[idx]).abs() * 1000.0)
            for m, f_cur in zip(idx, f_sub):
                f_errs_mev.append((f_cur.detach().to(self.device, self.dtype) - self.teacher_exact_forces[m]).abs().reshape(-1) * 1000.0)

        all_e = torch.cat(e_errs_mev)
        all_f = torch.cat(f_errs_mev)
        return {
            "anchor_e_drift_mae_mev_atom": float(all_e.mean().item()),
            "anchor_e_drift_rmse_mev_atom": float(torch.sqrt(all_e.pow(2).mean()).item()),
            "anchor_f_drift_mae_mev_a": float(all_f.mean().item()),
            "anchor_f_drift_rmse_mev_a": float(torch.sqrt(all_f.pow(2).mean()).item()),
            "anchor_e_sketch_drift_l2": e_sketch_l2,
            "anchor_f_sketch_drift_l2": f_sketch_l2,
            "anchor_f_sketch_drift_rms": f_sketch_rms,
        }


def _flatten_grads(
    grads: Sequence[torch.Tensor | None],
    params: Sequence[nn.Parameter],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    parts = []
    for g, p in zip(grads, params):
        if g is None:
            parts.append(torch.zeros(p.numel(), device=p.device, dtype=out_dtype))
        else:
            parts.append(g.detach().reshape(-1).to(dtype=out_dtype))
    return torch.cat(parts, dim=0)


def compute_afss_jacobian(
    probes: AFSSProbes,
    params: Sequence[nn.Parameter],
    *,
    out_dtype: torch.dtype = torch.float32,
    cost_tracker: CostTracker | None = None,
) -> JacobianResult:
    """Build separately normalized J_hat = [J_E_hat; J_F_hat] using reuse-baseline forward differences."""
    if not params:
        raise ValueError("compute_afss_jacobian requires trainable parameters")

    device = params[0].device
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)
    else:
        base_mem = 0

    t0 = time.perf_counter()
    d_total = sum(p.numel() for p in params)
    m_total = probes.n_anchors
    chunk_size = probes.config.chunk_size
    fwd_calls = 0
    bwd_calls = 0

    # 1. Cache per-frame unperturbed energy gradients G_E (M, d) once.
    g_base = torch.empty((m_total, d_total), device=device, dtype=out_dtype)
    for start in range(0, m_total, chunk_size):
        idx = list(range(start, min(start + chunk_size, m_total)))
        e_sub = probes.eval_energy_subset_fn(idx, None).reshape(-1)
        fwd_calls += 1
        for local_i, m in enumerate(idx):
            grads = torch.autograd.grad(
                e_sub[local_i],
                params,
                retain_graph=(local_i + 1 < len(idx)),
                create_graph=False,
                allow_unused=True,
            )
            bwd_calls += 1
            if cost_tracker is not None and cost_tracker.enabled:
                cost_tracker.record_backward(1)
            g_base[m] = _flatten_grads(grads, params, out_dtype)

    # 2. Form J_E (k_E, d) directly from cached G_E with zero extra passes.
    counts_t = torch.tensor(probes.atom_counts, device=device, dtype=out_dtype)
    if probes.k_energy > 0:
        w_e = probes.s_energy.to(out_dtype) / counts_t.unsqueeze(0)
        j_e = w_e @ g_base
    else:
        j_e = torch.empty((0, d_total), device=device, dtype=out_dtype)

    # 3. Form J_F (k_F, d) via single-sided reuse-baseline FD.
    h = float(probes.config.fd_step)
    if probes.k_force > 0:
        j_f_rows: list[torch.Tensor | None] = [None] * probes.k_force
        aligned_indices = [j for j, sp in enumerate(probes.force_specs) if sp.shared_aligned]
        if aligned_indices:
            assert probes.aligned_u is not None
            g_pert_all = torch.empty((m_total, d_total), device=device, dtype=out_dtype)
            for start in range(0, m_total, chunk_size):
                idx = list(range(start, min(start + chunk_size, m_total)))
                offs = [h * probes.aligned_u[m] for m in idx]
                e_sub = probes.eval_energy_subset_fn(idx, offs).reshape(-1)
                fwd_calls += 1
                for local_i, m in enumerate(idx):
                    grads = torch.autograd.grad(
                        e_sub[local_i],
                        params,
                        retain_graph=(local_i + 1 < len(idx)),
                        create_graph=False,
                        allow_unused=True,
                    )
                    bwd_calls += 1
                    if cost_tracker is not None and cost_tracker.enabled:
                        cost_tracker.record_backward(1)
                    g_pert_all[m] = _flatten_grads(grads, params, out_dtype)
            g_diff = -(g_pert_all - g_base) / (h * torch.sqrt(counts_t).unsqueeze(1))
            w_aligned = torch.stack([probes.force_specs[j].weights.to(out_dtype) for j in aligned_indices], dim=0)
            j_aligned = w_aligned @ g_diff
            for row_i, j_idx in enumerate(aligned_indices):
                j_f_rows[j_idx] = j_aligned[row_i]

        # Fast batched path for single-structure probe groups (e.g., RD-CL Q_{F,res} and Q_{F,rand}).
        single_groups = sorted(
            {sp.single_struct_group for sp in probes.force_specs if sp.single_struct_group is not None}
        )
        for gid in single_groups:
            group_items = [
                (j_idx, sp) for j_idx, sp in enumerate(probes.force_specs) if sp.single_struct_group == gid
            ]
            for pos in range(0, len(group_items), chunk_size):
                chunk = group_items[pos : pos + chunk_size]
                sub_anchors = [sp.active_indices[0] for _, sp in chunk]
                offs = [h * sp.u_per_frame[sp.active_indices[0]] for _, sp in chunk]
                e_sub = probes.eval_energy_subset_fn(sub_anchors, offs).reshape(-1)
                fwd_calls += 1
                for local_i, (j_idx, sp) in enumerate(chunk):
                    grads = torch.autograd.grad(
                        e_sub[local_i],
                        params,
                        retain_graph=(local_i + 1 < len(chunk)),
                        create_graph=False,
                        allow_unused=True,
                    )
                    bwd_calls += 1
                    if cost_tracker is not None and cost_tracker.enabled:
                        cost_tracker.record_backward(1)
                    m = sp.active_indices[0]
                    coeff = float(sp.weights[0].item()) / float(sp.denom_per_frame[m])
                    g_p = _flatten_grads(grads, params, out_dtype)
                    j_f_rows[j_idx] = -coeff * (g_p - g_base[m]) / h

        for j_idx, spec in enumerate(probes.force_specs):
            if spec.shared_aligned or spec.single_struct_group is not None:
                continue
            act = spec.active_indices
            denoms = torch.tensor([spec.denom_per_frame[m] for m in act], device=device, dtype=out_dtype)
            coeffs = spec.weights.to(out_dtype) / denoms
            g_pert = torch.zeros(d_total, device=device, dtype=out_dtype)
            for pos in range(0, len(act), chunk_size):
                sub = act[pos : pos + chunk_size]
                sub_c = coeffs[pos : pos + len(sub)]
                offs = [h * spec.u_per_frame[m] for m in sub]
                e_sub = probes.eval_energy_subset_fn(sub, offs).reshape(-1)
                fwd_calls += 1
                scalar_pert = torch.sum(sub_c * e_sub)
                grads = torch.autograd.grad(
                    scalar_pert,
                    params,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )
                bwd_calls += 1
                if cost_tracker is not None and cost_tracker.enabled:
                    cost_tracker.record_backward(1)
                g_pert.add_(_flatten_grads(grads, params, out_dtype))
            g_base_proj = coeffs @ g_base[act]
            j_f_rows[j_idx] = -(g_pert - g_base_proj) / h

        j_f = torch.stack([row for row in j_f_rows if row is not None], dim=0)
    else:
        j_f = torch.empty((0, d_total), device=device, dtype=out_dtype)

    # 4. Separate Energy/Force Gram normalization in FP64 (§2.2).
    eps = float(probes.config.eps)
    alpha_f = float(probes.config.alpha_f)
    norm_parts: list[torch.Tensor] = []

    if probes.k_energy > 0:
        j_e64 = j_e.to(torch.float64)
        tr_e = float(torch.sum(j_e64 * j_e64).item() / probes.k_energy)
        scale_e = (tr_e + eps) ** 0.5
        probes.gram_scale_e = scale_e
        norm_parts.append((j_e64 / scale_e).to(out_dtype))

    if probes.k_force > 0:
        j_f64 = j_f.to(torch.float64)
        af_sqrt = alpha_f ** 0.5
        if probes.force_block_split is None:
            tr_f = float(torch.sum(j_f64 * j_f64).item() / probes.k_force)
            scale_f = (tr_f + eps) ** 0.5
            probes.gram_scale_f = scale_f
            norm_parts.append((af_sqrt * (j_f64 / scale_f)).to(out_dtype))
        else:
            s = probes.force_block_split
            j_res = j_f64[:s]
            tr_res = float(torch.sum(j_res * j_res).item() / s)
            scale_res = (tr_res + eps) ** 0.5
            probes.gram_scale_f_res = scale_res
            norm_parts.append((af_sqrt * (j_res / scale_res)).to(out_dtype))
            if s < probes.k_force:
                j_rand = j_f64[s:]
                tr_rand = float(torch.sum(j_rand * j_rand).item() / (probes.k_force - s))
                scale_rand = (tr_rand + eps) ** 0.5
                probes.gram_scale_f_rand = scale_rand
                norm_parts.append((af_sqrt * (j_rand / scale_rand)).to(out_dtype))

    J = torch.cat(norm_parts, dim=0)
    if use_cuda:
        torch.cuda.synchronize(device)
        peak_vram_mb = max(0.0, (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0 ** 2))
    else:
        peak_vram_mb = 0.0
    build_time_s = time.perf_counter() - t0

    J64 = J.to(torch.float64)
    gram = J64 @ J64.T
    trace_mean = float(torch.trace(gram).item() / max(1, J.shape[0]))
    svals = torch.linalg.svdvals(J64)
    s_max = float(svals[0].item()) if svals.numel() > 0 else 0.0
    s_min = float(svals[-1].item()) if svals.numel() > 0 else 0.0
    cond = (s_max / s_min) if s_min > 1e-15 else float("inf")
    col_norms = J.abs().max(dim=0).values
    zero_col_fraction = float((col_norms <= 1e-12).to(torch.float32).mean().item())

    return JacobianResult(
        J=J,
        gram=gram,
        trace_mean=trace_mean,
        cond=cond,
        zero_col_fraction=zero_col_fraction,
        build_time_s=build_time_s,
        peak_vram_mb=peak_vram_mb,
        fwd_calls=fwd_calls,
        bwd_calls=bwd_calls,
    )


def afss_anchor_mse_backward(
    probes: AFSSProbes,
    mu: float,
    *,
    alpha_f: float = 1.0,
    cost_tracker: CostTracker | None = None,
) -> float:
    """Memory-bounded exact gradient accumulation for matched Anchor-MSE on AFSSProbes."""
    with torch.no_grad():
        z_e_now, z_f_now = probes.evaluate_raw_probes()
        r_e = ((z_e_now - probes.z_e0) / probes.teacher_e_scale).detach() if probes.k_energy > 0 else torch.empty(0)
        r_f = ((z_f_now - probes.z_f0) / probes.teacher_f_scale).detach() if probes.k_force > 0 else torch.empty(0)
        loss_val = 0.5 * float(mu) * (
            float(torch.sum(r_e * r_e).item()) + float(alpha_f) * float(torch.sum(r_f * r_f).item())
        )

    if mu == 0.0:
        return loss_val

    chunk_size = probes.config.chunk_size
    counts_t = torch.tensor(probes.atom_counts, device=probes.device, dtype=probes.dtype)
    h = float(probes.config.fd_step)

    # Pre-aggregate per-anchor baseline coefficients across E and F probes so baseline passes run once.
    base_coeffs = torch.zeros(probes.n_anchors, device=probes.device, dtype=probes.dtype)
    if probes.k_energy > 0:
        e_coeff = (float(mu) / probes.teacher_e_scale) * (r_e @ probes.s_energy) / counts_t
        base_coeffs.add_(e_coeff)

    if probes.k_force > 0:
        scale_f = float(mu) * float(alpha_f) / probes.teacher_f_scale
        for j, spec in enumerate(probes.force_specs):
            act = spec.active_indices
            denoms = torch.tensor([spec.denom_per_frame[m] for m in act], device=probes.device, dtype=probes.dtype)
            c_sub = scale_f * r_f[j] * spec.weights / (h * denoms)
            # f = -(E_pert - E_base)/(h*denom) => +c_sub * E_base and -c_sub * E_pert
            base_coeffs[act] += c_sub

            if not spec.shared_aligned:
                for pos in range(0, len(act), chunk_size):
                    sub = act[pos : pos + chunk_size]
                    sub_c = c_sub[pos : pos + len(sub)]
                    offs = [h * spec.u_per_frame[m] for m in sub]
                    e_pert = probes.eval_energy_subset_fn(sub, offs).reshape(-1)
                    (-torch.sum(sub_c * e_pert)).backward()
                    if cost_tracker is not None and cost_tracker.enabled:
                        cost_tracker.record_backward(1)

        aligned_indices = [j for j, sp in enumerate(probes.force_specs) if sp.shared_aligned]
        if aligned_indices:
            assert probes.aligned_u is not None
            aligned_coeffs = torch.zeros(probes.n_anchors, device=probes.device, dtype=probes.dtype)
            for j in aligned_indices:
                spec = probes.force_specs[j]
                c_sub = scale_f * r_f[j] * spec.weights / (h * torch.sqrt(counts_t))
                aligned_coeffs.add_(c_sub)
            for start in range(0, probes.n_anchors, chunk_size):
                idx = list(range(start, min(start + chunk_size, probes.n_anchors)))
                offs = [h * probes.aligned_u[m] for m in idx]
                e_pert = probes.eval_energy_subset_fn(idx, offs).reshape(-1)
                (-torch.sum(aligned_coeffs[idx] * e_pert)).backward()
                if cost_tracker is not None and cost_tracker.enabled:
                    cost_tracker.record_backward(1)

    # Single baseline pass for all energy + force baseline terms
    for start in range(0, probes.n_anchors, chunk_size):
        idx = list(range(start, min(start + chunk_size, probes.n_anchors)))
        e_base = probes.eval_energy_subset_fn(idx, None).reshape(-1)
        torch.sum(base_coeffs[idx] * e_base).backward()
        if cost_tracker is not None and cost_tracker.enabled:
            cost_tracker.record_backward(1)

    return loss_val
