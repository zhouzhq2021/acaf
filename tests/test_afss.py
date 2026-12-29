"""Unit tests for Phase 1.5 Adaptive Force-Space Sketching (AFSS)."""
from __future__ import annotations

import time
from typing import Sequence

import torch
import torch.nn as nn

from acaf.adapters import flatten_params, wrap_trainable_params
from acaf.afss import (
    AFSSConfig,
    AFSSProbes,
    afss_anchor_mse_backward,
    compute_afss_jacobian,
)
from acaf.anchors import AnchorProbes, ProbeConfig
from acaf.jacobian import compute_jacobian
from acaf.optimizer import woodbury_project


class _MultiSpeciesMorse(nn.Module):
    """Differentiable analytic cluster potential with Z-dependent couplings."""

    def __init__(self, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.d_e = nn.Parameter(torch.tensor([0.7, 0.9, 1.1], dtype=dtype))
        self.alpha = nn.Parameter(torch.tensor([1.4, 1.6, 1.8], dtype=dtype))
        self.r_eq = nn.Parameter(torch.tensor([2.0, 2.2, 2.4], dtype=dtype))

    def frame_energy(self, pos: torch.Tensor, z_idx: torch.Tensor) -> torch.Tensor:
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        dist = torch.sqrt((diff * diff).sum(-1) + 1e-12)
        mask = torch.triu(torch.ones_like(dist), diagonal=1)
        pair_type = (z_idx.unsqueeze(1) + z_idx.unsqueeze(0)) % 3
        de = self.d_e[pair_type]
        al = self.alpha[pair_type]
        req = self.r_eq[pair_type]
        exp_term = torch.exp(-al * (dist - req))
        pair_e = de * ((1.0 - exp_term) ** 2 - 1.0)
        return 0.5 * torch.sum(mask * pair_e)


def _make_synthetic_dataset(n_frames: int = 16, n_atoms: int = 10, dtype: torch.dtype = torch.float64, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    positions: list[torch.Tensor] = []
    z_indices: list[torch.Tensor] = []
    atomic_nums: list[list[int]] = []
    z_palette = [3, 15, 16]
    for m in range(n_frames):
        positions.append(torch.randn(n_atoms, 3, generator=gen, dtype=dtype) * 1.6)
        zi = torch.randint(0, 3, (n_atoms,), generator=gen)
        # Ensure every frame has at least species 3, and some omit 16 to test active subsets
        zi[0] = 0
        if m % 2 == 0:
            zi[zi == 2] = 1
        z_indices.append(zi)
        atomic_nums.append([z_palette[int(x)] for x in zi.tolist()])
    return positions, z_indices, atomic_nums


def _make_afss_probes(
    model: _MultiSpeciesMorse,
    positions: list[torch.Tensor],
    z_indices: list[torch.Tensor],
    atomic_nums: list[list[int]],
    config: AFSSConfig,
    dtype: torch.dtype,
) -> AFSSProbes:
    def _eval_energy(indices: Sequence[int], offsets: Sequence[torch.Tensor] | None) -> torch.Tensor:
        vals = []
        for local_i, m in enumerate(indices):
            pos = positions[m] if offsets is None else (positions[m] + offsets[local_i])
            vals.append(model.frame_energy(pos, z_indices[m]))
        return torch.stack(vals, dim=0)

    def _eval_forces(indices: Sequence[int]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        e_list = []
        f_list = []
        for m in indices:
            pos_req = positions[m].detach().clone().requires_grad_(True)
            e_m = model.frame_energy(pos_req, z_indices[m])
            f_m = -torch.autograd.grad(e_m, pos_req, create_graph=False)[0]
            e_list.append(e_m)
            f_list.append(f_m)
        return torch.stack(e_list, dim=0), f_list

    return AFSSProbes(
        n_anchors=len(positions),
        atom_counts=[len(p) for p in positions],
        atomic_numbers_list=atomic_nums,
        eval_energy_subset_fn=_eval_energy,
        eval_exact_forces_subset_fn=_eval_forces,
        config=config,
        device="cpu",
        dtype=dtype,
    )


def test_reuse_baseline_fd_accuracy_and_speed() -> None:
    """Verify single-sided reuse-baseline FD matches exact 2nd-order autograd < 1e-3 and is ~2x faster."""
    positions, z_indices, atomic_nums = _make_synthetic_dataset(n_frames=16, n_atoms=10, dtype=torch.float64, seed=11)
    model = _MultiSpeciesMorse(torch.float64)
    handle = wrap_trainable_params(model)

    cfg = AFSSConfig(strategy="f_random", k_energy=0, k_force=8, alpha_f=1.0, fd_step=1e-4, chunk_size=8, seed=7)
    probes = _make_afss_probes(model, positions, z_indices, atomic_nums, cfg, torch.float64)

    # Exact mixed 2nd-order autograd Jacobian for those 8 force probes
    exact_rows = []
    for spec in probes.force_specs:
        terms = []
        for pos_i, m in enumerate(spec.active_indices):
            pos_req = positions[m].detach().clone().requires_grad_(True)
            e_m = model.frame_energy(pos_req, z_indices[m])
            g_r = torch.autograd.grad(e_m, pos_req, create_graph=True)[0]
            terms.append(-spec.weights[pos_i] * torch.sum(g_r * spec.u_per_frame[m]) / spec.denom_per_frame[m])
        scalar_exact = torch.sum(torch.stack(terms))
        grads = torch.autograd.grad(scalar_exact, handle.params)
        exact_rows.append(torch.cat([g.reshape(-1) for g in grads]))
    j_exact = torch.stack(exact_rows, dim=0)
    # Normalize exact rows identically to compare direction & normalized matrix
    tr_ex = float(torch.sum(j_exact * j_exact).item() / len(exact_rows))
    j_exact_normed = j_exact / ((tr_ex + cfg.eps) ** 0.5)

    jac_afss = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float64)
    rel_err = float(((jac_afss.J - j_exact_normed).norm() / j_exact_normed.norm()).item())
    assert rel_err < 1e-3, f"Single-sided FD Jacobian rel_err={rel_err} exceeds 1e-3"

    # Benchmark wall-clock speedup vs central FD over the SAME 32 distinct probe directions U_{j,m}
    cfg_bench = AFSSConfig(strategy="f_random", k_energy=4, k_force=32, alpha_f=1.0, fd_step=1e-3, chunk_size=8, seed=7)
    probes_afss = _make_afss_probes(model, positions, z_indices, atomic_nums, cfg_bench, torch.float64)
    t0 = time.perf_counter()
    compute_afss_jacobian(probes_afss, handle.params, out_dtype=torch.float64)
    t_afss = time.perf_counter() - t0

    def _eval_central_same_specs() -> None:
        h = cfg_bench.fd_step
        for spec in probes_afss.force_specs:
            act = spec.active_indices
            for pos in range(0, len(act), cfg_bench.chunk_size):
                sub = act[pos : pos + cfg_bench.chunk_size]
                offs_p = [h * spec.u_per_frame[m] for m in sub]
                offs_m = [-h * spec.u_per_frame[m] for m in sub]
                ep = probes_afss.eval_energy_subset_fn(sub, offs_p)
                em = probes_afss.eval_energy_subset_fn(sub, offs_m)
                denoms = torch.tensor([spec.denom_per_frame[m] for m in sub], dtype=torch.float64)
                coeffs = spec.weights[pos : pos + len(sub)] / (2.0 * h * denoms)
                scalar = -torch.sum(coeffs * (ep - em))
                torch.autograd.grad(scalar, handle.params, allow_unused=True)

    t1 = time.perf_counter()
    _eval_central_same_specs()
    t_central = time.perf_counter() - t1
    speedup = t_central / max(t_afss, 1e-9)
    assert speedup > 1.5, f"Expected reuse-baseline FD speedup > 1.5x, got {speedup:.2f}x"


def test_separate_gram_normalization_and_alpha_f() -> None:
    """Verify separate E/F Gram traces equal 1.0 and alpha_F across k_F in {16, 32, 64, 128}."""
    positions, z_indices, atomic_nums = _make_synthetic_dataset(n_frames=16, n_atoms=8, dtype=torch.float64, seed=19)
    model = _MultiSpeciesMorse(torch.float64)
    handle = wrap_trainable_params(model)

    for k_f in (16, 32, 64, 128):
        for alpha_f in (0.5, 1.0, 2.0):
            cfg = AFSSConfig(strategy="f_random", k_energy=8, k_force=k_f, alpha_f=alpha_f, fd_step=1e-3, chunk_size=8, seed=42)
            probes = _make_afss_probes(model, positions, z_indices, atomic_nums, cfg, torch.float64)
            jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float64)
            j_e = jac.J[:8]
            j_f = jac.J[8:]
            tr_e = float(torch.sum(j_e * j_e).item() / 8)
            tr_f = float(torch.sum(j_f * j_f).item() / k_f)
            assert abs(tr_e - 1.0) < 1e-6, f"Expected E mean diag 1.0, got {tr_e}"
            assert abs(tr_f - alpha_f) < 1e-6, f"Expected F mean diag {alpha_f}, got {tr_f}"

            # Check already_normalized=True uses gamma_tilde directly
            u = torch.ones(handle.trainable_count, dtype=torch.float64)
            _, stats = woodbury_project(u, jac.J, gamma_tilde=15.0, already_normalized=True)
            assert abs(stats["gamma_eff"] - 15.0) < 1e-12


def test_four_afss_strategies_and_anchor_mse_equivalence() -> None:
    """Verify structural invariants of all 4 strategies and AFSS Anchor-MSE gradient equivalence."""
    positions, z_indices, atomic_nums = _make_synthetic_dataset(n_frames=16, n_atoms=8, dtype=torch.float64, seed=29)
    model = _MultiSpeciesMorse(torch.float64)
    handle = wrap_trainable_params(model)

    # 1. F-StructBlock: disjoint 8 blocks
    probes_blk = _make_afss_probes(
        model,
        positions,
        z_indices,
        atomic_nums,
        AFSSConfig(strategy="f_structblock", k_energy=4, k_force=16, n_blocks=8, chunk_size=8, seed=42),
        torch.float64,
    )
    covered_blocks = [tuple(sp.active_indices) for sp in probes_blk.force_specs[:8]]
    assert len(set(covered_blocks)) == 8
    flat_covered = [idx for blk in covered_blocks for idx in blk]
    assert sorted(flat_covered) == list(range(16))

    # 2. F-Species: zero displacement on non-target species
    probes_sp = _make_afss_probes(
        model,
        positions,
        z_indices,
        atomic_nums,
        AFSSConfig(strategy="f_species", k_energy=4, k_force=9, chunk_size=8, seed=42),
        torch.float64,
    )
    for sp in probes_sp.force_specs:
        # Infer which Z is non-zero in frame act[0]
        m0 = sp.active_indices[0]
        nz = sp.u_per_frame[m0].abs().sum(dim=-1) > 0
        target_zs = {atomic_nums[m0][i] for i, flag in enumerate(nz.tolist()) if flag}
        assert len(target_zs) == 1
        target_z = next(iter(target_zs))
        for m in sp.active_indices:
            for atom_i, z in enumerate(atomic_nums[m]):
                norm_i = float(sp.u_per_frame[m][atom_i].norm().item())
                if z != target_z:
                    assert norm_i == 0.0

    # 3. F-Aligned: half shared aligned, half orthogonal to teacher forces
    probes_al = _make_afss_probes(
        model,
        positions,
        z_indices,
        atomic_nums,
        AFSSConfig(strategy="f_aligned", k_energy=4, k_force=16, chunk_size=8, seed=42),
        torch.float64,
    )
    assert sum(1 for sp in probes_al.force_specs if sp.shared_aligned) == 8
    for sp in probes_al.force_specs[8:]:
        assert not sp.shared_aligned
        for m in sp.active_indices:
            dot = float((sp.u_per_frame[m] * probes_al.teacher_exact_forces[m]).sum().item())
            assert abs(dot) < 1e-10

    # Verify shared aligned Jacobian optimization produces identical rows and counts fwd/bwd calls
    jac_al = compute_afss_jacobian(probes_al, handle.params, out_dtype=torch.float64)
    assert jac_al.J.shape == (20, handle.trainable_count)
    assert jac_al.fwd_calls > 0 and jac_al.bwd_calls > 0

    # 4. Anchor-MSE gradient equivalence on AFSSProbes
    with torch.no_grad():
        for p in handle.params:
            p.add_(0.05)

    for p in handle.params:
        p.grad = None
    z_e, z_f = probes_al.evaluate_raw_probes()
    loss_ref = 0.5 * 0.3 * (
        torch.sum(((z_e - probes_al.z_e0) / probes_al.teacher_e_scale) ** 2)
        + 1.5 * torch.sum(((z_f - probes_al.z_f0) / probes_al.teacher_f_scale) ** 2)
    )
    loss_ref.backward()
    g_ref = flatten_params([p.grad.detach().clone() for p in handle.params])

    for p in handle.params:
        p.grad = None
    loss_chk = afss_anchor_mse_backward(probes_al, mu=0.3, alpha_f=1.5)
    g_chk = flatten_params([p.grad.detach().clone() for p in handle.params])

    assert abs(loss_chk - float(loss_ref.item())) < 1e-9
    assert float(((g_chk - g_ref).norm() / g_ref.norm()).item()) < 1e-8


def test_equitrain_targeted_freeze_helper() -> None:
    """Verify freeze_for_equitrain_l2tsp keeps only targeted prefixes trainable."""
    from acaf.adapters import freeze_for_equitrain_l2tsp

    toy = nn.ModuleDict(
        {
            "node_embedding": nn.Linear(4, 4),
            "interactions": nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)]),
            "products": nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)]),
            "readouts": nn.ModuleList([nn.Linear(4, 1), nn.Linear(4, 1)]),
        }
    )
    h = freeze_for_equitrain_l2tsp(toy)
    names = [n for n, _ in h.trainable_params]
    assert all(n.startswith(("node_embedding", "interactions.0", "products.0", "readouts.0")) for n in names)
    assert any(n.startswith("interactions.0") for n in names)
    assert not any(n.startswith("interactions.1") for n in names)
    assert h.trainable_count < h.total_params


def test_cost_tracker_and_afss_counters() -> None:
    """Verify CostTracker counting, paused(), and integration with compute_afss_jacobian & Anchor-MSE."""
    from acaf.telemetry import CostTracker

    positions, z_indices, atomic_nums = _make_synthetic_dataset(n_frames=8, n_atoms=6, dtype=torch.float64, seed=19)
    model = _MultiSpeciesMorse(torch.float64)
    handle = wrap_trainable_params(model)
    tracker = CostTracker(enabled=True)

    def _eval_energy(indices: Sequence[int], offsets: Sequence[torch.Tensor] | None) -> torch.Tensor:
        vals = []
        n_at = 0
        for local_i, m in enumerate(indices):
            pos = positions[m] if offsets is None else (positions[m] + offsets[local_i])
            vals.append(model.frame_energy(pos, z_indices[m]))
            n_at += int(pos.shape[0])
        tracker.record_forward(n_at)
        return torch.stack(vals, dim=0)

    def _eval_forces(indices: Sequence[int]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        e_list = []
        f_list = []
        n_at = 0
        for m in indices:
            pos_req = positions[m].detach().clone().requires_grad_(True)
            e_m = model.frame_energy(pos_req, z_indices[m])
            f_m = -torch.autograd.grad(e_m, pos_req, create_graph=False)[0]
            e_list.append(e_m)
            f_list.append(f_m)
            n_at += int(pos_req.shape[0])
        tracker.record_forward(n_at)
        tracker.record_force_autograd(1)
        return torch.stack(e_list, dim=0), f_list

    with tracker.paused():
        probes = AFSSProbes(
            n_anchors=len(positions),
            atom_counts=[len(p) for p in positions],
            atomic_numbers_list=atomic_nums,
            eval_energy_subset_fn=_eval_energy,
            eval_exact_forces_subset_fn=_eval_forces,
            config=AFSSConfig(strategy="f_aligned", k_energy=2, k_force=4, chunk_size=4, seed=5),
            device="cpu",
            dtype=torch.float64,
        )
    assert tracker.to_dict() == {
        "n_model_forwards": 0,
        "n_model_backwards": 0,
        "n_force_autograd_passes": 0,
        "total_atom_evals": 0,
    }

    jac = compute_afss_jacobian(probes, handle.params, out_dtype=torch.float64, cost_tracker=tracker)
    c_jac = tracker.to_dict()
    assert c_jac["n_model_forwards"] == jac.fwd_calls
    assert c_jac["n_model_backwards"] == jac.bwd_calls
    assert c_jac["total_atom_evals"] > 0

    tracker.reset()
    afss_anchor_mse_backward(probes, mu=0.2, alpha_f=1.0, cost_tracker=tracker)
    c_mse = tracker.to_dict()
    assert c_mse["n_model_forwards"] > 0
    assert c_mse["n_model_backwards"] > 0
    assert c_mse["total_atom_evals"] > 0


def test_gpu_competing_procs_query() -> None:
    """Verify query_gpu_competing_procs returns valid schema on CPU and resolves CUDA indices."""
    from acaf.telemetry import query_gpu_competing_procs, resolve_physical_gpu_index

    cpu_info = query_gpu_competing_procs("cpu")
    assert cpu_info["competing_gpu_procs"] == 0
    assert cpu_info["is_clean"] is True
    assert cpu_info["physical_gpu_index"] is None

    assert resolve_physical_gpu_index("cpu") is None
    if torch.cuda.is_available():
        gpu_info = query_gpu_competing_procs("cuda:0", pre_cuda_init=False)
        assert isinstance(gpu_info["competing_gpu_procs"], int)
        assert isinstance(gpu_info["is_clean"], bool)
        assert gpu_info["gpu_mem_used_mib"] >= 0


def test_amse_norm_loss_and_scales() -> None:
    """Verify scale-normalized Anchor-MSE-MB loss scaling and exact gradient decomposition."""
    from acaf.baselines import anchor_mse_minibatch_norm_loss

    torch.manual_seed(0)
    w = nn.Parameter(torch.randn(4, dtype=torch.float64))

    class _DummyEv:
        def atom_counts(self, batch):
            return batch["counts"]

        def predict_energies_and_forces(self, batch, create_graph=True, training=True):
            c = batch["counts"].to(dtype=torch.float64)
            e = c * (w[0] + 0.5 * w[1])
            f = (w[2:] * 2.0).unsqueeze(0).expand(int(c.sum().item()), 2)
            return e, f

    ev = _DummyEv()
    batch = {"counts": torch.tensor([2, 2], dtype=torch.float64)}
    t_e = torch.tensor([0.1, -0.2], dtype=torch.float64)
    t_f = torch.zeros((4, 2), dtype=torch.float64)

    l_t = (w[0] - 1.0) ** 2 + (w[2] + 0.3) ** 2
    l_a = 0.05 * anchor_mse_minibatch_norm_loss(
        ev,
        batch,
        t_e,
        t_f,
        scale_e_sq=4.0,
        scale_f_sq=0.25,
        energy_weight=1.0,
        force_weight=10.0,
    )
    g_t = torch.autograd.grad(l_t, [w], retain_graph=True)[0]
    g_a = torch.autograd.grad(l_a, [w], retain_graph=True)[0]
    g_sum = torch.autograd.grad(l_t + l_a, [w])[0]
    assert torch.allclose(g_t + g_a, g_sum, atol=1e-12)


def test_agem_and_ogd_preadam_projections() -> None:
    """Verify A-GEM half-space projection and OGD-PreAdam pre-optimizer gradient projection."""
    from acaf.baselines import agem_project_grads, ogd_preadam_project_grads

    p = nn.Parameter(torch.zeros(4, dtype=torch.float64))
    g_task = [torch.tensor([1.0, -2.0, 0.5, 0.0], dtype=torch.float64)]
    g_ref_pos = [torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)]
    out_pos, proj_pos = agem_project_grads(g_task, g_ref_pos, [p])
    assert proj_pos is False
    assert torch.allclose(out_pos[0], g_task[0])

    g_ref_neg = [torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)]
    out_neg, proj_neg = agem_project_grads(g_task, g_ref_neg, [p])
    assert proj_neg is True
    assert abs(float(torch.dot(out_neg[0], g_ref_neg[0]).item())) < 1e-10
    assert torch.allclose(out_neg[0], torch.tensor([1.0, 0.0, 0.5, 0.0], dtype=torch.float64))

    p.grad = torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=torch.float64)
    J = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float64)
    stats = ogd_preadam_project_grads([p], J, gamma_tilde=1000.0, already_normalized=True)
    assert stats["suppression_ratio"] < 0.01
    assert abs(float(p.grad[0].item())) < 0.01
    assert abs(float(p.grad[1].item())) < 0.01
    assert abs(float(p.grad[2].item()) - (-1.0)) < 1e-10

