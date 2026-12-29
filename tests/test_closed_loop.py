"""Unit tests for Closed-Loop Residual Woodbury ACAF (ACAF-CL)."""
from __future__ import annotations

import torch
import torch.nn as nn

from acaf.afss import AFSSConfig, AFSSProbes, compute_afss_jacobian
from acaf.jacobian import JacobianResult
from acaf.optimizer import ACAFConfig, ACAFOptimizer, woodbury_project


def test_woodbury_restore_kkt_stationarity_fp64() -> None:
    """Verify (I + gamma Q^T Q) Delta == u - gamma beta Q^T r to < 1e-10."""
    torch.manual_seed(0)
    k, d = 16, 48
    Q = torch.randn(k, d, dtype=torch.float64)
    u = torch.randn(d, dtype=torch.float64)
    r = torch.randn(k, dtype=torch.float64)
    gamma = 200.0
    beta = 0.35

    delta, stats = woodbury_project(
        u,
        Q,
        gamma,
        residual=r,
        restore_beta=beta,
        max_restore_ratio=None,
        already_normalized=True,
    )
    lhs = (torch.eye(d, dtype=torch.float64) + gamma * (Q.T @ Q)) @ delta
    rhs = u - gamma * beta * (Q.T @ r)
    rel_err = float((lhs - rhs).norm() / rhs.norm())
    assert rel_err < 1e-10, f"KKT residual too large: {rel_err}"
    assert stats["restore_norm"] > 0.0


def test_closed_loop_contracts_accumulated_drift() -> None:
    """On a linear anchor map, restore mode contracts accumulated drift while incremental does not."""
    torch.manual_seed(1)
    k, d = 8, 24
    Q = torch.randn(k, d, dtype=torch.float64)
    Q = Q / torch.sqrt((Q.pow(2).sum() / k))
    G = Q @ Q.T
    phi0 = torch.zeros(d, dtype=torch.float64)
    dphi_init = torch.randn(d, dtype=torch.float64) * 0.5
    r0 = Q @ dphi_init
    assert float(r0.norm()) > 0.5

    def _run(mode: str) -> list[float]:
        p = nn.Parameter(dphi_init.clone())
        opt = ACAFOptimizer(
            [p],
            phi0,
            lr=1e-2,
            config=ACAFConfig(
                gamma_tilde=200.0,
                mode=mode,
                restore_beta=0.35,
                max_restore_ratio=None,
                already_normalized=True,
            ),
        )
        jac = JacobianResult(
            J=Q,
            gram=G,
            trace_mean=1.0,
            cond=1.0,
            zero_col_fraction=0.0,
            build_time_s=0.0,
            peak_vram_mb=0.0,
            fwd_calls=0,
            bwd_calls=0,
        )
        opt.set_jacobian(jac, true_residual=r0)
        norms = []
        for _ in range(15):
            # Zero task gradient isolates drift restoration behavior.
            p.grad = torch.zeros_like(p)
            opt.step()
            norms.append(float((Q @ (p.detach() - phi0)).norm().item()))
        return norms

    cl_norms = _run("restore")
    ol_norms = _run("incremental")
    assert all(cl_norms[i + 1] < cl_norms[i] for i in range(len(cl_norms) - 1)), cl_norms
    assert cl_norms[-1] < 0.05 * float(r0.norm().item()), cl_norms
    assert abs(ol_norms[-1] - float(r0.norm().item())) < 1e-10, ol_norms


def test_exact_normalized_residual_matches_fd_and_linearized_jacobian() -> None:
    """Verify sign, magnitude, and Gram normalization of evaluate_exact_normalized_residual."""
    torch.manual_seed(7)
    n_anchors = 4
    atom_counts = [5, 6, 4, 5]
    zs_list = [[14] * c for c in atom_counts]
    coords_0 = [torch.randn(c, 3, dtype=torch.float64) for c in atom_counts]
    # Smooth quadratic + cubic nonlinear energy surface parameterized by phi in R^12.
    d_param = 12
    phi = nn.Parameter(torch.randn(d_param, dtype=torch.float64) * 0.2)
    phi_init = phi.detach().clone()
    feat_weights = [torch.randn(d_param, c, 3, dtype=torch.float64) * 0.3 for c in atom_counts]
    pair_weights = [torch.randn(d_param, dtype=torch.float64) * 0.2 for _ in atom_counts]

    def _energy_frame(m: int, r: torch.Tensor) -> torch.Tensor:
        lin = torch.einsum("p,pai->ai", phi, feat_weights[m])
        e_lin = torch.sum(lin * r)
        e_quad = 0.5 * torch.sum(phi * pair_weights[m]) * torch.sum(r.pow(2)) / atom_counts[m]
        e_cub = 0.05 * torch.sum(r.pow(3)) * (phi[0] + 0.3 * phi[1]) / atom_counts[m]
        return e_lin + e_quad + e_cub

    def _eval_energy_subset(indices, offsets):
        outs = []
        for pos, m in enumerate(indices):
            r = coords_0[m] if offsets is None else (coords_0[m] + offsets[pos])
            outs.append(_energy_frame(m, r))
        return torch.stack(outs, dim=0)

    def _eval_exact_forces_subset(indices):
        es, fs = [], []
        for m in indices:
            r = coords_0[m].detach().clone().requires_grad_(True)
            e = _energy_frame(m, r)
            f = -torch.autograd.grad(e, r, create_graph=False)[0]
            es.append(e)
            fs.append(f)
        return torch.stack(es, dim=0), fs

    cfg = AFSSConfig(
        strategy="f_structblock",
        k_energy=4,
        k_force=8,
        alpha_f=1.0,
        fd_step=1e-4,
        n_blocks=2,
        chunk_size=2,
        seed=42,
    )
    probes = AFSSProbes(
        n_anchors=n_anchors,
        atom_counts=atom_counts,
        atomic_numbers_list=zs_list,
        eval_energy_subset_fn=_eval_energy_subset,
        eval_exact_forces_subset_fn=_eval_exact_forces_subset,
        config=cfg,
        device="cpu",
        dtype=torch.float64,
    )
    jac = compute_afss_jacobian(probes, [phi], out_dtype=torch.float64)
    z0_norm = probes.evaluate_normalized_probes().detach().clone()

    # Apply a small perturbation dphi and compare exact residual vs FD residual vs J @ dphi.
    dphi = torch.randn(d_param, dtype=torch.float64) * 1e-4
    with torch.no_grad():
        phi.copy_(phi_init + dphi)

    r_exact = probes.evaluate_exact_normalized_residual()
    r_fd = probes.evaluate_normalized_probes().detach() - z0_norm
    r_lin = jac.J @ dphi

    rel_exact_vs_fd = float((r_exact - r_fd).norm() / r_exact.norm())
    rel_exact_vs_lin = float((r_exact - r_lin).norm() / r_exact.norm())
    cos_exact_vs_lin = float(torch.nn.functional.cosine_similarity(r_exact, r_lin, dim=0).item())
    assert rel_exact_vs_fd < 1e-2, f"exact vs FD mismatch: {rel_exact_vs_fd}"
    assert rel_exact_vs_lin < 1e-2, f"exact vs J@dphi mismatch: {rel_exact_vs_lin}"
    assert cos_exact_vs_lin > 0.9999, f"cosine too low: {cos_exact_vs_lin}"


def test_beta_zero_matches_open_loop_exact() -> None:
    """Verify restore mode with beta=0 reproduces open-loop incremental mode identically."""
    torch.manual_seed(11)
    k, d = 8, 24
    Q = torch.randn(k, d, dtype=torch.float64)
    Q = Q / torch.sqrt((Q.pow(2).sum() / k))
    G = Q @ Q.T
    phi0 = torch.zeros(d, dtype=torch.float64)
    phi_init = torch.randn(d, dtype=torch.float64) * 0.5
    r0 = Q @ (phi_init - phi0)
    assert float(r0.norm()) > 0.5

    jac = JacobianResult(
        J=Q,
        gram=G,
        trace_mean=1.0,
        cond=1.0,
        zero_col_fraction=0.0,
        build_time_s=0.0,
        peak_vram_mb=0.0,
        fwd_calls=0,
        bwd_calls=0,
    )

    p_cl = nn.Parameter(phi_init.clone())
    p_ol = nn.Parameter(phi_init.clone())
    opt_cl = ACAFOptimizer(
        [p_cl],
        phi0,
        lr=1e-2,
        config=ACAFConfig(
            gamma_tilde=200.0,
            mode="restore",
            restore_beta=0.0,
            max_restore_ratio=None,
            already_normalized=True,
        ),
    )
    opt_ol = ACAFOptimizer(
        [p_ol],
        phi0,
        lr=1e-2,
        config=ACAFConfig(
            gamma_tilde=200.0,
            mode="incremental",
            already_normalized=True,
        ),
    )
    opt_cl.set_jacobian(jac, true_residual=r0)
    opt_ol.set_jacobian(jac)

    for _ in range(10):
        g = torch.randn(d, dtype=torch.float64)
        p_cl.grad = g.clone()
        p_ol.grad = g.clone()
        opt_cl.step()
        opt_ol.step()

    assert torch.allclose(p_cl.detach(), p_ol.detach(), atol=1e-12, rtol=1e-12), (
        f"Max diff: {(p_cl - p_ol).abs().max().item()}"
    )


def test_anchor_residual_zero_create_graph_true() -> None:
    """Verify evaluate_exact_normalized_residual makes zero create_graph=True autograd calls."""
    torch.manual_seed(17)
    n_anchors = 4
    atom_counts = [5, 6, 4, 5]
    zs_list = [[14] * c for c in atom_counts]
    coords_0 = [torch.randn(c, 3, dtype=torch.float64) for c in atom_counts]
    d_param = 12
    phi = nn.Parameter(torch.randn(d_param, dtype=torch.float64) * 0.2)
    feat_weights = [torch.randn(d_param, c, 3, dtype=torch.float64) * 0.3 for c in atom_counts]
    pair_weights = [torch.randn(d_param, dtype=torch.float64) * 0.2 for _ in atom_counts]

    def _energy_frame(m: int, r: torch.Tensor) -> torch.Tensor:
        lin = torch.einsum("p,pai->ai", phi, feat_weights[m])
        e_lin = torch.sum(lin * r)
        e_quad = 0.5 * torch.sum(phi * pair_weights[m]) * torch.sum(r.pow(2)) / atom_counts[m]
        e_cub = 0.05 * torch.sum(r.pow(3)) * (phi[0] + 0.3 * phi[1]) / atom_counts[m]
        return e_lin + e_quad + e_cub

    def _eval_energy_subset(indices, offsets):
        outs = []
        for pos, m in enumerate(indices):
            r = coords_0[m] if offsets is None else (coords_0[m] + offsets[pos])
            outs.append(_energy_frame(m, r))
        return torch.stack(outs, dim=0)

    def _eval_exact_forces_subset(indices):
        es, fs = [], []
        for m in indices:
            r = coords_0[m].detach().clone().requires_grad_(True)
            e = _energy_frame(m, r)
            f = -torch.autograd.grad(e, r, create_graph=False)[0]
            es.append(e)
            fs.append(f)
        return torch.stack(es, dim=0), fs

    cfg = AFSSConfig(
        strategy="f_structblock",
        k_energy=4,
        k_force=8,
        alpha_f=1.0,
        fd_step=1e-4,
        n_blocks=2,
        chunk_size=2,
        seed=42,
    )
    probes = AFSSProbes(
        n_anchors=n_anchors,
        atom_counts=atom_counts,
        atomic_numbers_list=zs_list,
        eval_energy_subset_fn=_eval_energy_subset,
        eval_exact_forces_subset_fn=_eval_exact_forces_subset,
        config=cfg,
        device="cpu",
        dtype=torch.float64,
    )
    _ = compute_afss_jacobian(probes, [phi], out_dtype=torch.float64)

    orig_grad = torch.autograd.grad
    recorded_create_graph: list[bool] = []

    def _wrapped_grad(*args, **kwargs):
        recorded_create_graph.append(bool(kwargs.get("create_graph", False)))
        return orig_grad(*args, **kwargs)

    torch.autograd.grad = _wrapped_grad
    try:
        r_exact = probes.evaluate_exact_normalized_residual()
    finally:
        torch.autograd.grad = orig_grad

    assert r_exact.shape == (cfg.k_energy + cfg.k_force,)
    assert not r_exact.requires_grad
    assert len(recorded_create_graph) >= n_anchors, recorded_create_graph
    assert all(cg is False for cg in recorded_create_graph), recorded_create_graph


def test_residual_directed_refresh_capture_orthogonality_and_consistency() -> None:
    """Verify 100% E/F residual capture, orthogonality, zero create_graph=True, and 3-block Jacobian consistency."""
    torch.manual_seed(23)
    n_anchors = 8
    atom_counts = [4, 5, 6, 4, 5, 3, 6, 5]
    zs_list = [[14] * c for c in atom_counts]
    coords_0 = [torch.randn(c, 3, dtype=torch.float64) for c in atom_counts]
    d_param = 16
    phi = nn.Parameter(torch.randn(d_param, dtype=torch.float64) * 0.2)
    phi_0 = phi.detach().clone()
    feat_weights = [torch.randn(d_param, c, 3, dtype=torch.float64) * 0.3 for c in atom_counts]
    pair_weights = [torch.randn(d_param, dtype=torch.float64) * 0.2 for _ in atom_counts]

    def _energy_frame(m: int, r: torch.Tensor) -> torch.Tensor:
        lin = torch.einsum("p,pai->ai", phi, feat_weights[m])
        e_lin = torch.sum(lin * r)
        e_quad = 0.5 * torch.sum(phi * pair_weights[m]) * torch.sum(r.pow(2)) / atom_counts[m]
        e_cub = 0.05 * torch.sum(r.pow(3)) * (phi[0] + 0.3 * phi[1]) / atom_counts[m]
        return e_lin + e_quad + e_cub

    def _eval_energy_subset(indices, offsets):
        outs = []
        for pos, m in enumerate(indices):
            r = coords_0[m] if offsets is None else (coords_0[m] + offsets[pos])
            outs.append(_energy_frame(m, r))
        return torch.stack(outs, dim=0)

    def _eval_exact_forces_subset(indices):
        es, fs = [], []
        for m in indices:
            r = coords_0[m].detach().clone().requires_grad_(True)
            e = _energy_frame(m, r)
            f = -torch.autograd.grad(e, r, create_graph=False)[0]
            es.append(e)
            fs.append(f)
        return torch.stack(es, dim=0), fs

    k_e = 4
    k_f = 2 * n_anchors
    cfg = AFSSConfig(
        strategy="f_structblock",
        k_energy=k_e,
        k_force=k_f,
        alpha_f=1.0,
        fd_step=1e-4,
        n_blocks=4,
        chunk_size=4,
        seed=42,
    )
    probes = AFSSProbes(
        n_anchors=n_anchors,
        atom_counts=atom_counts,
        atomic_numbers_list=zs_list,
        eval_energy_subset_fn=_eval_energy_subset,
        eval_exact_forces_subset_fn=_eval_exact_forces_subset,
        config=cfg,
        device="cpu",
        dtype=torch.float64,
    )

    # Move parameters significantly away from phi_0 to create rich non-zero residuals.
    with torch.no_grad():
        phi.copy_(phi_0 + torch.randn(d_param, dtype=torch.float64) * 0.05)
    phi_1 = phi.detach().clone()

    for rand_mode in ("block8", "single_orth"):
        with torch.no_grad():
            phi.copy_(phi_1)

        orig_grad = torch.autograd.grad
        recorded_cg: list[bool] = []

        def _wrapped_grad(*args, **kwargs):
            recorded_cg.append(bool(kwargs.get("create_graph", False)))
            return orig_grad(*args, **kwargs)

        torch.autograd.grad = _wrapped_grad
        try:
            e_cur_pa, f_cur = probes.evaluate_current_exact_ef()
            diag = probes.update_residual_directed_probes(
                e_cur_pa, f_cur, rand_mode=rand_mode, rand_seed=123
            )
            jac = compute_afss_jacobian(probes, [phi], out_dtype=torch.float64)
            r_1 = probes.evaluate_exact_normalized_residual(e_cur_pa=e_cur_pa, f_cur=f_cur)
        finally:
            torch.autograd.grad = orig_grad

        assert len(recorded_cg) > 0 and all(cg is False for cg in recorded_cg), recorded_cg

        # 1. Verify 100% energy and force residual norm capture.
        raw_r_e_sq = float(((r_1[:k_e] * probes.gram_scale_e).pow(2).sum()).item())
        raw_r_f_res_sq = float(((r_1[k_e : k_e + n_anchors] * probes.gram_scale_f_res).pow(2).sum()).item())
        assert abs(raw_r_e_sq - diag["de_norm_sq"]) <= 1e-12 * max(1.0, diag["de_norm_sq"]), (
            rand_mode,
            raw_r_e_sq,
            diag["de_norm_sq"],
        )
        assert abs(raw_r_f_res_sq - diag["sum_rho_sq"]) <= 1e-12 * max(1.0, diag["sum_rho_sq"]), (
            rand_mode,
            raw_r_f_res_sq,
            diag["sum_rho_sq"],
        )

        # 2. Verify exact orthogonality & unit RMS for single_orth.
        if rand_mode == "single_orth":
            assert diag["max_abs_orth_dot"] < 1e-12, diag["max_abs_orth_dot"]
            for m in range(n_anchors):
                u_res = probes.force_specs[m].u_per_frame[m]
                u_rand = probes.force_specs[n_anchors + m].u_per_frame[m]
                rms_res = float(torch.sqrt(u_res.pow(2).sum(dim=-1).mean()).item())
                rms_rand = float(torch.sqrt(u_rand.pow(2).sum(dim=-1).mean()).item())
                dot = abs(float((u_res * u_rand).sum().item()))
                assert abs(rms_res - 1.0) < 1e-12
                assert abs(rms_rand - 1.0) < 1e-12
                assert dot < 1e-12, (m, dot)

        # 3. Verify 3-block Jacobian-residual linearization consistency after perturbation.
        dphi = torch.randn(d_param, dtype=torch.float64) * 1e-4
        with torch.no_grad():
            phi.copy_(phi_1 + dphi)
        r_2 = probes.evaluate_exact_normalized_residual()
        dr_exact = r_2 - r_1
        dr_lin = jac.J @ dphi
        rel_err = float((dr_exact - dr_lin).norm() / dr_exact.norm())
        cos_sim = float(torch.nn.functional.cosine_similarity(dr_exact, dr_lin, dim=0).item())
        assert rel_err < 1e-2, f"{rand_mode} rel_err too high: {rel_err}"
        assert cos_sim > 0.9999, f"{rand_mode} cosine too low: {cos_sim}"

        # Verify FD probes and exact residual agree on 3-block scaling.
        r_fd = probes.evaluate_normalized_probes().detach() - (
            torch.cat(
                [
                    probes.z_e0 / probes.gram_scale_e,
                    probes.z_f0[:n_anchors] / probes.gram_scale_f_res,
                    probes.z_f0[n_anchors:] / probes.gram_scale_f_rand,
                ],
                dim=0,
            )
        )
        rel_fd = float((r_2 - r_fd).norm() / r_2.norm())
        assert rel_fd < 1e-2, f"{rand_mode} FD vs exact residual mismatch: {rel_fd}"


def test_rot_fast_isomorphic_control_orthogonality_and_no_create_graph():
    """Verify rot_fast keeps exact 3-block single_orth layout without aligning to residuals."""
    torch.manual_seed(17)
    n_anchors, d_param, k_e, k_f = 4, 32, 2, 8
    atom_counts = [3, 4, 3, 5]
    zs_list = [torch.full((n,), 14, dtype=torch.long) for n in atom_counts]
    w_e = torch.randn(n_anchors, d_param, dtype=torch.float64)
    w_f = [torch.randn(n * 3, d_param, dtype=torch.float64) for n in atom_counts]
    phi = (torch.randn(d_param, dtype=torch.float64) * 0.25).requires_grad_(True)

    def _eval_energy_subset(indices, offsets=None):
        vals = []
        for idx, m in enumerate(indices):
            u_off = torch.zeros(atom_counts[m] * 3, dtype=torch.float64) if offsets is None else offsets[idx].reshape(-1)
            e_m = (w_e[m] @ phi) * atom_counts[m] - (u_off @ (w_f[m] @ phi))
            vals.append(e_m)
        return torch.stack(vals, dim=0)

    def _eval_exact_forces_subset(indices):
        es = _eval_energy_subset(indices, None)
        fs = [(w_f[m] @ phi).reshape(atom_counts[m], 3) for m in indices]
        return es, fs

    cfg = AFSSConfig(
        strategy="f_structblock", k_energy=k_e, k_force=k_f, alpha_f=1.0,
        fd_step=1e-4, n_blocks=2, chunk_size=4, seed=42,
    )
    probes = AFSSProbes(
        n_anchors=n_anchors, atom_counts=atom_counts, atomic_numbers_list=zs_list,
        eval_energy_subset_fn=_eval_energy_subset,
        eval_exact_forces_subset_fn=_eval_exact_forces_subset,
        config=cfg, device="cpu", dtype=torch.float64,
    )
    # Perturb phi so residuals are strictly non-zero
    with torch.no_grad():
        phi.add_(torch.randn(d_param, dtype=torch.float64) * 0.2)
    e_cur_pa, f_cur = probes.evaluate_current_exact_ef()
    diag = probes.update_residual_directed_probes(
        e_cur_pa, f_cur, rand_mode="single_orth", rand_seed=99, use_residual_directions=False
    )
    assert diag["max_abs_orth_dot"] < 1e-12
    assert probes.force_block_split == n_anchors
    cosines = []
    for m in range(n_anchors):
        u_b2 = probes.force_specs[m].u_per_frame[m].reshape(-1)
        f_res = (f_cur[m] - probes.teacher_exact_forces[m]).reshape(-1)
        cos = abs(float(torch.nn.functional.cosine_similarity(u_b2, f_res, dim=0).item()))
        cosines.append(cos)
        assert abs(float((u_b2 * probes.force_specs[n_anchors + m].u_per_frame[m].reshape(-1)).sum().item())) < 1e-12
    assert max(cosines) < 0.99, f"rot_fast unexpectedly aligned with residuals: {cosines}"
