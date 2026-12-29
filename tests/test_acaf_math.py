"""Mathematical and engineering verification tests (Tests 1-4) for ACAF."""
from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn

from acaf.adapters import flatten_params, wrap_trainable_params
from acaf.anchors import AnchorProbes, ProbeConfig
from acaf.jacobian import compute_jacobian
from acaf.optimizer import ACAFConfig, ACAFOptimizer, woodbury_project


def _make_synthetic_jacobian(k: int = 16, d: int = 256, cond_scale: float = 1e2, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(k, k, generator=gen, dtype=torch.float64))
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=gen, dtype=torch.float64))
    s = torch.logspace(0.0, -math.log10(cond_scale), steps=k, dtype=torch.float64)
    return (u * s.unsqueeze(0)) @ q.T


def test_1_row_space_suppression_monotonic_and_exact_spectrum() -> None:
    """Test 1: ||J Delta|| / ||J u|| decreases strictly monotonically with gamma_tilde."""
    for cond_scale in (10.0, 1e3):
        J64 = _make_synthetic_jacobian(k=16, d=256, cond_scale=cond_scale, seed=7)
        J32 = J64.to(torch.float32)
        gen = torch.Generator().manual_seed(11)
        coeffs = torch.randn(16, generator=gen, dtype=torch.float64)
        u64 = J64.T @ coeffs
        u32 = u64.to(torch.float32)

        gammas = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1e4]
        ratios: list[float] = []
        for g in gammas:
            delta, stats = woodbury_project(u32, J32, g)
            ratios.append(stats["suppression_ratio"])

            # Verify exact spectral singular value damping 1 / (1 + gamma_eff * sigma_i^2)
            if g > 0.0:
                u_svd, s_svd, vt_svd = torch.linalg.svd(J64, full_matrices=False)
                trace_mean = float((s_svd.pow(2).sum() / J64.shape[0]).item())
                gamma_eff = g / (trace_mean + 1e-12)
                expected_delta = u64 - vt_svd.T @ (
                    (gamma_eff * s_svd.pow(2) / (1.0 + gamma_eff * s_svd.pow(2))) * (vt_svd @ u64)
                )
                err = float((delta.to(torch.float64) - expected_delta).abs().max().item())
                assert err < 1e-5, f"Spectral mismatch {err} at gamma={g}, cond={cond_scale}"

        for a, b in zip(ratios[:-1], ratios[1:]):
            assert b < a, f"Non-monotonic suppression ratios: {ratios}"
        assert ratios[-1] < 5e-2 * (cond_scale / 100.0 + 1.0)


def test_2_null_space_preservation() -> None:
    """Test 2: When J u = 0, Delta equals u within floating-point tolerance."""
    J64 = _make_synthetic_jacobian(k=16, d=256, cond_scale=100.0, seed=19)
    gen = torch.Generator().manual_seed(23)
    raw = torch.randn(256, generator=gen, dtype=torch.float64)
    # Project out row space of J64 cleanly via QR basis
    q, _ = torch.linalg.qr(J64.T)
    u_null64 = raw - q @ (q.T @ raw)
    assert float((J64 @ u_null64).norm().item()) < 1e-13

    for gamma in (0.0, 1.0, 1e3, 1e6):
        delta64, _ = woodbury_project(u_null64, J64, gamma)
        assert float((delta64 - u_null64).abs().max().item()) < 1e-12

        delta32, _ = woodbury_project(u_null64.to(torch.float32), J64.to(torch.float32), gamma)
        assert float((delta32 - u_null64.to(torch.float32)).abs().max().item()) < 1e-6


def test_3_exact_degeneration_gamma_zero() -> None:
    """Test 3: gamma_tilde=0 matches plain AdamW identically across multiple steps."""
    torch.manual_seed(42)
    m_acaf = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    m_adam = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    m_adam.load_state_dict(m_acaf.state_dict())

    handle = wrap_trainable_params(m_acaf)
    opt_acaf = ACAFOptimizer(
        handle.params,
        handle.phi_0,
        lr=1e-2,
        config=ACAFConfig(gamma_tilde=0.0, weight_decay_to_phi0=0.0),
    )
    opt_adam = torch.optim.AdamW(m_adam.parameters(), lr=1e-2, weight_decay=0.0)

    J_dummy = _make_synthetic_jacobian(k=8, d=handle.trainable_count, cond_scale=10.0, seed=3).to(torch.float32)
    from acaf.jacobian import JacobianResult

    opt_acaf.set_jacobian(
        JacobianResult(
            J=J_dummy,
            gram=(J_dummy.double() @ J_dummy.double().T),
            trace_mean=1.0,
            cond=10.0,
            zero_col_fraction=0.0,
            build_time_s=0.0,
            peak_vram_mb=0.0,
        )
    )

    x = torch.randn(12, 8)
    y = torch.randn(12, 1)
    for _ in range(15):
        opt_acaf.zero_grad()
        loss_a = nn.functional.mse_loss(m_acaf(x), y)
        loss_a.backward()
        opt_acaf.step()

        opt_adam.zero_grad()
        loss_b = nn.functional.mse_loss(m_adam(x), y)
        loss_b.backward()
        opt_adam.step()

    diff = float((flatten_params(handle.params) - flatten_params(list(m_adam.parameters()))).abs().max().item())
    assert diff < 1e-7, f"gamma=0 diverged from AdamW by {diff}"


def test_4a_post_adamw_vs_pre_adamw_projection() -> None:
    """Test 4A: Pre-AdamW gradient projection leaks via v_t rescaling; post-AdamW stays bounded."""
    torch.manual_seed(5)
    d = 64
    k = 8
    J = _make_synthetic_jacobian(k=k, d=d, cond_scale=5.0, seed=5).to(torch.float64)
    q_row, _ = torch.linalg.qr(J.T)  # orthonormal basis for row(J)

    def _run(mode: str) -> float:
        phi_init = torch.zeros(d, dtype=torch.float64)
        p = nn.Parameter(phi_init.clone())
        if mode == "post":
            opt = ACAFOptimizer(
                [p],
                phi_init,
                lr=5e-2,
                config=ACAFConfig(gamma_tilde=1e4, mode="incremental"),
            )
            from acaf.jacobian import JacobianResult

            opt.set_jacobian(
                JacobianResult(
                    J=J,
                    gram=J @ J.T,
                    trace_mean=float(torch.trace(J @ J.T).item() / k),
                    cond=5.0,
                    zero_col_fraction=0.0,
                    build_time_s=0.0,
                    peak_vram_mb=0.0,
                )
            )
        else:
            adam = torch.optim.AdamW([p], lr=5e-2, weight_decay=0.0)

        # Anisotropic gradient scales across coordinates trigger AdamW preconditioning drift.
        scales = torch.logspace(0.0, 3.0, steps=d, dtype=torch.float64)
        for step in range(25):
            g_raw = scales * torch.sin(torch.arange(d, dtype=torch.float64) + 0.3 * step)
            if mode == "post":
                opt.zero_grad()
                p.grad = g_raw
                opt.step()
            else:
                adam.zero_grad()
                # Pre-AdamW orthogonal gradient projection onto ker(J)
                g_proj = g_raw - q_row @ (q_row.T @ g_raw)
                p.grad = g_proj
                adam.step()
        return float((J @ (p.detach() - phi_init)).norm().item())

    drift_pre = _run("pre")
    drift_post = _run("post")
    assert drift_pre > 1e-2, f"Expected pre-AdamW leak, got {drift_pre}"
    assert drift_post < 1e-3 * drift_pre, f"Post-AdamW drift {drift_post} not suppressed vs pre {drift_pre}"


def test_4b_analytic_morse_potential_fd_jacobian_convergence() -> None:
    """Test 4B: Coordinate FD force Jacobian converges at O(h^2) to exact 2nd-order autograd in FP64."""

    class MorseCluster(nn.Module):
        def __init__(self, dtype: torch.dtype) -> None:
            super().__init__()
            self.d_e = nn.Parameter(torch.tensor(0.8, dtype=dtype))
            self.alpha = nn.Parameter(torch.tensor(1.5, dtype=dtype))
            self.r_eq = nn.Parameter(torch.tensor(2.1, dtype=dtype))

        def forward(self, pos: torch.Tensor) -> torch.Tensor:
            diff = pos.unsqueeze(1) - pos.unsqueeze(0)
            dist = torch.sqrt((diff * diff).sum(-1) + 1e-12)
            mask = torch.triu(torch.ones_like(dist), diagonal=1)
            exp_term = torch.exp(-self.alpha * (dist - self.r_eq))
            pair_e = self.d_e * ((1.0 - exp_term) ** 2 - 1.0)
            return 0.5 * torch.sum(mask * pair_e)

    gen = torch.Generator().manual_seed(99)
    pos0 = torch.randn(12, 3, generator=gen, dtype=torch.float64) * 1.4
    u_dir = torch.randn(12, 3, generator=gen, dtype=torch.float64)
    u_dir = u_dir / torch.sqrt(torch.mean(u_dir.pow(2).sum(dim=-1)))

    # Exact mixed 2nd-order autograd Jacobian: d/dphi [ -(u . grad_R E) / sqrt(N) ]
    m64 = MorseCluster(torch.float64)
    pos_req = pos0.clone().requires_grad_(True)
    e0 = m64(pos_req)
    grad_r = torch.autograd.grad(e0, pos_req, create_graph=True)[0]
    exact_probe = -(grad_r * u_dir).sum() / (12.0 ** 0.5)
    j_exact = torch.stack(torch.autograd.grad(exact_probe, list(m64.parameters())))

    errs_fp64: list[float] = []
    steps = [1e-2, 5e-3, 2e-3, 1e-3, 5e-4]
    for h in steps:
        e_p = m64(pos0 + h * u_dir)
        e_m = m64(pos0 - h * u_dir)
        fd_probe = -(e_p - e_m) / (2.0 * h * (12.0 ** 0.5))
        j_fd = torch.stack(torch.autograd.grad(fd_probe, list(m64.parameters())))
        rel_err = float(((j_fd - j_exact).norm() / j_exact.norm()).item())
        errs_fp64.append(rel_err)

    # Central FD has O(h^2) truncation error before roundoff: 1e-2 -> 1e-3 drops by ~100x
    assert errs_fp64[0] > errs_fp64[2] > errs_fp64[4]
    assert errs_fp64[-1] < 1e-6, f"Expected <1e-6 rel err in FP64, got {errs_fp64}"

    # Verify FP32 roundoff floor behavior (should stay bounded at optimal h ~ 2e-3..5e-3)
    m32 = MorseCluster(torch.float32)
    pos32 = pos0.to(torch.float32)
    u32 = u_dir.to(torch.float32)
    errs_fp32: list[float] = []
    for h in steps:
        e_p = m32(pos32 + h * u32)
        e_m = m32(pos32 - h * u32)
        fd_probe32 = -(e_p - e_m) / (2.0 * h * (12.0 ** 0.5))
        j_fd32 = torch.stack(torch.autograd.grad(fd_probe32, list(m32.parameters())))
        errs_fp32.append(float(((j_fd32.double() - j_exact).norm() / j_exact.norm()).item()))
    assert min(errs_fp32) < 5e-3, f"Unexpectedly high FP32 FD error across h sweep: {errs_fp32}"


def test_4c_engineering_checks_chunked_gpu_restore_and_lora_b0() -> None:
    """Test 4C: Chunked vs unchunked Jacobian, GPU consistency, damped Restore, and LoRA B=0 degeneracy."""

    class ToyPotential(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.W0 = nn.Parameter(torch.randn(6, 4) * 0.1, requires_grad=False)
            self.lora_A = nn.Parameter(torch.randn(4, 4))
            self.lora_B = nn.Parameter(torch.zeros(6, 4))

        def forward(self, pos: torch.Tensor) -> torch.Tensor:
            w = self.W0 + self.lora_B @ self.lora_A
            feat = torch.tanh(pos @ w[:3, :] + 0.1)
            return torch.sum(feat @ w[3:6, :].T)

    # 1. Demonstrate LoRA B=0 zero-column degeneracy and step-1 warmup resolution
    torch.manual_seed(123)
    model = ToyPotential()
    handle = wrap_trainable_params(model)
    batches = [torch.randn(6, 3), torch.randn(8, 3)]
    counts = [torch.tensor([6.0]), torch.tensor([8.0])]

    def _eval_fn(b: torch.Tensor, offset: torch.Tensor | None) -> torch.Tensor:
        pos = b if offset is None else (b + offset)
        return model(pos).reshape(1)

    probes = AnchorProbes(
        batches,
        counts,
        _eval_fn,
        ProbeConfig(k_energy=2, k_force=2, fd_step=2e-3, seed=7),
        device="cpu",
        dtype=torch.float32,
    )
    jac_t0 = compute_jacobian(probes, handle.params, chunked=True)
    # lora_A has 16 params out of 40 (40%) which MUST have zero columns at B=0
    assert jac_t0.zero_col_fraction >= 0.40 - 1e-6

    with torch.no_grad():
        model.lora_B.add_(0.05)

    jac_chunked = compute_jacobian(probes, handle.params, chunked=True)
    jac_full = compute_jacobian(probes, handle.params, chunked=False)
    assert jac_chunked.zero_col_fraction == 0.0
    rel_diff = float(((jac_chunked.J - jac_full.J).norm() / jac_full.J.norm()).item())
    assert rel_diff < 1e-5, f"Chunked vs full Jacobian relative diff {rel_diff}"

    # 2. ACAF-Restore reduces injected residual monotonically without overshoot under damping
    r = torch.tensor([0.4, -0.3, 0.25, -0.15], dtype=torch.float64)
    u_zero = torch.zeros(handle.trainable_count, dtype=torch.float32)
    r_norms = [float(r.norm().item())]
    for _ in range(20):
        delta, _ = woodbury_project(
            u_zero,
            jac_chunked.J,
            gamma_tilde=50.0,
            residual=r,
            restore_beta=0.3,
            max_restore_ratio=None,
        )
        r = r + jac_chunked.J.double() @ delta.double()
        r_norms.append(float(r.norm().item()))
    assert r_norms[-1] < 0.1 * r_norms[0]
    assert all(b <= a + 1e-12 for a, b in zip(r_norms[:-1], r_norms[1:]))

    # 3. GPU vs CPU consistency (if CUDA available)
    if torch.cuda.is_available():
        delta_cpu, _ = woodbury_project(torch.ones_like(u_zero) * 1e-3, jac_chunked.J, gamma_tilde=2.0, residual=r)
        delta_gpu, _ = woodbury_project(
            (torch.ones_like(u_zero) * 1e-3).cuda(),
            jac_chunked.J.cuda(),
            gamma_tilde=2.0,
            residual=r.cuda(),
        )
        assert float((delta_cpu - delta_gpu.cpu()).abs().max().item()) < 1e-6


def test_4d_chunked_anchor_mse_backward_equivalence() -> None:
    """Test 4D: anchor_mse_backward matches (mu * anchor_mse_loss).backward() identically."""
    from acaf.baselines import anchor_mse_backward, anchor_mse_loss

    torch.manual_seed(77)
    model = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))
    handle = wrap_trainable_params(model)
    batches = [torch.randn(5, 3), torch.randn(7, 3)]
    counts = [torch.tensor([5.0]), torch.tensor([7.0])]

    def _eval_fn(b: torch.Tensor, offset: torch.Tensor | None) -> torch.Tensor:
        pos = b if offset is None else (b + offset)
        return model(pos).sum().reshape(1)

    probes = AnchorProbes(
        batches,
        counts,
        _eval_fn,
        ProbeConfig(k_energy=3, k_force=3, fd_step=2e-3, seed=11),
        device="cpu",
        dtype=torch.float32,
    )
    with torch.no_grad():
        for p in handle.params:
            p.add_(0.05 * torch.randn_like(p))

    mu = 0.25
    for p in handle.params:
        p.grad = None
    loss_full = mu * anchor_mse_loss(probes)
    loss_full.backward()
    g_full = flatten_params([p.grad.detach().clone() for p in handle.params])

    for p in handle.params:
        p.grad = None
    loss_val = anchor_mse_backward(probes, mu)
    g_chunked = flatten_params([p.grad.detach().clone() for p in handle.params])

    assert abs(loss_val - float(loss_full.item())) < 1e-6
    rel_diff = float(((g_chunked - g_full).norm() / g_full.norm().clamp_min(1e-12)).item())
    assert rel_diff < 1e-5, f"Gradient mismatch: {rel_diff}"
