"""Matched baseline regularizers for ACAF comparison."""
from __future__ import annotations

from typing import Callable, Sequence

import torch
import torch.nn as nn

from .adapters import flatten_params
from .anchors import AnchorProbes


def l2_tsp_penalty(params: Sequence[nn.Parameter], phi_0: torch.Tensor) -> torch.Tensor:
    """Isotropic parameter-space anchor penalty 0.5 * ||phi - phi_0||^2 (Targeted L2-SP / L2-TSP)."""
    phi = flatten_params(params)
    diff = phi - phi_0.to(device=phi.device, dtype=phi.dtype)
    return 0.5 * torch.sum(diff * diff)


def anchor_mse_loss(probes: AnchorProbes) -> torch.Tensor:
    """Online functional distillation loss 0.5 * ||z_A(phi) - z_A(phi_0)||^2."""
    z_now = probes.evaluate_probes()
    diff = z_now - probes.z_0.to(device=z_now.device, dtype=z_now.dtype)
    return 0.5 * torch.sum(diff * diff)


def anchor_mse_backward(probes: AnchorProbes, mu: float) -> float:
    """Exact chunked gradient accumulation for ``0.5 * mu * ||z_A(phi) - z_0||^2``.

    Mathematically identical to ``(mu * anchor_mse_loss(probes)).backward()`` while
    bounding peak GPU memory to a single anchor batch instead of all M anchors.
    """
    with torch.no_grad():
        r = (probes.evaluate_probes() - probes.z_0.to(device=probes.device, dtype=probes.dtype)).detach()
        loss_val = 0.5 * float(mu) * float(torch.sum(r * r).item())

    if mu == 0.0:
        return loss_val

    r_e = r[: probes.k_energy]
    r_f = r[probes.k_energy :]
    for b_idx in range(len(probes.batches)):
        if probes.k_energy > 0:
            z_e, _ = probes.evaluate_probe_parts_for_batch(b_idx, need_energy=True, need_force=False)
            assert z_e is not None
            (float(mu) * torch.sum(r_e * z_e)).backward()
        if probes.k_force > 0:
            _, z_f = probes.evaluate_probe_parts_for_batch(b_idx, need_energy=False, need_force=True)
            assert z_f is not None
            (float(mu) * torch.sum(r_f * z_f)).backward()
    return loss_val


def anchor_mse_minibatch_loss(
    ev,
    batch: dict[str, torch.Tensor],
    teacher_e_per_atom: torch.Tensor,
    teacher_forces: torch.Tensor,
    *,
    force_weight: float = 10.0,
) -> torch.Tensor:
    """Mini-batch online distillation loss against cached teacher per-atom energies and exact forces."""
    e_pred, f_pred = ev.predict_energies_and_forces(batch, create_graph=True, training=True)
    counts = ev.atom_counts(batch).to(dtype=e_pred.dtype)
    loss_e = torch.mean((e_pred / counts - teacher_e_per_atom) ** 2)
    loss_f = torch.mean((f_pred - teacher_forces) ** 2)
    return loss_e + float(force_weight) * loss_f


@torch.no_grad()
def compute_amse_norm_scales(
    ev,
    train_frames: Sequence,
    shift_per_atom: float,
    anchor_e_per_atom: Sequence[float],
    anchor_forces_list: Sequence[torch.Tensor],
    *,
    min_scale: float = 1e-4,
) -> dict[str, float]:
    """Compute fixed Step-0 frozen scale constants for scale-normalized Anchor-MSE-MB."""
    import numpy as np

    e_sq_list: list[np.ndarray] = []
    f_sq_list: list[np.ndarray] = []
    for i in range(0, len(train_frames), 8):
        sub = train_frames[i : i + 8]
        batch = ev.collate(sub)
        with torch.enable_grad():
            e_pred, f_pred = ev.predict_energies_and_forces(batch, create_graph=False, training=False)
        counts = ev.atom_counts(batch).cpu().numpy()
        e_refs = np.array([a.get_potential_energy() for a in sub], dtype=np.float64)
        f_refs = np.concatenate([np.asarray(a.get_forces(), dtype=np.float64) for a in sub], axis=0)
        e_pa_pred = e_pred.detach().cpu().numpy() / counts + float(shift_per_atom)
        e_pa_ref = e_refs / counts
        e_sq_list.append((e_pa_pred - e_pa_ref) ** 2)
        f_sq_list.append((f_pred.detach().cpu().numpy() - f_refs).reshape(-1) ** 2)

    s_e_t0 = max(float(np.sqrt(np.mean(np.concatenate(e_sq_list)))), min_scale)
    s_f_t0 = max(float(np.sqrt(np.mean(np.concatenate(f_sq_list)))), min_scale)

    e_a_np = np.asarray(anchor_e_per_atom, dtype=np.float64)
    s_e_a0 = max(float(np.std(e_a_np)), min_scale)
    f_a_cat = torch.cat([f.detach().reshape(-1) for f in anchor_forces_list], dim=0).to(torch.float64)
    s_f_a0 = max(float(torch.sqrt(torch.mean(f_a_cat * f_a_cat)).item()), min_scale)

    return {
        "s_e_t0": s_e_t0,
        "s_f_t0": s_f_t0,
        "s_e_a0": s_e_a0,
        "s_f_a0": s_f_a0,
        "scale_e_sq": (s_e_t0 / s_e_a0) ** 2,
        "scale_f_sq": (s_f_t0 / s_f_a0) ** 2,
    }


def anchor_mse_minibatch_norm_loss(
    ev,
    batch: dict[str, torch.Tensor],
    teacher_e_per_atom: torch.Tensor,
    teacher_forces: torch.Tensor,
    *,
    scale_e_sq: float,
    scale_f_sq: float,
    energy_weight: float = 1.0,
    force_weight: float = 10.0,
) -> torch.Tensor:
    """Scale-normalized mini-batch distillation: w_E * scale_e_sq * L_{A,E} + w_F * scale_f_sq * L_{A,F}."""
    e_pred, f_pred = ev.predict_energies_and_forces(batch, create_graph=True, training=True)
    counts = ev.atom_counts(batch).to(dtype=e_pred.dtype)
    loss_e = torch.mean((e_pred / counts - teacher_e_per_atom) ** 2)
    loss_f = torch.mean((f_pred - teacher_forces) ** 2)
    return (float(energy_weight) * float(scale_e_sq)) * loss_e + (
        float(force_weight) * float(scale_f_sq)
    ) * loss_f


def compute_diagonal_fisher(
    sample_losses: Sequence[Callable[[], torch.Tensor]],
    params: Sequence[nn.Parameter],
) -> torch.Tensor:
    """Estimate empirical diagonal Fisher information over replay samples (for reEWC)."""
    d_total = sum(p.numel() for p in params)
    device = params[0].device
    fisher = torch.zeros(d_total, device=device, dtype=torch.float64)
    n_samples = max(1, len(sample_losses))
    for loss_fn in sample_losses:
        loss = loss_fn()
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        flat = torch.cat(
            [
                (torch.zeros(p.numel(), device=device, dtype=torch.float64) if g is None else g.detach().reshape(-1).to(torch.float64))
                for g, p in zip(grads, params)
            ]
        )
        fisher += flat * flat
    return (fisher / n_samples).to(dtype=params[0].dtype)


def ewc_penalty(
    params: Sequence[nn.Parameter],
    phi_0: torch.Tensor,
    fisher_diag: torch.Tensor,
) -> torch.Tensor:
    """Quadratic diagonal Fisher penalty 0.5 * sum_i F_ii (phi_i - phi_{0,i})^2."""
    phi = flatten_params(params)
    diff = phi - phi_0.to(device=phi.device, dtype=phi.dtype)
    return 0.5 * torch.sum(fisher_diag.to(device=phi.device, dtype=phi.dtype) * diff * diff)


def agem_project_grads(
    task_grads: Sequence[torch.Tensor | None],
    ref_grads: Sequence[torch.Tensor | None],
    params: Sequence[nn.Parameter],
    *,
    eps: float = 1e-12,
) -> tuple[list[torch.Tensor], bool]:
    """A-GEM episodic memory gradient projection in FP64.

    If <g_task, g_ref> < 0, projects g_task onto the half-space <g, g_ref> >= 0:
    ``g_proj = g_task - (<g_task, g_ref> / (<g_ref, g_ref> + eps)) * g_ref``.
    """
    gt_flat = torch.cat(
        [
            (torch.zeros(p.numel(), device=p.device, dtype=torch.float64) if g is None else g.detach().reshape(-1).to(torch.float64))
            for g, p in zip(task_grads, params)
        ]
    )
    gr_flat = torch.cat(
        [
            (torch.zeros(p.numel(), device=p.device, dtype=torch.float64) if g is None else g.detach().reshape(-1).to(torch.float64))
            for g, p in zip(ref_grads, params)
        ]
    )
    dot = torch.dot(gt_flat, gr_flat)
    if float(dot.item()) >= 0.0:
        out_flat = gt_flat
        projected = False
    else:
        denom = torch.dot(gr_flat, gr_flat) + float(eps)
        out_flat = gt_flat - (dot / denom) * gr_flat
        projected = True

    out_grads: list[torch.Tensor] = []
    offset = 0
    for p in params:
        n = p.numel()
        out_grads.append(out_flat[offset : offset + n].view_as(p).to(dtype=p.dtype, device=p.device))
        offset += n
    return out_grads, projected


@torch.no_grad()
def ogd_preadam_project_grads(
    params: Sequence[nn.Parameter],
    J: torch.Tensor | None,
    gamma_tilde: float,
    *,
    gram: torch.Tensor | None = None,
    already_normalized: bool = True,
) -> dict[str, float]:
    """Apply damped functional projection directly to p.grad BEFORE AdamW.step() (OGD-PreAdam)."""
    from .optimizer import woodbury_project

    if J is None or J.numel() == 0:
        return {"suppression_ratio": 1.0, "ju_norm": 0.0, "jdelta_norm": 0.0}

    g_flat = torch.cat(
        [
            (torch.zeros(p.numel(), device=p.device, dtype=p.dtype) if p.grad is None else p.grad.detach().reshape(-1))
            for p in params
        ]
    )
    g_proj, stats = woodbury_project(
        g_flat,
        J,
        gamma_tilde,
        gram=gram,
        already_normalized=already_normalized,
    )
    offset = 0
    for p in params:
        n = p.numel()
        g_slice = g_proj[offset : offset + n].view_as(p).to(dtype=p.dtype, device=p.device)
        if p.grad is None:
            p.grad = g_slice.clone()
        else:
            p.grad.copy_(g_slice)
        offset += n
    return stats
