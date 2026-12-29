"""Low-rank functional-space Jacobian construction via chunked first-order autograd."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import torch
import torch.nn as nn

from .anchors import AnchorProbes


@dataclass
class JacobianResult:
    """Cached functional Jacobian J_A (FP32) and FP64 Gram diagnostics."""

    J: torch.Tensor
    gram: torch.Tensor
    trace_mean: float
    cond: float
    zero_col_fraction: float
    build_time_s: float
    peak_vram_mb: float
    fwd_calls: int = 0
    bwd_calls: int = 0


def _flatten_grads(
    grads: Sequence[torch.Tensor | None],
    params: Sequence[nn.Parameter],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    parts = []
    for grad, param in zip(grads, params):
        if grad is None:
            parts.append(torch.zeros(param.numel(), device=param.device, dtype=out_dtype))
        else:
            parts.append(grad.detach().reshape(-1).to(dtype=out_dtype))
    return torch.cat(parts, dim=0)


def compute_jacobian(
    source: AnchorProbes | Callable[[], torch.Tensor],
    params: Sequence[nn.Parameter],
    *,
    chunked: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> JacobianResult:
    """Build J_A = d z_A(phi) / d phi of shape (k, d) using 1st-order autograd.

    When ``source`` is an :class:`AnchorProbes` instance and ``chunked=True``,
    gradients are accumulated over anchor batches one batch at a time so peak
    VRAM scales with a single batch rather than all M anchors simultaneously.
    """
    if not params:
        raise ValueError("compute_jacobian requires at least one trainable parameter")

    device = params[0].device
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base_mem = torch.cuda.memory_allocated(device)
    else:
        base_mem = 0

    t0 = time.perf_counter()
    rows: list[torch.Tensor] = []

    if isinstance(source, AnchorProbes) and chunked:
        d_total = sum(p.numel() for p in params)
        acc = torch.zeros((source.k_total, d_total), device=device, dtype=out_dtype)
        for b_idx in range(len(source.batches)):
            if source.k_energy > 0:
                z_e, _ = source.evaluate_probe_parts_for_batch(b_idx, need_energy=True, need_force=False)
                assert z_e is not None
                for j in range(source.k_energy):
                    grads = torch.autograd.grad(
                        z_e[j],
                        params,
                        retain_graph=(j + 1 < source.k_energy),
                        create_graph=False,
                        allow_unused=True,
                    )
                    acc[j].add_(_flatten_grads(grads, params, out_dtype))
            if source.k_force > 0:
                _, z_f = source.evaluate_probe_parts_for_batch(b_idx, need_energy=False, need_force=True)
                assert z_f is not None
                for j in range(source.k_force):
                    grads = torch.autograd.grad(
                        z_f[j],
                        params,
                        retain_graph=(j + 1 < source.k_force),
                        create_graph=False,
                        allow_unused=True,
                    )
                    acc[source.k_energy + j].add_(_flatten_grads(grads, params, out_dtype))
        J = acc
    else:
        probe_vec = source.evaluate_probes() if isinstance(source, AnchorProbes) else source()
        if probe_vec.dim() != 1:
            raise ValueError(f"Expected 1D probe vector, got shape {tuple(probe_vec.shape)}")
        k_total = int(probe_vec.shape[0])
        for j in range(k_total):
            grads = torch.autograd.grad(
                probe_vec[j],
                params,
                retain_graph=(j + 1 < k_total),
                create_graph=False,
                allow_unused=True,
            )
            rows.append(_flatten_grads(grads, params, out_dtype))
        J = torch.stack(rows, dim=0)
    if use_cuda:
        torch.cuda.synchronize(device)
        peak_vram_mb = max(0.0, (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0 ** 2))
    else:
        peak_vram_mb = 0.0
    build_time_s = time.perf_counter() - t0

    J64 = J.to(torch.float64)
    gram = J64 @ J64.T
    k = max(1, J.shape[0])
    trace_mean = float(torch.trace(gram).item() / k)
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
    )
