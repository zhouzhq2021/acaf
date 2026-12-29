"""Auxiliary anchor-based health monitoring, curvature drift, and Jacobian refresh."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch
import torch.nn as nn

from .adapters import flatten_params, unflatten_into_params
from .anchors import AnchorProbes
from .jacobian import JacobianResult, compute_jacobian
from .optimizer import ACAFOptimizer


def directional_curvature(
    energy_fn: Callable[[torch.Tensor], torch.Tensor],
    positions: torch.Tensor,
    direction: torch.Tensor,
    h: float = 2e-3,
) -> float:
    """Second-order central finite-difference directional curvature [E(R+hu)-2E(R)+E(R-hu)]/h^2."""
    with torch.no_grad():
        e_0 = energy_fn(torch.zeros_like(positions)).sum()
        e_p = energy_fn(h * direction).sum()
        e_m = energy_fn(-h * direction).sum()
        return float(((e_p - 2.0 * e_0 + e_m) / (h * h)).item())


@dataclass
class MonitorConfig:
    """Configuration for anchor monitoring and conditional Jacobian refresh."""

    warmup_refresh_steps: tuple[int, ...] = (1, 5)
    check_every: int = 10
    lin_err_threshold: float = 0.05
    max_steps_without_refresh: int = 50


@dataclass
class HealthMonitor:
    """Tracks linearized vs. true anchor residuals and triggers Jacobian refreshes."""

    probes: AnchorProbes
    params: Sequence[nn.Parameter]
    config: MonitorConfig = field(default_factory=MonitorConfig)
    history: list[dict[str, float]] = field(default_factory=list)
    last_refresh_step: int = 0
    refresh_count: int = 0
    best_snapshot: torch.Tensor | None = None

    def save_snapshot(self) -> None:
        self.best_snapshot = flatten_params(self.params).detach().clone()

    def restore_snapshot(self) -> None:
        if self.best_snapshot is None:
            raise RuntimeError("No snapshot has been saved")
        unflatten_into_params(self.best_snapshot, self.params)

    def should_refresh(self, step: int, optimizer: ACAFOptimizer) -> tuple[bool, float, torch.Tensor]:
        """Evaluate true anchor residual and decide whether J_A must be rebuilt."""
        with torch.no_grad():
            z_now = self.probes.evaluate_probes()
            r_true = (z_now - self.probes.z_0).to(torch.float64)

        if step in self.config.warmup_refresh_steps:
            lin_err = float((r_true - optimizer.r_hat).norm().item()) if optimizer.r_hat is not None else float(r_true.norm().item())
            return True, lin_err, r_true

        if optimizer.r_hat is None:
            return True, float(r_true.norm().item()), r_true

        lin_err = float((r_true - optimizer.r_hat).norm().item())
        due_periodic = (step - self.last_refresh_step) >= self.config.max_steps_without_refresh
        due_drift = lin_err > self.config.lin_err_threshold
        return (due_periodic or due_drift), lin_err, r_true

    def maybe_refresh(self, step: int, optimizer: ACAFOptimizer, *, chunked: bool = True) -> JacobianResult | None:
        """Check residual and rebuild J_A if warmup, periodic, or drift threshold triggers."""
        need, lin_err, r_true = self.should_refresh(step, optimizer)
        record: dict[str, float] = {
            "step": float(step),
            "r_true_norm": float(r_true.norm().item()),
            "lin_err": lin_err,
            "refreshed": 1.0 if need else 0.0,
        }
        jac = None
        if need:
            jac = compute_jacobian(self.probes, list(self.params), chunked=chunked)
            optimizer.set_jacobian(jac, true_residual=r_true)
            self.last_refresh_step = step
            self.refresh_count += 1
            record["jac_time_s"] = jac.build_time_s
            record["jac_zero_frac"] = jac.zero_col_fraction
        self.history.append(record)
        return jac
