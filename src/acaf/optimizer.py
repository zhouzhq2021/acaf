"""Post-AdamW Woodbury proximal projection optimizer for ACAF."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn

from .adapters import flatten_params, unflatten_into_params
from .jacobian import JacobianResult


@dataclass
class ACAFConfig:
    """Configuration for post-AdamW functional anchor projection."""

    gamma_tilde: float = 1.0
    mode: Literal["incremental", "restore"] = "incremental"
    restore_beta: float = 0.2
    max_restore_ratio: float | None = 1.0
    weight_decay_to_phi0: float = 0.0
    eps: float = 1e-12
    jitter: float = 1e-10
    already_normalized: bool = False


def woodbury_project(
    u: torch.Tensor,
    J: torch.Tensor | None,
    gamma_tilde: float,
    *,
    residual: torch.Tensor | None = None,
    restore_beta: float = 0.2,
    max_restore_ratio: float | None = 1.0,
    eps: float = 1e-12,
    jitter: float = 1e-10,
    gram: torch.Tensor | None = None,
    already_normalized: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve the ACAF proximal projection in FP64 via Woodbury + Cholesky.

    Minimizes ``0.5 ||Delta - u||^2 + 0.5 * gamma_eff ||beta * r + J Delta||^2``
    where ``gamma_eff = gamma_tilde / (Tr(J J^T)/k + eps)``.
    """
    u_flat = u.reshape(-1)
    u_norm = float(u_flat.norm().item())

    if gamma_tilde < 0:
        raise ValueError(f"gamma_tilde must be non-negative, got {gamma_tilde}")
    if gamma_tilde == 0.0 or J is None or J.numel() == 0:
        ju_norm = float((J.to(torch.float64) @ u_flat.to(torch.float64)).norm().item()) if (J is not None and J.numel() > 0) else 0.0
        return u_flat.clone(), {
            "gamma_eff": 0.0,
            "u_norm": u_norm,
            "delta_norm": u_norm,
            "ju_norm": ju_norm,
            "jdelta_norm": ju_norm,
            "suppression_ratio": 1.0,
            "restore_norm": 0.0,
        }

    k = J.shape[0]
    J64 = J.to(torch.float64)
    u64 = u_flat.to(torch.float64)
    G64 = (J64 @ J64.T) if gram is None else gram.to(device=J.device, dtype=torch.float64)
    trace_mean = float(torch.trace(G64).item() / max(1, k))

    if trace_mean <= eps:
        return u_flat.clone(), {
            "gamma_eff": 0.0,
            "u_norm": u_norm,
            "delta_norm": u_norm,
            "ju_norm": 0.0,
            "jdelta_norm": 0.0,
            "suppression_ratio": 1.0,
            "restore_norm": 0.0,
        }

    gamma_eff = float(gamma_tilde) if already_normalized else (float(gamma_tilde) / (trace_mean + eps))
    inv_gamma = 1.0 / gamma_eff
    eye_k = torch.eye(k, device=J.device, dtype=torch.float64)
    A = G64 + inv_gamma * eye_k

    # Cholesky solve with escalating jitter fallback for extreme conditioning.
    chol = None
    for exp in range(7):
        try:
            scale = jitter * (10.0 ** exp) if exp > 0 else 0.0
            chol = torch.linalg.cholesky(A + scale * eye_k)
            break
        except RuntimeError:
            continue

    ju = J64 @ u64

    def _solve(rhs: torch.Tensor) -> torch.Tensor:
        if chol is not None:
            return torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
        return torch.linalg.lstsq(A, rhs.unsqueeze(-1)).solution.squeeze(-1)

    alpha_inc = _solve(ju)
    delta_inc = u64 - J64.T @ alpha_inc

    restore_norm = 0.0
    delta_res = torch.zeros_like(u64)
    if residual is not None and restore_beta > 0.0:
        r64 = residual.reshape(-1).to(device=J.device, dtype=torch.float64)
        alpha_res = _solve(restore_beta * r64)
        delta_res = -(J64.T @ alpha_res)
        restore_norm = float(delta_res.norm().item())
        if max_restore_ratio is not None and u_norm > 0.0:
            cap = float(max_restore_ratio) * u_norm
            if restore_norm > cap:
                delta_res = delta_res * (cap / restore_norm)
                restore_norm = cap

    delta64 = delta_inc + delta_res
    ju_norm = float(ju.norm().item())
    jdelta_norm = float((J64 @ delta64).norm().item())
    suppression = (jdelta_norm / ju_norm) if ju_norm > 1e-15 else 1.0

    return delta64.to(dtype=u.dtype), {
        "gamma_eff": gamma_eff,
        "u_norm": u_norm,
        "delta_norm": float(delta64.norm().item()),
        "ju_norm": ju_norm,
        "jdelta_norm": jdelta_norm,
        "suppression_ratio": suppression,
        "restore_norm": restore_norm,
    }


class ACAFOptimizer:
    """Wraps AdamW and applies Woodbury proximal projection AFTER AdamW's step."""

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        phi_0: torch.Tensor,
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
        config: ACAFConfig | None = None,
    ) -> None:
        self.params = list(params)
        self.phi_0 = phi_0.detach().clone().to(device=self.params[0].device, dtype=self.params[0].dtype)
        self.lr = float(lr)
        self.config = config or ACAFConfig()
        # Disable internal AdamW decay because decay must point toward phi_0, not 0.
        self.base_optimizer = torch.optim.AdamW(
            self.params,
            lr=self.lr,
            betas=betas,
            eps=adam_eps,
            weight_decay=0.0,
        )
        self.jac: JacobianResult | None = None
        self.r_hat: torch.Tensor | None = None
        self.step_count = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def set_jacobian(
        self,
        jac_result: JacobianResult | None,
        true_residual: torch.Tensor | None = None,
    ) -> None:
        self.jac = jac_result
        if jac_result is None:
            self.r_hat = None
            return
        k = jac_result.J.shape[0]
        if true_residual is None:
            self.r_hat = torch.zeros(k, device=jac_result.J.device, dtype=torch.float64)
        else:
            self.r_hat = true_residual.detach().reshape(-1).to(device=jac_result.J.device, dtype=torch.float64).clone()

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        """Advance AdamW, build full update u_t, project via Woodbury, and apply."""
        phi_old = flatten_params(self.params)
        self.base_optimizer.step()
        phi_adam = flatten_params(self.params)
        u_adam = phi_adam - phi_old

        current_lr = float(self.base_optimizer.param_groups[0]["lr"])
        if self.config.weight_decay_to_phi0 > 0.0:
            u_t = u_adam - current_lr * self.config.weight_decay_to_phi0 * (phi_old - self.phi_0)
        else:
            u_t = u_adam

        residual = self.r_hat if self.config.mode == "restore" else None
        J = self.jac.J if self.jac is not None else None
        gram = self.jac.gram if self.jac is not None else None

        delta, stats = woodbury_project(
            u_t,
            J,
            self.config.gamma_tilde,
            residual=residual,
            restore_beta=self.config.restore_beta,
            max_restore_ratio=self.config.max_restore_ratio,
            eps=self.config.eps,
            jitter=self.config.jitter,
            gram=gram,
            already_normalized=self.config.already_normalized,
        )

        unflatten_into_params(phi_old + delta, self.params)
        self.step_count += 1

        if self.jac is not None:
            if self.r_hat is None:
                self.r_hat = torch.zeros(self.jac.J.shape[0], device=self.jac.J.device, dtype=torch.float64)
            self.r_hat = self.r_hat + (self.jac.J.to(torch.float64) @ delta.to(torch.float64))
            stats["r_hat_norm"] = float(self.r_hat.norm().item())
        else:
            stats["r_hat_norm"] = 0.0

        return stats
