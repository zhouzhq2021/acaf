"""Backbone freezing, LoRA injection, and flat trainable parameter utilities."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn


@dataclass
class LoRAHandle:
    """Container tracking frozen backbone + trainable adapter parameters."""

    model: nn.Module
    trainable_params: list[tuple[str, nn.Parameter]]
    phi_0: torch.Tensor
    rank: int
    alpha: float
    freeze_lora_a: bool
    total_params: int
    trainable_count: int

    @property
    def params(self) -> list[nn.Parameter]:
        return [param for _, param in self.trainable_params]


def flatten_params(params: Sequence[torch.Tensor]) -> torch.Tensor:
    """Flatten a sequence of parameter tensors into a 1D vector."""
    if not params:
        return torch.empty(0)
    return torch.cat([p.reshape(-1) for p in params])


@torch.no_grad()
def unflatten_into_params(vec: torch.Tensor, params: Sequence[nn.Parameter]) -> None:
    """Copy values from a 1D vector back into parameter tensors in-place."""
    offset = 0
    for param in params:
        numel = param.numel()
        param.copy_(vec[offset : offset + numel].view_as(param).to(dtype=param.dtype, device=param.device))
        offset += numel
    if offset != vec.numel():
        raise ValueError(f"Vector length {vec.numel()} does not match parameter count {offset}")


def load_mace_model(
    model_path: str | Path,
    device: str = "cuda",
    dtype: str = "float32",
    head: str | None = "omat_pbe",
):
    """Load a pretrained MACE model and its calculator wrapper."""
    from mace.calculators import MACECalculator

    calc_kwargs = {
        "model_paths": str(model_path),
        "device": device,
        "default_dtype": dtype,
    }
    if head not in (None, "default"):
        calc_kwargs["head"] = head

    try:
        calc = MACECalculator(**calc_kwargs)
    except (KeyError, ValueError):
        if head in (None, "default"):
            calc_kwargs.pop("head", None)
            calc = MACECalculator(**calc_kwargs)
        else:
            raise
    model = calc.models[0]
    model.eval()
    return model, calc


def freeze_and_inject_lora(
    model: nn.Module,
    rank: int = 4,
    alpha: float | None = None,
    wrap_equivariant: bool = True,
    wrap_dense: bool = True,
    freeze_lora_a: bool = False,
) -> LoRAHandle:
    """Freeze all backbone weights, inject MACE LoRA modules, and snapshot phi_0."""
    from mace.modules.lora import inject_lora

    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    lora_alpha = float(rank) if alpha is None else float(alpha)

    for param in model.parameters():
        param.requires_grad_(False)

    inject_lora(
        model,
        rank=rank,
        alpha=lora_alpha,
        wrap_equivariant=wrap_equivariant,
        wrap_dense=wrap_dense,
    )

    if freeze_lora_a:
        for name, param in model.named_parameters():
            if param.requires_grad and "lora_A" in name:
                param.requires_grad_(False)

    trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters found after LoRA injection")

    phi_0 = flatten_params([p.detach().clone() for _, p in trainable])
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for _, p in trainable)
    return LoRAHandle(
        model=model,
        trainable_params=trainable,
        phi_0=phi_0,
        rank=rank,
        alpha=lora_alpha,
        freeze_lora_a=freeze_lora_a,
        total_params=total_params,
        trainable_count=trainable_count,
    )


def wrap_trainable_params(
    model: nn.Module,
    param_names: Iterable[str] | None = None,
) -> LoRAHandle:
    """Freeze unselected parameters on a generic/synthetic PyTorch model and snapshot phi_0."""
    selected = None if param_names is None else set(param_names)
    trainable: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        keep = param.requires_grad if selected is None else (name in selected)
        param.requires_grad_(keep)
        if keep:
            trainable.append((name, param))
    if not trainable:
        raise RuntimeError("wrap_trainable_params selected zero trainable parameters")

    phi_0 = flatten_params([p.detach().clone() for _, p in trainable])
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for _, p in trainable)
    return LoRAHandle(
        model=model,
        trainable_params=trainable,
        phi_0=phi_0,
        rank=0,
        alpha=0.0,
        freeze_lora_a=False,
        total_params=total_params,
        trainable_count=trainable_count,
    )


def freeze_for_equitrain_l2tsp(
    model: nn.Module,
    trainable_prefixes: tuple[str, ...] = ("node_embedding", "interactions.0", "products.0", "readouts.0"),
) -> LoRAHandle:
    """Freeze deeper layers and keep early Equitrain-style layers trainable without LoRA."""
    trainable: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        keep = any(name.startswith(prefix) for prefix in trainable_prefixes)
        param.requires_grad_(keep)
        if keep:
            trainable.append((name, param))
    if not trainable:
        raise RuntimeError(f"freeze_for_equitrain_l2tsp matched no parameters for {trainable_prefixes}")

    phi_0 = flatten_params([p.detach().clone() for _, p in trainable])
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for _, p in trainable)
    return LoRAHandle(
        model=model,
        trainable_params=trainable,
        phi_0=phi_0,
        rank=0,
        alpha=0.0,
        freeze_lora_a=False,
        total_params=total_params,
        trainable_count=trainable_count,
    )


def freeze_for_equitrain_l2tsp_official(model: nn.Module) -> LoRAHandle:
    """Official Equitrain L2-TSP freeze_layers='2-' parity: keep only node_embedding + interactions.0 trainable."""
    return freeze_for_equitrain_l2tsp(model, trainable_prefixes=("node_embedding", "interactions.0"))
