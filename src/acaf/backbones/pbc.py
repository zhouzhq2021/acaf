"""Periodic edge vectors for the scalar-head SMD neighbourhood.

Row convention, checked on a non-cubic cell: a fractional shift s (E, 3) becomes
s @ cell. In a batch, each edge uses the cell of its own frame. Taking cell[0]
for every edge is correct on one frame and wrong as soon as two frames differ.
"""
from __future__ import annotations

import torch


def cartesian_cell_shift(
    fractional: torch.Tensor,
    cell: torch.Tensor,
    frame_index: torch.Tensor | None,
) -> torch.Tensor:
    """Map fractional cell shifts to Cartesian displacements.

    ``cell`` is (3, 3) or (n_frames, 3, 3). ``frame_index`` is (n_edges,) and
    is required once there is more than one cell.
    """
    if cell.dim() == 2:
        return fractional @ cell
    if cell.dim() != 3 or cell.shape[-2:] != (3, 3):
        raise ValueError(f"cell must be (3, 3) or (n_frames, 3, 3), got {tuple(cell.shape)}")
    if cell.shape[0] == 1:
        return fractional @ cell[0]
    if frame_index is None:
        raise ValueError("a batch of cells needs the frame index of each edge")
    lattices = cell[frame_index.long()]
    return torch.einsum("ei,eij->ej", fractional, lattices)


def shifted_edge_vectors(
    pos: torch.Tensor,
    recv: torch.Tensor,
    send: torch.Tensor,
    fractional: torch.Tensor,
    cell: torch.Tensor,
    node_batch: torch.Tensor | None,
) -> torch.Tensor:
    """r_send - r_recv plus the periodic image of that edge's own cell."""
    frame_index = None if node_batch is None else node_batch[recv.long()]
    return pos[send] - pos[recv] + cartesian_cell_shift(fractional, cell, frame_index)
