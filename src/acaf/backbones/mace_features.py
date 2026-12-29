"""Per-atom head input built from MACE node features.

Shared by ``scripts/train_fair_ef.py`` and the public release loader
(``frozen_adapt.release_head``) so both read the same channels of the same
layers.

``inv`` selects the invariant (l=0, even) channels. With ``norms=True`` the
head also gets, for every channel of every l>0 block, the norm over the 2l+1
components, which is rotation invariant, so the energy stays invariant.
"""
from __future__ import annotations

import torch
from e3nn import o3


class FeatureMap:
    """Per-atom head input built from MACE node features."""

    def __init__(self, inv_idx: torch.Tensor, blocks: list[tuple[int, int, int]], norms: bool):
        self.inv_idx = inv_idx
        self.blocks = blocks if norms else []        # (start, stop, l) of each l>0 irrep block
        self.n_norm = sum((stop - start) // (2 * l + 1) for start, stop, l in self.blocks)

    def numel(self) -> int:
        return int(self.inv_idx.numel()) + self.n_norm

    def __call__(self, node_feats: torch.Tensor, n_atoms: int) -> torch.Tensor:
        x = node_feats[:n_atoms, self.inv_idx]
        if not self.blocks:
            return x
        parts = [x]
        for start, stop, l in self.blocks:
            blk = node_feats[:n_atoms, start:stop].reshape(n_atoms, -1, 2 * l + 1)
            parts.append(torch.sqrt((blk * blk).sum(-1) + 1e-12))
        return torch.cat(parts, dim=-1)


def feature_indices(model: torch.nn.Module, device: str, norms: bool = False) -> FeatureMap:
    slices, blocks = [], []
    offset = 0
    for product in model.products:
        irreps = o3.Irreps(str(product.linear.irreps_out))
        for (_, irrep), slc in zip(irreps, irreps.slices()):
            if irrep.l == 0 and irrep.p == 1:
                slices.append((offset + slc.start, offset + slc.stop))
            elif irrep.l > 0:
                blocks.append((offset + slc.start, offset + slc.stop, irrep.l))
        offset += irreps.dim
    if not slices:
        raise RuntimeError("MACE has no node_feats_0e stream")
    idx = torch.cat([torch.arange(start, stop) for start, stop in slices]).to(device)
    return FeatureMap(idx, blocks, norms)
