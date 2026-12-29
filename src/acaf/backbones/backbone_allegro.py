"""Allegro-OAM-L backbone wrapper (env .venv-nequip; nequip 0.16.2, torch 2.9.1+cu128).

Scalar feature contract (ADAPTER_HANDOFF §8): Allegro exposes NO per-node
features. Its forward returns per-EDGE invariant features (n_edges, 1280) and
per-edge energies; the head needs per-atom features, so the invariant edge
features are MEAN-POOLED onto the center atom, edge_index[0] -- the NequIP data
convention (nequip/data/AtomicDataDict.py: ``edge_center_idx = EDGE_INDEX[0]``).
This pooling is a different feature entry than NequIP's node_features and is
recorded as such in every results.json. The acceptance script verifies on
frame 0 that pooling is rotation-invariant and that no center column is empty.
"""
import os
from pathlib import Path

import torch
from nequip.ase import NequIPCalculator

from .pbc import shifted_edge_vectors

ROOT = Path(__file__).resolve().parents[3]
ADAPT_DEVICE = os.environ.get("ADAPT_DEVICE", "cuda")
CKPT = os.environ.get(
    "ADAPT_ALLEGRO_CHECKPOINT",
    str(ROOT / "backbones/allegro-oam/Allegro-OAM-L-0.1.nequip.zip"),
)


class AllegroBB:
    name = "allegro"
    feature_dim = 1280

    def __init__(self) -> None:
        self.calc = NequIPCalculator._from_saved_model(
            CKPT, device=ADAPT_DEVICE, chemical_species_to_atom_type_map=True,
        )
        self.model = self.calc.model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        # The deployed pipeline is GraphModel -> ForceStressOutput ->
        # SequentialGraphNetwork("func"). ForceStressOutput computes forces with an
        # INTERNAL autograd.grad that frees the energy graph, which breaks the
        # caller's own backward. Drive "func" directly: energy + features only, no
        # internal force pass. NequIP's deployed model carries the same wrapper.
        self.core = self.model.model.func
        self.core.eval()
        self.cutoff = next(float(t.r_max) for t in self.calc.transforms
                           if getattr(t, "r_max", None))

    def graphs(self, atoms) -> list:
        from nequip.data import from_ase
        out = []
        for atoms_frame in atoms:
            data = from_ase(atoms_frame)
            for transform in self.calc.transforms:
                data = transform(data)
            out.append(data)
        return out

    def collate(self, graphs, device: str | None = None):
        import nequip.data
        target = ADAPT_DEVICE if device is None else device
        batch = nequip.data.AtomicDataDict.batched_from_list(graphs)
        return nequip.data.AtomicDataDict.to_(batch, torch.device(target))

    def pos(self, b) -> torch.Tensor:
        return b["pos"]

    def n_nodes(self, b) -> int:
        return b["pos"].shape[0]

    def node_batch(self, b) -> torch.Tensor:
        return b["batch"]

    def recv(self, b) -> torch.Tensor:
        return b["edge_index"][0]

    def send(self, b) -> torch.Tensor:
        return b["edge_index"][1]

    def _pool_to_atoms(self, edge_feat: torch.Tensor, edge_index: torch.Tensor,
                       n_nodes: int) -> torch.Tensor:
        """Mean of the invariant edge features at the center atom (edge_index[0]).

        An atom with no edges gets a zero feature row (the training domains never
        contain isolated atoms).
        """
        acc = edge_feat.new_zeros(n_nodes, edge_feat.shape[1])
        acc.index_add_(0, edge_index[0], edge_feat)
        deg = edge_feat.new_zeros(n_nodes)
        deg.index_add_(0, edge_index[0],
                       torch.ones(edge_feat.shape[0], dtype=edge_feat.dtype,
                                  device=edge_feat.device))
        return acc / deg.clamp_min(1.0)[:, None]

    def edge_vectors(self, b) -> torch.Tensor:
        """Per-edge vectors including the periodic shift.

        Same cell convention as NequIP: each edge uses the cell of its center
        atom's frame.
        """
        return shifted_edge_vectors(
            b["pos"], b["edge_index"][0], b["edge_index"][1],
            b["edge_cell_shift"], b["cell"], b.get("batch"),
        )

    def energy_and_features(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.core(b)
        features = self._pool_to_atoms(
            out["edge_features"], b["edge_index"], b["pos"].shape[0]
        )
        return out["total_energy"].reshape(-1), features
