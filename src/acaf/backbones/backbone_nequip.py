"""NequIP-OAM-L backbone wrapper (env .venv-nequip; nequip 0.16.2, torch 2.9.1+cu128).

Scalar feature contract (ADAPTER_HANDOFF §8): per-atom invariant features =
out["node_features"], (n_nodes, 128), float32; rotation invariance measured at
6e-6 max abs diff after a 90-degree z rotation on the tompa_lpsc validation
frame 0.

The ASE calculator detaches everything, so the adapter drives ``model(data)``
directly: ``data["pos"]`` is the same tensor the caller differentiates. Graphs
are built exactly like the calculator builds them: ``from_ase`` then the
calculator's transform list; batches via ``AtomicDataDict.batched_from_list``
plus ``AtomicDataDict.to_`` (the batch is a plain dict and has no ``.to``).
"""
import os
from pathlib import Path

import torch
from nequip.ase import NequIPCalculator

from .pbc import shifted_edge_vectors

ROOT = Path(__file__).resolve().parents[3]
ADAPT_DEVICE = os.environ.get("ADAPT_DEVICE", "cuda")
CKPT = os.environ.get(
    "ADAPT_NEQUIP_CHECKPOINT",
    str(ROOT / "backbones/nequip-oam/NequIP-OAM-L-0.1.nequip.zip"),
)


class NequipBB:
    name = "nequip"
    feature_dim = 128

    def __init__(self) -> None:
        self.calc = NequIPCalculator._from_saved_model(
            CKPT, device=ADAPT_DEVICE, chemical_species_to_atom_type_map=True,
        )
        self.model = self.calc.model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        # Same as allegro: the deployed pipeline is GraphModel ->
        # ForceStressOutput -> SequentialGraphNetwork("func"). ForceStressOutput
        # computes forces with an INTERNAL autograd.grad that frees the energy
        # graph, which breaks the caller's own backward on the second forward.
        # Drive "func" directly: energy + features only.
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

    def edge_vectors(self, b) -> torch.Tensor:
        """Per-edge vectors including the periodic shift.

        ``edge_cell_shift`` holds cell multiples. The Cartesian shift is the
        row product with that edge's own cell, not ``cell[0]`` for the batch.
        """
        return shifted_edge_vectors(
            b["pos"], b["edge_index"][0], b["edge_index"][1],
            b["edge_cell_shift"], b["cell"], b.get("batch"),
        )

    def energy_and_features(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.core(b)
        return out["total_energy"].reshape(-1), out["node_features"]
