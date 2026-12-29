"""DPA4-Air backbone wrapper (env .venv-dpa; deepmd 3.2.1.dev63+g0edeaef56,
torch 2.11.0+cu128).

Differences from the pretrained model that matter for the adapter (measured on
the tompa_lpsc validation frame 0, frozen energy -217.06802662328124 eV):
- load with ``DP(model=path, freeze=False)``; freeze=True writes a .pt2 on this
  machine;
- ``model.forward(coord, atype, box)`` internally calls autograd.grad for its
  forces and consumes the graph, so the second backward fails -- use
  ``model.forward_common(coord, atype, box, atomic_output_only=True)`` instead;
  its energy keeps requires_grad against coord;
- the per-atom descriptor is not in that return value and a forward hook on
  ``get_descriptor`` catches nothing: the descriptor comes from
  ``atomic_model.descriptor.forward_with_edges``, whose first return element is
  (1, nloc, 64), float64, requires_grad;
- the type table of this checkpoint starts at H (index 0), so the type index of
  atomic number Z is Z-1 (``z_to_type`` below); the flattened cell is
  (n_frames, 9);
- LD_PRELOAD must point at a libstdc++ >= GLIBCXX_3.4.29 before python starts.
"""
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
ADAPT_DEVICE = os.environ.get("ADAPT_DEVICE", "cuda")
CKPT = os.environ.get(
    "ADAPT_DPA4_CHECKPOINT",
    str(ROOT / "backbones/dpa4-omat24-v20260911/DPA4-Air-OMat24-v20260911.pt"),
)


def _cell_row(atoms, device: str) -> torch.Tensor:
    import numpy as np
    return torch.as_tensor(np.asarray(atoms.cell.array, dtype=np.float64).reshape(-1),
                           dtype=torch.float64, device=device)


class DPA4AirBB:
    name = "dpa4_air"
    feature_dim = 64

    def __init__(self) -> None:
        from deepmd.calculator import DP
        self.calc = DP(model=CKPT, freeze=False)
        self.dp = self.calc.dp
        self.model = self.dp.get_model()
        type_map = self.dp.get_type_map()
        # This checkpoint's table starts at H (index 0 == hydrogen), so the type
        # index of atomic number Z is Z-1.
        self.z_to_type = {z + 1: i for i, z in enumerate(range(len(type_map)))}
        self.cutoff = float(self.model.get_rcut())

    def graphs(self, atoms) -> list:
        return list(atoms)

    def collate(self, graphs, device: str | None = None):
        target = ADAPT_DEVICE if device is None else device
        coords, atypes, cells, natoms = [], [], [], []
        for atoms_frame in graphs:
            coords.append(torch.as_tensor(atoms_frame.positions, dtype=torch.float64,
                                          device=target))
            atypes.append(torch.as_tensor([self.z_to_type[int(z)] for z in atoms_frame.numbers],
                                          dtype=torch.long, device=target))
            cells.append(_cell_row(atoms_frame, target))
            natoms.append(len(atoms_frame))
        offsets = [0]
        for count in natoms:
            offsets.append(offsets[-1] + count)
        return {
            "coord": torch.cat(coords) if len(coords) > 1 else coords[0],
            "atype": torch.cat(atypes) if len(atypes) > 1 else atypes[0],
            "box": torch.stack(cells),   # (n_frames, 9)
            "natoms": [int(x) for x in natoms],
            "offsets": offsets,
            "frames": list(graphs),
        }

    def pos(self, b) -> torch.Tensor:
        return b["coord"]

    def n_nodes(self, b) -> int:
        return int(b["coord"].shape[0])

    def node_batch(self, b) -> torch.Tensor:
        return torch.repeat_interleave(
            torch.arange(len(b["natoms"]), device=b["coord"].device),
            torch.as_tensor(b["natoms"], device=b["coord"].device),
        )

    def _frame_energies_and_features(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-frame total energies (n_frames,) and descriptor (n_atoms, 64).

        All frames read views of ONE coordinate tensor, so the caller's autograd
        pass has a single leaf. The descriptor is captured by wrapping
        ``descriptor.forward_with_edges`` for the duration of the forward; the
        wrapper and the captured tensors stay local to this call.
        """
        descriptor = self.model.atomic_model.descriptor
        original = descriptor.forward_with_edges
        captured: list = []

        def forward_with_edges(*args, **kwargs):
            out = original(*args, **kwargs)
            first = out[0] if isinstance(out, tuple) else out
            # (1, n, d) for a single frame; flatten the frame dim before the cat,
            # otherwise a single-frame batch keeps its leading 1 (cat on dim 0)
            captured.append(first.reshape(-1, first.shape[-1]))
            return out

        descriptor.forward_with_edges = forward_with_edges
        energies: list = []
        try:
            for i, count in enumerate(b["natoms"]):
                lo, hi = b["offsets"][i], b["offsets"][i + 1]
                coord = b["coord"][lo:hi].reshape(1, -1, 3)
                out = self.model.forward_common(coord, b["atype"][lo:hi].reshape(1, -1),
                                                b["box"][i].reshape(1, 9),
                                                atomic_output_only=True)
                energy = out["energy"] if isinstance(out, dict) else out[0]
                energies.append(energy.reshape(-1).sum())
        finally:
            descriptor.forward_with_edges = original
        if not captured:
            raise RuntimeError("descriptor.forward_with_edges was never called; "
                               "check the DPA4 model path")
        return torch.stack(energies), torch.cat(captured, dim=0)

    def energy_and_features(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        return self._frame_energies_and_features(b)
