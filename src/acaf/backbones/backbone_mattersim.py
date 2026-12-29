"""MatterSim-v1.0.0-5M (M3GNet-type) backbone wrapper for the adapter study
(env .venv-gnn; mattersim 1.2.3).

Adapter hook points per block: (a) edge_layer_atom (radial weight net
multiplying the atom-update messages; receiver = edge_index[0], verified
against MatterSim's own calculator forces, worst 2.2e-6 eV/A, 2026-11-02);
(b) atom features output by the block. Three-body and bond-update paths frozen.

Scalar feature contract (ADAPTER_HANDOFF §8): the LAST graph-conv block's atom
features, dim = units (all 0e). Captured with a per-call forward hook inside
energy_and_features; no feature survives the call on self.
"""
import os
from pathlib import Path

import torch
from mattersim.forcefield.potential import Potential, batch_to_dict
from mattersim.datasets.utils.convertor import GraphConvertor
from torch_geometric.data import Batch

from .pbc import shifted_edge_vectors
ROOT = Path(__file__).resolve().parents[3]
dev = os.environ.get("ADAPT_DEVICE", "cuda")
CKPT = os.environ.get(
    "ADAPT_MATTERSIM_CHECKPOINT",
    str(ROOT / "backbones/mattersim-5m/mattersim-v1.0.0-5M.pth"),
)
class MatterSimBB:
    name = "mattersim"
    def __init__(self):
        pot = Potential.from_checkpoint(load_path=CKPT, device=dev, load_training_state=False)
        self.model = pot.model.to(dev).float().eval(); a = self.model.model_args
        self.cutoff, self.tb_cutoff = float(a["cutoff"]), float(a["threebody_cutoff"])
        self.conv = GraphConvertor("m3gnet", self.cutoff, True, self.tb_cutoff)
        self.orig_flags = {n: p.requires_grad for n, p in self.model.named_parameters()}
        for p in self.model.parameters(): p.requires_grad_(False)
        units = int(a["units"]); max_n = int(a["max_n"])
        self.node_points = [(blk, f"{units}x0e") for blk in self.model.graph_conv]
        self.radial_points = [(blk, "edge_layer_atom", max_n, units) for blk in self.model.graph_conv]
        self.feature_dim = units
    def graphs(self, atoms): return [self.conv.convert(a.copy(), None, None, None) for a in atoms]
    def collate(self, gs, device=None):
        target = dev if device is None else device
        d = batch_to_dict(Batch.from_data_list(gs), device=target)
        for k in ("atom_pos", "cell", "pbc_offsets"): d[k] = d[k].float()
        return d
    def pos(self, b): return b["atom_pos"]
    def n_nodes(self, b): return b["atom_pos"].shape[0]
    def node_batch(self, b): return b["batch"]
    def recv(self, b): return b["edge_index"][0].long()   # atom update scatters at edge_index[0]; receiver convention verified against mattersim's own MatterSimCalculator forces (probe_model.py preflight, worst 2.2e-6 eV/A over the pilot domains, 2026-11-02)
    def send(self, b): return b["edge_index"][1].long()
    def energy(self, b): return self.model(dict(b)).reshape(-1)
    def get_x(self, out): return out[0]
    def set_x(self, out, x): return (x, out[1])
    def edge_vectors(self, b) -> torch.Tensor:
        """Per-edge vectors including the periodic shift.

        ``pbc_offsets`` are fractional cell multiples. Each edge is shifted by
        its own frame's cell; a batched ``cell[0]`` applies the first frame to
        every later frame.
        """
        return shifted_edge_vectors(
            b["atom_pos"], b["edge_index"][0], b["edge_index"][1],
            b["pbc_offsets"], b["cell"], b.get("batch"),
        )

    def energy_and_features(self, b):
        """Per-frame frozen energies and the last graph-conv block's atom features."""
        feats: list = []
        def hook(mod, inp, out):
            feats.append(out[0])
        handle = self.model.graph_conv[-1].register_forward_hook(hook)
        try:
            energy = self.model(dict(b)).reshape(-1)
        finally:
            handle.remove()
        if not feats:
            raise RuntimeError("matter_sim hook did not capture the last block output")
        return energy, feats[0]
