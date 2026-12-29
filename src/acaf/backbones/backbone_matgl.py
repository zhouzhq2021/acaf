"""CHGNet-MatPES and M3GNet-MatPES backbone wrappers (env .venv-matgl; matgl
4.1.4, torch 2.11.0+cu128).

The PESCalculator detaches energy and forces, so the adapter bypasses it:
graphs come from ``Atoms2Graph(element_types, cutoff).get_graph(atoms)`` and the
internal ``CHGNet``/``M3GNet`` forward is called directly. Per-atom invariant
features are read from ``model.feature_dict`` after the same forward
(ADAPTER_HANDOFF §8):
- CHGNet: feature_dict["gc_4"]["atom_feat"], (n_nodes, 128)
- M3GNet: feature_dict["gc_3"]["node_feat"], (n_nodes, 64)
The forward computes bond vectors from ``g.pos`` internally, so features stay
connected to a ``g.pos`` leaf that requires grad; the acceptance script
verifies rotation invariance and this graph connectivity.
"""
import os
from pathlib import Path

import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[3]
ADAPT_DEVICE = os.environ.get("ADAPT_DEVICE", "cuda")


class _MatglBBBase:
    feature_key: tuple[str, str] = ("", "")

    def __init__(self, model_dir: str) -> None:
        import matgl
        loaded = matgl.load_model(model_dir)
        # load_model returns the Potential wrapper; the core model (with
        # element_types, cutoff, forward and feature_dict) sits under .model
        self.potential = loaded
        self.model = loaded.model.to(ADAPT_DEVICE)
        self.model.eval()
        self.element_types = tuple(self.model.element_types)
        self.cutoff = float(self.model.cutoff)
        from matgl.ext.ase import Atoms2Graph
        self._atoms2graph = Atoms2Graph(self.element_types, self.cutoff)
        self._state_attr = getattr(self.model, "state_attr", None)
        for p in self.model.parameters():
            p.requires_grad_(False)
        # The Potential wrapper converts the raw model output to the physical
        # energy: E = data_std * raw + data_mean (+ per-element references; the
        # MatPES weights ship with calc_repuls=False and no repulsion module).
        # The adapter must replicate the SAME conversion or its energies and
        # forces differ from the calculator by the scale factor and offsets.
        self.data_std = float(loaded.data_std)
        self.data_mean = float(loaded.data_mean)
        self.calc_repuls = bool(getattr(loaded, "calc_repuls", False))
        self.repuls = getattr(loaded, "repuls", None)
        self.element_refs = loaded.element_refs
        # The reference/repulsion modules ride on the graph: they must sit on the
        # same device as the backbone, or element_refs(g) fails on GPU runs.
        if self.repuls is not None:
            self.repuls.to(ADAPT_DEVICE)
        if self.element_refs is not None:
            self.element_refs.to(ADAPT_DEVICE)

    def graphs(self, atoms) -> list:
        return list(atoms)

    def collate(self, graphs, device: str | None = None):
        """Build graphs and attach lattice/pbc_offshift/pos exactly as
        matgl.apps.pes.Potential.forward does: the Atoms2Graph graph carries
        frac_coords, and the model needs Cartesian pos plus per-edge PBC
        offsets computed from the lattice. g.pos built here is the coordinate
        leaf the caller differentiates."""
        import copy
        target = ADAPT_DEVICE if device is None else device
        model_dtype = next(self.model.parameters()).dtype
        gs, lattices, states = [], [], []
        for atoms_frame in graphs:
            graph, lattice, state_default = self._atoms2graph.get_graph(atoms_frame)
            gs.append(graph)
            lattices.append(lattice)
            states.append(self._state_attr if self._state_attr is not None else state_default)
        graph = gs[0].to(target) if len(gs) == 1 else Batch.from_data_list(gs).to(target)
        lat = torch.stack([torch.as_tensor(x, dtype=model_dtype, device=target).reshape(3, 3)
                           for x in lattices])   # get_graph returns (1, 3, 3); flatten to (3, 3)
        state = torch.cat([torch.as_tensor(x, dtype=model_dtype, device=target).reshape(1, -1)
                           for x in states]) if states[0] is not None else None
        graph = copy.copy(graph)
        batch_size = graph.num_graphs if hasattr(graph, "num_graphs") else len(gs)
        # a single Atoms2Graph graph has no .batch; Potential.forward uses zeros
        if graph.batch is not None:
            edge_batch = graph.batch[graph.edge_index[0]]
            node_batch = graph.batch
        else:
            edge_batch = torch.zeros(graph.edge_index.shape[1], dtype=torch.long,
                                     device=graph.edge_index.device)
            node_batch = torch.zeros(graph.num_nodes, dtype=torch.long,
                                     device=graph.edge_index.device)
        graph.lattice = lat[edge_batch]                                        # (E, 3, 3)
        graph.pbc_offshift = (graph.pbc_offset.unsqueeze(dim=-1) * graph.lattice).sum(dim=1)
        lattice_per_node = lat[node_batch]
        graph.pos = (graph.frac_coords.unsqueeze(-1) * lattice_per_node).sum(dim=1)
        return {"g": graph, "lattice": lat, "state": state, "frames": list(graphs),
                "n_graphs": batch_size}

    def pos(self, b) -> torch.Tensor:
        return b["g"].pos

    def n_nodes(self, b) -> int:
        return int(b["g"].pos.shape[0])

    def node_batch(self, b) -> torch.Tensor:
        g = b["g"]
        if g.batch is not None:
            return g.batch
        return torch.zeros(g.num_nodes, dtype=torch.long, device=g.pos.device)

    def recv(self, b) -> torch.Tensor:
        return b["g"].edge_index[0]

    def send(self, b) -> torch.Tensor:
        return b["g"].edge_index[1]

    def edge_vectors(self, b) -> torch.Tensor:
        """Per-edge vectors incl. the periodic shift; pbc_offshift is already
        cartesian (collate builds it as pbc_offset x lattice per edge)."""
        g = b["g"] if "g" in b else b
        return g.pos[g.edge_index[1]] - g.pos[g.edge_index[0]] + g.pbc_offshift

    def energy_and_features(self, b) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-frame physical energies (full Potential conversion) and the
        per-atom invariant features, from one forward of the core model."""
        out = self.model(b["g"], b["state"])
        energy = out["total_energy"] if isinstance(out, dict) else out
        energy = torch.as_tensor(energy).reshape(-1)
        energy = self.data_std * energy + self.data_mean
        if self.calc_repuls:
            energy = energy + self.repuls(self.model.element_types, b["g"])
        if self.element_refs is not None:
            energy = energy + torch.squeeze(self.element_refs(b["g"]))
        block, field = self.feature_key
        features = self.model.feature_dict[block][field]
        return energy, features


class CHGNetMatpesBB(_MatglBBBase):
    name = "chgnet_matpes"
    feature_dim = 128
    feature_key = ("gc_4", "atom_feat")

    def __init__(self) -> None:
        super().__init__(os.environ.get(
            "ADAPT_CHGNET_DIR",
            str(ROOT / "backbones/chgnet/CHGNet-PES-MatPES-PBE-1M-2026.9"),
        ))


class M3GNetMatpesBB(_MatglBBBase):
    name = "m3gnet_matpes"
    feature_dim = 64
    feature_key = ("gc_3", "node_feat")

    def __init__(self) -> None:
        super().__init__(os.environ.get(
            "ADAPT_M3GNET_DIR",
            str(ROOT / "backbones/matgl-m3gnet-matpes/M3GNet-PES-MatPES-PBE-2025.2"),
        ))
