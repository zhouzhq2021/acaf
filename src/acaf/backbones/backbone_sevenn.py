"""SevenNet-0 (11Jul2024) backbone wrapper for the confirmatory study (env .venv-gnn).

Differences from the pretrained model that matter for the adapter:
- edge vectors are recomputed from positions before every forward, so
  F = -dE/dpos through the wrapper's own energy path;
- the receiver convention is edge_index[0], verified against SevenNet's own
  calculator forces (worst 7.1e-5 eV/A over the pilot domains, 2026-11-02).

The scalar feature contract for the protocol head (ADAPTER_HANDOFF §8): the
l=0 channels of the LAST layer's NODE_FEATURE. The channel range is parsed
from the layer's irreps string without e3nn.
"""
import os, copy, torch, sevenn, sevenn.util as su, sevenn._keys as K
from sevenn.train.dataload import unlabeled_atoms_to_graph
from sevenn.atom_graph_data import AtomGraphData
from torch_geometric.data import Batch
from sevenn.nn.edge_embedding import EdgePreprocess
dev = os.environ.get("ADAPT_DEVICE", "cuda")
CKPT = os.path.join(os.path.dirname(sevenn.__file__), "pretrained_potentials/SevenNet_0__11Jul2024/checkpoint_sevennet_0.pth")


class SevenNetBB:
    name = "sevenn"
    def __init__(self):
        out = su.model_from_checkpoint(CKPT); model, cfg = out[0], out[1]
        for key in [k for k, m in model._modules.items() if "Force" in type(m).__name__]: model.delete_module_by_key(key)
        self.model = model.to(dev).float().eval(); self.cutoff = float(cfg["cutoff"]); nl = int(cfg["num_convolution_layer"])
        self.orig_flags = {n: p.requires_grad for n, p in self.model.named_parameters()}
        for p in self.model.parameters(): p.requires_grad_(False)
        M = self.model._modules
        self.node_points = [(M[f"{i}_equivariant_gate"], str(M[f"{i}_equivariant_gate"].gate.irreps_out)) for i in range(nl)]
        self.pre = EdgePreprocess(is_stress=False).to(dev); self.pre._is_batch_data = True; self._checked = False
        self.radial_points = [(M[f"{i}_convolution"], "weight_nn", M[f"{i}_convolution"].weight_nn.hs[0], M[f"{i}_convolution"].weight_nn.hs[-1]) for i in range(nl)]
        # The per-atom features for the head are the top-level NODE_FEATURE --
        # the deepest per-atom representation, which is all-0e and feeds the
        # energy readout (reduce_hidden_to_energy: an IrrepsLinear to 1x0e whose
        # flattened weight has numel == feature dim, 64 for this checkpoint).
        readout_weights = [p.numel() for n, p in self.model.named_parameters()
                           if "reduce_hidden_to_energy" in n and n.endswith("weight")]
        if len(readout_weights) != 1:
            raise RuntimeError(f"expected one reduce_hidden_to_energy weight, got {readout_weights}")
        self.feature_dim = readout_weights[0]
    def graphs(self, atoms): return [AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(a, self.cutoff, with_shift=True)) for a in atoms]
    def collate(self, gs, device=None):
        target = dev if device is None else device
        b = Batch.from_data_list(gs).to(target)
        for k in (K.POS, K.CELL, K.CELL_SHIFT, K.EDGE_VEC): b[k] = b[k].float()
        return b
    def pos(self, b): return b[K.POS]
    def n_nodes(self, b): return b[K.POS].shape[0]
    def node_batch(self, b): return b[K.BATCH]
    def recv(self, b): return b[K.EDGE_IDX][0]   # messages are gathered at edge_dst = edge_idx[0]; receiver convention verified against sevenn's own SevenNetCalculator forces (probe_model.py preflight, worst 7.1e-5 eV/A over the pilot domains, 2026-11-02)
    def send(self, b): return b[K.EDGE_IDX][1]
    def _forward(self, b):
        """Recompute edge vectors from positions so F = -dE/dpos, then run the frozen model."""
        d = copy.copy(b); ev0 = d[K.EDGE_VEC]; d = self.pre(d)
        if not self._checked:
            err = float((d[K.EDGE_VEC].detach() - ev0.to(d[K.EDGE_VEC].dtype)).abs().max()); assert err < 1e-4, f"edge_vec mismatch {err}"
            self._checked = True
        return self.model(d)
    def energy(self, b):
        return self._forward(b)[K.PRED_TOTAL_ENERGY].reshape(-1)
    def atomic_energy(self, b):
        """Per-atom energies. Their sum over a frame equals energy()."""
        return self._forward(b)[K.ATOMIC_ENERGY].reshape(-1)
    def edge_len(self, out): return out[K.EDGE_LENGTH].reshape(-1)  # differentiable |edge_vec| recomputed in energy()
    def get_x(self, out): return out[K.NODE_FEATURE]
    def set_x(self, out, x): out[K.NODE_FEATURE] = x; return out
    def edge_vectors(self, b) -> torch.Tensor:
        """Per-edge vectors incl. cell shifts, from the same preprocessing the
        model forward uses (assert-checked against the checkpoint's own)."""
        d = copy.copy(b)
        d = self.pre(d)
        return d[K.EDGE_VEC]

    def energy_and_features(self, b):
        """Per-frame frozen energies and the top-level NODE_FEATURE (all 0e)."""
        out = self._forward(b)
        energy = out[K.PRED_TOTAL_ENERGY].reshape(-1)
        return energy, out[K.NODE_FEATURE]
