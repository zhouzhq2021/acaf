"""ORB-v3 conservative-inf-omat backbone wrapper (env .venv-orb; orb-models 0.5.5, torch 2.6). Porting rule (protocol-A §1):
node points = node latents output by every AttentionInteractionNetwork (5 x 256 scalars; scalar MLP adapter);
radial point = the encoder edge MLP (_encoder._edge_fn), whose input is the cutoff-enveloped RBF x angular outer
product (vanishes at r_c, so a bias-free residual vanishes there too) - ORB has no per-layer radial weight network.
receiver = batch.receivers (vectors = pos[recv] - pos[send]). Energy = denormalized energy head + ZBL pair repulsion,
exactly as ConservativeForcefieldRegressor.forward, but with plain differentiable edge vectors (no stress/rotation
generator), F = -dE/dpos taken by the caller. Precision float32-highest (no TF32)."""
import os
from pathlib import Path

import torch
from orb_models.forcefield import pretrained, atomic_system, base
ROOT = Path(__file__).resolve().parents[3]
dev = os.environ.get("ADAPT_DEVICE", "cuda")
CK = os.environ.get(
    "ADAPT_ORB_CHECKPOINT",
    str(ROOT / "backbones/orb-v3/orb-v3-conservative-inf-omat-20250404.ckpt"),
)
class OrbBB:
    name = "orb"
    # No scalar-head support: the last-layer node latents are NOT rotation
    # invariant (max feature diff 0.64 under a 90-degree z rotation on the
    # acceptance frame), so a residual head on them would break rotational
    # invariance of the adapted energy. ADAPTER_HANDOFF.md section 8.
    def __init__(self):
        m = pretrained.orb_v3_conservative_inf_omat(weights_path=CK, device=dev, precision="float32-highest", compile=False, train=False)
        self.model = m.to(dev).float().eval(); self.sc = m.system_config
        # orb_models freezes every parameter when loaded with train=False (only the
        # energy reference head stays fixed even with train=True), but the released
        # model is fully trainable; record that fact so Adapted mode "naive" can
        # re-enable the whole backbone.
        self.orig_flags = {n: True for n, _ in self.model.named_parameters()}
        for p in self.model.parameters(): p.requires_grad_(False)
        g = self.model.model; L = g.gnn_stacks[0].latent_dim
        self.node_points = [(blk, f"{L}x0e") for blk in g.gnn_stacks]
        self.radial_points = [(g._encoder, "_edge_fn", int(g.edge_embed_size), int(L))]
        self.cutoff = float(self.sc.radius)
    def graphs(self, atoms):
        return [atomic_system.ase_atoms_to_atom_graphs(a, self.sc, device=torch.device("cpu"), output_dtype=torch.float32) for a in atoms]
    def collate(self, gs): return base.batch_graphs(gs).to(dev)
    def pos(self, b): return b.node_features["positions"]
    def n_nodes(self, b): return b.node_features["positions"].shape[0]
    def node_batch(self, b): return torch.repeat_interleave(torch.arange(len(b.n_node), device=b.n_node.device), b.n_node)
    def recv(self, b): return b.receivers
    def send(self, b): return b.senders
    def energy(self, b):
        vec, _, _ = b.compute_differentiable_edge_vectors(use_stress_displacement=False, use_rotation=False)
        b.edge_features["vectors"] = vec
        M = self.model; out = M.model(b); h = M.heads[M.energy_name]
        e = h.denormalize(h(out["node_features"], b), b)
        if M.pair_repulsion: e = e + M.pair_repulsion_fn(b)["energy"]
        return e.reshape(-1)
    def get_x(self, out): return out[0]
    def set_x(self, out, x): return (x, out[1])
