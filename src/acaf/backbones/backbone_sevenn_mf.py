"""SevenNet-MF-ompa backbone wrapper (env .venv-gnn, sevenn 0.13): same port as cf_bb_sevenn (SevenNet-0) with the
multi-fidelity checkpoint and the 'mpa' modality (PBE(+U), MPtrj+sAlex) set on every graph."""
import os
from pathlib import Path

import sevenn._keys as K
from . import backbone_sevenn as S

ROOT = Path(__file__).resolve().parents[3]
class SevenNetMFBB(S.SevenNetBB):
    name = "sevenn_mf"; MODAL = "mpa"
    def __init__(self):
        S.CKPT = os.environ.get(
            "ADAPT_SEVENNET_CHECKPOINT",
            str(ROOT / "backbones/sevennet-mf-ompa/checkpoint_sevennet_mf_ompa.pth"),
        )
        super().__init__()
        mm = self.model.modal_map; assert mm and self.MODAL in mm, f"modal_map {mm}"
        self.model.eval_modal_map = True
    def graphs(self, atoms):
        gs = super().graphs(atoms)
        for g in gs: g[K.DATA_MODALITY] = self.MODAL
        return gs
    def energy_and_features(self, b):
        """Per-frame frozen energies and the top-level NODE_FEATURE (mpa modality)."""
        out = self._forward(b)
        return out[K.PRED_TOTAL_ENERGY].reshape(-1), out[K.NODE_FEATURE]
