"""Backbone weights and virtual-environment registry for ACAF."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _python(env: str) -> str:
    """Interpreter of the environment a backbone runs in (docs/BACKBONES_AND_ENVS.md).

    Defaults to the repository's ``.venv-<env>/bin/python`` layout; override with
    ``ACAF_PYTHON_<ENV>``, e.g. ``ACAF_PYTHON_MACE=/opt/envs/mace/bin/python``.
    """
    return os.environ.get(f"ACAF_PYTHON_{env.upper()}", str(ROOT / f".venv-{env}/bin/python"))


MODELS: dict[str, dict[str, object]] = {
    "mace": {
        "label": "MACE-MH-1",
        "kind": "mace",
        "python": _python("mace"),
        "package": "mace-torch",
        "checkpoint": ROOT / "backbones/mace-mh-1/mace-mh-1.model",
        "notes": "Primary reference backbone; load via MACECalculator(..., head='omat_pbe') and inject LoRA with mace.modules.lora.inject_lora.",
    },
    "orb": {
        "label": "ORB-v3 conservative-inf-omat",
        "kind": "orb",
        "python": _python("orb"),
        "package": "orb-models",
        "checkpoint": ROOT / "backbones/orb-v3/orb-v3-conservative-inf-omat-20250404.ckpt",
        "notes": "ORB-v3 conservative omat checkpoint; float32-highest precision. Note: last-layer node latents are not rotation invariant.",
    },
    "sevenn_mf": {
        "label": "SevenNet-MF-ompa",
        "kind": "sevenn_mf",
        "python": _python("gnn"),
        "package": "sevenn",
        "checkpoint": ROOT / "backbones/sevennet-mf-ompa/checkpoint_sevennet_mf_ompa.pth",
        "notes": "SevenNet graph edge vectors are recomputed before differentiating energy; mpa modality is fixed.",
    },
    "mattersim": {
        "label": "MatterSim-v1.0.0-5M",
        "kind": "mattersim",
        "python": _python("gnn"),
        "package": "mattersim",
        "checkpoint": ROOT / "backbones/mattersim-5m/mattersim-v1.0.0-5M.pth",
        "notes": "MatterSim M3GNet-type 5M checkpoint; last graph_conv block output gives per-atom 0e features.",
    },
    "nequip": {
        "label": "NequIP-OAM-L",
        "kind": "nequip",
        "python": _python("nequip"),
        "package": "nequip",
        "checkpoint": ROOT / "backbones/nequip-oam/NequIP-OAM-L-0.1.nequip.zip",
        "notes": "Drives internal SequentialGraphNetwork 'func' directly so ForceStressOutput does not consume the autograd graph.",
    },
    "allegro": {
        "label": "Allegro-OAM-L",
        "kind": "allegro",
        "python": _python("nequip"),
        "package": "nequip",
        "checkpoint": ROOT / "backbones/allegro-oam/Allegro-OAM-L-0.1.nequip.zip",
        "notes": "No per-node features; edge_features (n_edges, 1280) are mean-pooled onto center atoms edge_index[0].",
    },
    "dpa4_air": {
        "label": "DPA4-Air-OMat24",
        "kind": "dpa4_air",
        "python": _python("dpa"),
        "package": "deepmd",
        "checkpoint": ROOT / "backbones/dpa4-omat24-v20260911/DPA4-Air-OMat24-v20260911.pt",
        "notes": "Uses model.forward_common(..., atomic_output_only=True) and descriptor.forward_with_edges; Z-1 type index.",
    },
    "dpa4_max": {
        "label": "DPA4-Max-OMat24",
        "kind": "dpa4_max",
        "python": _python("dpa"),
        "package": "deepmd",
        "checkpoint": ROOT / "backbones/dpa4-omat24-v20260911/DPA4-Max-OMat24-v20260911.pt",
        "notes": "99M capacity ceiling DPA4 checkpoint on disk (set ADAPT_DPA4_CHECKPOINT when invoking DPA4AirBB or add dedicated wrapper).",
    },
    "chgnet_matpes": {
        "label": "CHGNet-MatPES-PBE-1M",
        "kind": "chgnet_matpes",
        "python": _python("matgl"),
        "package": "matgl",
        "checkpoint": ROOT / "backbones/chgnet/CHGNet-PES-MatPES-PBE-1M-2026.9",
        "notes": "Internal CHGNet.forward on Atoms2Graph with Potential data_std/data_mean/element_refs scaling.",
    },
    "m3gnet_matpes": {
        "label": "M3GNet-MatPES-PBE",
        "kind": "m3gnet_matpes",
        "python": _python("matgl"),
        "package": "matgl",
        "checkpoint": ROOT / "backbones/matgl-m3gnet-matpes/M3GNet-PES-MatPES-PBE-2025.2",
        "notes": "Internal M3GNet.forward on Atoms2Graph with Potential data_std/data_mean/element_refs scaling.",
    },
}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(with_sha256: bool = False) -> dict[str, dict[str, object]]:
    """Return registry metadata and on-disk availability for all backbones."""
    result: dict[str, dict[str, object]] = {}
    for name, spec in MODELS.items():
        path = Path(spec["checkpoint"])
        entry: dict[str, object] = {
            **{key: value for key, value in spec.items() if key != "checkpoint"},
            "checkpoint": str(path),
            "checkpoint_exists": path.exists(),
            "python_exists": Path(str(spec["python"])).is_file(),
        }
        if with_sha256:
            entry["checkpoint_sha256"] = sha256_file(path) if path.is_file() else None
        result[name] = entry
    return result


if __name__ == "__main__":
    import json

    print(json.dumps(describe(), indent=2, sort_keys=True))
