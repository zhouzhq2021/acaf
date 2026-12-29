"""Lazy backbone loader for multi-architecture evaluation and adaptation."""
from __future__ import annotations


def get_bb(name: str):
    """Instantiate a differentiable non-MACE backbone wrapper by registry name."""
    if name == "orb":
        from .backbone_orb import OrbBB
        return OrbBB()
    if name == "sevenn_mf":
        from .backbone_sevenn_mf import SevenNetMFBB
        return SevenNetMFBB()
    if name == "mattersim":
        from .backbone_mattersim import MatterSimBB
        return MatterSimBB()
    if name == "nequip":
        from .backbone_nequip import NequipBB
        return NequipBB()
    if name == "allegro":
        from .backbone_allegro import AllegroBB
        return AllegroBB()
    if name == "dpa4_air":
        from .backbone_dpa4 import DPA4AirBB
        return DPA4AirBB()
    if name == "chgnet_matpes":
        from .backbone_matgl import CHGNetMatpesBB
        return CHGNetMatpesBB()
    if name == "m3gnet_matpes":
        from .backbone_matgl import M3GNetMatpesBB
        return M3GNetMatpesBB()
    raise ValueError(
        f"unknown backbone {name!r}; expected one of "
        "orb, sevenn_mf, mattersim, nequip, allegro, dpa4_air, chgnet_matpes, m3gnet_matpes"
    )
