"""Dataset reading helpers normalizing standard extxyz and Equitrain REF_* formats."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read


def is_isolated_atom(atoms: Atoms) -> bool:
    """Return True if an ASE frame represents an isolated reference atom."""
    return len(atoms) == 1 or atoms.info.get("config_type") == "IsolatedAtom"


def get_ref_energy(atoms: Atoms) -> float:
    """Extract reference potential energy, preferring Equitrain's ``REF_energy`` key."""
    if "REF_energy" in atoms.info:
        return float(atoms.info["REF_energy"])
    return float(atoms.get_potential_energy())


def get_ref_forces(atoms: Atoms) -> np.ndarray:
    """Extract reference atomic forces (N, 3), preferring Equitrain's ``REF_forces`` key."""
    if "REF_forces" in atoms.arrays:
        return np.asarray(atoms.arrays["REF_forces"], dtype=np.float64)
    return np.asarray(atoms.get_forces(), dtype=np.float64)


def attach_ref_calculator(atoms: Atoms) -> Atoms:
    """Ensure ``atoms.get_potential_energy()`` and ``atoms.get_forces()`` return reference targets."""
    has_energy = atoms.calc is not None and "energy" in getattr(atoms.calc, "results", {})
    has_forces = atoms.calc is not None and "forces" in getattr(atoms.calc, "results", {})
    if has_energy and has_forces and "REF_energy" not in atoms.info and "REF_forces" not in atoms.arrays:
        return atoms
    energy = get_ref_energy(atoms)
    forces = get_ref_forces(atoms)
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
    return atoms


def _apply_slice(frames: list[Atoms], slice_str: str) -> list[Atoms]:
    s = slice_str.strip()
    if not s or s == ":":
        return frames
    if ":" not in s:
        return [frames[int(s)]]
    parts = [int(p) if p.strip() != "" else None for p in s.split(":")]
    if len(parts) > 3:
        raise ValueError(f"Unsupported slice syntax: {slice_str!r}")
    return frames[slice(*parts)]


def read_frames(
    path: str | Path,
    slice_str: str = ":",
    *,
    drop_isolated: bool = True,
) -> list[Atoms]:
    """Read atomic configurations from extxyz/xyz, normalize REF_* keys, and optionally drop isolated atoms."""
    raw = list(read(str(path), index=":"))
    filtered = [a for a in raw if not is_isolated_atom(a)] if drop_isolated else list(raw)
    selected = _apply_slice(filtered, slice_str)
    return [attach_ref_calculator(a) for a in selected]


__all__ = [
    "attach_ref_calculator",
    "get_ref_energy",
    "get_ref_forces",
    "is_isolated_atom",
    "read_frames",
]
