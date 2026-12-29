"""Tests for Equitrain REF_energy/REF_forces and IsolatedAtom dataset utilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from acaf.data_utils import get_ref_energy, get_ref_forces, is_isolated_atom, read_frames

ROOT = Path(__file__).resolve().parents[1]
EQUITRAIN_MP1000_16 = ROOT / "data/equitrain53/training_data/large_supercells/mp-1000/16.xyz"
TOMPA_TRAIN = ROOT / "data/tompa_lpsc/train.extxyz"


def test_read_frames_equitrain_drops_isolated_and_exposes_ref() -> None:
    if not EQUITRAIN_MP1000_16.exists():
        pytest.skip("Equitrain dataset not extracted")

    all_with_iso = read_frames(EQUITRAIN_MP1000_16, drop_isolated=False)
    assert len(all_with_iso) == 18
    assert sum(1 for a in all_with_iso if is_isolated_atom(a)) == 2

    bulk = read_frames(EQUITRAIN_MP1000_16, drop_isolated=True)
    assert len(bulk) == 16
    for atoms in bulk:
        assert not is_isolated_atom(atoms)
        assert atoms.get_chemical_formula() == "Ba32Te32"
        e_ase = atoms.get_potential_energy()
        f_ase = atoms.get_forces()
        assert np.isfinite(e_ase)
        assert np.all(np.isfinite(f_ase))
        assert e_ase == pytest.approx(get_ref_energy(atoms))
        np.testing.assert_allclose(f_ase, get_ref_forces(atoms))


def test_read_frames_standard_extxyz_preserves_targets() -> None:
    if not TOMPA_TRAIN.exists():
        pytest.skip("tompa_lpsc train.extxyz not found")

    frames = read_frames(TOMPA_TRAIN, slice_str=":4", drop_isolated=True)
    assert len(frames) == 4
    for atoms in frames:
        e_ase = atoms.get_potential_energy()
        f_ase = atoms.get_forces()
        assert np.isfinite(e_ase)
        assert f_ase.shape == (len(atoms), 3)
        assert np.all(np.isfinite(f_ase))
