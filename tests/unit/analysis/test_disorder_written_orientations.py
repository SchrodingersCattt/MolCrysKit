"""Whole orientations written as PARTs, crossing on a position by chance.

The files are built from complete molecules.  PART 1 and PART 2 hold the
same atoms in two arrangements, and a few atoms of different elements fall on
one place: a bridging S-O that is flipped beside a ring with two orientations,
and two ring ligands (a six- and a five-membered one) that exchange sides
or take turns on one.
Nothing is substituted, so every molecule of every replica is complete.
"""

import collections
import os
import warnings

import pytest

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites as generate,
)

CIF_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")
CASES = {
    "synthetic_flipped_bridge": {"C20ORu2S": 4},
    "synthetic_exchanged_rings": {"C8Cl2N3Pt": 2},
    # The more occupied ring; the PARTs hold different numbers of atoms.
    "synthetic_unequal_rings": {"C5Cl2NPt": 2},
}


@pytest.mark.parametrize("name", CASES)
def test_every_molecule_is_complete(name):
    path = os.path.join(CIF_DIR, f"{name}.cif")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        [crystal] = generate(path)
    formulas = collections.Counter(m.get_chemical_formula() for m in crystal.molecules)
    assert dict(formulas) == CASES[name]
