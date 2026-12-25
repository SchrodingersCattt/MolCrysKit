"""A disordered molecule keeps the geometry it is listed with."""

import os
import warnings

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    ReplicaGeometryWarning,
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.analysis.disorder.orientations import (
    geometry_findings,
    listed_geometry,
)
from molcrys_kit.io.cif import scan_cif_disorder

NATCOMM = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "cif", "NatComm-1.cif"
)


def _thiocyanates(info, kept):
    """``(angle N-C-S, C-S, C-N)`` around every kept thiocyanate carbon."""
    lattice = np.asarray(info.lattice_matrix)
    frac = np.asarray(info.frac_coords)

    def vector(i, j):
        delta = frac[j] - frac[i]
        return (delta - np.round(delta)) @ lattice

    found = []
    for carbon in (i for i in kept if info.labels[i] == "C1"):
        sulfur, nitrogen = (
            [
                vector(carbon, i)
                for i in kept
                if info.labels[i] == label and np.linalg.norm(vector(carbon, i)) < 1.9
            ]
            for label in ("S1", "N1")
        )
        assert len(sulfur) == 1 and len(nitrogen) == 1
        s, n = sulfur[0], nitrogen[0]
        cs, cn = np.linalg.norm(s), np.linalg.norm(n)
        angle = np.degrees(np.arccos(np.clip(s @ n / cs / cn, -1.0, 1.0)))
        found.append((angle, cs, cn))
    return found


@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
def test_thiocyanate_keeps_one_orientation(method):
    info = scan_cif_disorder(NATCOMM)
    options = {} if method == "optimal" else {"generate_count": 4, "random_seed": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ReplicaGeometryWarning)
        replicas = generate(
            NATCOMM, method=method, return_kept_indices=True, **options
        )
    for _crystal, kept in replicas:
        ligands = _thiocyanates(info, kept)
        assert len(ligands) == 6
        for angle, cs, cn in ligands:
            assert angle > 170.0
            assert cs == pytest.approx(1.65, abs=0.02)
            assert cn == pytest.approx(1.15, abs=0.02)


def test_geometry_check_tells_a_mixed_replica_from_a_sound_one():
    info = scan_cif_disorder(NATCOMM)
    lattice = np.asarray(info.lattice_matrix)
    listed = listed_geometry(info, lattice)

    def site(label, operation):
        return next(
            i
            for i, (l, o) in enumerate(zip(info.labels, info.sym_op_indices))
            if l == label and o == operation
        )

    def check(kept):
        return geometry_findings(info, lattice, listed, info.frac_coords, kept)

    carbon = site("C1", 0)
    assert check([carbon, site("S1", 0), site("N1", 0)]) == []
    # S and N of the orientation that is turned end for end.
    mixed = check([carbon, site("S1", 11), site("N1", 11)])
    assert mixed and mixed[0]["count"] >= 2
    # Right bond lengths, the two arms from different images.
    assert check([carbon, site("S1", 0), site("N1", 20)])


FLATTENED = "tests/data/cif/phenethylammonium_sp_p21m.cif"


def _flattened():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crystal = generate(FLATTENED)[0]
    return crystal, caught


def test_a_flattened_ring_is_reported():
    crystal, caught = _flattened()
    assert any(w.category is ReplicaGeometryWarning for w in caught)
    assert crystal.disorder_provenance.geometry_findings


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the CIF's ring sites cannot form a ring: C2 is bonded to C11 and its "
        "mirror image and no listed position of C2 is 1.35 A from both, so it "
        "stays midway between them"
    ),
)
def test_a_ring_beside_a_special_position_keeps_its_geometry():
    crystal, _caught = _flattened()
    assert not crystal.disorder_provenance.geometry_findings
