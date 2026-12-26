"""Returned geometry, independent of selection and occupancy."""

from pathlib import Path
import warnings

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.analysis.disorder.diagnostics import ReplicaGeometryWarning
from molcrys_kit.analysis.disorder.replica_checks import final_contacts
from molcrys_kit.analysis.disorder.solver import DisorderSolver
from molcrys_kit.io.cif import DisorderInfo

DATA = Path(__file__).resolve().parents[2] / "data" / "cif"


@pytest.mark.parametrize("epsilon", [0.0, 1e-13])
def test_short_contact_in_skew_cell(epsilon):
    # The nearest image is displaced by -2a even though both fractional
    # components are below 1/2. Direct distance exceeds 8 angstroms.
    cell = np.array([[4.0, 0.0, 0.0], [20.0, 1.0, 0.0], [0.0, 0.0, 10.0]])
    info = DisorderInfo(
        labels=["A", "B"],
        symbols=["C", "C"],
        occupancies=[1.0, 1.0],
        disorder_groups=[0, 0],
        assemblies=["", ""],
        frac_coords=np.array([[0.0, 0.0, 0.0], [epsilon, 0.4, 0.0]]),
        lattice_matrix=cell,
        pbc=(True, False, False),
    )
    (finding,) = final_contacts(info, cell, [0, 1])
    assert finding["image"] == [-2, 0, 0]
    assert finding["distance"] == pytest.approx(0.4, abs=1e-12, rel=0)
    info.pbc = (False, False, False)
    assert final_contacts(info, cell, [0, 1]) == []


def test_reconstructed_full_sites_warn_without_dropping_atoms(tmp_path):
    source = (DATA / "synthetic_face_crossing_water.cif").read_text()
    path = tmp_path / "close.cif"
    path.write_text(source.replace("0.0657000000", "0.0100000000"))
    with pytest.warns(ReplicaGeometryWarning, match="overlap"):
        crystal, kept = generate(str(path), return_kept_indices=True)[0]
    assert sorted(kept) == [0, 1, 2]
    (finding,) = crystal.disorder_provenance.geometry_findings
    assert finding["distance"] == pytest.approx(0.4, abs=1e-12, rel=0)
    assert finding["image"] == [1, 0, 0]
    path.write_text(source)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ReplicaGeometryWarning)
        assert not generate(str(path))[0].disorder_provenance.geometry_findings


def test_missing_ordered_h_is_not_silent(monkeypatch):
    original = DisorderSolver._postprocess_independent_set

    def omit_last(self, selection):
        return [i for i in original(self, selection) if i != 2]

    monkeypatch.setattr(DisorderSolver, "_postprocess_independent_set", omit_last)
    with pytest.warns(UserWarning, match="fully occupied"):
        generate(str(DATA / "synthetic_face_crossing_water.cif"))
