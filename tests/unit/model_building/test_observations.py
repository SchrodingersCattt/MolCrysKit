"""Crystallographic oracles for the read-only observation and edit records."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from molcrys_kit.model_building.cif import read_cif_observations
from molcrys_kit.model_building.hypotheses import infer_site_hypotheses
from molcrys_kit.model_building.coordinates import (
    CoordinateEdit,
    propose_coordinate_edits,
)
from molcrys_kit.model_building.observations import (
    AsymmetricUnit,
    ObservedScalar,
    SiteObservation,
)
from molcrys_kit.structures.symmetry import CrystalSymmetry, FractionalAffineOperation


def _asu(lattice, xyz, *sites):
    operations = tuple(FractionalAffineOperation.from_xyz(op) for op in xyz)
    return AsymmetricUnit(lattice, CrystalSymmetry(operations), sites)


def test_special_position_keeps_exact_operation_and_cell_population():
    site = SiteObservation("S", (0.25, 0.0, 0.0), occupancy=ObservedScalar(1))
    alternate = SiteObservation(
        "A", site.fractional_position, occupancy=ObservedScalar(0.1)
    )
    near = SiteObservation("N", (0.250002, 0.0, 0.0), occupancy=ObservedScalar(0.5))
    asu = _asu(np.eye(3) * 12, ("-x-1/2,-y,-z", "x,y,z"), site, alternate, near)

    assert asu.orbit("S").multiplicity == 1
    assert asu.orbit("S").stabilizer_order == 2
    assert asu.orbit("S").stabilizers[0] == asu.image_reference("S", 0, (1, 0, 0))
    assert asu.observed_cell_population("S") == 1.0
    assert asu.observed_cell_population("A") == 0.1
    assert asu.orbit("N").multiplicity == 2
    assert asu.observed_cell_population("N") == 1.0
    assert len(asu.sites) == 3
    assert not asu.lattice.flags.writeable


def test_images_invert_and_preserve_explicit_unwrapped_crossing():
    site = SiteObservation("X", (0.99, 0.3, 0.4))
    asu = _asu(np.diag([10, 12, 14]), ("-x,-y,-z", "x,y,z"), site)
    moved = (1.01, 0.3, 0.4)
    inverted = asu.image_reference("X", 0, (3, 2, -1))
    direct = asu.image_reference("X", 1)
    assert asu.source_fractional(inverted, asu.fractional(inverted)) == pytest.approx(
        site.fractional_position
    )
    edits = (
        CoordinateEdit(inverted, (1.99, 1.7, -1.4)),
        CoordinateEdit(direct, moved),
    )
    proposed = propose_coordinate_edits(asu, edits)
    assert proposed.asu is asu
    assert proposed.fractional(direct) == pytest.approx(moved)
    assert proposed.cartesian(direct) == pytest.approx((10.1, 3.6, 5.6))
    assert proposed.fractional(inverted) == pytest.approx(edits[0].fractional_position)
    assert asu.fractional(direct) == site.fractional_position
    assert (
        propose_coordinate_edits(asu, ()).fractional(direct) == site.fractional_position
    )


def test_single_off_site_edit_refused_or_projected_in_cartesian_metric():
    site = SiteObservation("axis", (0.2, 0.0, 0.3))
    lattice = [[10, 0, 0], [5, 8, 0], [0, 0, 12]]
    asu = _asu(lattice, ("x,y,z", "x+y,-y,z"), site)
    edit = CoordinateEdit(asu.image_reference("axis", 0), (0.2, 0.01, 0.3))
    with pytest.raises(ValueError, match="stabilizer"):
        propose_coordinate_edits(asu, (edit,))
    with pytest.raises(ValueError, match="exceeds"):
        propose_coordinate_edits(
            asu, (edit,), symmetry_policy="project", max_projection_A=0.01
        )
    proposal = propose_coordinate_edits(
        asu, (edit,), symmetry_policy="project", max_projection_A=0.1
    )
    assert proposal.changes[0].projection_distance_A == pytest.approx(0.08)
    assert proposal.fractional(edit.image) == pytest.approx((0.205, 0, 0.3))
    assert asu.fractional(edit.image) == site.fractional_position


def test_conflicting_image_edits_and_orbit_gain_are_refused():
    asu = _asu(np.eye(3), ("x,y,z", "-x,-y,-z"), SiteObservation("X", (0.2, 0, 0)))
    direct = asu.image_reference("X", 0)
    inverted = asu.image_reference("X", 1)
    with pytest.raises(ValueError, match="conflicting"):
        propose_coordinate_edits(
            asu,
            (
                CoordinateEdit(direct, (0.3, 0, 0)),
                CoordinateEdit(inverted, (-0.25, 0, 0)),
            ),
        )
    with pytest.raises(ValueError, match="changes the symmetry orbit"):
        propose_coordinate_edits(asu, (CoordinateEdit(direct, (0, 0, 0)),))


def test_lattice_and_group_validation():
    with pytest.raises(ValueError, match="metric"):
        _asu(np.diag([1, 2, 3]), ("x,y,z", "y,x,z"))
    with pytest.raises(ValueError, match="not closed"):
        _asu(np.eye(3), ("x,y,z", "-x,y,z", "x,-y,z"))
    with pytest.raises(ValueError, match="duplicate"):
        _asu(np.eye(3), ("x,y,z", "x+1,y,z"))


_SOURCE_CIF = b"""data_observations
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P -1'
loop_
_space_group_symop_operation_xyz
'-x-1/2,-y,-z'
'x,y,z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
_atom_site_disorder_assembly
_atom_site_disorder_group
D1 D 0.2500(2) 0 0 1.050(7) ? . .
Q1 ? ? 0.1 0.2 ? 0.02(1) A 2
loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
D1 0.015(2) 0.02
"""


def test_cif_preserves_missing_refined_values_and_aniso_source(tmp_path):
    path = tmp_path / "observations.cif"
    path.write_bytes(_SOURCE_CIF)

    asu = read_cif_observations(path)
    assert asu.source.sha256 == sha256(_SOURCE_CIF).hexdigest()
    assert asu.source.block == "data_observations"
    first = asu.site("label:D1")
    assert first.element_candidates == ("H",)
    assert first.isotope == 2
    assert first.occupancy.value == 1.05
    assert first.occupancy.standard_uncertainty == pytest.approx(0.007)
    assert first.occupancy.raw == "1.050(7)"
    assert first.occupancy_issue == "outside_unit_interval"
    assert asu.observed_cell_population(first.site_id) is None
    assert first.fractional_raw[0] == "0.2500(2)"
    assert first.fractional_su[0] == pytest.approx(0.0002)
    assert asu.symmetry.operations[0].translation[0] == -0.5
    aniso = first.displacement[1]
    assert aniso.convention == "CIF_Uij"
    assert aniso.values[0] == ObservedScalar(0.015, 0.002, "0.015(2)")
    assert aniso.values[2].value is None
    second = asu.site("label:Q1")
    assert second.element_candidates == ()
    assert second.fractional_position is None
    assert second.occupancy == ObservedScalar(raw="?")
    assert (second.disorder_assembly, second.disorder_group) == ("A", "2")
    assert path.read_bytes() == _SOURCE_CIF


def test_cif_block_selection_and_no_invented_occupancy(tmp_path):
    path = tmp_path / "blocks.cif"
    source = _SOURCE_CIF.replace(b"_atom_site_occupancy\n", b"")
    source = source.replace(b" 1.050(7) ? . .", b" ? . .")
    source = source.replace(b"0.1 0.2 ? 0.02", b"0.1 0.2 0.02")
    path.write_bytes(b"data_annotation\n_note 'two blocks'\n" + source)

    with pytest.raises(ValueError, match="multiple data blocks"):
        read_cif_observations(path)
    asu = read_cif_observations(path, block="observations")
    assert asu.site("label:D1").occupancy == ObservedScalar()


def test_pinned_disorder_fixture_keeps_marginals_and_special_site_population():
    path = Path(__file__).resolve().parents[2] / "data/cif/forward/IQUHUY.cif"
    asu = read_cif_observations(path)
    assert len(asu.sites) == 18
    assert len(asu.symmetry.operations) == 8
    partial = [site for site in asu.sites if site.occupancy.value == 0.5]
    assert len(partial) == 4
    assert {site.disorder_group for site in partial} == {"1", "2"}
    assert all(asu.orbit(site.site_id).multiplicity == 4 for site in partial)
    assert sum(asu.observed_cell_population(site.site_id) for site in asu.sites) == 96


def test_near_integer_twofold_group_validates_like_exact_integer():
    identity = FractionalAffineOperation(np.eye(3), np.zeros(3), xyz="x,y,z")
    site = SiteObservation("C", (0.2, 0.3, 0.4), occupancy=ObservedScalar(1))
    near = FractionalAffineOperation(np.diag((-1 + 1e-10, -1.0, 1.0)), np.zeros(3))
    exact = FractionalAffineOperation(np.diag((-1.0, -1.0, 1.0)), np.zeros(3))
    assert near.equivalent_to(near.inverse())
    for lattice, rotation in (
        (np.eye(3), near),
        (np.eye(3), exact),
        (
            np.eye(3) * 10.0,
            FractionalAffineOperation(np.diag((-1 + 1e-12, -1.0, 1.0)), np.zeros(3)),
        ),
    ):
        asu = AsymmetricUnit(lattice, CrystalSymmetry((identity, rotation)), (site,))
        assert asu.orbit("C").multiplicity == 2
        assert asu.orbit("C").stabilizer_order == 1


def _p1_cif(operations, occupancy="1.0"):
    ops = "\n".join(f"'{item}'" for item in operations)
    return f"""data_mismatch
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_IT_number 2
_space_group_name_H-M_alt 'P-1'
loop_
_space_group_symop_operation_xyz
{ops}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
C1 C 0 0.2 0 {occupancy}
""".encode()


def test_cif_declared_pminus1_does_not_accept_twofold_operations(tmp_path):
    conflicting = tmp_path / "twofold.cif"
    conflicting.write_bytes(_p1_cif(("x,y,z", "-x,y,-z")))
    with pytest.raises(ValueError, match="do not match P-1"):
        read_cif_observations(conflicting)

    inversion = tmp_path / "inversion.cif"
    inversion.write_bytes(_p1_cif(("x,y,z", "-x,-y,-z")))
    asu = read_cif_observations(inversion)
    assert asu.symmetry.space_group_number == 2
    assert asu.orbit("label:C1").multiplicity == 2
    assert asu.orbit("label:C1").stabilizer_order == 1
    assert asu.observed_cell_population("label:C1") == pytest.approx(2.0)


def test_image_reference_is_rejected_on_a_foreign_operation_order():
    site = SiteObservation("C1", (0.1, 0.2, 0.3), occupancy=ObservedScalar(1))
    first = _asu(np.eye(3) * 10.0, ("x,y,z", "-x,-y,-z"), site)
    second = _asu(np.eye(3) * 10.0, ("-x,-y,-z", "x,y,z"), site)
    identity = first.image_reference("C1", 0)
    assert first.fractional(identity) == pytest.approx((0.1, 0.2, 0.3))
    with pytest.raises(ValueError, match="snapshot"):
        second.fractional(identity)
    with pytest.raises(ValueError, match="snapshot"):
        propose_coordinate_edits(
            second, (CoordinateEdit(identity, (0.11, 0.21, 0.31)),)
        )
    proposal = propose_coordinate_edits(
        first, (CoordinateEdit(identity, (0.11, 0.21, 0.31)),)
    )
    assert proposal.fractional(identity) == pytest.approx((0.11, 0.21, 0.31))
    assert proposal.changes[0].proposed_position == pytest.approx((0.11, 0.21, 0.31))


def test_cif_unknown_occupancy_does_not_inherit_shelx_defaults(tmp_path):
    path = tmp_path / "unknown.cif"
    path.write_bytes(_p1_cif(("x,y,z", "-x,-y,-z"), occupancy="?"))
    asu = read_cif_observations(path)
    site = asu.site("label:C1")
    assert site.occupancy == ObservedScalar(raw="?")
    assert site.effective_model_occupancy is None
    assert site.occupancy_provenance == "unevaluated"
    assert site.occupancy_issue == "missing_or_unevaluated"
    assert asu.observed_cell_population(site.site_id) is None
    report = infer_site_hypotheses(asu, (site.site_id,))
    assert report.status == "ambiguous"
    assert report.marginals[0].observed == ObservedScalar(raw="?")
    assert report.marginals[0].attainable_range == (0.0, 1.0)
