"""SHELX adapter regressions using synthetic source data."""

from hashlib import sha256

import numpy as np
import pytest

from molcrys_kit.model_building.hypotheses import infer_site_hypotheses
from molcrys_kit.model_building.observations import ObservedScalar
from molcrys_kit.refinement.shelx import ShelxImportError, parse_shelx, read_shelx

_CELL = b"CELL 0.71 9 10 11 90 90 90\n"
_HEADER = b"TITL Synthetic model\n" + _CELL + b"LATT -1\nSFAC C O D\nUNIT 6 2 1\n"


def test_byte_round_trip_and_continued_source_spans(tmp_path):
    source = (
        b"\xef\xbb\xbfTITL A title with ! and = \xf6\r\n"
        b"CELL 0.71 9 10 11 90 90 90\r\n"
        b"LATT -1\r\nSFAC C O\r\n"
        b" \tindented comment\r\n"
        b"REM Preserved ! detail = text\r\n\r\n"
        b"FVAR 1.2 .45\r\n"
        b"EQIV $1 X+1,Y,Z\r\n"
        b"SUMP 1.0 0.02 1 2 1 3\r\n"
        b"FutureCard alpha beta\r\n"
        b"C1 1 .20 .33 .41 11 .040 .030 = ! keep spacing\r\n"
        b"  .020 -.003 .002 .001 ! anisotropic U\r\n"
        b"HKLF 4\r\nEND\r\n"
        b"WGHT .04 .31\r\n"
        b"Q1 1 .10 .20 .30 11 .05 .82"
    )
    path = tmp_path / "observation.res"
    path.write_bytes(source)

    document = read_shelx(path)

    assert document.source.source_id == path.name
    assert document.source.sha256 == sha256(source).hexdigest()
    assert document.to_bytes() == path.read_bytes() == source
    assert (
        b"".join(source[start:end] for start, end in (r.span for r in document.records))
        == source
    )
    assert document.hklf == 4
    assert document.overall_scale == pytest.approx(1.2)
    assert document.free_variables == pytest.approx((0.45,))
    kinds = {record.keyword: record.kind for record in document.records}
    assert kinds["EQIV"] == kinds["SUMP"] == kinds["FutureCard"] == "opaque"
    assert kinds["WGHT"] == "trailing"
    atom = document.atoms[0]
    assert atom.record.line == 12
    for token in atom.record.tokens:
        assert source[slice(*token.span)].decode("ascii") == token.value
    assert b"keep spacing\r\n  .020" in source[slice(*atom.record.span)]
    site = document.asu.site(atom.site_id)
    assert site.displacement[0].convention == "SHELX_U11_U22_U33_U23_U13_U12"
    assert [u.value for u in site.displacement[0].values] == pytest.approx(
        (0.040, 0.030, 0.020, -0.003, 0.002, 0.001)
    )
    (peak,) = document.peaks
    assert peak.label == "Q1"
    assert peak.height_e_per_A3.value == pytest.approx(0.82)
    assert peak.fractional_position == (0.1, 0.2, 0.3)


def test_sof_normalization_distinguishes_fixed_and_linked_special_positions():
    document = parse_shelx(
        _CELL + b"LATT 1\nSFAC C O D\n"
        b"C0  1 0 0 0 10.5 .04\n"
        b"C1  1 .23 .34 .45 21 .04\n"
        b"O1  2 .23 .34 .45 -21 .04\n"
        b"O0  2 .5 .5 .5 20.5 .04\n"
        b"D0  3 .5 .5 .5 -20.5 .04\n"
        b"FVAR 1.1\nFVAR .35\nHKLF 4\n"
    )
    asu = document.asu
    fixed, related, complement, special, isotope = document.atoms

    assert fixed.occupancy.population == pytest.approx(0.5)
    assert fixed.occupancy.mode == "fixed"
    assert asu.orbit(fixed.site_id).stabilizer_order == 2
    assert asu.orbit(fixed.site_id).multiplicity == 1
    assert asu.site(fixed.site_id).occupancy.value == pytest.approx(1)
    assert asu.observed_cell_population(fixed.site_id) == pytest.approx(1)
    assert asu.orbit(related.site_id).multiplicity == 2
    assert related.occupancy.mode == "variable"
    assert related.occupancy.free_variable == 2
    assert complement.occupancy.mode == "complement"
    assert complement.occupancy.free_variable == 2
    assert asu.site(related.site_id).occupancy.value == pytest.approx(0.35)
    assert asu.site(complement.site_id).occupancy.value == pytest.approx(0.65)
    assert special.occupancy.population == pytest.approx(0.175)
    assert special.occupancy.normalized == pytest.approx(0.35)
    assert isotope.occupancy.population == pytest.approx(0.325)
    assert isotope.occupancy.normalized == pytest.approx(0.65)
    assert sum(
        asu.observed_cell_population(atom.site_id) for atom in (special, isotope)
    ) == pytest.approx(1)
    assert asu.site(isotope.site_id).isotope == 2
    assert asu.site(isotope.site_id).element_candidates == ("H",)


def test_sof_11_on_evaluated_twofold_special_site_is_not_clamped():
    document = parse_shelx(_CELL + b"LATT 1\nSFAC C\nC1 1 0 0 0 11.0 .04\nHKLF 4\n")
    (atom,) = document.atoms
    site = document.asu.site(atom.site_id)
    orbit = document.asu.orbit(atom.site_id)

    assert atom.occupancy.atom_token == "11.0"
    assert atom.occupancy.mode == "fixed"
    assert atom.occupancy.population == pytest.approx(1.0)
    assert atom.occupancy.normalized == pytest.approx(2.0)
    assert site.fractional_position == (0.0, 0.0, 0.0)
    assert site.occupancy.value == pytest.approx(2.0)
    assert site.occupancy.raw == "11.0"
    assert site.occupancy_issue == "outside_unit_interval"
    assert orbit.stabilizer_order == 2
    assert orbit.multiplicity == 1
    assert document.asu.observed_cell_population(atom.site_id) is None
    assert {item.code for item in document.diagnostics} == {
        "occupancy_outside_unit_interval"
    }


def test_scoped_labels_part_and_afix_override_preserve_parameter_ties():
    document = parse_shelx(
        _HEADER + b"FVAR 1.0 .3 .8\n"
        b"RESI GLY 1 7\nPART 1 21\n"
        b"AFIX 43 0.95 31 -1.2\n"
        b"C1  1 .2 .1 .3 11 .06\n"
        b"O1  2 0 0 0 11 .06\n"
        b"PART -2 -21\n"
        b"C1  1 .4 .2 .3 11 .06\n"
        b"PART 0\n"
        b"C1'  1 .6 .2 .3 11 .06\n"
        b"AFIX 0\nRESI 2 GLY\nPART 1\n"
        b"C1  1 .2 .4 .3 11 .06\nHKLF 4\n"
    )
    first, placeholder, negative, afix_only, other_residue = document.atoms

    assert len({atom.site_id for atom in document.atoms}) == 5
    assert all(atom.residue.residue_class == "GLY" for atom in document.atoms)
    assert first.residue.alias == 7
    assert other_residue.residue.number == 2
    assert other_residue.afix == 0
    assert first.part == 1 and first.afix == 43
    assert first.occupancy.atom_token == "11"
    assert first.occupancy.effective_token == "21"
    assert first.occupancy.origin == "part"
    assert first.occupancy.normalized == pytest.approx(0.3)
    assert document.asu.site(first.site_id).disorder_assembly is None
    assert document.asu.site(first.site_id).disorder_group == "1"

    assert document.asu.site(placeholder.site_id).fractional_position is None
    assert document.asu.site(placeholder.site_id).fractional_raw == ("0", "0", "0")
    assert placeholder.occupancy.normalized is None
    assert negative.part == -2
    assert negative.occupancy.effective_token == "-21"
    assert negative.occupancy.population == pytest.approx(0.7)
    assert document.asu.site(negative.site_id).occupancy.value is None
    adp = document.asu.site(negative.site_id).displacement[0]
    assert adp.convention == "SHELX_riding_Ueq_coefficient"
    assert adp.values[0].raw == "-1.2"
    assert afix_only.occupancy.origin == "afix"
    assert afix_only.occupancy.normalized == pytest.approx(0.8)
    assert {item.code for item in document.diagnostics} == {
        "afix_geometry",
        "negative_part_occupancy",
        "unevaluated_occupancy",
        "unevaluated_position",
    }


def test_missing_and_out_of_range_observations_are_preserved():
    document = parse_shelx(
        _HEADER + b"C1 1 .2 .3 .4\nC2 1 .2 .3 .4 31 .01\n"
        b"C3 1 .2 .3 .4 11.20 .01\nC4 1 .2 .3 .4 9.9 .01\nHKLF 4\n"
    )
    missing, tied, over, under = document.atoms

    assert missing.occupancy.origin == "default"
    assert tied.occupancy.free_variable == 3
    assert document.asu.site(tied.site_id).occupancy.raw == "31"
    assert document.asu.site(tied.site_id).occupancy.value is None
    assert document.asu.site(over.site_id).occupancy.value == pytest.approx(1.2)
    assert document.asu.site(under.site_id).occupancy.value == pytest.approx(-0.1)
    assert document.asu.site(over.site_id).occupancy.standard_uncertainty is None
    assert [item.code for item in document.diagnostics].count(
        "occupancy_outside_unit_interval"
    ) == 2


def test_source_symmetry_retains_written_lattice_translation():
    document = parse_shelx(
        _CELL + b"LATT -1\nSYMM 1 - X, Y, Z\nSFAC C\nC1 1 .25 .20 .30 11 .05\nHKLF 4\n"
    )

    assert len(document.asu.symmetry.operations) == 2
    operation = document.asu.symmetry.operations[1]
    assert operation.xyz == "1-X,Y,Z"
    np.testing.assert_array_equal(operation.translation, (1, 0, 0))
    np.testing.assert_allclose(operation.apply((0.25, 0.20, 0.30)), (0.75, 0.20, 0.30))


def test_near_special_site_preserves_the_source_orbit():
    document = parse_shelx(
        _CELL + b"LATT 1\nSFAC C\nC1 1 .5002 .5 .5 10.5 .03\nHKLF 4\n"
    )
    (atom,) = document.atoms
    assert document.asu.orbit(atom.site_id).stabilizer_order == 1
    assert document.asu.site(atom.site_id).occupancy.value == pytest.approx(0.5)


def test_rhombohedral_centering_and_implicit_inversion():
    document = parse_shelx(
        b"CELL 0.71 9 9 14 90 90 120\nLATT 3\nSFAC C\nC1 1 0 0 0 10.5 .05\nHKLF 4\n"
    )

    (atom,) = document.atoms
    assert len(document.asu.symmetry.operations) == 6
    assert document.asu.orbit(atom.site_id).multiplicity == 3
    assert document.asu.orbit(atom.site_id).stabilizer_order == 2
    assert document.asu.observed_cell_population(atom.site_id) == pytest.approx(3)


def test_custom_scattering_factors_preserve_opaque_labels():
    source = (
        _HEADER + b"SFAC Cu2+ 1 2 3 4 5 6 7 8 =\n 9 10 11 12 13 14\n"
        b"SFAC Cus 1 2 3 4 5 6 7 8 9 10 11 12 13 14\n"
        b"Cu1 4 .2 .3 .4 11 .05\nCu2 5 .2 .3 .4 11 .05\nEND\n"
    )
    document = parse_shelx(source)
    resolved, unresolved = document.asu.sites

    assert document.sfac_labels == ("C", "O", "D", "Cu2+", "Cus")
    assert resolved.element_candidates == ("Cu",)
    assert resolved.formal_charge is None
    assert unresolved.element_candidates == ()


@pytest.mark.parametrize("card", [b"+missing.ins", b"++missing.ins", b"MOVE .5 0 0"])
def test_unsupported_model_source_remains_inspectable(card):
    source = _HEADER + card + b"\nC1 1 .2 .3 .4 11 .05\nHKLF 4\n"

    document = parse_shelx(source)

    assert document.asu is None
    assert not document.atoms
    assert document.to_bytes() == source
    assert document.diagnostics[0].code in {
        "unresolved_include",
        "unsupported_model_card",
    }


def test_empty_seed_keeps_cell_and_reflection_modifiers():
    document = parse_shelx(_HEADER + b"TREF\nHKLF 4 2\nEND\n")
    assert document.asu.sites == ()
    assert document.hklf == 4
    assert [item.code for item in document.diagnostics] == ["hklf_options"]


def test_shelxt_source_preserves_initial_solution_heights():
    source = _HEADER + (
        b"REM SHELXT solution in P1\n"
        b"C01 1 .2 .3 .4 11 .05 6.24\n"
        b"HKLF 4\n"
        b"Q1 1 .3 .4 .5 11 .05 1.38\n"
    )

    document = parse_shelx(source)

    (atom,) = document.atoms
    assert atom.solution_peak_height.value == pytest.approx(6.24)
    assert atom.solution_peak_height.raw == "6.24"
    assert document.peaks[0].height_e_per_A3.value == pytest.approx(1.38)
    assert document.asu.site(atom.site_id).displacement[0].values[
        0
    ].value == pytest.approx(0.05)
    assert document.to_bytes() == source


@pytest.mark.parametrize(
    ("tail", "error"),
    [
        (b"C1 1 .1 .2 .3 11 .05 =\nHKLF 4\n", "indented continuation"),
        (b"C1 4 .1 .2 .3 11 .05\n", "undefined SFAC"),
        (b"C1 1 .1 .2 .3 11 .05 .3\n", "unsupported atom parameter layout"),
        (b"C1 1 .1 .2 .3 11 .05\nc1 1 .8 .9 .7 11 .05\n", "duplicate source site IDs"),
        (b"SYMM -Y,X,Z\nEND\n", "lattice metric"),
        (b"SYMM X+1/3,Y,Z\nEND\n", "missing an inverse"),
    ],
)
def test_invalid_model_refused(tail, error):
    with pytest.raises(ShelxImportError, match=error):
        parse_shelx(_HEADER + tail)


def test_omitted_sof_applies_documented_defaults_on_evaluable_sites():
    general = parse_shelx(_HEADER + b"C1 1 .2 .3 .4\nHKLF 4\n")
    (atom,) = general.atoms
    site = general.asu.site(atom.site_id)
    assert atom.occupancy.atom_token is None
    assert atom.occupancy.effective_token is None
    assert atom.occupancy.origin == "default"
    assert atom.occupancy.mode == "fixed"
    assert atom.occupancy.population == pytest.approx(1.0)
    assert atom.occupancy.normalized == pytest.approx(1.0)
    assert site.occupancy == ObservedScalar()
    assert site.effective_model_occupancy == pytest.approx(1.0)
    assert site.occupancy_provenance == "default"
    assert general.asu.observed_cell_population(atom.site_id) == pytest.approx(1.0)
    assert "unevaluated_occupancy" not in {item.code for item in general.diagnostics}
    report = infer_site_hypotheses(general.asu, (atom.site_id,))
    assert report.status == "no_change"

    explicit = parse_shelx(_HEADER + b"C1 1 .2 .3 .4 11.0 .04\nHKLF 4\n")
    (explicit_atom,) = explicit.atoms
    explicit_site = explicit.asu.site(explicit_atom.site_id)
    assert explicit_atom.occupancy.atom_token == "11.0"
    assert explicit_site.occupancy.value == pytest.approx(1.0)
    assert explicit_site.occupancy.raw == "11.0"
    assert explicit_site.occupancy_provenance == "explicit"
    assert (
        infer_site_hypotheses(explicit.asu, (explicit_atom.site_id,)).status
        == "no_change"
    )

    special = parse_shelx(_CELL + b"LATT 1\nSFAC C\nC1 1 0 0 0\nHKLF 4\n")
    (special_atom,) = special.atoms
    special_site = special.asu.site(special_atom.site_id)
    assert special.asu.orbit(special_atom.site_id).stabilizer_order == 2
    assert special_atom.occupancy.atom_token is None
    assert special_atom.occupancy.effective_token is None
    assert special_atom.occupancy.origin == "default"
    assert special_atom.occupancy.population == pytest.approx(0.5)
    assert special_atom.occupancy.normalized == pytest.approx(1.0)
    assert special_site.occupancy == ObservedScalar()
    assert special_site.effective_model_occupancy == pytest.approx(1.0)
    assert special_site.occupancy_provenance == "default"
    assert special.asu.observed_cell_population(special_atom.site_id) == pytest.approx(
        1.0
    )
    assert "unevaluated_occupancy" not in {item.code for item in special.diagnostics}
    assert (
        infer_site_hypotheses(special.asu, (special_atom.site_id,)).status
        == "no_change"
    )


def test_omitted_sof_on_unevaluable_afix_placeholder_stays_unevaluated():
    document = parse_shelx(
        _HEADER + b"AFIX 43\nH1 2 0 0 0\nAFIX 0\nC1 1 .2 .3 .4 11 .04\nHKLF 4\n"
    )
    placeholder, parent = document.atoms
    site = document.asu.site(placeholder.site_id)
    assert site.fractional_position is None
    assert placeholder.occupancy.origin == "default"
    assert placeholder.occupancy.atom_token is None
    assert placeholder.occupancy.population is None
    assert placeholder.occupancy.normalized is None
    assert site.occupancy == ObservedScalar()
    assert site.effective_model_occupancy is None
    assert site.occupancy_provenance == "unevaluated"
    assert {item.code for item in document.diagnostics} >= {
        "afix_geometry",
        "unevaluated_occupancy",
        "unevaluated_position",
    }
