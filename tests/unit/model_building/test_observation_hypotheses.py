"""Oracles for inverse occupancy fitting on supplied ASU observations."""

import json
import sys
from dataclasses import asdict

import numpy as np
import pytest

from molcrys_kit.constants.occupancy_fit import OCCUPANCY_FIT_FEASIBILITY_TOLERANCE
from molcrys_kit.model_building.hypotheses import (
    SiteAlternatives,
    infer_site_hypotheses,
)
from molcrys_kit.model_building.observations import (
    AsymmetricUnit,
    ObservedScalar,
    SiteObservation,
)
from molcrys_kit.structures.symmetry import (
    CrystalSymmetry,
    FractionalAffineOperation,
    identity_operation,
)


def _site(
    site_id,
    occupancy=None,
    *,
    uncertainty=None,
    elements=("C",),
    position=(0.21, 0.43, 0.17),
    raw=None,
):
    return SiteObservation(
        site_id=site_id,
        fractional_position=position,
        element_candidates=elements,
        occupancy=ObservedScalar(occupancy, uncertainty, raw),
    )


def _asu(*sites, inversion=False):
    operations = (identity_operation(),)
    if inversion:
        operations += (FractionalAffineOperation(-np.eye(3), np.zeros(3)),)
    return AsymmetricUnit(
        lattice=np.diag((9.0, 10.0, 11.0)),
        symmetry=CrystalSymmetry(operations),
        sites=sites,
    )


def _weights(report):
    return {
        item.configuration.site_ids: item.attainable_range
        for item in report.configurations
    }


# Attainable ranges, witnesses and compositions are LP optima from HiGHS, which
# meets constraints only to the solver feasibility tolerance and does not snap
# vertices. Compare them in occupancy units to that same tolerance; statuses,
# keys, assignments and multiplicities stay exact.
_TOL = OCCUPANCY_FIT_FEASIBILITY_TOLERANCE


def _lp(value):
    return pytest.approx(value, abs=_TOL, rel=0.0)


def _assert_same_lp_values(actual, expected):
    assert set(actual) == set(expected)
    for key, value in expected.items():
        assert actual[key] == _lp(value), key


def _assert_optional_lp(actual, expected):
    assert (actual is None) == (expected is None)
    if expected is not None:
        assert actual == _lp(expected)


def _assert_reports_match(report, other):
    """Structural equality; LP-derived floats agree to the solver tolerance."""
    assert report.feasibility_tolerance == other.feasibility_tolerance == _TOL
    for name in (
        "status",
        "uncertainty_scale",
        "max_configurations",
        "search_size",
        "source",
        "families",
        "forbidden",
        "expected_composition",
        "diagnostics",
    ):
        assert getattr(report, name) == getattr(other, name), name
    assert [
        (m.site_id, m.observed, m.multiplicity) for m in report.marginals
    ] == [(m.site_id, m.observed, m.multiplicity) for m in other.marginals]
    for left, right in zip(report.marginals, other.marginals):
        for name in ("predicted", "attainable_range", "residual"):
            _assert_optional_lp(getattr(left, name), getattr(right, name))
    assert [item.configuration for item in report.configurations] == [
        item.configuration for item in other.configurations
    ]
    for left, right in zip(report.configurations, other.configurations):
        assert left.witness_weight == _lp(right.witness_weight)
        assert left.attainable_range == _lp(right.attainable_range)
    assert (report.cell_composition is None) == (other.cell_composition is None)
    if report.cell_composition is not None:
        _assert_same_lp_values(
            dict(report.cell_composition), dict(other.cell_composition)
        )


def test_ordered_control_stays_unchanged_and_does_not_need_scipy(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.optimize", None)
    asu = _asu(
        _site("b", 1.0), _site("a", 1.0, elements=("N",), position=(0.37, 0.43, 0.17))
    )
    report = infer_site_hypotheses(
        asu,
        ("b", "a"),
        max_configurations=np.int64(8),
        uncertainty_scale=np.float32(1.0),
    )
    assert report.status == "no_change"
    assert report.search_size == 1
    assert _weights(report) == {("a", "b"): (1.0, 1.0)}
    assert dict(report.cell_composition) == {"C": 1.0, "N": 1.0}
    assert all(item.residual == 0.0 for item in report.marginals)
    assert json.loads(json.dumps(asdict(report)))["search_size"] == 1


def test_multicomponent_family_with_a_shared_special_site_and_vacancy():
    pytest.importorskip("scipy")
    asu = _asu(
        _site("a", 0.4),
        _site("b", 0.3, position=(0.13, 0.41, 0.24)),
        _site("c", 0.2, elements=("N",), position=(0.15, 0.48, 0.13)),
        _site("shared", 1.0, elements=("O",), position=(0.0, 0.0, 0.0)),
        inversion=True,
    )
    family = SiteAlternatives(
        (("shared", "b"), ("shared", "a"), ("c", "shared"), ("shared",))
    )
    report = infer_site_hypotheses(
        asu,
        ("a", "b", "c", "shared"),
        families=(family,),
        expected_composition={"C": 1.4, "N": 0.4, "O": 1.0},
    )
    assert report.status == "unique"
    assert {
        item.configuration.site_ids: item.witness_weight
        for item in report.configurations
    } == pytest.approx(
        {
            ("a", "shared"): 0.4,
            ("b", "shared"): 0.3,
            ("c", "shared"): 0.2,
            ("shared",): 0.1,
        }
    )
    assert dict(report.cell_composition) == pytest.approx(
        {"C": 1.4, "N": 0.4, "O": 1.0}
    )
    assert [item.multiplicity for item in report.marginals] == [2, 2, 2, 1]


def test_same_marginals_admit_different_joint_distributions():
    pytest.importorskip("scipy")
    first = _site("a", 0.5)
    second = _site("b", 0.5, position=(0.13, 0.41, 0.24))
    report = infer_site_hypotheses(_asu(first, second), ("a", "b"))
    permuted = infer_site_hypotheses(_asu(second, first), ("b", "a"))
    _assert_reports_match(report, permuted)
    assert report.status == "ambiguous"
    _assert_same_lp_values(
        _weights(report),
        {
            (): (0.0, 0.5),
            ("a",): (0.0, 0.5),
            ("b",): (0.0, 0.5),
            ("a", "b"): (0.0, 0.5),
        },
    )
    assert [item.site_id for item in report.marginals] == ["a", "b"]
    for item in report.marginals:
        assert item.attainable_range == _lp((0.5, 0.5))

    exclusive = infer_site_hypotheses(
        _asu(first, second),
        ("a", "b"),
        forbidden=(("b", "a"),),
    )
    assert exclusive.status == "unique"
    _assert_same_lp_values(
        _weights(exclusive), {("a",): (0.5, 0.5), ("b",): (0.5, 0.5)}
    )


def test_occupancy_only_data_cannot_choose_between_candidate_elements():
    pytest.importorskip("scipy")
    asu = _asu(_site("x", 1.0, elements=("N", "C")), inversion=True)
    report = infer_site_hypotheses(asu, ("x",))
    assert report.status == "ambiguous"
    _assert_same_lp_values(
        {
            item.configuration.assignments: item.attainable_range
            for item in report.configurations
        },
        {(("x", "C"),): (0.0, 1.0), (("x", "N"),): (0.0, 1.0)},
    )
    constrained = infer_site_hypotheses(asu, ("x",), expected_composition={"N": 2.0})
    assert constrained.status == "unique"
    assert constrained.configurations[0].configuration.assignments == (("x", "N"),)
    # Cell counts are orbit multiplicity times weights fitted to the tolerance.
    multiplicity = constrained.marginals[0].multiplicity
    assert multiplicity == 2
    composition = dict(constrained.cell_composition)
    assert set(composition) == {"C", "N"}
    assert composition["C"] == pytest.approx(0.0, abs=multiplicity * _TOL, rel=0.0)
    assert composition["N"] == pytest.approx(2.0, abs=multiplicity * _TOL, rel=0.0)


def test_unknown_identity_and_missing_occupancy_remain_unknown():
    pytest.importorskip("scipy")
    asu = _asu(_site("x", elements=(), position=None, raw="?"))
    report = infer_site_hypotheses(asu, ("x",))
    assert report.status == "ambiguous"
    assert report.marginals[0].observed == ObservedScalar(raw="?")
    assert report.marginals[0].attainable_range == _lp((0.0, 1.0))
    assert report.marginals[0].residual is None
    assert report.marginals[0].multiplicity is None
    assert report.cell_composition is None
    assert report.configurations[1].configuration.assignments == (("x", None),)
    constrained = infer_site_hypotheses(asu, ("x",), expected_composition={"C": 1.0})
    assert constrained.status == "unassessable"


def test_ranged_observations_preserve_out_of_range_source_values():
    pytest.importorskip("scipy")
    asu = _asu(_site("x", 1.02, uncertainty=0.03, raw="1.02(3)"))
    report = infer_site_hypotheses(asu, ("x",))
    assert report.status == "ambiguous"
    assert report.marginals[0].observed == ObservedScalar(1.02, 0.03, "1.02(3)")
    assert report.marginals[0].attainable_range == pytest.approx((0.99, 1.0))
    assert report.marginals[0].residual < 0.0
    hard = infer_site_hypotheses(asu, ("x",), uncertainty_scale=0.0)
    assert hard.status == "infeasible"
    assert hard.marginals[0].predicted is None
    assert hard.marginals[0].observed.raw == "1.02(3)"


def test_conflicting_marginals_are_not_relaxed():
    pytest.importorskip("scipy")
    family = SiteAlternatives((("a",), ("b",)))
    asu = _asu(_site("a", 0.7), _site("b", 0.6))
    report = infer_site_hypotheses(asu, ("a", "b"), families=(family,))
    assert report.status == "infeasible"
    assert not report.configurations
    assert all(item.predicted is None for item in report.marginals)
    noisy = _asu(_site("a", 0.7, uncertainty=0.2), _site("b", 0.6, uncertainty=0.15))
    report = infer_site_hypotheses(noisy, ("a", "b"), families=(family,))
    assert report.status == "ambiguous"
    assert _weights(report)[("a",)] == pytest.approx((0.5, 0.55))


def test_truncated_search_reports_no_candidate_or_infeasibility_claim():
    names = tuple(f"site-{i:03d}" for i in range(12))
    asu = _asu(*(_site(name) for name in names))
    report = infer_site_hypotheses(asu, names, max_configurations=4)
    assert report.status == "truncated"
    assert report.search_size == 2**12
    assert not report.configurations
    assert all(item.predicted is None for item in report.marginals)


def test_bad_choices_are_refused():
    asu = _asu(_site("a"), _site("b"))
    with pytest.raises(ValueError, match="families must contain selected"):
        infer_site_hypotheses(asu, ("a",), families=(SiteAlternatives((("b",),)),))
    with pytest.raises(ValueError, match="cannot share"):
        infer_site_hypotheses(
            asu,
            ("a", "b"),
            families=(SiteAlternatives((("a",),)), SiteAlternatives((("a", "b"),))),
        )
    with pytest.raises(ValueError, match="forbidden subsets"):
        infer_site_hypotheses(asu, ("a",), forbidden=((),))
