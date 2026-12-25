"""Experimental decision model: introspection, provenance and constraints.

Fixtures are hand-written CIFs.  ``decision_model_two_orbits.cif`` (P -1) and
``decision_model_four_copies.cif`` (P 21/c) hold one three-alternative
disorder assembly, one independent two-alternative assembly and one ordered
molecule in the asymmetric unit.  ``decision_model_substitution.cif`` holds
one site shared by two elements.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
from collections import Counter

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    AllowedAlternatives,
    CoupleDecisions,
    DisorderConstraintError,
    DisorderSolver,
    EmptyAllowedSetError,
    ExcludedAlternatives,
    HomogeneousOrbit,
    InconsistentConstraintsError,
    NoFeasibleAssignmentError,
    OrbitEquivalenceError,
    UnknownDisorderIdError,
    build_disorder_model,
    generate_ordered_replicas_from_disordered_sites,
)
from molcrys_kit.analysis.disorder import decisions as decisions_module
from molcrys_kit.constants.disorder_decisions import DISORDER_DECISION_MODEL_SCHEMA
from molcrys_kit.io.cif import scan_cif_disorder

CIF_DATA_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")
)
TWO_ORBITS = os.path.join(CIF_DATA_DIR, "decision_model_two_orbits.cif")
FOUR_COPIES = os.path.join(CIF_DATA_DIR, "decision_model_four_copies.cif")
SUBSTITUTION = os.path.join(CIF_DATA_DIR, "decision_model_substitution.cif")

THREE_WAY = "orbit:C1A+C1B+C1C+O1A+O1B+O1C"
TWO_WAY = "orbit:N1A+N1B+N2A+N2B"


@pytest.fixture(scope="module")
def two_orbits():
    return build_disorder_model(TWO_ORBITS)


@pytest.fixture(scope="module")
def four_copies():
    return build_disorder_model(FOUR_COPIES)


@pytest.fixture(scope="module")
def two_orbits_all(two_orbits):
    return two_orbits.enumerate()


def _legacy(path, **kwargs):
    kwargs.setdefault("generate_count", 0)
    return generate_ordered_replicas_from_disordered_sites(
        path, method="enumerate", return_kept_indices=True, **kwargs
    )


def _without_repeats(kept_lists):
    return list(dict.fromkeys(tuple(kept) for kept in kept_lists))


def _keys(model, assignment):
    """Map decision id -> orbit-local alternative key."""
    return {
        decision_id: model.alternative(alternative_id).key
        for decision_id, alternative_id in assignment.items()
    }


# ---------------------------------------------------------------------------
# Stage 1: read-only model
# ---------------------------------------------------------------------------


def test_model_lists_orbits_decisions_and_alternatives(two_orbits):
    model = two_orbits

    assert [orbit.id for orbit in model.orbits] == [THREE_WAY, TWO_WAY]
    assert model.symmetry_provenance == "recorded"
    assert len(model.decisions) == 4
    assert len(model.fixed_site_indices) == 6
    assert model.excluded_site_indices == ()

    three_way = model.orbit(THREE_WAY)
    assert three_way.decision_ids == (
        "decision:C1A+C1B+C1C+O1A+O1B+O1C@op0",
        "decision:C1A+C1B+C1C+O1A+O1B+O1C@op1",
    )
    assert three_way.equivalence == "asymmetric_unit_site_labels"
    assert three_way.alternative_keys == ("C1A+O1A", "C1B+O1B", "C1C+O1C")
    assert model.orbit(TWO_WAY).alternative_keys == ("N1A+N2A", "N1B+N2B")

    for operation, decision_id in enumerate(three_way.decision_ids):
        decision = model.decision(decision_id)
        assert decision.orbit_id == THREE_WAY
        assert decision.sym_op_index == operation
        assert decision.sym_op_indices == (operation,)
        assert decision.alternatives_complete
        major = decision.alternative("C1A+O1A")
        assert major.id == f"{decision_id}/C1A+O1A"
        assert major.site_labels == ("C1A", "O1A")
        assert major.sym_op_indices == (operation, operation)
        assert major.disorder_groups == (1,)
        assert major.assemblies == ("A",)
        assert major.site_occupancies == (0.5, 0.5)
        assert major.occupancy_weight == pytest.approx(1.0)
        assert major.composition == (("C", 1), ("O", 1))
        assert major.is_reference
        assert [alt.disorder_groups for alt in decision.alternatives] == [
            (1,),
            (2,),
            (3,),
        ]


def test_model_sites_follow_the_parsed_input(two_orbits):
    info = scan_cif_disorder(TWO_ORBITS)
    for decision in two_orbits.decisions:
        for alternative in decision.alternatives:
            assert tuple(
                info.labels[index] for index in alternative.source_indices
            ) == alternative.site_labels
            assert tuple(
                info.asym_id[index] for index in alternative.source_indices
            ) == alternative.asym_ids
    covered = set(two_orbits.fixed_site_indices)
    for decision in two_orbits.decisions:
        covered.update(decision.source_indices)
    assert covered == set(range(len(info.labels)))


def test_model_serialises_with_schema_and_describes_itself(two_orbits):
    payload = two_orbits.to_dict()

    assert payload["schema"] == DISORDER_DECISION_MODEL_SCHEMA
    assert payload["experimental"] is True
    assert json.loads(json.dumps(payload)) == payload
    assert [orbit["id"] for orbit in payload["orbits"]] == [THREE_WAY, TWO_WAY]
    assert payload["reference_assignment"] == dict(two_orbits.reference_assignment)

    text = two_orbits.describe()
    assert THREE_WAY in text
    assert "unconstrained assignments: 36 (exact)" in text
    assert "C1B+O1B: weight 0.6, groups 2, assemblies A, composition C1O1" in text


def test_coupled_model_has_one_decision_per_assembly():
    model = build_disorder_model(TWO_ORBITS, coupled=True)

    assert [len(orbit.decision_ids) for orbit in model.orbits] == [1, 1]
    assert [len(decision.alternatives) for decision in model.decisions] == [3, 2]
    assert all(decision.sym_op_index is None for decision in model.decisions)
    assert model.decisions[0].sym_op_indices == (0, 1)
    assert model.count().assignments == 6


def test_identifiers_do_not_depend_on_build_or_atom_row_order(
    two_orbits, two_orbits_all, tmp_path
):
    again = build_disorder_model(TWO_ORBITS)
    assert again.to_dict() == two_orbits.to_dict()
    assert again.enumerate().requested_assignments == two_orbits_all.requested_assignments

    with open(TWO_ORBITS, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    first_site = next(i for i, line in enumerate(lines) if line.startswith("C1A "))
    shuffled_path = tmp_path / "shuffled.cif"
    shuffled_path.write_text(
        "\n".join(lines[:first_site] + lines[first_site:][::-1]) + "\n",
        encoding="utf-8",
    )
    shuffled = build_disorder_model(str(shuffled_path))

    def identifiers(model):
        return (
            [orbit.id for orbit in model.orbits],
            [orbit.alternative_keys for orbit in model.orbits],
            [decision.id for decision in model.decisions],
            [[alt.id for alt in decision.alternatives] for decision in model.decisions],
        )

    assert identifiers(shuffled) == identifiers(two_orbits)
    assert shuffled.reference_assignment == two_orbits.reference_assignment
    # Source indices are build-local and do change with the row order.
    assert [d.source_indices for d in shuffled.decisions] != [
        d.source_indices for d in two_orbits.decisions
    ]

    shuffled_all = shuffled.enumerate()
    def as_set(result):
        return {tuple(sorted(a.items())) for a in result.requested_assignments}

    assert as_set(shuffled_all) == as_set(two_orbits_all)
    assert shuffled_all.requested_assignments[0] == two_orbits_all.requested_assignments[0]

    def kept_labels(path, result):
        info = scan_cif_disorder(path)
        return {
            tuple(sorted(record.requested_assignment)): Counter(
                info.labels[index] for index in record.kept_site_indices
            )
            for record in result.records
        }

    assert kept_labels(str(shuffled_path), shuffled_all) == kept_labels(
        TWO_ORBITS, two_orbits_all
    )


@pytest.mark.filterwarnings("ignore:Structure contains disorder")
def test_model_from_crystal_matches_model_from_file(two_orbits):
    from molcrys_kit.io import read_mol_crystal

    model = build_disorder_model(crystal=read_mol_crystal(TWO_ORBITS))

    assert model.source is None
    assert model.symmetry_provenance == "recorded"
    assert [decision.to_dict() for decision in model.decisions] == [
        decision.to_dict() for decision in two_orbits.decisions
    ]
    assert model.orbits == two_orbits.orbits
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_disorder_model(TWO_ORBITS, crystal=read_mol_crystal(TWO_ORBITS))
    with pytest.raises(ValueError, match="must be provided"):
        build_disorder_model()


def test_missing_symmetry_provenance_is_reported_not_guessed(monkeypatch):
    info = scan_cif_disorder(TWO_ORBITS)
    assert decisions_module._symmetry_provenance_recorded(info)
    info.crystal_symmetry = None
    assert not decisions_module._symmetry_provenance_recorded(info)

    monkeypatch.setattr(
        decisions_module, "_symmetry_provenance_recorded", lambda _info: False
    )
    model = build_disorder_model(TWO_ORBITS)

    assert model.symmetry_provenance == "unavailable"
    assert len(model.orbits) == len(model.decisions) == 4
    assert all(len(orbit.decision_ids) == 1 for orbit in model.orbits)
    assert all(orbit.equivalence == "unavailable" for orbit in model.orbits)
    assert all("@src" in decision.id for decision in model.decisions)
    assert any("not recorded" in note for note in model.notes)
    assert model.count().assignments == 36
    with pytest.raises(OrbitEquivalenceError, match="not recorded"):
        model.count([HomogeneousOrbit(model.orbits[0].id)])


# ---------------------------------------------------------------------------
# Parity with method="enumerate"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coupled", [False, True])
def test_unconstrained_enumeration_matches_enumerate(coupled):
    legacy = _legacy(TWO_ORBITS, coupled=coupled)
    result = build_disorder_model(TWO_ORBITS, coupled=coupled).enumerate()

    assert [record.kept_site_indices for record in result.records] == [
        tuple(kept) for _crystal, kept in legacy
    ]
    assert not result.rejected
    assert not result.truncated
    for (legacy_crystal, _kept), crystal in zip(legacy, result):
        legacy_atoms = legacy_crystal.to_ase()
        atoms = crystal.to_ase()
        assert atoms.get_chemical_symbols() == legacy_atoms.get_chemical_symbols()
        assert np.array_equal(atoms.get_positions(), legacy_atoms.get_positions())
        assert crystal.disorder_provenance.method == "enumerate"
        assert (
            crystal.disorder_provenance.kept_indices
            == legacy_crystal.disorder_provenance.kept_indices
        )


def test_top_n_enumeration_matches_enumerate(four_copies):
    legacy = _legacy(FOUR_COPIES, generate_count=7)
    result = four_copies.enumerate(limit=7)

    assert [record.kept_site_indices for record in result.records] == [
        tuple(kept) for _crystal, kept in legacy
    ]
    assert result.truncated
    assert result.truncation_reason == "limit"
    assert result.limit == 7
    assert result.assignment_count.assignments == 1296


def test_solver_enumeration_cap_is_reported(monkeypatch):
    monkeypatch.setattr(DisorderSolver, "_MAX_ENUMERATED_STRUCTURES", 5)
    legacy = _legacy(TWO_ORBITS)
    model = build_disorder_model(TWO_ORBITS)
    result = model.enumerate()

    assert model.enumeration_cap == 5
    assert model.count().exceeds_enumeration_cap
    assert len(result) == len(legacy) == 5
    assert [record.kept_site_indices for record in result.records] == [
        tuple(kept) for _crystal, kept in legacy
    ]
    assert result.truncated
    assert result.truncation_reason == "enumeration_cap"
    assert any("36 assignments are admitted" in note for note in result.notes)


def test_existing_fixture_keeps_enumerate_order():
    path = os.path.join(CIF_DATA_DIR, "synthetic_parent_symmetry_disorder.cif")
    for coupled in (False, True):
        legacy = _legacy(path, coupled=coupled)
        result = build_disorder_model(path, coupled=coupled).enumerate()
        assert [record.kept_site_indices for record in result.records] == (
            _without_repeats(kept for _crystal, kept in legacy)
        )


def test_composition_changing_assignments_are_reported_not_substituted():
    """``enumerate`` drops another composition; the model says which.

    Cl 0.70 / Br 0.30 on two images is a solid solution. Its representative
    cell holds the whole numbers nearest 1.4 Cl and 0.6 Br, one of each
    (substitution rules: "optimal" takes the integer nearest each occupancy and
    "enumerate" keeps that composition), in either arrangement.
    """
    legacy = _legacy(SUBSTITUTION)
    model = build_disorder_model(SUBSTITUTION)
    result = model.enumerate()

    assert model.count().assignments == 4
    assert len(legacy) == 2
    assert len(_without_repeats(kept for _crystal, kept in legacy)) == 2
    assert [record.kept_site_indices for record in result.records] == (
        _without_repeats(kept for _crystal, kept in legacy)
    )
    for crystal in result:
        symbols = Counter(crystal.to_ase().get_chemical_symbols())
        assert symbols == Counter({"Cl": 1, "Br": 1, "Na": 2})
    assert len(result.rejected) == 2
    assert {item.reason for item in result.rejected} == {
        "composition_differs_from_first_replica"
    }
    assert all(item.requested_assignment is not None for item in result.rejected)
    assert result.notes

    minor_only = model.enumerate(
        [AllowedAlternatives(where=lambda alt: dict(alt.composition).get("Br", 0) > 0)]
    )
    assert len(minor_only) == 1
    assert not minor_only.rejected
    assert Counter(minor_only[0].to_ase().get_chemical_symbols()) == Counter(
        {"Br": 2, "Na": 2}
    )


# ---------------------------------------------------------------------------
# Stage 2: assignment provenance
# ---------------------------------------------------------------------------


def test_assignment_provenance_round_trip(two_orbits, two_orbits_all):
    model, result = two_orbits, two_orbits_all

    assert len(result) == 36
    assert len({tuple(sorted(a.items())) for a in result.requested_assignments}) == 36
    assert result.requested_assignments[0] == dict(model.reference_assignment)
    for crystal, record in zip(result, result.records):
        provenance = crystal.disorder_provenance
        assignment = provenance.requested_assignment
        assert assignment == dict(record.requested_assignment)
        assert provenance.realized_assignment == assignment
        assert dict(record.realized_assignment) == assignment
        assert record.realizes_request
        assert provenance.constraint_status == record.constraint_status == "satisfied"
        assert provenance.violated_constraints == ()
        assert set(assignment) == {decision.id for decision in model.decisions}
        assert record.reproduces_kept_sites
        assert model.selected_site_indices(assignment) == tuple(
            sorted(crystal.disorder_provenance.kept_indices)
        )
        assert model.match_assignment(crystal.disorder_provenance.kept_indices) == (
            assignment
        )
        serialised = provenance.to_dict()
        assert serialised["requested_assignment"] == assignment
        assert serialised["realized_assignment"] == assignment
        assert serialised["constraint_status"] == "satisfied"
        assert serialised["violated_constraints"] == []
        assert crystal.to_ase().info["disorder_provenance"] == serialised

    payload = result.to_dict()
    assert payload["schema"] == DISORDER_DECISION_MODEL_SCHEMA
    assert json.loads(json.dumps(payload)) == payload
    assert len(payload["replicas"]) == 36


def test_assignment_follows_replicas_into_a_replica_supercell(two_orbits):
    from molcrys_kit.operations.builders import assemble_replica_supercell

    result = two_orbits.enumerate(limit=2)
    supercell = assemble_replica_supercell(result, (2, 1, 1), [1, 0])

    assert [
        cell["disorder_provenance"]["realized_assignment"]
        for cell in supercell.disorder_provenance["cells"]
    ] == [result.requested_assignments[1], result.requested_assignments[0]]


def test_assignment_errors_name_the_problem(two_orbits):
    assignment = dict(two_orbits.reference_assignment)
    decision_id = two_orbits.decisions[0].id

    incomplete = {k: v for k, v in assignment.items() if k != decision_id}
    with pytest.raises(DisorderConstraintError, match="does not cover"):
        two_orbits.selected_site_indices(incomplete)
    with pytest.raises(UnknownDisorderIdError):
        two_orbits.selected_site_indices({**assignment, decision_id: "nowhere"})
    with pytest.raises(UnknownDisorderIdError):
        two_orbits.selected_site_indices({**assignment, "decision:none": "x"})


def test_optimal_and_random_are_unchanged_and_readable(two_orbits):
    optimal = generate_ordered_replicas_from_disordered_sites(TWO_ORBITS)[0]

    assert optimal.disorder_provenance.requested_assignment is None
    assert optimal.disorder_provenance.realized_assignment is None
    assert optimal.disorder_provenance.constraint_status is None
    serialised = optimal.disorder_provenance.to_dict()
    assert not {"requested_assignment", "realized_assignment", "constraint_status"} & set(
        serialised
    )
    assert two_orbits.match_assignment(optimal.disorder_provenance.kept_indices) == (
        dict(two_orbits.reference_assignment)
    )

    sampled = generate_ordered_replicas_from_disordered_sites(
        TWO_ORBITS, method="random", generate_count=4, random_seed=11
    )
    again = generate_ordered_replicas_from_disordered_sites(
        TWO_ORBITS, method="random", generate_count=4, random_seed=11
    )
    assert [c.disorder_provenance.kept_indices for c in sampled] == [
        c.disorder_provenance.kept_indices for c in again
    ]
    for crystal in sampled:
        assert crystal.disorder_provenance.realized_assignment is None
        matched = two_orbits.match_assignment(crystal.disorder_provenance.kept_indices)
        assert all(value is not None for value in matched.values())


# ---------------------------------------------------------------------------
# Stage 3: constraints before the product
# ---------------------------------------------------------------------------


def test_homogeneous_orbit_reduces_power_to_orbit_states(four_copies, monkeypatch):
    model = four_copies
    assert model.count().assignments == 3**4 * 2**4
    assert model.count([HomogeneousOrbit(THREE_WAY)]).assignments == 3 * 2**4
    both = [HomogeneousOrbit(THREE_WAY), HomogeneousOrbit(TWO_WAY)]
    assert model.count(both).assignments == 3 * 2

    calls = Counter()
    for name in ("_reconstruct_crystal", "_postprocess_independent_set"):
        original = getattr(DisorderSolver, name)

        def counted(self, *args, _original=original, _name=name, **kwargs):
            calls[_name] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(DisorderSolver, name, counted)

    result = model.enumerate(both)

    assert len(result) == 6
    assert not result.truncated
    assert not result.rejected
    assert calls == {"_reconstruct_crystal": 6, "_postprocess_independent_set": 6}
    # Partial assignments formed while ranking: far below the 1296 products.
    assert result.assignments_expanded <= 6 * len(model.decisions)
    states = set()
    for assignment in result.requested_assignments:
        keys = _keys(model, assignment)
        per_orbit = []
        for orbit in model.orbits:
            chosen = {keys[decision_id] for decision_id in orbit.decision_ids}
            assert len(chosen) == 1
            per_orbit.append(chosen.pop())
        states.add(tuple(per_orbit))
    assert len(states) == 6


def test_constraint_on_one_orbit_leaves_the_other_free(two_orbits, two_orbits_all):
    model = two_orbits
    result = model.enumerate([HomogeneousOrbit(THREE_WAY)])
    free = model.orbit(TWO_WAY).decision_ids
    constrained = model.orbit(THREE_WAY).decision_ids

    assert len(result) == 3 * 2 * 2
    by_state = {}
    for assignment in result.requested_assignments:
        keys = _keys(model, assignment)
        assert keys[constrained[0]] == keys[constrained[1]]
        by_state.setdefault(keys[constrained[0]], set()).add(
            tuple(keys[decision_id] for decision_id in free)
        )
    assert set(by_state) == {"C1A+O1A", "C1B+O1B", "C1C+O1C"}
    assert all(len(combinations) == 4 for combinations in by_state.values())

    # Same replicas, same relative order, as filtering the full enumeration.
    expected = [
        assignment
        for assignment in two_orbits_all.requested_assignments
        if _keys(model, assignment)[constrained[0]]
        == _keys(model, assignment)[constrained[1]]
    ]
    assert list(result.requested_assignments) == expected


def test_allowed_and_excluded_alternatives_prune(two_orbits, two_orbits_all):
    model = two_orbits
    first, second = model.orbit(THREE_WAY).decision_ids

    allowed = [
        AllowedAlternatives(orbit=THREE_WAY, alternatives=("C1B+O1B", "C1C+O1C")),
        HomogeneousOrbit(THREE_WAY),
    ]
    assert model.count(allowed).assignments == 2 * 4
    result = model.enumerate(allowed)
    assert len(result) == 8
    assert {_keys(model, a)[first] for a in result.requested_assignments} == {
        "C1B+O1B",
        "C1C+O1C",
    }
    # The solver reference is excluded, so the best admitted assignment leads.
    assert _keys(model, result.requested_assignments[0])[first] == "C1B+O1B"

    excluded = [ExcludedAlternatives(decision=second, alternatives="C1A+O1A")]
    assert model.count(excluded).assignments == 3 * 2 * 4
    expected = [
        assignment
        for assignment in two_orbits_all.requested_assignments
        if _keys(model, assignment)[second] != "C1A+O1A"
    ]
    assert list(model.enumerate(excluded).requested_assignments) == expected

    by_identifier = [AllowedAlternatives(alternatives=(f"{first}/C1C+O1C",))]
    assert model.count(by_identifier).assignments == 1 * 3 * 4


def test_predicates_select_by_generic_attributes(two_orbits):
    model = two_orbits

    first_group = [AllowedAlternatives(where=lambda alt: alt.disorder_groups == (1,))]
    assert model.count(first_group).assignments == 1
    only = model.enumerate(first_group)
    assert only.requested_assignments == (dict(model.reference_assignment),)

    minor = [ExcludedAlternatives(where=lambda alt: alt.occupancy_weight > 0.9)]
    assert model.count(minor).assignments == 2 * 2 * 1 * 1

    scoped = [
        AllowedAlternatives(
            orbit=TWO_WAY, where=lambda alt: min(alt.site_occupancies) < 0.5
        )
    ]
    assert model.count(scoped).assignments == 3 * 3 * 1 * 1
    assert model.enumerate(scoped).to_dict()["constraints"] == [
        {
            "type": "AllowedAlternatives",
            "alternatives": [],
            "decision": None,
            "orbit": TWO_WAY,
            "predicate": True,
        }
    ]


def test_couple_decisions_couples_only_the_named_copies(four_copies):
    decisions = four_copies.orbit(THREE_WAY).decision_ids
    count = four_copies.count([CoupleDecisions(decisions[:2])])
    assert count.assignments == 3 * 3 * 3 * 2**4
    assert count.assignments_exact
    assert count.replica_bound == "upper_bound"

    chained = [CoupleDecisions(decisions[:2]), CoupleDecisions(decisions[1:3])]
    assert four_copies.count(chained).assignments == 3 * 3 * 2**4


def test_unknown_identifiers_are_named(two_orbits):
    model = two_orbits
    decision_id = model.decisions[0].id

    with pytest.raises(UnknownDisorderIdError, match="unknown orbit"):
        model.count([HomogeneousOrbit("orbit:missing")])
    with pytest.raises(UnknownDisorderIdError, match="unknown decision"):
        model.count([AllowedAlternatives(decision="decision:x", alternatives="a")])
    with pytest.raises(UnknownDisorderIdError, match="unknown alternative"):
        model.count([AllowedAlternatives(orbit=THREE_WAY, alternatives="N1A+N2A")])
    with pytest.raises(UnknownDisorderIdError, match="needs a decision or orbit"):
        model.count([ExcludedAlternatives(alternatives="C1A+O1A")])
    with pytest.raises(UnknownDisorderIdError, match="outside the named scope"):
        model.count(
            [AllowedAlternatives(orbit=TWO_WAY, alternatives=f"{decision_id}/C1A+O1A")]
        )
    with pytest.raises(UnknownDisorderIdError):
        model.enumerate([CoupleDecisions((decision_id, "decision:missing"))])


def test_empty_inconsistent_and_infeasible_constraints_are_distinct(two_orbits):
    model = two_orbits
    first, second = model.orbit(THREE_WAY).decision_ids

    with pytest.raises(EmptyAllowedSetError):
        model.count([AllowedAlternatives(decision=first)])
    with pytest.raises(EmptyAllowedSetError, match="admits no alternative"):
        model.count([AllowedAlternatives(where=lambda alt: alt.disorder_groups == (3,))])

    clash = [
        AllowedAlternatives(decision=first, alternatives="C1A+O1A"),
        AllowedAlternatives(decision=second, alternatives="C1B+O1B"),
        HomogeneousOrbit(THREE_WAY),
    ]
    with pytest.raises(InconsistentConstraintsError, match="share no admissible"):
        model.count(clash)
    assert model.count(clash[:2]).assignments == 4
    with pytest.raises(InconsistentConstraintsError):
        model.enumerate(
            [
                AllowedAlternatives(decision=first, alternatives="C1A+O1A"),
                ExcludedAlternatives(decision=first, alternatives="C1A+O1A"),
            ]
        )

    everything = ExcludedAlternatives(decision=first, where=lambda alt: True)
    with pytest.raises(NoFeasibleAssignmentError, match="alone admits no") as caught:
        model.count([everything, HomogeneousOrbit(TWO_WAY)])
    assert not isinstance(caught.value, InconsistentConstraintsError)

    with pytest.raises(OrbitEquivalenceError, match="different orbits"):
        model.count([CoupleDecisions((first, model.orbit(TWO_WAY).decision_ids[0]))])
    with pytest.raises(DisorderConstraintError, match="unsupported constraint"):
        model.count(["homogeneous"])
    with pytest.raises(DisorderConstraintError, match="not both"):
        model.count(
            [AllowedAlternatives(alternatives="x", where=lambda alt: True)]
        )
    with pytest.raises(ValueError, match="positive integer"):
        model.enumerate(limit=0)


def test_limit_truncation_is_explicit_under_constraints(two_orbits):
    constraints = [HomogeneousOrbit(THREE_WAY)]
    full = two_orbits.enumerate(constraints)
    top = two_orbits.enumerate(constraints, limit=5)

    assert not full.truncated and full.truncation_reason is None
    assert len(top) == 5
    assert top.truncated and top.truncation_reason == "limit"
    assert top.assignment_count.assignments == 12
    assert list(top.requested_assignments) == list(full.requested_assignments)[:5]


# ---------------------------------------------------------------------------
# Ranking under coupling
# ---------------------------------------------------------------------------


def _rank_tables(tables, classes, limit, admitted=None):
    """Rank weight tables through the model's join and the solver ranking.

    Alternative ``k`` of decision ``p`` keeps the single site ``100 * p + k``
    and has key ``k``.  Returns ``(choice per decision, weight)`` pairs.
    """
    solver = DisorderSolver.__new__(DisorderSolver)
    components = [
        [([100 * position + index], weight) for index, weight in enumerate(weights)]
        for position, weights in enumerate(tables)
    ]
    if admitted is None:
        admitted = [list(range(len(weights))) for weights in tables]
    joint, expansion = decisions_module._join_coupled_components(
        components, admitted, classes, lambda _position, index: index
    )
    ranked = []
    for weight, picked in solver._rank_weighted_picks(joint, limit=limit):
        choice = {}
        for alternative in picked:
            choice.update(dict(expansion[id(alternative)]))
        ranked.append((tuple(choice[p] for p in range(len(tables))), weight))
    return ranked


def _brute_force(tables, classes, admitted):
    rows = []
    for choice in itertools.product(*admitted):
        if any(len({choice[p] for p in members}) != 1 for members in classes):
            continue
        rows.append((choice, math.prod(tables[p][k] for p, k in enumerate(choice))))
    rows.sort(key=lambda row: row[1], reverse=True)
    return rows


def test_top_n_is_exact_when_first_and_last_decisions_are_coupled():
    """A cut on partial weights would keep AA, BA and return AAA, BAB."""
    tables = [[0.60, 0.40], [0.65, 0.35], [0.60, 0.40]]

    everything = _rank_tables(tables, [(0, 2)], None)
    assert [choice for choice, _weight in everything] == [
        (0, 0, 0),
        (0, 1, 0),
        (1, 0, 1),
        (1, 1, 1),
    ]
    assert [weight for _choice, weight in everything] == pytest.approx(
        [0.234, 0.126, 0.104, 0.056]
    )
    assert [choice for choice, _weight in _rank_tables(tables, [(0, 2)], 2)] == [
        (0, 0, 0),
        (0, 1, 0),
    ]


def test_top_n_matches_brute_force_for_random_tables_and_couplings():
    rng = random.Random(20240611)
    checked_with_coupling = 0
    for _trial in range(300):
        n_decisions = rng.randint(2, 5)
        tables = [
            [rng.uniform(0.05, 1.0) for _ in range(rng.randint(2, 3))]
            for _ in range(n_decisions)
        ]
        admitted = [
            sorted(rng.sample(range(len(weights)), rng.randint(1, len(weights))))
            for weights in tables
        ]
        positions = list(range(n_decisions))
        rng.shuffle(positions)
        classes = []
        while len(positions) >= 2 and rng.random() < 0.6:
            size = rng.randint(2, min(3, len(positions)))
            classes.append(tuple(positions[:size]))
            positions = positions[size:]
        expected = _brute_force(tables, classes, admitted)
        checked_with_coupling += bool(classes and expected)
        for limit in (None, 1, 2, 3, 5):
            ranked = _rank_tables(tables, classes, limit, admitted)
            wanted = expected if limit is None else expected[:limit]
            assert [choice for choice, _weight in ranked] == [
                choice for choice, _weight in wanted
            ]
            assert [weight for _choice, weight in ranked] == pytest.approx(
                [weight for _choice, weight in wanted]
            )
    assert checked_with_coupling > 50


def test_top_n_under_coupling_matches_full_enumeration_on_a_model(four_copies):
    decisions = four_copies.orbit(THREE_WAY).decision_ids
    constraints = [
        CoupleDecisions((decisions[0], decisions[3])),
        HomogeneousOrbit(TWO_WAY),
    ]
    assert four_copies.count(constraints).assignments == 3 * 3 * 3 * 2
    full = four_copies.enumerate(constraints)
    top = four_copies.enumerate(constraints, limit=7)

    assert len(full) == 54
    assert list(top.requested_assignments) == list(full.requested_assignments)[:7]
    for assignment in full.requested_assignments:
        keys = _keys(four_copies, assignment)
        assert keys[decisions[0]] == keys[decisions[3]]


# ---------------------------------------------------------------------------
# Requested versus realized assignment
# ---------------------------------------------------------------------------


def test_assess_constraints_reports_satisfied_violated_and_not_assessed(two_orbits):
    model = two_orbits
    first, second = model.orbit(THREE_WAY).decision_ids
    reference = dict(model.reference_assignment)
    constraints = [
        HomogeneousOrbit(THREE_WAY),
        ExcludedAlternatives(decision=first, alternatives="C1C+O1C"),
    ]

    assert model.assess_constraints(reference, constraints) == ("satisfied", ())
    assert model.assess_constraints(reference) == ("satisfied", ())

    mixed = {**reference, second: f"{second}/C1B+O1B"}
    assert model.assess_constraints(mixed, constraints) == ("violated", (0,))
    both = {**mixed, first: f"{first}/C1C+O1C"}
    assert model.assess_constraints(both, constraints) == ("violated", (0, 1))

    gap = {**reference, second: None}
    assert model.assess_constraints(gap, constraints) == ("not_assessed", ())
    assert model.assess_constraints(gap, constraints[1:]) == ("satisfied", ())
    # A gap does not hide a violation that the known part already shows.
    assert model.assess_constraints({**both, second: None}, constraints) == (
        "violated",
        (1,),
    )


def test_post_processing_separates_requested_from_realized_assignment():
    """Special-position completion adds and removes sites in this fixture."""
    path = os.path.join(CIF_DATA_DIR, "phenethylammonium_sp_p21m.cif")
    model = build_disorder_model(path)
    reference = dict(model.reference_assignment)
    decision_id, alternative_id = sorted(reference.items())[0]
    constraints = [AllowedAlternatives(alternatives=(alternative_id,))]

    result = model.enumerate(constraints, limit=1)

    assert len(result) == 1
    record = result.records[0]
    provenance = result[0].disorder_provenance
    assert dict(record.requested_assignment) == reference
    assert not record.reproduces_kept_sites
    assert record.added_site_indices and record.removed_site_indices
    assert not record.realizes_request
    assert dict(record.realized_assignment)[decision_id] is None
    assert record.constraint_status == "not_assessed"
    assert record.violated_constraints == ()
    assert provenance.requested_assignment == reference
    assert provenance.realized_assignment == dict(record.realized_assignment)
    assert provenance.realized_assignment != provenance.requested_assignment
    assert provenance.constraint_status == "not_assessed"
    assert provenance.to_dict()["realized_assignment"][decision_id] is None
    assert any("do not realize the requested assignment" in note for note in result.notes)
    assert any("constraint_status" in note for note in result.notes)

    unconstrained = model.enumerate(limit=1).records[0]
    assert not unconstrained.realizes_request
    assert unconstrained.constraint_status == "satisfied"


# ---------------------------------------------------------------------------
# Conservative orbits, search flags, identifier basis
# ---------------------------------------------------------------------------


def test_decision_spanning_two_operations_gets_no_orbit_equivalence():
    model = build_disorder_model(TWO_ORBITS, coupled=True)

    assert len(model.orbits) == len(model.decisions) == 2
    for orbit, decision in zip(model.orbits, model.decisions):
        assert decision.sym_op_indices == (0, 1)
        assert orbit.decision_ids == (decision.id,)
        assert orbit.id.endswith("@op0.1")
        assert orbit.equivalence == "unavailable"
        assert orbit.alternative_keys == ()
        assert "several symmetry operations" in orbit.equivalence_note
        with pytest.raises(OrbitEquivalenceError, match="several symmetry operations"):
            model.count([HomogeneousOrbit(orbit.id)])
    assert any("several symmetry operations" in note for note in model.notes)
    assert "several symmetry operations" in model.describe()
    # Per-decision selection by key still works; only equivalence is refused.
    scoped = [
        AllowedAlternatives(decision=model.decisions[0].id, alternatives="C1B*2+O1B*2")
    ]
    assert model.count(scoped).assignments == 2


def test_spanning_decisions_with_equal_labels_are_not_grouped():
    path = os.path.join(CIF_DATA_DIR, "phenethylammonium_sp_p21m.cif")
    model = build_disorder_model(path)

    assert len(model.decisions) == 4
    assert len({decision.site_labels for decision in model.decisions}) == 1
    assert all(len(decision.sym_op_indices) == 2 for decision in model.decisions)
    assert len(model.orbits) == 4
    assert all(orbit.equivalence == "unavailable" for orbit in model.orbits)


def test_single_operation_decisions_keep_orbit_equivalence(two_orbits):
    for orbit in two_orbits.orbits:
        assert orbit.equivalence == "asymmetric_unit_site_labels"
        assert orbit.equivalence_note is None
        assert len(orbit.decision_ids) == 2


def test_alternative_search_flags_come_from_the_solver(two_orbits, monkeypatch):
    for decision in two_orbits.decisions:
        assert decision.alternatives_complete
        assert decision.alternatives_truncation == ()
        assert not decision.reference_inserted
    assert two_orbits.count().assignments_exact

    monkeypatch.setattr(DisorderSolver, "_MAX_ALTERNATIVES_PER_COMPONENT", 2)
    cut = build_disorder_model(TWO_ORBITS)
    by_element = {decision.site_labels[0][0]: decision for decision in cut.decisions}
    # Two alternatives found and two allowed: complete, although the list is
    # as long as the limit.
    assert by_element["N"].alternatives_complete
    assert len(by_element["N"].alternatives) == 2
    # Three found, two allowed: the solver reports the cut.
    assert not by_element["C"].alternatives_complete
    assert by_element["C"].alternatives_truncation == ("cut",)
    assert len(by_element["C"].alternatives) == 2
    assert not cut.count().assignments_exact
    assert not cut.enumerate(limit=1).assignment_count.assignments_exact
    assert any("incomplete (cut)" in note for note in cut.notes)
    assert "alternative search incomplete: cut" in cut.describe()
    assert {
        tuple(decision["alternatives_truncation"])
        for decision in cut.to_dict()["decisions"]
    } == {(), ("cut",)}


def test_identifier_basis_is_stated(two_orbits, monkeypatch):
    assert two_orbits.id_basis == "site_label_and_symmetry_operation"
    assert two_orbits.to_dict()["ids_stable_under_row_reordering"] is True
    assert "stable under atom-site row reordering" in two_orbits.describe()

    monkeypatch.setattr(
        decisions_module, "_symmetry_provenance_recorded", lambda _info: False
    )
    model = build_disorder_model(TWO_ORBITS)
    assert model.id_basis == "site_label_and_source_index"
    assert model.to_dict()["ids_stable_under_row_reordering"] is False
    assert "valid for this atom-site row order only" in model.describe()
