"""Constraint protocol and closure sets (M2).

Every fixture is hand-built and every distance stays inside the covalent
bonding window used by the rest of the kinematics tests, so a decomposition is
the same deterministic split the other suites see.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    ConstraintError,
    ConstraintKind,
    DecompositionPolicy,
    DistanceConstraint,
    FixedAtomsConstraint,
    KinematicModel,
    RingClosureConstraint,
    SymmetryCouplingConstraint,
    apply_tangent,
    build_decomposition,
    constraint_jacobian,
    constraint_residuals,
    constraints_satisfied,
    current_lattice,
    evaluate_constraint,
    ring_closure_constraints,
    structure_view,
    tangent_slices,
    tangent_size,
)
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.symmetry import FractionalAffineOperation

REL_TOL = 1e-5


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Planar zig-zag carbon chain with fixed bond lengths."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def ring_positions(n_atoms: int = 6, length: float = 1.5) -> np.ndarray:
    """Regular polygon, so every ring bond and every angle is well defined."""
    radius = length / (2.0 * np.sin(np.pi / n_atoms))
    angles = np.linspace(0.0, 2.0 * np.pi, n_atoms, endpoint=False)
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.zeros(n_atoms)]
    )


def chain_model(n_atoms: int = 4) -> KinematicModel:
    return KinematicModel.from_structure(
        Atoms(f"C{n_atoms}", positions=zigzag(n_atoms))
    )


def test_distance_constraint_batch_reuses_same_geometry(monkeypatch):
    from molcrys_kit.kinematics import GeometrySnapshot

    model = chain_model()
    ids = model.atom_ids
    state = model.reference_state()
    constraints = (DistanceConstraint(ids[0], ids[1], 0., target=1.5),
                   DistanceConstraint(ids[1], ids[2], 0., bounds=(1.4, 1.6)))
    expected = [evaluate_constraint(model, state, item).residuals for item in constraints]
    observed_calls = []
    evaluate = GeometrySnapshot.from_state

    def count(model, state):
        observed_calls.append(state)
        return evaluate(model, state)

    monkeypatch.setattr(GeometrySnapshot, "from_state", staticmethod(count))
    actual = constraint_residuals(model, state, constraints)
    assert len(observed_calls) == 1
    for report, reference in zip(actual, expected, strict=True):
        assert np.array_equal(report.residuals, reference)


def rigid_model() -> KinematicModel:
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag(4)),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def open_ring_model() -> KinematicModel:
    """Six-ring split into four bodies by an explicit ring cut plus bridges."""
    view = structure_view(Atoms("C6", positions=ring_positions(6)))
    result = build_decomposition(
        view,
        policy=DecompositionPolicy(
            rotatable_policy="all_bridges",
            keep_rings_rigid=False,
            force_joints=((view.atom_ids[0], view.atom_ids[1]),),
        ),
    )
    return KinematicModel.from_decomposition(view, result)


def periodic_model() -> KinematicModel:
    lattice = np.diag([12.0, 12.0, 12.0])
    crystal = MolecularCrystal(
        lattice,
        [Atoms("C4", positions=zigzag(4))],
        pbc=(True, True, True),
    )
    return KinematicModel.from_structure(crystal, cell=CellPolicy())


def moved_state(model: KinematicModel, step: np.ndarray):
    return apply_tangent(model, model.reference_state(), step)


def finite_difference_residual(constraint, model, state, step_size: float = 1e-6):
    """Central difference of the residual through the tangent retraction."""
    size = tangent_size(model)
    columns = []
    for index in range(size):
        direction = np.zeros(size, dtype=float)
        direction[index] = 1.0
        plus = constraint.residual(
            model, apply_tangent(model, state, direction, scale=step_size)
        )
        minus = constraint.residual(
            model, apply_tangent(model, state, direction, scale=-step_size)
        )
        columns.append((plus - minus) / (2.0 * step_size))
    return np.column_stack(columns)


def moves(model: KinematicModel) -> np.ndarray:
    """Deterministic non-trivial tangent step for derivative checks."""
    rng = np.random.default_rng(20240607)
    return rng.normal(size=tangent_size(model)) * 0.3


# ── declared contract: units, tolerances, labels ─────────────────────


def test_fixed_atoms_declares_one_angstrom_component_per_axis():
    constraint = FixedAtomsConstraint(atom_ids=("a", "b"), tolerance=2e-6)
    assert constraint.kind is ConstraintKind.EQUALITY
    assert constraint.units == ("A", "A", "A", "A", "A", "A")
    assert constraint.tolerances == (2e-6,) * 6
    assert constraint.labels() == (
        "position(a)[x]",
        "position(a)[y]",
        "position(a)[z]",
        "position(b)[x]",
        "position(b)[y]",
        "position(b)[z]",
    )
    assert "a" in constraint.describe()


def test_distance_equality_and_bounds_declare_different_kinds():
    equality = DistanceConstraint(
        atom_id_a="a", atom_id_b="b", tolerance=5e-7, target=1.5
    )
    bounds = DistanceConstraint(
        atom_id_a="a", atom_id_b="b", tolerance=5e-7, bounds=(1.2, 1.8)
    )
    assert equality.kind is ConstraintKind.EQUALITY
    assert equality.units == ("A",)
    assert equality.tolerances == (5e-7,)
    assert bounds.kind is ConstraintKind.INEQUALITY
    assert bounds.units == ("A", "A")
    assert bounds.tolerances == (5e-7, 5e-7)
    assert bounds.labels() == ("min_distance(a-b)", "max_distance(a-b)")


def test_distance_requires_exactly_one_of_target_or_bounds():
    with pytest.raises(ConstraintError):
        DistanceConstraint(atom_id_a="a", atom_id_b="b", tolerance=1e-6)
    with pytest.raises(ConstraintError):
        DistanceConstraint(
            atom_id_a="a",
            atom_id_b="b",
            tolerance=1e-6,
            target=1.5,
            bounds=(1.0, 2.0),
        )
    with pytest.raises(ConstraintError):
        DistanceConstraint(
            atom_id_a="a", atom_id_b="b", tolerance=1e-6, bounds=(2.0, 1.0)
        )


def test_ring_closure_declares_mixed_units_and_tolerances():
    constraint = RingClosureConstraint(
        atom_ids=("a", "b", "c", "d"),
        cut_bond=(0, 3),
        tolerance_position_A=1e-6,
        tolerance_angle_rad=2e-6,
    )
    assert constraint.kind is ConstraintKind.EQUALITY
    assert constraint.units == ("A", "rad", "rad")
    assert constraint.tolerances == (1e-6, 2e-6, 2e-6)
    assert constraint.labels() == (
        "cut_bond_length",
        "angle_at_first",
        "angle_at_second",
    )
    assert "4 atoms" in constraint.describe()
    with pytest.raises(ConstraintError):
        RingClosureConstraint(
            atom_ids=("a", "b", "c"),
            cut_bond=(0, 2),
            tolerance_position_A=1e-6,
            tolerance_angle_rad=1e-6,
        )


def test_symmetry_coupling_declares_three_components_per_pair():
    operation = FractionalAffineOperation(np.eye(3), np.zeros(3))
    constraint = SymmetryCouplingConstraint(
        pairs=(("a", "b"), ("c", "d")), operation=operation, tolerance=1e-6
    )
    assert constraint.kind is ConstraintKind.EQUALITY
    assert constraint.units == ("A",) * 6
    assert constraint.tolerances == (1e-6,) * 6
    assert constraint.labels()[0] == "map(a->b)[x]"
    assert "det=1.0" in constraint.describe()


def test_fixed_atoms_defaults_to_reference_positions():
    model = chain_model(4)
    constraint = FixedAtomsConstraint(atom_ids=(model.atom_ids[1],), tolerance=1e-6)
    assert np.allclose(constraint.residual(model, model.reference_state()), 0.0)
    moved = moved_state(model, moves(model))
    expected = (
        model.forward(moved)[model.global_index(model.atom_ids[1])]
        - model.positions[model.global_index(model.atom_ids[1])]
    )
    assert np.allclose(constraint.residual(model, moved), expected)
    assert constraint.residual(model, moved).shape == (3,)


def test_fixed_atoms_custom_targets_are_validated():
    model = chain_model(4)
    constraint = FixedAtomsConstraint(
        atom_ids=(model.atom_ids[0],),
        tolerance=1e-6,
        targets=np.zeros((2, 3)),
    )
    with pytest.raises(ConstraintError, match="shape"):
        constraint.residual(model, model.reference_state())


def test_fixed_atoms_unknown_atom_id_raises():
    model = chain_model(4)
    constraint = FixedAtomsConstraint(atom_ids=("missing",), tolerance=1e-6)
    with pytest.raises(ConstraintError):
        constraint.residual(model, model.reference_state())


def test_fixed_atoms_equality_violation_semantics():
    model = chain_model(4)
    atom_id = model.atom_ids[3]
    constraint = FixedAtomsConstraint(atom_ids=(atom_id,), tolerance=1e-3)
    moved = moved_state(model, moves(model))
    report = evaluate_constraint(model, moved, constraint)
    assert report.violated()
    assert np.allclose(report.violations(), np.abs(report.residuals) - 1e-3)
    label, metric, tolerance, unit = report.worst()
    assert label.startswith(f"position({atom_id})")
    assert unit == "A"
    assert tolerance == pytest.approx(1e-3)
    assert metric > tolerance


def test_fixed_atoms_analytic_jacobian_matches_finite_difference():
    model = chain_model(4)
    moved = moved_state(model, moves(model))
    constraint = FixedAtomsConstraint(
        atom_ids=(model.atom_ids[0], model.atom_ids[2]), tolerance=1e-6
    )
    analytic = constraint.jacobian(model, moved)
    assert analytic is not None
    numeric = finite_difference_residual(constraint, model, moved)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) <= REL_TOL
    assert analytic.shape == (6, tangent_size(model))


# ── distances ────────────────────────────────────────────────────────


def test_distance_equality_residual_is_signed_difference():
    model = chain_model(4)
    state = model.reference_state()
    first, second = model.atom_ids[0], model.atom_ids[3]
    reference = float(
        np.linalg.norm(
            model.positions[model.global_index(second)]
            - model.positions[model.global_index(first)]
        )
    )
    constraint = DistanceConstraint(
        atom_id_a=first, atom_id_b=second, tolerance=1e-6, target=reference + 0.2
    )
    assert constraint.residual(model, state) == pytest.approx([-0.2])
    report = evaluate_constraint(model, state, constraint)
    assert report.kind is ConstraintKind.EQUALITY
    assert report.violated()


def test_distance_bounds_inequality_semantics():
    model = chain_model(4)
    state = model.reference_state()
    first, second = model.atom_ids[0], model.atom_ids[3]
    distance = float(
        np.linalg.norm(
            model.positions[model.global_index(second)]
            - model.positions[model.global_index(first)]
        )
    )
    inside = DistanceConstraint(
        atom_id_a=first,
        atom_id_b=second,
        tolerance=1e-6,
        bounds=(distance - 0.5, distance + 0.5),
    )
    assert np.allclose(inside.residual(model, state), [0.5, 0.5])
    assert not evaluate_constraint(model, state, inside).violated()

    outside = DistanceConstraint(
        atom_id_a=first,
        atom_id_b=second,
        tolerance=1e-6,
        bounds=(distance + 0.1, distance + 0.2),
    )
    report = evaluate_constraint(model, state, outside)
    assert report.violated()
    assert np.allclose(report.residuals, [-0.1, 0.2])
    assert np.allclose(report.violations(), [-(-0.1) - 1e-6, -0.2 - 1e-6])


def test_distance_analytic_jacobian_matches_finite_difference():
    model = chain_model(4)
    moved = moved_state(model, moves(model))
    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[3],
        tolerance=1e-6,
        target=3.0,
    )
    analytic = constraint.jacobian(model, moved)
    numeric = finite_difference_residual(constraint, model, moved)
    assert np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric) <= REL_TOL
    bounded = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[3],
        tolerance=1e-6,
        bounds=(2.0, 4.0),
    )
    numeric_bounded = finite_difference_residual(bounded, model, moved)
    analytic_bounded = bounded.jacobian(model, moved)
    assert (
        np.linalg.norm(analytic_bounded - numeric_bounded)
        / np.linalg.norm(numeric_bounded)
        <= REL_TOL
    )
    assert np.allclose(analytic_bounded[0], -analytic_bounded[1])


def test_distance_declared_image_shift_uses_the_state_lattice():
    """The declared integer offset is imaged on the *state* lattice ``L(q)``.

    Renamed from ``..._uses_the_reference_lattice``: the integer offset stays
    part of the declaration, but its Cartesian image is ``m @ L(q)``, which is
    exactly the reference-lattice image only at a zero-strain state.
    """
    model = periodic_model()
    state = model.reference_state()
    first, second = model.atom_ids[0], model.atom_ids[1]
    lattice = model.view.lattice
    pair = (
        model.positions[model.global_index(second)]
        - model.positions[model.global_index(first)]
    )
    expected = float(np.linalg.norm(pair + np.array([1.0, 0.0, 0.0]) @ lattice))
    constraint = DistanceConstraint(
        atom_id_a=first,
        atom_id_b=second,
        tolerance=1e-6,
        target=expected,
        image_shift=(1, 0, 0),
    )
    assert constraint.residual(model, state) == pytest.approx([0.0], abs=1e-12)
    without_shift = DistanceConstraint(
        atom_id_a=first, atom_id_b=second, tolerance=1e-6, target=expected
    )
    assert without_shift.residual(model, state)[0] < -1.0

    values = state.as_array()
    values[model.layout.slice_for("cell")] = [0.01, 0.0, 0.0, 0.0, 0.0, 0.0]
    strained = model.state_from_array(values)
    state_lattice = current_lattice(model, strained)
    assert not np.allclose(state_lattice, lattice)
    strain_pair = (
        model.forward(strained)[model.global_index(second)]
        - model.forward(strained)[model.global_index(first)]
    )
    image = np.array([1.0, 0.0, 0.0])
    distance_at_strain = float(np.linalg.norm(strain_pair + image @ state_lattice))
    assert constraint.residual(model, strained)[0] == pytest.approx(
        distance_at_strain - expected, abs=1e-12
    )
    # The reference-lattice image is short by exactly the cell change, so the
    # obsolete convention would have kept reporting a satisfied constraint.
    reference_distance = float(np.linalg.norm(strain_pair + image @ lattice))
    assert reference_distance - expected == pytest.approx(0.0, abs=1e-12)
    assert abs(distance_at_strain - expected) > 0.1


def test_distance_image_shift_on_a_non_periodic_model_raises():
    model = chain_model(4)
    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[3],
        tolerance=1e-6,
        target=3.0,
        image_shift=(1, 0, 0),
    )
    with pytest.raises(ConstraintError, match="periodic"):
        constraint.residual(model, model.reference_state())


def test_zero_length_distance_raises_instead_of_nan():
    positions = np.zeros((2, 3), dtype=float)
    model = KinematicModel.from_structure(
        Atoms("C2", positions=positions + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    )
    constraint = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[1],
        tolerance=1e-6,
        target=1.0,
    )
    with pytest.raises(ConstraintError, match="zero"):
        constraint.residual(model, model.reference_state())


# ── ring closure ─────────────────────────────────────────────────────


def test_ring_closure_helper_uses_model_tolerances_and_reference_target():
    model = open_ring_model()
    (constraint,) = ring_closure_constraints(model, model.atom_ids)
    assert isinstance(constraint, RingClosureConstraint)
    assert constraint.cut_bond == (0, len(model.atom_ids) - 1)
    assert constraint.tolerance_position_A == pytest.approx(
        model.tolerances.constraint_position_A
    )
    assert constraint.tolerance_angle_rad == pytest.approx(
        model.tolerances.constraint_angle_rad
    )
    assert np.allclose(
        constraint.residual(model, model.reference_state()), 0.0, atol=1e-12
    )


def test_ring_closure_residual_responds_to_a_joint_rotation():
    model = open_ring_model()
    assert len(model.joints) >= 1
    (constraint,) = ring_closure_constraints(model, model.atom_ids)
    start = tangent_slices(model)[f"joint:{model.joints[0].joint_id}"].start
    step = np.zeros(tangent_size(model), dtype=float)
    step[start] = 0.4
    rotated = apply_tangent(model, model.reference_state(), step)
    residual = constraint.residual(model, rotated)
    assert abs(residual[1]) > 1e-2 or abs(residual[2]) > 1e-2
    report = evaluate_constraint(model, rotated, constraint)
    assert report.violated()


def test_ring_closure_helper_respects_an_explicit_cut_bond_and_tolerances():
    model = open_ring_model()
    ring = model.atom_ids
    (constraint,) = ring_closure_constraints(
        model,
        ring,
        cut_bond=(0, 1),
        tolerance_position_A=3e-6,
        tolerance_angle_rad=4e-6,
    )
    assert constraint.cut_bond == (0, 1)
    assert constraint.tolerances == (3e-6, 4e-6, 4e-6)
    assert np.allclose(
        constraint.residual(model, model.reference_state()), 0.0, atol=1e-12
    )


def test_ring_closure_gradient_falls_back_to_finite_differences():
    model = open_ring_model()
    (constraint,) = ring_closure_constraints(model, model.atom_ids)
    start = tangent_slices(model)[f"joint:{model.joints[0].joint_id}"].start
    step = np.zeros(tangent_size(model), dtype=float)
    step[start] = 0.3
    state = apply_tangent(model, model.reference_state(), step)
    assert constraint.jacobian(model, state) is None
    numeric = finite_difference_residual(constraint, model, state)
    fallback = constraint_jacobian(model, state, constraint)
    assert fallback.shape == numeric.shape
    assert np.linalg.norm(fallback - numeric) / np.linalg.norm(numeric) <= REL_TOL


def test_ring_closure_zero_length_cut_bond_raises():
    # Atoms 0 and 3 coincide, so the declared cut bond has zero length while the
    # ring order still forms one connected cycle in the reference geometry.
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.5, 0.0], [0.0, 0.0, 0.0]],
        dtype=float,
    )
    model = KinematicModel.from_structure(
        Atoms("C4", positions=positions),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    constraint = RingClosureConstraint(
        atom_ids=model.atom_ids,
        cut_bond=(0, 3),
        tolerance_position_A=1e-6,
        tolerance_angle_rad=1e-6,
        target=(1.5, 2.0, 2.0),
    )
    with pytest.raises(ConstraintError, match="zero length"):
        constraint.residual(model, model.reference_state())


def test_ring_closure_collinear_triple_raises():
    positions = np.column_stack([np.arange(4) * 1.5, np.zeros(4), np.zeros(4)])
    model = KinematicModel.from_structure(
        Atoms("C4", positions=positions),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    constraint = RingClosureConstraint(
        atom_ids=model.atom_ids,
        cut_bond=(0, 3),
        tolerance_position_A=1e-6,
        tolerance_angle_rad=1e-6,
        target=(4.5, 2.0, 2.0),
    )
    with pytest.raises(ConstraintError, match="collinear"):
        constraint.residual(model, model.reference_state())


def test_ring_closure_helper_refuses_a_non_cycle():
    model = chain_model(5)
    with pytest.raises(ConstraintError, match="cycle|degree"):
        ring_closure_constraints(model, model.atom_ids)


def test_ring_closure_helper_refuses_two_disjoint_rings():
    graph_positions = np.vstack(
        [ring_positions(4, 1.5), ring_positions(4, 1.5) + np.array([6.0, 0.0, 0.0])]
    )
    atoms = Atoms("C8", positions=graph_positions)
    model = KinematicModel.from_structure(
        atoms,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    with pytest.raises(ConstraintError, match="cycle|ring|connected"):
        ring_closure_constraints(model, model.atom_ids)


def test_ring_closure_helper_refuses_a_non_adjacent_cut_bond():
    model = open_ring_model()
    with pytest.raises(ConstraintError, match="consecutive"):
        ring_closure_constraints(model, model.atom_ids, cut_bond=(0, 3))


# ── symmetry coupling ────────────────────────────────────────────────


def test_symmetry_identity_operation_has_zero_residual():
    model = periodic_model()
    state = model.reference_state()
    identity = FractionalAffineOperation(np.eye(3), np.zeros(3))
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[0]),),
        operation=identity,
        tolerance=1e-6,
    )
    assert np.allclose(constraint.residual(model, state), 0.0, atol=1e-14)


def test_symmetry_pure_translation_reports_the_declared_offset():
    model = periodic_model()
    state = model.reference_state()
    lattice = model.view.lattice
    shift = np.array([0.25, 0.0, 0.0])
    operation = FractionalAffineOperation(np.eye(3), shift)
    source, target = model.atom_ids[0], model.atom_ids[0]
    constraint = SymmetryCouplingConstraint(
        pairs=((source, target),), operation=operation, tolerance=1e-6
    )
    residual = constraint.residual(model, state)
    assert np.allclose(residual, -(shift @ lattice), atol=1e-12)

    image = SymmetryCouplingConstraint(
        pairs=((source, target),),
        operation=operation,
        tolerance=1e-6,
        image_shifts=((0, 0, 0),),
    )
    assert np.allclose(image.residual(model, state), residual)


def test_symmetry_improper_operation_is_applied_as_declared():
    model = periodic_model()
    state = model.reference_state()
    mirror = FractionalAffineOperation(np.diag([-1.0, 1.0, 1.0]), np.zeros(3))
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[0]),),
        operation=mirror,
        tolerance=1e-6,
    )
    assert mirror.determinant == pytest.approx(-1.0)
    assert "det=-1.0" in constraint.describe()
    lattice = model.view.lattice
    position = model.positions[0]
    expected = (
        position
        - (position @ np.linalg.inv(lattice)) @ np.diag([-1.0, 1.0, 1.0]) @ lattice
    )
    residual = constraint.residual(model, state)
    assert np.allclose(residual[:3], expected, atol=1e-12)
    assert np.allclose(residual[3:], 0.0, atol=1e-12)


def test_symmetry_coupling_applies_the_declared_image_shift():
    model = periodic_model()
    state = model.reference_state()
    lattice = model.view.lattice
    identity = FractionalAffineOperation(np.eye(3), np.zeros(3))
    shifted = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[0]),),
        operation=identity,
        tolerance=1e-6,
        image_shifts=((1, 0, 0),),
    )
    assert np.allclose(shifted.residual(model, state), -lattice[0], atol=1e-12)


def test_symmetry_coupling_requires_a_lattice():
    model = chain_model(4)
    identity = FractionalAffineOperation(np.eye(3), np.zeros(3))
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[1]),),
        operation=identity,
        tolerance=1e-6,
    )
    with pytest.raises(ConstraintError, match="periodic"):
        constraint.residual(model, model.reference_state())


def test_symmetry_coupling_mismatched_shifts_raise():
    model = periodic_model()
    identity = FractionalAffineOperation(np.eye(3), np.zeros(3))
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[1]),),
        operation=identity,
        tolerance=1e-6,
        image_shifts=((0, 0, 0), (1, 0, 0)),
    )
    with pytest.raises(ConstraintError, match="image"):
        constraint.residual(model, model.reference_state())


def test_symmetry_coupling_gradient_falls_back_to_finite_differences():
    model = periodic_model()
    state = model.reference_state()
    operation = FractionalAffineOperation(np.eye(3), np.array([0.1, 0.0, 0.0]))
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[1]),),
        operation=operation,
        tolerance=1e-6,
    )
    assert constraint.jacobian(model, state) is None
    fallback = constraint_jacobian(model, state, constraint)
    numeric = finite_difference_residual(constraint, model, state)
    assert np.linalg.norm(fallback - numeric) / np.linalg.norm(numeric) <= REL_TOL


def test_symmetry_coupling_accepts_a_matrix_translation_pair():
    model = periodic_model()
    state = model.reference_state()
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[0]),),
        operation=(np.eye(3), np.zeros(3)),
        tolerance=1e-6,
    )
    assert np.allclose(constraint.residual(model, state), 0.0, atol=1e-14)


def test_symmetry_coupling_rejects_an_unusable_operation():
    model = periodic_model()
    constraint = SymmetryCouplingConstraint(
        pairs=((model.atom_ids[0], model.atom_ids[0]),),
        operation="not-an-operation",
        tolerance=1e-6,
    )
    with pytest.raises(ConstraintError, match="operation"):
        constraint.residual(model, model.reference_state())


# ── aggregate evaluation ─────────────────────────────────────────────


def test_constraint_residuals_and_satisfaction_are_independent_reports():
    model = chain_model(4)
    state = model.reference_state()
    satisfied = FixedAtomsConstraint(atom_ids=(model.atom_ids[0],), tolerance=1e-6)
    violated = DistanceConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[3],
        tolerance=1e-6,
        target=0.5,
    )
    assert constraints_satisfied(model, state, (satisfied,)) is True
    assert constraints_satisfied(model, state, (satisfied, violated)) is False
    reports = constraint_residuals(model, state, (satisfied, violated))
    assert [report.name for report in reports] == ["fixed_atoms", "distance"]
    assert reports[0].violated() is False
    assert reports[1].violated() is True
