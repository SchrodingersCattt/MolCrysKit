"""Trajectory objective and bounded optimiser contracts (M4).

Fixtures are hand-built and deterministic: a bent four-carbon chain (one
torsion), the same chain with one caller-declared local mode, single-atom and
two-molecule cubic crystals, and two ways of placing a pair at an exact
distance. Every state is built directly from ``KinematicState``,
``reference_state()``, ``apply_tangent`` or ``replace_root_pose``; the M2
constraint classes are stubbed on this branch, so the constraint plumbing is
exercised with a small protocol-faithful dummy constraint declared here.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import KINEMATICS_POSITION_TOL_A
from molcrys_kit.kinematics import (
    ConstraintKind,
    DecompositionPolicy,
    FlexibilityPolicy,
    KinematicError,
    KinematicModel,
    KinematicState,
    apply_tangent,
    body_transforms,
    evaluate_positions,
    replace_root_pose,
    tangent_slices,
    tangent_size,
)
from molcrys_kit.kinematics.optimize import (
    SolverBudget,
    SolverStatus,
    TrajectoryObjective,
    contact_energy,
    deformation_energy,
    interval_increments,
    objective_breakdown,
    optimize_kinematic_states,
    tangent_increment,
)
from molcrys_kit.operations.kinematic_path import (
    optimize_kinematic_path,
    path_from_states,
)
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.utils.geometry import get_rotation_matrix

# ── fixtures ──────────────────────────────────────────────────────────


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Planar zig-zag carbon chain with the supplied bond length."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def chain_model() -> KinematicModel:
    """Four-carbon chain: one root body and one hinged body."""
    return KinematicModel.from_structure(Atoms("C4", positions=zigzag(4)))


def rigid_model() -> KinematicModel:
    """Single rigid body with no joint."""
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag(4)),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def mode_model() -> KinematicModel:
    """Chain plus one caller-declared local mode on the hinged body."""
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag(4)),
        flexibility=FlexibilityPolicy(
            mode="free", free_basis={"m0:a3": np.array([0.0, 0.0, 0.05])}
        ),
    )


def periodic_chain_model(with_cell: bool = False) -> KinematicModel:
    from molcrys_kit.kinematics import CellPolicy

    crystal = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]), [Atoms("C4", positions=zigzag(4))]
    )
    return KinematicModel.from_structure(
        crystal, cell=CellPolicy() if with_cell else None
    )


def single_atom_cell_model(length: float = 3.5) -> KinematicModel:
    """One carbon in a small cubic cell: its nearest image is ``length`` away."""
    crystal = MolecularCrystal(
        np.diag([length, length, length]),
        [Atoms("C1", positions=[[0.0, 0.0, 0.0]])],
    )
    return KinematicModel.from_structure(crystal)


def two_atom_model(gap0: float = 6.0) -> KinematicModel:
    """Two one-atom molecules in a large non-periodic cell."""
    crystal = MolecularCrystal(
        np.diag([40.0, 40.0, 40.0]),
        [
            Atoms("C1", positions=[[0.0, 0.0, 0.0]]),
            Atoms("C1", positions=[[gap0, 0.0, 0.0]]),
        ],
        pbc=(False, False, False),
    )
    return KinematicModel.from_structure(crystal)


def two_molecule_model(shift_z: float = 6.0) -> KinematicModel:
    """Two four-carbon molecules; ``shift_z`` controls their separation."""
    crystal = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]),
        [
            Atoms("C4", positions=zigzag(4)),
            Atoms("C4", positions=zigzag(4) + np.array([0.0, 0.0, shift_z])),
        ],
        pbc=(False, False, False),
    )
    return KinematicModel.from_structure(crystal)


def root_block(model: KinematicModel, index: int) -> slice:
    root = [body for body in model.bodies if body.is_root][index]
    return model.layout.slice_for(f"root:{root.body_id}")


def state_at_gap(model: KinematicModel, gap: float) -> KinematicState:
    """State of :func:`two_atom_model` with an exact C...C distance."""
    state = model.reference_state()
    values = state.as_array()
    block = root_block(model, 1)
    values[block.start + 4] = gap
    return KinematicState(values)


def joint_key(model: KinematicModel) -> str:
    return f"joint:{model.joints[0].joint_id}"


def joint_value(model: KinematicModel, state: KinematicState) -> float:
    return float(state.values[model.layout.slice_for(joint_key(model))][0])


def step_vector(model: KinematicModel, **slots: float) -> np.ndarray:
    """Tangent step with the supplied per-slot values."""
    tangent = np.zeros(tangent_size(model), dtype=float)
    slices = tangent_slices(model)
    for key, value in slots.items():
        tangent[slices[key]] = value
    return tangent


def chain_states(model: KinematicModel, values: list[float]) -> tuple:
    """Chain path whose only motion is the torsion."""
    reference = model.reference_state()
    key = joint_key(model)
    return tuple(
        apply_tangent(model, reference, step_vector(model, **{key: value}))
        for value in values
    )


def jagged_chain_path() -> tuple[KinematicModel, tuple]:
    """Path with a jagged interior frame, used by the smoothing tests."""
    model = chain_model()
    key = joint_key(model)
    reference = model.reference_state()
    stop = apply_tangent(model, reference, step_vector(model, **{key: 1.0}))
    middle = apply_tangent(model, reference, step_vector(model, **{key: 0.4}))
    return model, (reference, middle, stop)


def rotate_root(model: KinematicModel, state: KinematicState, axis, angle: float):
    root = [body for body in model.bodies if body.is_root][0]
    return replace_root_pose(
        state,
        model.layout,
        root.body_id,
        rotation=get_rotation_matrix(np.asarray(axis, dtype=float), angle),
    )


# ── protocol-faithful dummy constraints (M2 built-ins are not used) ───


class _ModePin:
    """Equality constraint pinning the first local-mode coordinate."""

    def __init__(self, target: float, name: str = "mode_pin") -> None:
        self.target = target
        self.name = name
        self.kind = ConstraintKind.EQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return ("eta",)

    @property
    def tolerances(self) -> tuple[float, ...]:
        return (1e-6,)

    def labels(self) -> tuple[str, ...]:
        return ("eta",)

    def residual(self, model: KinematicModel, state: KinematicState) -> np.ndarray:
        return np.array([self._eta(model, state) - self.target])

    def jacobian(self, model: KinematicModel, state: KinematicState):
        return None

    def describe(self) -> str:
        return f"pin mode coordinate to {self.target}"

    @staticmethod
    def _eta(model: KinematicModel, state: KinematicState) -> float:
        block = model.layout.slice_for(f"mode:{model.modes[0].mode_id}")
        return float(state.values[block][0])


class _ModeFloor(_ModePin):
    """Inequality constraint requiring a non-negative mode coordinate."""

    def __init__(self, name: str = "mode_floor") -> None:
        super().__init__(0.0, name=name)
        self.kind = ConstraintKind.INEQUALITY

    def residual(self, model: KinematicModel, state: KinematicState) -> np.ndarray:
        return np.array([self._eta(model, state)])

    def describe(self) -> str:
        return "mode coordinate >= 0"


class _ModeObservation(_ModePin):
    """Diagnostic observation: reported, never enforced."""

    def __init__(self, name: str = "mode_observation") -> None:
        super().__init__(0.0, name=name)
        self.kind = ConstraintKind.DIAGNOSTIC


def mode_path(model: KinematicModel, eta: float, torsion: float) -> KinematicState:
    return apply_tangent(
        model,
        model.reference_state(),
        step_vector(
            model,
            **{
                f"mode:{model.modes[0].mode_id}": eta,
                joint_key(model): torsion,
            },
        ),
    )


# ── increments and metric scaling ─────────────────────────────────────


def test_tangent_increment_is_exactly_zero_for_identical_states():
    model = chain_model()
    state = chain_states(model, [0.3])[0]
    increment = tangent_increment(model, state, state)
    assert increment.shape == (tangent_size(model),)
    assert np.array_equal(increment, np.zeros(tangent_size(model)))


def test_tangent_increment_reproduces_a_rotated_and_twisted_stop_state():
    model = chain_model()
    start = model.reference_state()
    turned = rotate_root(model, start, [0.2, 0.3, 0.9304], 0.7)
    stop = apply_tangent(model, turned, step_vector(model, **{joint_key(model): 0.45}))
    increment = tangent_increment(model, start, stop)
    retracted = apply_tangent(model, start, increment)
    assert np.abs(retracted.values - stop.values).max() <= 1e-12
    difference = evaluate_positions(model, retracted) - evaluate_positions(model, stop)
    assert np.abs(difference).max() <= 1e-10


def test_tangent_increment_reproduces_a_periodic_root_and_cell_state():
    model = periodic_chain_model(with_cell=True)
    start = model.reference_state()
    values = start.as_array()
    root = model.bodies[0].body_id
    block = model.layout.slice_for(f"root:{root}")
    values[block.start + 4 : block.start + 7] = [0.31, 0.12, 0.07]
    values[model.layout.slice_for("cell")] = [0.01, 0.0, 0.0, 0.0, 0.0, 0.0]
    values[model.layout.slice_for(joint_key(model))] = [0.6]
    stop = KinematicState(values)
    increment = tangent_increment(model, start, stop)
    assert interval_increments(model, (start, stop)).shape == (1, tangent_size(model))
    retracted = apply_tangent(model, start, increment)
    assert np.abs(retracted.values - stop.values).max() <= 1e-12
    assert (
        np.abs(
            evaluate_positions(model, retracted) - evaluate_positions(model, stop)
        ).max()
        <= 1e-10
    )


def test_interval_increments_has_one_row_per_interval():
    model = chain_model()
    states = chain_states(model, [0.0, 0.2, 0.5, 0.9])
    increments = interval_increments(model, states)
    assert increments.shape == (3, tangent_size(model))
    assert np.array_equal(
        interval_increments(model, states[:1]), np.zeros((0, tangent_size(model)))
    )


def test_increments_refuse_a_state_that_does_not_fit_the_model():
    model = chain_model()
    reference = model.reference_state()
    shortened = KinematicState(reference.values[:-1])
    with pytest.raises(KinematicError, match="coordinates"):
        interval_increments(model, (reference, shortened))


def test_metric_scaling_makes_a_radian_angstrom_equivalent():
    model = rigid_model()
    start = model.reference_state()
    angle = 0.5
    stop = rotate_root(model, start, [0.0, 0.0, 1.0], angle)
    rows = interval_increments(model, (start, stop))
    centroid = model.positions.mean(axis=0)
    relative = model.positions - centroid
    analytic = float(np.sqrt(np.sum(relative[:, 0] ** 2 + relative[:, 1] ** 2)))
    root = model.bodies[0].body_id
    block = tangent_slices(model)[f"root:{root}"]
    assert rows[0, block.start] == pytest.approx(0.0, abs=1e-12)
    assert rows[0, block.start + 1] == pytest.approx(0.0, abs=1e-12)
    assert rows[0, block.start + 2] == pytest.approx(angle * analytic, rel=1e-9)
    breakdown = objective_breakdown(model, (start, stop))
    assert breakdown[f"metric_scale:root:{root}"] == pytest.approx(analytic, rel=1e-9)
    assert breakdown["metric_scale_max"] >= breakdown["metric_scale_min"] > 0.0


def test_near_pi_rotation_increment_is_reported_and_still_retracts():
    model = rigid_model()
    start = model.reference_state()
    stop = rotate_root(model, start, [0.0, 0.0, 1.0], np.pi - 1e-8)
    increment = tangent_increment(model, start, stop)
    retracted = apply_tangent(model, start, increment)
    difference = evaluate_positions(model, retracted) - evaluate_positions(model, stop)
    assert np.abs(difference).max() <= 1e-7
    breakdown = objective_breakdown(model, (start, stop))
    assert breakdown["rotation_log_branch_count"] == 1.0
    gentle = rotate_root(model, start, [0.0, 0.0, 1.0], 0.5)
    assert (
        objective_breakdown(model, (start, gentle))["rotation_log_branch_count"] == 0.0
    )


# ── deformation energy ────────────────────────────────────────────────


def test_deformation_energy_is_zero_at_the_reference_state():
    model = mode_model()
    assert deformation_energy(model, model.reference_state()) == 0.0


def test_deformation_energy_is_zero_for_a_rigid_motion_of_the_whole_model():
    model = mode_model()
    start = model.reference_state()
    turned = rotate_root(model, start, [0.1, 0.2, 0.95], 1.1)
    values = turned.as_array()
    block = model.layout.slice_for(f"root:{model.bodies[0].body_id}")
    values[block.start + 4 : block.start + 7] += np.array([1.3, -2.1, 0.4])
    rigid = KinematicState(values)
    assert deformation_energy(model, rigid) == pytest.approx(0.0, abs=1e-14)
    assert deformation_energy(model, mode_path(model, 1.0, 0.0)) > 0.0


def test_deformation_energy_is_quadratic_in_the_mode_coordinate():
    model = mode_model()
    first = mode_path(model, 1.0, 0.0)
    second = mode_path(model, 2.0, 0.0)
    base = deformation_energy(model, first)
    assert base > 0.0
    assert deformation_energy(model, second) == pytest.approx(4.0 * base, rel=1e-12)


def test_deformation_energy_matches_the_independent_body_frame_residual():
    model = mode_model()
    state = mode_path(model, 1.0, 0.0)
    positions = evaluate_positions(model, state)
    transforms = body_transforms(model, state)
    total = 0.0
    for body, (rotation, translation) in zip(model.bodies, transforms, strict=True):
        if not any(mode.body_id == body.body_id for mode in model.modes):
            residual = positions[list(body.global_indices)] - (
                body.local_positions @ rotation.T + translation
            )
            assert np.abs(residual).max() <= 1e-14
            continue
        residual = positions[list(body.global_indices)] - (
            body.local_positions @ rotation.T + translation
        )
        total += float(np.sum(residual * residual))
    assert deformation_energy(model, state) == pytest.approx(total, rel=1e-12)


def test_deformation_energy_is_finite_difference_consistent_and_weighted():
    model = mode_model()
    delta = 1e-6
    eta = 1.3
    plus = deformation_energy(model, mode_path(model, eta + delta, 0.0))
    minus = deformation_energy(model, mode_path(model, eta - delta, 0.0))
    slope = (plus - minus) / (2.0 * delta)
    basis = model.modes[0].basis[0]
    expected = 2.0 * eta * float(np.sum(basis * basis))
    assert slope == pytest.approx(expected, rel=1e-6)
    weighting = np.ones(len(model.atom_ids))
    weighting[list(model.body(model.modes[0].body_id).global_indices)] = 0.0
    zeroed = deformation_energy(
        model,
        mode_path(model, 1.0, 0.0),
        TrajectoryObjective(reference_weighting=weighting),
    )
    assert zeroed == 0.0


# ── contact energy and the frozen screen ──────────────────────────────


def test_contact_energy_is_zero_beyond_the_cutoff():
    model = two_atom_model()
    for gap, pairs in ((30.0, 0), (6.0, 0), (4.5, 0), (4.4, 1), (4.0, 1)):
        energy, diagnostics = contact_energy(model, state_at_gap(model, gap))
        assert energy == 0.0
        assert diagnostics["pair_count"] == pairs
        if pairs == 0:
            assert diagnostics["minimum_distance_A"] is None
        else:
            assert diagnostics["minimum_distance_A"] == pytest.approx(gap)


def test_contact_energy_has_zero_one_sided_derivative_at_the_collision_threshold():
    model = two_atom_model()
    cutoff = 1.6
    step = 1e-6
    at_cutoff = contact_energy(model, state_at_gap(model, cutoff - step))[0]
    assert at_cutoff > 0.0
    slope_at_cutoff = at_cutoff / step
    near_cutoff = contact_energy(model, state_at_gap(model, cutoff - 0.5))[0]
    further = contact_energy(model, state_at_gap(model, cutoff - 0.5 - step))[0]
    reference_slope = (near_cutoff - further) / step
    assert abs(reference_slope) > 0.1
    assert abs(slope_at_cutoff) < 1e-3 * abs(reference_slope)


def test_contact_energy_is_positive_and_grows_when_strained():
    model = two_atom_model()
    separation = 1.6
    for gap in (1.5, 1.0, 0.5):
        energy, diagnostics = contact_energy(model, state_at_gap(model, gap))
        assert diagnostics["pair_count"] == 1
        assert energy == pytest.approx((separation - gap) ** 2, rel=1e-9)
    assert (
        contact_energy(model, state_at_gap(model, 0.5))[0]
        > contact_energy(model, state_at_gap(model, 1.0))[0]
    )


def test_contact_energy_reports_exact_coincidence_without_a_spike():
    model = two_molecule_model()
    state = model.reference_state()
    positions = evaluate_positions(model, state)
    shifted = state.as_array()
    block = root_block(model, 1)
    shifted[block.start + 4 : block.start + 7] += positions[0] - positions[4]
    coincident = KinematicState(shifted)
    moved = evaluate_positions(model, coincident)
    energy, diagnostics = contact_energy(model, coincident)
    # The translation p0 - p4 is applied in floating point, so coincidence is
    # judged by the library's declared position tolerance, not bitwise.
    tolerance = diagnostics["coincidence_tolerance_A"]
    assert tolerance == KINEMATICS_POSITION_TOL_A
    assert np.linalg.norm(moved[4] - moved[0]) <= tolerance
    assert 0.0 <= diagnostics["minimum_distance_A"] <= tolerance
    records = diagnostics["coincidences"]
    assert ("m0:a0", "m1:a0", (0, 0, 0)) in records
    assert len(records) == 4
    assert np.isfinite(energy)
    assert (
        energy >= len(records) * (diagnostics["contact_min_separation_A"] - 1e-8) ** 2
    )
    other = diagnostics["minimum_pair"]
    assert other is not None
    near = coincident.as_array()
    near[block.start + 4] += 1e-9
    floored = contact_energy(model, KinematicState(near))[0]
    assert energy == pytest.approx(floored, abs=1e-12)


def test_contact_energy_respects_graph_distance_exclusion():
    model = chain_model()
    screened = TrajectoryObjective(contact_cutoff_A=6.0, w_contact=1.0)
    energy, diagnostics = contact_energy(model, model.reference_state(), screened)
    assert diagnostics["pair_count"] == 0
    assert energy == 0.0
    opened = TrajectoryObjective(
        contact_cutoff_A=6.0, w_contact=1.0, graph_distance_exclusion=None
    )
    energy, diagnostics = contact_energy(model, model.reference_state(), opened)
    assert diagnostics["pair_count"] == 6
    assert energy > 0.0


def test_contact_energy_respects_explicit_excluded_pairs():
    model = two_atom_model(gap0=2.0)
    exclusion = TrajectoryObjective(
        excluded_atom_pairs=(("m0:a0", "m1:a0"),), w_contact=1.0
    )
    energy, diagnostics = contact_energy(model, state_at_gap(model, 2.0), exclusion)
    assert diagnostics["pair_count"] == 0
    assert energy == 0.0
    energy, diagnostics = contact_energy(model, state_at_gap(model, 0.5), exclusion)
    assert diagnostics["pair_count"] == 1
    assert energy > 0.
    with pytest.raises(KinematicError, match="unknown atom id"):
        contact_energy(
            model,
            state_at_gap(model, 2.0),
            TrajectoryObjective(excluded_atom_pairs=(("m0:a0", "nope"),)),
        )


def test_cross_component_contacts_are_not_exempted():
    model = two_molecule_model(shift_z=1.2)
    energy, diagnostics = contact_energy(model, model.reference_state())
    assert energy > 0.0
    assert diagnostics["pair_count"] >= 1
    assert diagnostics["minimum_distance_A"] < 4.0
    first, second, _offset = diagnostics["minimum_pair"]
    assert first.split(":")[0] != second.split(":")[0]
    assert diagnostics["minimum_distance_A"] == pytest.approx(1.2, abs=1e-12)


def test_self_image_pairs_are_screened_and_deduplicated_in_a_small_cell():
    model = single_atom_cell_model(3.5)
    energy, diagnostics = contact_energy(model, model.reference_state())
    assert diagnostics["pair_count"] == 3
    assert diagnostics["minimum_pair"] == ("m0:a0", "m0:a0", (0, 0, 1))
    assert diagnostics["minimum_distance_A"] == pytest.approx(3.5, rel=1e-12)
    assert energy == 0.0
    beyond, beyond_diagnostics = contact_energy(
        model, model.reference_state(), TrajectoryObjective(contact_cutoff_A=3.0)
    )
    assert beyond == 0.0
    assert beyond_diagnostics["pair_count"] == 0


def test_declared_image_offsets_restrict_and_validate_the_screen():
    model = single_atom_cell_model(3.5)
    declared = TrajectoryObjective(
        image_offsets=((0, 0, 1),), contact_skin_A=0.05, w_contact=1.0
    )
    energy, diagnostics = contact_energy(model, model.reference_state(), declared)
    assert diagnostics["pair_count"] == 1
    assert energy == 0.0
    printable = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]),
        [Atoms("C1", positions=[[0.0, 0.0, 0.0]])],
        pbc=(True, False, False),
    )
    layered = KinematicModel.from_structure(printable)
    with pytest.raises(KinematicError, match="non-periodic axis"):
        contact_energy(
            layered,
            layered.reference_state(),
            TrajectoryObjective(image_offsets=((0, 1, 0),)),
        )


def test_contact_diagnostics_report_the_frozen_list_and_the_skin_bound():
    model = two_molecule_model(shift_z=2.0)
    energy, diagnostics = contact_energy(model, model.reference_state())
    assert diagnostics["frozen"] is True
    assert diagnostics["screen"] == "frozen"
    assert diagnostics["frozen_pair_count"] == diagnostics["pair_count"]
    assert diagnostics["coverage_bound_A"] == pytest.approx(0.25)
    assert diagnostics["screen_radius_A"] == pytest.approx(4.5)
    assert diagnostics["clearance_certificate"] == "sampled_mesh_only"
    assert "not a proof of continuous clearance" in diagnostics["clearance_note"]
    assert energy == pytest.approx(diagnostics["energy"])


# ── objective breakdown ───────────────────────────────────────────────


def test_breakdown_terms_add_up_to_the_total():
    model, states = jagged_chain_path()
    values = objective_breakdown(model, states)
    expected = sum(
        values[key] for key in ("length", "smoothness", "deformation", "contact")
    )
    assert values["total"] == pytest.approx(expected, rel=1e-12)
    assert values["length"] > 0.0
    assert values["smoothness"] > 0.0


def test_breakdown_smoothness_is_zero_for_a_straight_uniform_path():
    model = chain_model()
    key = joint_key(model)
    states = tuple(
        apply_tangent(
            model, model.reference_state(), step_vector(model, **{key: 0.25 * index})
        )
        for index in range(4)
    )
    values = objective_breakdown(model, states)
    assert values["smoothness"] == pytest.approx(0.0, abs=1e-18)
    assert values["length"] > 0.0
    assert values["contact"] == 0.0


def test_breakdown_contact_is_zero_for_a_well_separated_path():
    model = two_molecule_model(shift_z=8.0)
    reference = model.reference_state()
    values = objective_breakdown(model, (reference, reference, reference))
    assert values["contact"] == 0.0
    assert values["frozen_pair_count"] == 0.0
    assert values["contact_rebuild_required"] == 0.0


def test_breakdown_distinguishes_length_smoothness_and_deformation():
    model = mode_model()
    eta_key = f"mode:{model.modes[0].mode_id}"
    key = joint_key(model)
    states = (
        model.reference_state(),
        apply_tangent(
            model,
            model.reference_state(),
            step_vector(model, **{key: 0.5, eta_key: 1.0}),
        ),
        apply_tangent(model, model.reference_state(), step_vector(model, **{key: 1.0})),
    )
    values = objective_breakdown(model, states)
    assert values["length"] > 0.0
    assert values["smoothness"] > 0.0
    assert values["deformation"] > 0.0
    weights = TrajectoryObjective(w_smoothness=0.0)
    without = objective_breakdown(model, states, weights)
    assert without["smoothness"] == 0.0
    assert without["length"] == pytest.approx(values["length"], rel=1e-12)
    assert without["deformation"] == pytest.approx(values["deformation"], rel=1e-12)


def test_breakdown_reports_constraint_penalty_without_adding_it():
    model = mode_model()
    states = (
        model.reference_state(),
        mode_path(model, 0.3, 0.4),
        mode_path(model, 0.0, 1.0),
    )
    plain = objective_breakdown(model, states)
    pinned = objective_breakdown(model, states, constraints=(_ModePin(0.0),))
    for key in ("length", "smoothness", "deformation", "contact", "total"):
        assert pinned[key] == pytest.approx(plain[key], rel=1e-12)
    assert pinned["constraint_penalty"] > 0.0
    assert pinned["constraint_violation_max"] == pytest.approx(0.3 - 1e-6, rel=1e-9)
    assert pinned["constraint_infeasible_frames"] == 1.0
    assert plain["constraint_penalty"] == 0.0


# ── optimiser ─────────────────────────────────────────────────────────


def test_optimizer_keeps_endpoints_bit_identical():
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(model, states)
    assert np.array_equal(result.states[0].values, states[0].values)
    assert np.array_equal(result.states[-1].values, states[-1].values)
    assert result.lambdas.shape == (3,)
    assert result.summary().startswith("OptimizationResult(status=")


def test_optimizer_smooths_a_jagged_path_and_lowers_the_objective():
    model, states = jagged_chain_path()
    before = objective_breakdown(model, states)
    result = optimize_kinematic_states(
        model, states, budget=SolverBudget(max_iterations=200, convergence_tol=1e-8)
    )
    after = objective_breakdown(model, result.states)
    assert result.status is SolverStatus.CONVERGED
    assert result.converged
    assert result.final_value < result.initial_value
    assert after["total"] < before["total"]
    assert after["smoothness"] < 0.05 * before["smoothness"]
    assert result.iterations >= 1
    assert 1 <= len(result.objective_history) <= result.iterations + 1
    assert all(np.isfinite(value) for value in result.objective_history)
    assert result.message.startswith("converged")
    assert result.contact_report["objective_consistent"] is True


def test_optimizer_reports_budget_exhausted_at_the_iteration_cap():
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(
        model,
        states,
        budget=SolverBudget(max_iterations=1, convergence_tol=1e-12),
    )
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    assert not result.converged
    assert "without success" in result.message
    assert np.array_equal(result.states[0].values, states[0].values)


def test_optimizer_satisfies_a_satisfiable_hard_constraint():
    model = mode_model()
    states = (
        model.reference_state(),
        mode_path(model, 0.3, 0.4),
        mode_path(model, 0.0, 1.0),
    )
    pin = _ModePin(0.0)
    result = optimize_kinematic_states(model, states, constraints=(pin,))
    assert result.status is SolverStatus.CONVERGED
    assert len(result.constraint_reports) == len(states)
    for state in result.states:
        independent = pin.residual(model, state)
        assert abs(float(independent[0])) <= pin.tolerances[0]
    assert result.contact_report["constraints_satisfied"] is True


def test_optimizer_satisfies_an_inequality_constraint():
    model = mode_model()
    states = (
        model.reference_state(),
        mode_path(model, -0.4, 0.3),
        mode_path(model, 0.0, 0.9),
    )
    floor = _ModeFloor()
    result = optimize_kinematic_states(model, states, constraints=(floor,))
    assert result.status is SolverStatus.CONVERGED
    for state in result.states:
        assert float(floor.residual(model, state)[0]) >= -floor.tolerances[0]


def test_optimizer_reports_infeasible_when_a_frozen_frame_violates_a_constraint():
    model = mode_model()
    states = (
        model.reference_state(),
        mode_path(model, 0.3, 0.4),
        mode_path(model, 0.0, 1.0),
    )
    unreachable = _ModePin(5.0)
    result = optimize_kinematic_states(model, states, constraints=(unreachable,))
    assert result.status is SolverStatus.INFEASIBLE_CONSTRAINTS
    assert (
        result.contact_report["reason_code"] == "frozen_frame_violates_hard_constraint"
    )
    assert "cannot prove infeasibility" in result.message
    assert result.constraint_reports
    assert any(report.violated() for report in result.constraint_reports)
    assert np.array_equal(result.states[0].values, states[0].values)


def test_optimizer_ignores_diagnostic_constraints_but_reports_them():
    model = mode_model()
    states = (
        model.reference_state(),
        mode_path(model, 0.3, 0.4),
        mode_path(model, 0.0, 1.0),
    )
    result = optimize_kinematic_states(model, states, constraints=(_ModeObservation(),))
    assert result.status is SolverStatus.CONVERGED
    assert result.contact_report["constraints_satisfied"] is True
    assert len(result.constraint_reports) == len(states)
    assert not any(report.violated() for report in result.constraint_reports)


def test_optimizer_rebuilds_the_pair_list_when_the_skin_is_exhausted():
    model = two_molecule_model(shift_z=8.0)
    reference = model.reference_state()
    values = reference.as_array()
    block = root_block(model, 1)
    values[block.start + 4] += 1.5
    interior = KinematicState(values)
    objective = TrajectoryObjective(w_contact=1.0, w_length=0.05, w_smoothness=1.0)
    result = optimize_kinematic_states(
        model,
        (reference, interior, reference),
        objective=objective,
        budget=SolverBudget(max_iterations=60, max_pair_list_rebuilds=8),
    )
    assert result.pair_list_rebuilds >= 1
    assert result.status in (SolverStatus.CONVERGED, SolverStatus.BUDGET_EXHAUSTED)
    initial = evaluate_positions(model, interior)
    final = evaluate_positions(model, result.states[1])
    assert np.abs(final - initial).max() > objective.contact_skin_A / 2.0
    assert isinstance(result.contact_report["authoritative"], dict)
    assert result.contact_report["clearance_certificate"] == "sampled_mesh_only"
    assert "not a proof of continuous clearance" in result.message


def test_optimizer_is_deterministic_across_identical_runs():
    model, states = jagged_chain_path()
    budget = SolverBudget(max_iterations=40, convergence_tol=1e-8)
    first = optimize_kinematic_states(model, states, budget=budget)
    second = optimize_kinematic_states(model, states, budget=budget)
    assert first.status is second.status
    assert first.iterations == second.iterations
    assert first.pair_list_rebuilds == second.pair_list_rebuilds
    assert first.objective_history == second.objective_history
    assert first.final_value == second.final_value
    for left, right in zip(first.states, second.states, strict=True):
        assert np.array_equal(left.values, right.values)


def test_optimizer_free_indices_restrict_the_movable_frames():
    model = chain_model()
    states = chain_states(model, [0.0, 0.3, 0.9, 1.0])
    assert len(states) == 4
    result = optimize_kinematic_states(model, states, free_indices=(2,))
    assert np.array_equal(result.states[1].values, states[1].values)
    assert not np.array_equal(result.states[2].values, states[2].values)
    assert np.array_equal(result.states[-1].values, states[-1].values)


def test_optimizer_rejects_endpoint_and_duplicate_free_indices():
    model, states = jagged_chain_path()
    with pytest.raises(KinematicError, match="endpoints are always frozen"):
        optimize_kinematic_states(model, states, free_indices=(0,))
    with pytest.raises(KinematicError, match="endpoints are always frozen"):
        optimize_kinematic_states(model, states, free_indices=(2,))
    long_states = chain_states(model, [0.0, 0.2, 0.4, 0.6, 1.0])
    with pytest.raises(KinematicError, match="must not repeat"):
        optimize_kinematic_states(model, long_states, free_indices=(2, 2))
    with pytest.raises(KinematicError, match="strictly increasing"):
        optimize_kinematic_states(model, long_states, free_indices=(3, 2))
    with pytest.raises(KinematicError, match="lambdas"):
        optimize_kinematic_states(model, states, lambdas=(0.0, 0.5))


def test_optimizer_reports_unsupported_for_a_two_frame_path():
    model = chain_model()
    states = chain_states(model, [0.0, 1.0])
    result = optimize_kinematic_states(model, states)
    assert result.status is SolverStatus.UNSUPPORTED
    assert "at least three frames" in result.message
    assert result.contact_report["support"] == "unsupported"
    assert np.isnan(result.initial_value)


def test_optimizer_reports_unsupported_when_no_frame_is_free():
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(model, states, free_indices=())
    assert result.status is SolverStatus.UNSUPPORTED
    assert "no movable interior frame" in result.message


def test_optimizer_reports_unsupported_for_second_difference_only_weights():
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(
        model,
        states,
        objective=TrajectoryObjective(w_length=0.0, w_deformation=0.0),
    )
    assert result.status is SolverStatus.UNSUPPORTED
    assert "second-difference penalty alone" in result.message


def test_optimizer_accepts_cell_strain_with_an_active_contact_screen():
    model = periodic_chain_model(with_cell=True)
    reference = model.reference_state()
    key = joint_key(model)
    states = tuple(
        apply_tangent(model, reference, step_vector(model, **{key: value}))
        for value in (0.0, 0.4, 1.0)
    )
    result = optimize_kinematic_states(
        model, states, budget=SolverBudget(max_iterations=4)
    )
    assert "statable coverage bound" not in result.message
    assert "variable-cell strain slot" not in result.message
    assert result.contact_report["lattice_source"] == "current_state_lattice"
    assert result.contact_report["clearance_certificate"] == "sampled_mesh_only"
    allowed = optimize_kinematic_states(
        model, states, objective=TrajectoryObjective(w_contact=0.0)
    )
    assert allowed.status is not SolverStatus.UNSUPPORTED


def test_optimizer_refuses_a_declared_offset_set_that_misses_the_screen():
    crystal = MolecularCrystal(
        np.diag([4.0, 4.0, 4.0]), [Atoms("C4", positions=zigzag(4))]
    )
    model = KinematicModel.from_structure(crystal)
    reference = model.reference_state()
    key = joint_key(model)
    states = tuple(
        apply_tangent(model, reference, step_vector(model, **{key: value}))
        for value in (0.0, 0.4, 1.0)
    )
    assert objective_breakdown(model, states)["frozen_pair_count"] >= 1.0
    partial = TrajectoryObjective(image_offsets=((1, 0, 0),))
    refused = optimize_kinematic_states(model, states, objective=partial)
    assert refused.status is SolverStatus.UNSUPPORTED
    assert "declared image_offsets miss pair" in refused.message
    complete = TrajectoryObjective(
        image_offsets=tuple(
            (first, second, third)
            for first in range(-3, 4)
            for second in range(-3, 4)
            for third in range(-3, 4)
        )
    )
    accepted = optimize_kinematic_states(model, states, objective=complete)
    assert accepted.status is not SolverStatus.UNSUPPORTED


def test_optimizer_reports_budget_exhausted_for_an_exhausted_wall_clock():
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(
        model, states, budget=SolverBudget(max_wall_seconds=0.0)
    )
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    assert "max_wall_seconds" in result.message
    assert np.array_equal(result.states[0].values, states[0].values)
    assert np.array_equal(result.states[-1].values, states[-1].values)


def test_a_zero_wall_budget_is_exhausted_when_the_clock_has_not_ticked(monkeypatch):
    """A clock reading equal to the deadline is a missed deadline.

    ``time.monotonic`` advances in 15.6 ms steps on Windows, so the first check
    after a zero budget often reads the very value that set the deadline. The
    solver and the interval scanner already use ``>=``; the optimiser used
    ``>`` and, on such a clock, ran on (145 of 300 zero-budget calls did, on
    Windows Python 3.11). A clock that never advances makes that outcome
    deterministic.
    """
    monkeypatch.setattr(time, "monotonic", lambda: 1000.0)
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(
        model, states, budget=SolverBudget(max_wall_seconds=0.0)
    )
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    assert "max_wall_seconds" in result.message
    assert np.array_equal(result.states[0].values, states[0].values)
    assert np.array_equal(result.states[-1].values, states[-1].values)


def test_a_positive_wall_budget_is_exhausted_when_the_clock_reaches_the_deadline_exactly(
    monkeypatch,
):
    """The boundary case with a budget in hand: reading == deadline is exhausted.

    The clock advances by half a second per reading and then stops at the
    deadline, never passing it. With ``>`` the optimiser would wait for a
    reading beyond the deadline that never comes and run to convergence; with
    ``>=`` it reports the budget as spent at the reading that equals it.
    """
    start, budget, step = 1000.0, 2.0, 0.5
    readings = []

    def clock():
        value = min(start + step * len(readings), start + budget)
        readings.append(value)
        return value

    monkeypatch.setattr(time, "monotonic", clock)
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(
        model, states, budget=SolverBudget(max_wall_seconds=budget)
    )
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    assert "max_wall_seconds" in result.message
    assert max(readings) == start + budget
    assert len(readings) > budget / step

def test_a_positive_wall_budget_is_not_exhausted_by_a_clock_that_has_not_ticked(
    monkeypatch,
):
    """Only equality with the deadline counts: a budget in hand is not spent."""
    monkeypatch.setattr(time, "monotonic", lambda: 1000.0)
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(
        model, states, budget=SolverBudget(max_wall_seconds=60.0)
    )
    assert result.status is SolverStatus.CONVERGED
    assert "max_wall_seconds" not in result.message


def test_optimizer_result_reports_the_metric_scale_and_sampled_clearance():
    model, states = jagged_chain_path()
    result = optimize_kinematic_states(model, states)
    assert result.metric_scale_A
    assert all(value > 0.0 for value in result.metric_scale_A.values())
    assert result.contact_report["clearance_certificate"] == "sampled_mesh_only"
    assert result.contact_report["contact_active"] is True


def test_optimize_kinematic_path_returns_an_optimized_path():
    model, states = jagged_chain_path()
    path = path_from_states(model, states)
    outcome = optimize_kinematic_path(path)
    assert outcome.path.source == "optimized"
    assert outcome.path.n_frames == 3
    assert np.array_equal(outcome.path.start.values, states[0].values)
    assert np.array_equal(outcome.path.stop.values, states[-1].values)
    assert outcome.status is outcome.solver.status
    assert outcome.converged is (outcome.status is SolverStatus.CONVERGED)
    assert "OptimizationResult" in outcome.describe()
