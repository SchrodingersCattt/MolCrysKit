"""Non-ring task-space IK regressions with independent geometry oracles."""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import KinematicModel, tangent_slices, tangent_size
from molcrys_kit.kinematics.constraints import DistanceConstraint, FixedAtomsConstraint
from molcrys_kit.kinematics.contact_policy import ContactPolicy
from molcrys_kit.kinematics.decomposition import CellPolicy, DecompositionPolicy
from molcrys_kit.kinematics.forward import current_lattice
from molcrys_kit.kinematics.solver import (
    IKProblem,
    IKStatus,
    _Evaluator,
    solve_kinematic_ik,
)
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.structures.crystal import MolecularCrystal


class AtomPosition:
    units = ("A", "A", "A")

    def __init__(self, atom_id):
        self.atom_id = atom_id

    def value(self, geometry):
        return geometry.positions[geometry.atom_ids.index(self.atom_id)]

    def residual(self, value, target):
        return np.asarray(value) - target

    def jvp(self, geometry, tangent):
        return tangent.positions[geometry.atom_ids.index(self.atom_id)]


class AtomDistance:
    units = ("A",)

    def __init__(self, first, second):
        self.first, self.second = first, second

    def value(self, geometry):
        a, b = (
            geometry.positions[geometry.atom_ids.index(key)]
            for key in (self.first, self.second)
        )
        return np.array([np.linalg.norm(b - a)])

    def residual(self, value, target):
        return value - target

    def jvp(self, geometry, tangent):
        first = geometry.atom_ids.index(self.first)
        second = geometry.atom_ids.index(self.second)
        difference = geometry.positions[second] - geometry.positions[first]
        return np.array(
            [
                difference
                @ (tangent.positions[second] - tangent.positions[first])
                / np.linalg.norm(difference)
            ]
        )


class LatticeEntry:
    units = ("A",)

    def value(self, geometry):
        return np.array([geometry.lattice[0, 0]])

    def residual(self, value, target):
        return value - target

    def jvp(self, geometry, tangent):
        return np.array([0.0 if tangent.lattice is None else tangent.lattice[0, 0]])


def two_component_model(*, cell=None):
    crystal = MolecularCrystal(
        np.diag([20.0, 20.0, 20.0]),
        [Atoms("C", positions=[[0, 0, 0]]), Atoms("O", positions=[[2, 0, 0]])],
        pbc=(False, False, False) if cell is None else (True, True, True),
    )
    return KinematicModel.from_structure(crystal, cell=cell)


def root_translation_indices(model, number):
    block = tangent_slices(model)[f"root:{model.layout.roots[number].body_id}"]
    return tuple(range(block.start + 3, block.stop))


def test_atom_handle_moves_only_declared_root_with_multiple_hard_targets():
    model = two_component_model()
    state = model.reference_state()
    before = model.forward(state)
    target = np.array([3.2, 0.4, -0.3])
    item = ObservableTarget(AtomPosition(model.atom_ids[1]), target)
    problem = IKProblem(
        model, state, tasks=(item, item), active_dofs=root_translation_indices(model, 1)
    )
    result = solve_kinematic_ik(problem)
    assert result.accepted, result.message
    after = model.forward(result.state)
    assert np.allclose(after[0], before[0], atol=1e-10)
    assert np.allclose(after[1], target, atol=1e-6)
    assert all(report.passed for report in result.task_reports)
    assert result.evaluation_counts["task_jacobian"] > 0
    assert replace(problem, initial_state=result.state).initial_state is result.state
    assert np.array_equal(replace(item, target=before[1]).target, before[1])


def test_model_invariant_is_kept_when_caller_passes_no_constraints():
    model = two_component_model()
    state = model.reference_state()
    atom0, atom1 = model.atom_ids
    model.invariants = (FixedAtomsConstraint(atom_ids=(atom0,), tolerance=1e-7),)
    task = ObservableTarget(AtomPosition(atom1), [3.0, 0.5, 0.0])
    result = solve_kinematic_ik(IKProblem(model, state, tasks=(task,), constraints=()))
    assert result.accepted, result.message
    assert np.allclose(
        model.forward(result.state)[0], model.forward(state)[0], atol=1e-7
    )
    assert np.allclose(model.forward(result.state)[1], [3.0, 0.5, 0.0], atol=1e-6)
    assert result.diagnostics["model_invariant_count"] == 1
    assert len(result.constraint_reports) == 1
    assert not result.constraint_reports[0].violated()


def test_soft_objective_runs_even_when_the_initial_hard_constraints_are_satisfied():
    model = two_component_model()
    state = model.reference_state()
    atom0, atom1 = model.atom_ids
    anchor = FixedAtomsConstraint(atom_ids=(atom0,), tolerance=1e-7)
    model.invariants = (anchor,)
    soft = ObservableTarget(AtomPosition(atom1), [3.0, 0.0, 0.0], mode="soft")
    result = solve_kinematic_ik(
        IKProblem(
            model,
            state,
            objectives=(soft,),
            active_dofs=root_translation_indices(model, 1),
        )
    )
    assert result.accepted, result.message
    assert np.allclose(model.forward(result.state)[1], [3.0, 0, 0], atol=1e-6)
    assert not result.constraint_reports[0].violated()
    assert next(iter(result.objective_values.values())) < 1e-10
    assert result.iterations > 0


def test_soft_target_respects_hard_inequality_and_distance_observable():
    model = two_component_model()
    state = model.reference_state()
    atom0, atom1 = model.atom_ids
    bond = DistanceConstraint(
        atom_id_a=atom0, atom_id_b=atom1, bounds=(1.5, 3.0), tolerance=1e-7
    )
    soft = ObservableTarget(AtomPosition(atom1), [0.5, 0, 0], mode="soft")
    diagnostic = ObservableTarget(AtomDistance(atom0, atom1), [1.5], mode="diagnostic")
    result = solve_kinematic_ik(
        IKProblem(
            model,
            state,
            tasks=(diagnostic,),
            constraints=(bond,),
            objectives=(soft,),
            active_dofs=root_translation_indices(model, 1),
        )
    )
    assert result.accepted, result.message
    distance = np.linalg.norm(
        model.forward(result.state)[1] - model.forward(result.state)[0]
    )
    assert distance == pytest.approx(1.5, abs=2e-6)
    assert not result.constraint_reports[0].violated()
    assert result.task_reports[0].mode == "diagnostic"


def test_contact_regularizer_alone_moves_a_feasible_state():
    model = two_component_model()
    state = model.reference_state()
    fixed, moving = model.atom_ids
    anchor = ObservableTarget(AtomPosition(fixed), [0, 0, 0])
    policy = ContactPolicy(pair_thresholds={(fixed, moving): 5.0})
    result = solve_kinematic_ik(
        IKProblem(
            model,
            state,
            tasks=(anchor,),
            contact_policy=policy,
            active_dofs=root_translation_indices(model, 1),
        )
    )
    assert result.accepted, result.message
    first, second = model.forward(result.state)
    assert np.linalg.norm(first) < 1e-7
    assert np.linalg.norm(second - first) >= 5.0 - 1e-6
    assert result.objective_values == {
        "regularizer:contact": pytest.approx(0, abs=1e-12)
    }


def test_torsion_regularizer_alone_selects_a_feasible_pose():
    # Raising the end of a hinged chain can use both translation and torsion.
    model = KinematicModel.from_structure(
        Atoms(
            "C4",
            positions=[
                [0, 0, 0],
                [1.23, 0.86, 0],
                [2.46, 0, 0],
                [3.69, 0.86, 0],
            ],
        )
    )
    state = model.reference_state()
    joint = f"joint:{model.joints[0].joint_id}"
    target = model.forward(state)[-1] + [0, 0, 1]
    problem = IKProblem(
        model,
        state,
        tasks=(ObservableTarget(AtomPosition(model.atom_ids[-1]), target),),
        active_dofs=(
            *root_translation_indices(model, 0),
            tangent_slices(model)[joint].start,
        ),
        reference_torsion_weight=2.0,
    )
    result = solve_kinematic_ik(problem)
    assert result.accepted, result.message
    assert model.forward(result.state)[-1] == pytest.approx(target, abs=1e-6)
    assert result.state.values[model.layout.slice_for(joint)].item() == pytest.approx(
        0, abs=1e-6
    )
    assert result.objective_values == {
        "regularizer:reference_torsion": pytest.approx(0, abs=1e-12)
    }

    # With translation frozen, a target on the torsion arc has a nonzero
    # minimum cost of half the weight times the squared angle.
    values = state.as_array()
    angle = 0.4
    values[model.layout.slice_for(joint)] = angle
    forced_target = model.forward(model.state_from_array(values))[-1]
    forced = solve_kinematic_ik(
        replace(
            problem,
            tasks=(replace(problem.tasks[0], target=forced_target),),
            active_dofs=(tangent_slices(model)[joint].start,),
        )
    )
    assert forced.accepted, forced.message
    assert forced.objective_values["regularizer:reference_torsion"] == pytest.approx(
        angle**2
    )


@pytest.mark.parametrize(
    ("name", "reported_name"),
    [
        ("position", "position"),
        ("regularizer:contact", "observable:regularizer:contact"),
    ],
)
def test_contact_and_soft_observable_share_an_auditable_objective(name, reported_name):
    model = two_component_model()
    state = model.reference_state()
    moving = model.atom_ids[1]
    target = ObservableTarget(AtomPosition(moving), [1, 0, 0], mode="soft", name=name)
    result = solve_kinematic_ik(
        IKProblem(
            model,
            state,
            objectives=(target,),
            contact_policy=ContactPolicy(default_min_separation_A=4),
            active_dofs=root_translation_indices(model, 1),
        )
    )
    # For 0 < x < 4, J = (4 - x)^2 + (x - 1)^2 / 2 is minimal at x = 3.
    assert result.accepted, result.message
    assert model.forward(result.state)[1] == pytest.approx([3, 0, 0], abs=1e-6)
    assert result.objective_values == pytest.approx(
        {reported_name: 2, "regularizer:contact": 1}
    )


@pytest.mark.parametrize("weight", [-1, np.nan, np.inf])
def test_invalid_reference_torsion_weight_is_reported_even_without_observables(weight):
    model = two_component_model()
    result = solve_kinematic_ik(
        IKProblem(model, model.reference_state(), reference_torsion_weight=weight)
    )
    assert result.status is IKStatus.UNSUPPORTED
    assert "reference_torsion_weight" in result.message


def test_unreachable_handle_is_not_claimed_representable():
    model = two_component_model()
    state = model.reference_state()
    active = (root_translation_indices(model, 1)[0],)
    task = ObservableTarget(AtomPosition(model.atom_ids[1]), [3.0, 2.0, 0.0])
    result = solve_kinematic_ik(
        IKProblem(model, state, tasks=(task,), active_dofs=active)
    )
    assert not result.accepted
    assert result.status in {IKStatus.TARGET_NOT_REACHED, IKStatus.BUDGET_EXHAUSTED}
    assert not result.task_reports[0].passed
    assert result.task_reports[0].residuals[1] == pytest.approx(-2.0)


def test_zero_iteration_budget_does_not_report_a_soft_optimum():
    model = two_component_model()
    task = ObservableTarget(AtomPosition(model.atom_ids[1]), [3, 0, 0], mode="soft")
    result = solve_kinematic_ik(
        IKProblem(model, model.reference_state(), objectives=(task,), max_iterations=0)
    )
    assert not result.accepted
    assert result.status is IKStatus.BUDGET_EXHAUSTED


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (0.0, IKStatus.CONVERGED),
        (1e-9, IKStatus.CONVERGED),
        (1e-3, IKStatus.SOLVER_FAILED),
    ],
)
def test_frozen_soft_observable_uses_its_declared_tolerance(offset, expected):
    model = two_component_model()
    state = model.reference_state()
    target = ObservableTarget(
        AtomPosition(model.atom_ids[1]),
        model.forward(state)[1] + [offset, 0, 0],
        mode="soft",
        tolerance=1e-7,
    )
    result = solve_kinematic_ik(
        IKProblem(model, state, tasks=(target,), active_dofs=())
    )
    # The residual (x + offset) - x loses a few ulps of the 2 A coordinate, so
    # compare in absolute terms: the objective 0.5*r^2 moves by about r*dr.
    positions = model.forward(result.state)
    position_ulps = 8 * np.finfo(float).eps * np.max(np.abs(positions))
    recomputed = 0.5 * float(np.sum((positions[1] - target.target) ** 2))
    assert result.task_reports[0].objective == pytest.approx(
        recomputed, rel=0.0, abs=max(offset, position_ulps) * position_ulps
    )
    assert np.sqrt(2 * result.task_reports[0].objective) == pytest.approx(
        offset, rel=0.0, abs=position_ulps
    )
    assert result.status is expected


def test_frozen_hard_constraint_violation_precedes_an_unmet_soft_target():
    model = two_component_model()
    first, second = model.atom_ids
    bond = DistanceConstraint(
        atom_id_a=first, atom_id_b=second, bounds=(3, 4), tolerance=1e-7
    )
    soft = ObservableTarget(AtomPosition(second), [4, 0, 0], mode="soft")
    result = solve_kinematic_ik(
        IKProblem(
            model,
            model.reference_state(),
            constraints=(bond,),
            tasks=(soft,),
            active_dofs=(),
        )
    )
    assert result.status is IKStatus.CONSTRAINT_VIOLATION
    assert (
        result.message
        == "hard constraints cannot be satisfied because there are no active degrees of freedom"
    )


@pytest.mark.parametrize(
    ("overlap", "expected"),
    [
        (1e-10, IKStatus.CONVERGED),
        (1e-3, IKStatus.SOLVER_FAILED),
    ],
)
def test_frozen_contact_accounts_for_numerical_position_tolerance(overlap, expected):
    model = two_component_model()
    policy = ContactPolicy(default_min_separation_A=2 + overlap)
    result = solve_kinematic_ik(
        IKProblem(
            model,
            model.reference_state(),
            contact_policy=policy,
            active_dofs=(),
        )
    )
    # The gap (2 + overlap) - |d| with |d| near 2 A is a cancellation that keeps
    # only a few ulps of the coordinates, so the energy gap^2 is recomputed from
    # the returned (frozen) geometry and compared with an absolute allowance of
    # about 2*gap*dr, dr being a few ulps of the largest coordinate.
    energy = result.objective_values["regularizer:contact"]
    positions = model.forward(result.state)
    assert np.array_equal(result.state.values, model.reference_state().values)
    position_ulps = 8 * np.finfo(float).eps * np.max(np.abs(positions))
    distance = float(np.linalg.norm(positions[1] - positions[0]))
    gap = policy.default_min_separation_A - distance
    assert gap > 0.0
    assert energy == pytest.approx(
        gap**2, rel=0.0, abs=2 * max(gap, position_ulps) * position_ulps
    )
    assert result.status is expected


def test_finite_difference_fallback_is_reported_and_solves_the_task():
    class ValueOnly(AtomPosition):
        jvp = None

    model = two_component_model()
    target = ObservableTarget(ValueOnly(model.atom_ids[1]), [2.5, 0.25, 0])
    result = solve_kinematic_ik(
        IKProblem(
            model,
            model.reference_state(),
            tasks=(target,),
            active_dofs=root_translation_indices(model, 1),
        )
    )
    assert result.accepted, result.message
    assert np.allclose(model.forward(result.state)[1], [2.5, 0.25, 0], atol=1e-6)
    assert result.evaluation_counts["task_fd"] > 0


def test_zero_wall_budget_is_reported_with_independently_checked_state():
    model = two_component_model()
    target = ObservableTarget(AtomPosition(model.atom_ids[1]), [3, 0, 0])
    result = solve_kinematic_ik(
        IKProblem(model, model.reference_state(), tasks=(target,), max_wall_seconds=0)
    )
    assert result.status is IKStatus.BUDGET_EXHAUSTED
    assert not result.accepted
    assert result.task_reports and not result.task_reports[0].passed


def test_bad_active_indices_and_initial_cell_bound_are_refused():
    model = two_component_model(cell=CellPolicy(max_strain=0.1))
    initial = model.reference_state()
    invalid_indices = solve_kinematic_ik(IKProblem(model, initial, active_dofs=(1, 1)))
    assert invalid_indices.status is IKStatus.UNSUPPORTED
    values = initial.as_array()
    values[model.layout.slice_for("cell")] = [0.08, 0.08, 0, 0, 0, 0]
    invalid_cell = solve_kinematic_ik(IKProblem(model, model.state_from_array(values)))
    assert invalid_cell.status is IKStatus.UNSUPPORTED
    assert "bounds" in invalid_cell.message


def test_degenerate_observable_is_reported_and_never_accepted():
    class Degenerate(AtomPosition):
        def value(self, geometry):
            raise ValueError("reference plane is undefined")

    model = two_component_model()
    task = ObservableTarget(Degenerate(model.atom_ids[0]), [0, 0, 0])
    result = solve_kinematic_ik(
        IKProblem(model, model.reference_state(), tasks=(task,))
    )
    assert result.status is IKStatus.DEGENERATE_GEOMETRY
    assert not result.accepted
    assert "reference plane" in result.message


def test_observable_jvp_includes_the_exponential_rotation_chart():
    model = KinematicModel.from_structure(
        Atoms("C2", positions=[[0, 0, 0], [1.4, 0, 0]]),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    state = model.reference_state()
    task = ObservableTarget(AtomPosition(model.atom_ids[1]), [0, 0, 0])
    active = np.arange(tangent_size(model), dtype=int)
    evaluator = _Evaluator(IKProblem(model, state, tasks=(task,)), (task,), (), active)
    x = np.zeros(len(active))
    x[:3] = [0.4, -0.3, 0.2]
    analytic = evaluator.task_jacobian(x, 0)
    numerical = np.empty_like(analytic)
    step = 1e-6
    for index in range(len(x)):
        direction = np.eye(len(x))[index]
        numerical[:, index] = (
            evaluator.evaluate(x + step * direction)[3][0].residuals
            - evaluator.evaluate(x - step * direction)[3][0].residuals
        ) / (2 * step)
    assert np.allclose(analytic, numerical, atol=1e-7, rtol=1e-6)


def test_observable_jvp_includes_state_lattice_derivative():
    model = two_component_model(cell=CellPolicy(max_strain=0.1))
    state = model.reference_state()
    task = ObservableTarget(LatticeEntry(), [20.2])
    active = np.arange(tangent_size(model), dtype=int)
    evaluator = _Evaluator(IKProblem(model, state, tasks=(task,)), (task,), (), active)
    x = np.zeros(len(active))
    index = tangent_slices(model)["cell"].start
    x[index] = 0.01
    analytic = evaluator.task_jacobian(x, 0)[0, index]
    h = 1e-6
    direction = np.eye(len(x))[index]
    plus = current_lattice(model, evaluator.state(x + h * direction))[0, 0]
    minus = current_lattice(model, evaluator.state(x - h * direction))[0, 0]
    assert analytic == pytest.approx((plus - minus) / (2 * h), rel=1e-7)
