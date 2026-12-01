"""Bounded multi-start and direct-planner contracts.

The three-frame chain is the smallest optimizer fixture from
``test_optimize.py`` (one torsion, a jagged interior sample). Nothing here
uses a random generator or a mock of the local solver.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    FlexibilityPolicy,
    KinematicError,
    KinematicModel,
    apply_tangent,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics.optimize import (
    SolverBudget,
    SolverStatus,
    optimize_kinematic_states,
)
from molcrys_kit.kinematics.search import (
    SearchBudget,
    bounded_branch_search,
    deterministic_interior_seeds,
)

# ── fixture copied from test_optimize.py ──────────────────────────────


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


def joint_key(model: KinematicModel) -> str:
    return f"joint:{model.joints[0].joint_id}"


def step_vector(model: KinematicModel, **slots: float) -> np.ndarray:
    """Tangent step with the supplied per-slot values."""
    tangent = np.zeros(tangent_size(model), dtype=float)
    slices = tangent_slices(model)
    for key, value in slots.items():
        tangent[slices[key]] = value
    return tangent


def jagged_chain_path() -> tuple[KinematicModel, tuple]:
    """Path with a jagged interior frame, used by the smoothing tests."""
    model = chain_model()
    key = joint_key(model)
    reference = model.reference_state()
    stop = apply_tangent(model, reference, step_vector(model, **{key: 1.0}))
    middle = apply_tangent(model, reference, step_vector(model, **{key: 0.4}))
    return model, (reference, middle, stop)


def _values(states) -> tuple[np.ndarray, ...]:
    return tuple(np.array(state.values, copy=True) for state in states)


# ── seeds ─────────────────────────────────────────────────────────────


def test_interior_seeds_are_reproducible_and_start_at_zero():
    model, states = jagged_chain_path()
    first = deterministic_interior_seeds(model, states, 4)
    second = deterministic_interior_seeds(model, states, 4)
    assert len(first) == 4
    assert first[0].shape == (tangent_size(model),)
    assert np.array_equal(first[0], np.zeros(tangent_size(model)))
    for left, right in zip(first, second, strict=True):
        assert np.array_equal(left, right)
    # Both signs of tangent coordinate 0, then the positive step on coordinate 1.
    assert np.count_nonzero(first[1]) == 1
    assert first[1][0] == pytest.approx(1e-2)
    assert np.count_nonzero(first[2]) == 1
    assert first[2][0] == pytest.approx(-1e-2)
    assert np.count_nonzero(first[3]) == 1
    assert first[3][1] == pytest.approx(1e-2)


def test_interior_seeds_clip_joint_and_mode_bounds_of_the_first_interior_frame():
    atoms = Atoms(
        "C4", positions=[[0, 0, 0], [1.3, 0.86, 0], [2.6, 0, 0], [3.9, 0.86, 0]]
    )
    model = KinematicModel.from_structure(
        atoms,
        flexibility=FlexibilityPolicy(
            mode="free",
            free_basis={"m0:a3": [0.0, 0.0, 0.05]},
            free_bounds=(-0.005, 0.005),
        ),
    )
    reference = model.reference_state()
    key = f"mode:{model.modes[0].mode_id}"
    mode_index = tangent_slices(model)[key].start
    interior = apply_tangent(model, reference, step_vector(model, **{key: 0.004}))
    # The later frame sits on a different mode value and must not set the clip.
    other = apply_tangent(model, reference, step_vector(model, **{key: -0.004}))
    states = (reference, interior, other)
    positive_ordinal = 1 + 2 * mode_index
    seeds = deterministic_interior_seeds(model, states, positive_ordinal + 2)
    assert seeds[positive_ordinal][mode_index] == pytest.approx(0.001)
    assert seeds[positive_ordinal + 1][mode_index] == pytest.approx(-0.009)
    assert np.count_nonzero(seeds[positive_ordinal]) == 1
    assert np.count_nonzero(seeds[positive_ordinal + 1]) == 1


def test_interior_seeds_refuse_a_non_positive_count():
    model, states = jagged_chain_path()
    with pytest.raises(KinematicError, match="count"):
        deterministic_interior_seeds(model, states, 0)
    with pytest.raises(KinematicError, match="count"):
        deterministic_interior_seeds(model, states, True)
    with pytest.raises(KinematicError, match="count"):
        deterministic_interior_seeds(model, states, False)


def test_search_budget_rejects_bools_and_non_positive_limits():
    assert SearchBudget().max_starts == 4
    assert SearchBudget().max_iterations == 50
    assert SearchBudget(max_wall_seconds=None).max_wall_seconds is None
    assert SearchBudget(max_wall_seconds=1).max_wall_seconds == 1.0
    for kwargs in (
        {"max_starts": True},
        {"max_starts": 0},
        {"max_iterations": False},
        {"max_iterations": 0},
        {"max_pair_list_rebuilds": True},
        {"max_pair_list_rebuilds": -1},
        {"max_wall_seconds": 0},
        {"max_wall_seconds": -1.0},
        {"max_wall_seconds": float("inf")},
        {"max_wall_seconds": float("nan")},
        {"max_wall_seconds": True},
    ):
        with pytest.raises(KinematicError):
            SearchBudget(**kwargs)


# ── planners ──────────────────────────────────────────────────────────


def test_direct_planner_returns_samples_and_does_not_change_states():
    model, states = jagged_chain_path()
    held = list(states)
    before = _values(held)
    result = bounded_branch_search(model, held, planner="direct")
    assert result.status == "not_optimized"
    assert result.attempts == ()
    assert result.selected_index is None
    assert result.exhaustive is True
    assert result.accepted is False
    assert (
        result.message
        == "the direct planner only returns the supplied samples and is not an optimization"
    )
    assert [state for state in held] == [state for state in states]
    for state, values in zip(held, before, strict=True):
        assert np.array_equal(state.values, values)


def test_unknown_planner_is_unsupported_and_does_not_search():
    model, states = jagged_chain_path()
    before = _values(states)
    result = bounded_branch_search(
        model,
        states,
        planner="neb",
        budget=SearchBudget(max_starts=2, max_iterations=1),
    )
    assert result.status == "unsupported"
    assert result.attempts == ()
    assert result.selected_index is None
    assert result.accepted is False
    assert "neb" in result.message
    assert "unsupported" in result.message
    for state, values in zip(states, before, strict=True):
        assert np.array_equal(state.values, values)


def test_fewer_than_three_frames_does_not_call_the_optimizer():
    model, states = jagged_chain_path()
    result = bounded_branch_search(model, (states[0], states[-1]))
    assert result.status == "unsupported"
    assert result.attempts == ()
    assert result.accepted is False
    assert "three" in result.message
    assert "not called" in result.message


def test_multistart_on_a_three_frame_path_keeps_endpoints():
    model, states = jagged_chain_path()
    before = _values(states)
    result = bounded_branch_search(
        model,
        states,
        budget=SearchBudget(max_starts=2, max_iterations=200),
    )
    assert result.status in {"selected_local", "budget_exhausted"}
    assert result.exhaustive is (len(result.attempts) == 2)
    assert sum(attempt.iterations for attempt in result.attempts) <= 200
    if result.accepted:
        assert result.status == "selected_local"
        selected = result.attempts[result.selected_index]
        assert selected.status is SolverStatus.CONVERGED
    if result.status == "budget_exhausted":
        assert result.exhaustive is False
        assert result.accepted is False
        assert "not an exhaustive or global search" in result.message
        assert result.attempts[result.selected_index].status is SolverStatus.CONVERGED
    if result.status == "selected_local":
        assert result.exhaustive is True
        assert result.accepted is True
    for state, values in zip(states, before, strict=True):
        assert np.array_equal(state.values, values)
    for attempt in result.attempts:
        assert attempt.states[0] is states[0]
        assert attempt.states[-1] is states[-1]


def test_max_starts_is_exhaustive_only_for_the_full_requested_seed_list():
    model, states = jagged_chain_path()
    budget = SearchBudget(max_starts=1, max_iterations=200)
    single = bounded_branch_search(model, states, budget=budget)
    assert len(single.attempts) == 1
    assert single.exhaustive is True
    assert single.attempts[0].status is SolverStatus.CONVERGED
    assert single.status == "selected_local"
    assert single.accepted is True
    assert single.selected_index == 0

    seeds = deterministic_interior_seeds(model, states, 3)
    limited = bounded_branch_search(model, states, budget=budget, seeds=seeds)
    assert len(limited.attempts) == 1
    assert limited.exhaustive is False
    assert limited.attempts[0].status is SolverStatus.CONVERGED
    assert limited.status == "budget_exhausted"
    assert limited.selected_index == 0
    assert limited.accepted is False
    assert "not an exhaustive or global search" in limited.message
    assert limited.attempts[0].states[0] is states[0]
    assert limited.attempts[0].states[-1] is states[-1]


def test_iteration_cap_of_one_reports_all_failed_without_a_proof():
    """One iteration on the jagged chain does not converge.

    ``all_failed`` is the search status when every attempted local solve
    fails. The message states that this is not a proof that no feasible path
    exists. The shared iteration cap also stops a second start once the
    reported iterations reach ``max_iterations``.
    """
    model, states = jagged_chain_path()
    budget = SearchBudget(max_starts=2, max_iterations=1)
    result = bounded_branch_search(model, states, budget=budget)
    assert result.attempts
    assert result.status == "all_failed"
    assert result.selected_index is None
    assert result.accepted is False
    assert "local failure is not a proof that no feasible path exists" in result.message
    assert sum(attempt.iterations for attempt in result.attempts) <= 1
    assert all(
        attempt.status is not SolverStatus.CONVERGED for attempt in result.attempts
    )
    assert result.exhaustive is (len(result.attempts) == 2)
    if result.exhaustive:
        assert result.message.endswith("exists")
    else:
        assert "stopped early" in result.message
    for attempt in result.attempts:
        assert attempt.states[0] is states[0]
        assert attempt.states[-1] is states[-1]


def test_a_supplied_seed_is_the_optimizer_start_and_leaves_endpoints_fixed():
    model, states = jagged_chain_path()
    before = _values(states)
    # 0 -> 0.4 -> 1 and 0 -> 0.6 -> 1 have the same squared increments.
    # A step that breaks that symmetry must change the initial objective.
    seed = np.zeros(tangent_size(model), dtype=float)
    seed[tangent_slices(model)[joint_key(model)]] = -0.3
    seeded_interior = apply_tangent(model, states[1], seed)
    solver_budget = SolverBudget(max_iterations=1, max_pair_list_rebuilds=4)
    expected = optimize_kinematic_states(
        model,
        (states[0], seeded_interior, states[-1]),
        budget=solver_budget,
    )
    unseeded = optimize_kinematic_states(model, states, budget=solver_budget)
    found = bounded_branch_search(
        model,
        states,
        seeds=(seed,),
        budget=SearchBudget(max_starts=1, max_iterations=1, max_pair_list_rebuilds=4),
    )
    assert len(found.attempts) == 1
    assert found.exhaustive is True
    assert found.attempts[0].initial_value == pytest.approx(expected.initial_value)
    assert found.attempts[0].initial_value != pytest.approx(unseeded.initial_value)
    assert found.attempts[0].states[0] is states[0]
    assert found.attempts[0].states[-1] is states[-1]
    for state, values in zip(states, before, strict=True):
        assert np.array_equal(state.values, values)


def test_seed_is_applied_to_every_free_interior_frame():
    model = chain_model()
    key = joint_key(model)
    reference = model.reference_state()
    states = tuple(
        apply_tangent(model, reference, step_vector(model, **{key: value}))
        for value in (0.0, 0.2, 0.55, 1.0)
    )
    seed = np.zeros(tangent_size(model), dtype=float)
    seed[tangent_slices(model)[key]] = -0.15
    both = (
        states[0],
        apply_tangent(model, states[1], seed),
        apply_tangent(model, states[2], seed),
        states[-1],
    )
    only_first = (
        states[0],
        apply_tangent(model, states[1], seed),
        states[2],
        states[-1],
    )
    solver_budget = SolverBudget(max_iterations=1, max_pair_list_rebuilds=4)
    expected = optimize_kinematic_states(model, both, budget=solver_budget)
    partial = optimize_kinematic_states(model, only_first, budget=solver_budget)
    found = bounded_branch_search(
        model,
        states,
        seeds=(seed,),
        budget=SearchBudget(max_starts=1, max_iterations=1, max_pair_list_rebuilds=4),
    )
    assert found.attempts[0].initial_value == pytest.approx(expected.initial_value)
    assert found.attempts[0].initial_value != pytest.approx(partial.initial_value)
    assert found.attempts[0].states[0] is states[0]
    assert found.attempts[0].states[-1] is states[-1]
