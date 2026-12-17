"""``volume_ratio_bounds`` behaves exactly as before the shared ``VolumeRatioBound``.

``IntervalContactOptions.volume_ratio_bounds`` used to be implemented by a private
guard inside ``operations.kinematic_interval``. Its bound, acceptance test and
trace retraction now live in ``kinematics.cell_constraints.VolumeRatioBound``.
This module is the regression for that move. Three kinds of evidence:

* an independent restatement of the original retraction (``_legacy_retract``) is
  compared with the shared implementation over a seeded battery;
* the original guard class itself (``_PreMoveVolumeGuard``, a verbatim copy) is
  swapped in for the shared one and the restoring runs are executed twice in the
  same process, so the parity holds on every platform;
* numbers recorded by running the *unmodified* module (main before the move) where
  the answer is unique: retractions, the seeded restoration that needs no repair,
  the option validation messages and the fixed-knot refusal. They are compared with
  a tolerance far below any behavioural change but above platform round-off;
  discrete outcomes (status, labels, messages) are compared exactly.

A restoring run is a feasibility search and ends at whichever feasible point it
reaches first, so its end state is not unique. Changing the input height by
``1e-13`` already moves the final curve volume ratio by up to ``3e-3`` in the
unmodified code, and the unmodified code on CI's Linux ends at ``1.00143`` where a
Windows run ends at ``1.00174``. The restoring runs are therefore not compared with
recorded end states. The parity test above is the oracle for "nothing changed in the
move"; ``test_restoring_run_is_valid_at_whichever_feasible_point_it_stops`` is the
oracle for "the result is correct": it measures the restored path itself, at several
deterministic perturbations of the input, and ``test_independent_check_rejects_...``
shows that the measurement refuses invalid paths.
"""

import numpy as np
import pytest
from ase.geometry import find_mic

from molcrys_kit.kinematics import (
    VolumeRatioBound,
    apply_tangent,
    tangent_size,
    tangent_slices,
)
from molcrys_kit.kinematics._feasibility import BOUND_TOLERANCE
from molcrys_kit.kinematics.coordinates import KinematicState, clip_state
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.operations import (
    IntervalContactOptions,
    optimize_kinematic_path,
    path_from_states,
)
from molcrys_kit.operations import kinematic_interval
from molcrys_kit.operations.kinematic_interval import _VolumeGuard

from .test_interval_budget import _crossing

SEED = 20261212
SOLVER_ABS = 1e-6
SAME_ENVIRONMENT_ABS = 1e-12


class _PreMoveVolumeGuard:
    """The private guard exactly as it was before ``VolumeRatioBound`` (verbatim)."""

    instances = 0

    # Columns are the isotropic and two traceless orthonormal stretch axes.
    _STRETCH_AXES = np.column_stack(
        (
            np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),
            np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
            np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0),
        )
    )

    def __init__(self, model, bounds):
        if model.view.lattice is None or np.linalg.det(model.view.lattice) <= 0.0:
            raise KinematicError(
                "volume_ratio_bounds requires a positive-volume model lattice"
            )
        type(self).instances += 1
        self.model = model
        self.bounds = bounds
        self.log_bounds = np.log(bounds)
        self.chart = (
            model.cell_chart
            if model.cell_chart and model.cell_chart.max_strain
            else None
        )
        self.cell = model.layout.slice_for("cell") if self.chart is not None else None

    def trace(self, state):
        return (
            0.0
            if self.cell is None
            else float(np.sum(state.values[self.cell.start : self.cell.start + 3]))
        )

    def accepts(self, state):
        lo, hi = self.log_bounds
        return lo - BOUND_TOLERANCE <= self.trace(state) <= hi + BOUND_TOLERANCE

    def retract(self, original, clipped):
        if self.cell is None or self.accepts(clipped):
            return clipped
        trace = float(np.clip(self.trace(clipped), *self.log_bounds))
        values = clipped.as_array()
        strain = original.values[self.cell].copy()
        strain[:3] -= np.mean(strain[:3])
        transverse_limit = np.sqrt(max(0.0, self.chart.max_strain**2 - trace**2 / 3.0))
        norm = self.chart.strain_norm(strain)
        if norm > transverse_limit:
            strain *= transverse_limit / norm
        strain[:3] += trace / 3.0
        values[self.cell] = strain
        return KinematicState(values)

    def initial_states(self, path, free):
        states = list(path.states)
        movable = frozenset(free)
        for index, state in enumerate(states):
            if self.accepts(state):
                continue
            if index not in movable:
                raise KinematicError(f"fixed knot {index} violates volume_ratio_bounds")
            states[index] = self.retract(state, state)
        return tuple(states)

    def step_coordinates(self, matrix, bounds, path, free):
        from scipy.sparse import eye

        if self.cell is None:
            return matrix, bounds, None
        size = tangent_size(self.model)
        cell = tangent_slices(self.model)["cell"].start
        transform = eye(matrix.shape[1], format="lil")
        limit = self.chart.max_strain
        scaled_volume_bounds = self.log_bounds / np.sqrt(3.0)
        for slot, index in enumerate(free):
            start = slot * size + cell
            stretch = slice(start, start + 3)
            transform[stretch, stretch] = self._STRETCH_AXES
            current = (
                path.states[index].values[self.cell.start : self.cell.start + 3]
                @ self._STRETCH_AXES
            )
            bounds[stretch] = np.column_stack((-limit - current, limit - current))
            bounds[start] = np.clip(scaled_volume_bounds, -limit, limit) - current[0]
        transform = transform.tocsr()
        return matrix @ transform, bounds, transform

    def report(self, states):
        traces = [self.trace(state) for state in states]
        return {
            "bounds_ratio": list(self.bounds),
            "curve_ratio_range": [
                float(np.exp(min(traces))),
                float(np.exp(max(traces))),
            ],
            "scope": "interpolated_log_cell",
        }


def _legacy_retract(chart, bounds, cell, original, clipped):
    """The original ``_VolumeGuard.retract``, restated without the shared class."""
    log_bounds = np.log(bounds)
    trace_clipped = float(np.sum(clipped.values[cell][:3]))
    if log_bounds[0] - 1e-12 <= trace_clipped <= log_bounds[1] + 1e-12:
        return clipped
    trace = float(np.clip(trace_clipped, *log_bounds))
    values = clipped.as_array()
    strain = original.values[cell].copy()
    strain[:3] -= np.mean(strain[:3])
    transverse_limit = np.sqrt(max(0.0, chart.max_strain**2 - trace**2 / 3.0))
    norm = chart.strain_norm(strain)
    if norm > transverse_limit:
        strain *= transverse_limit / norm
    strain[:3] += trace / 3.0
    values[cell] = strain
    return KinematicState(values)


def _battery(model, cell):
    rng = np.random.default_rng(SEED)
    for index in range(40):
        strain = rng.uniform(-0.06, 0.06, 6)
        if index % 5 == 0:
            strain = np.array([0.027, 0.020, 0.020, 0.016, 0.0, 0.0]) * (
                1.0 + index / 40.0
            )
        values = model.reference_state().as_array()
        values[cell] = strain
        yield index, KinematicState(values)


def test_shared_retraction_equals_the_original_algorithm_on_a_seeded_battery():
    model = _crossing(1.5, periodic=True).model
    bounds = (0.96, 1.03)
    guard = _VolumeGuard(model, bounds)
    shared = VolumeRatioBound(*bounds)
    retracted_count = 0
    for _, original in _battery(model, guard.cell):
        clipped, _ = clip_state(original, model.layout)
        expected = _legacy_retract(
            model.cell_chart, bounds, guard.cell, original, clipped
        )
        got = guard.retract(original, clipped)
        np.testing.assert_array_equal(got.values, expected.values)
        direct = shared.retract(
            model.cell_chart, original.values[guard.cell], clipped.values[guard.cell]
        )
        np.testing.assert_array_equal(direct, expected.values[guard.cell])
        assert guard.accepts(got)
        assert guard.accepts(clipped) == shared.accepts_trace(
            shared.trace(clipped.values[guard.cell])
        )
        retracted_count += not guard.accepts(clipped)
    assert retracted_count == 18  # the battery exercises both branches


#: (battery index, strain, retraction recorded from the unmodified module)
RECORDED_RETRACTIONS = [
    (
        0,
        [0.027, 0.02, 0.02, 0.016, 0.0, 0.0],
        [
            0.014519600747181475,
            0.007519600747181476,
            0.007519600747181476,
            0.016,
            0.0,
            0.0,
        ],
    ),
    (
        1,
        [
            -0.058992749356055675,
            -0.0064279651552627826,
            0.037159878830114595,
            0.014972338986347158,
            0.03448454111084706,
            -0.05590213157656381,
        ],
        [
            -0.03483076373660689,
            -0.0037952280250372317,
            0.021940102370899234,
            0.008840035555391753,
            0.02036051747220228,
            -0.033005987321662815,
        ],
    ),
    (
        2,
        [
            -0.02131032410415848,
            -0.011423932593285932,
            0.032528721380439635,
            -0.034410349554478796,
            -0.04864227097524834,
            -0.000350102548913829,
        ],
        [
            -0.018225575109704052,
            -0.009770275689354693,
            0.02782006748673285,
            -0.029429322955906775,
            -0.04160112060393153,
            -0.0002994238975503277,
        ],
    ),
    (
        5,
        [0.030375, 0.0225, 0.0225, 0.018000000000000002, 0.0, 0.0],
        [
            0.01510293408051481,
            0.00722793408051481,
            0.00722793408051481,
            0.018000000000000002,
            0.0,
            0.0,
        ],
    ),
    (
        10,
        [0.03375, 0.025, 0.025, 0.02, 0.0, 0.0],
        [
            0.01568626741384814,
            0.006936267413848141,
            0.006936267413848141,
            0.02,
            0.0,
            0.0,
        ],
    ),
]


@pytest.mark.parametrize("index,strain,expected", RECORDED_RETRACTIONS)
def test_retraction_matches_values_recorded_before_the_move(index, strain, expected):
    model = _crossing(1.5, periodic=True).model
    guard = _VolumeGuard(model, (0.96, 1.03))
    cases = dict(_battery(model, guard.cell))
    original = cases[index]
    np.testing.assert_allclose(original.values[guard.cell], strain, rtol=0, atol=1e-15)
    clipped, _ = clip_state(original, model.layout)
    np.testing.assert_allclose(
        guard.retract(original, clipped).values[guard.cell],
        expected,
        rtol=0,
        atol=1e-14,
    )


def test_guard_keeps_its_bounds_and_cell_slice():
    model = _crossing(1.5, periodic=True).model
    guard = _VolumeGuard(model, (0.96, 1.03))
    assert (guard.cell.start, guard.cell.stop) == (28, 34)
    np.testing.assert_allclose(
        guard.log_bounds,
        [-0.040821994520255166, 0.02955880224154443],
        rtol=0,
        atol=1e-15,
    )
    assert guard.bounds == (0.96, 1.03)


def _seeded_path():
    path = _crossing(1.5, periodic=True)
    model = path.model
    high = np.zeros(tangent_size(model))
    high[tangent_slices(model)["cell"]] = [0.027, 0.020, 0.020, 0.016, 0.0, 0.0]
    candidate = apply_tangent(model, model.reference_state(), high)
    guard = _VolumeGuard(model, (0.96, 1.03))
    projected = guard.retract(candidate, candidate)
    seeded = path_from_states(
        model, (path.start, projected, path.stop), contact_policy=path.contact_policy
    )
    return seeded, guard, projected


def test_seeded_restoration_matches_the_run_recorded_before_the_move():
    seeded, guard, projected = _seeded_path()
    np.testing.assert_allclose(
        projected.values[guard.cell],
        [
            0.014519600747181475,
            0.007519600747181476,
            0.007519600747181476,
            0.016,
            0.0,
            0.0,
        ],
        rtol=0,
        atol=1e-14,
    )
    settings = IntervalContactOptions(
        0.1, feasibility_only=True, volume_ratio_bounds=(0.96, 1.03)
    )
    solved = optimize_kinematic_path(seeded, interval_contacts=settings)
    detail = solved.solver.contact_report["interval_contacts"]
    assert solved.solver.status.value == "converged"
    assert detail["status"] == "sampled"
    assert detail["restoration_cycles"] == 0
    assert detail["volume_guard"]["scope"] == "interpolated_log_cell"
    assert detail["volume_guard"]["bounds_ratio"] == [0.96, 1.03]
    assert detail["volume_guard"]["curve_ratio_range"] == pytest.approx(
        [1.0, 1.03], abs=1e-9
    )
    assert solved.path.lambdas.tolist() == [0.0, 0.5, 1.0]
    expected_cells = [
        [0.0] * 6,
        [
            0.014519600747181475,
            0.007519600747181476,
            0.007519600747181476,
            0.016,
            0.0,
            0.0,
        ],
        [0.0, 0.0, 0.0, 0.08, 0.0, 0.0],
    ]
    for state, expected in zip(solved.path.states, expected_cells, strict=True):
        np.testing.assert_allclose(
            state.values[guard.cell], expected, rtol=0, atol=SOLVER_ABS
        )
    assert solved.path.start is seeded.start and solved.path.stop is seeded.stop


def _restoring_run(height, bounds):
    path = _crossing(height, periodic=True)
    settings = IntervalContactOptions(
        0.1, feasibility_only=True, volume_ratio_bounds=bounds
    )
    run = optimize_kinematic_path(path, interval_contacts=settings)
    detail = run.solver.contact_report["interval_contacts"]
    return run.solver.status.value, detail, [state.values for state in run.path.states]


@pytest.mark.parametrize(
    "height,bounds",
    [(0.4, (0.97, 1.03)), (0.4, (0.995, 1.005)), (0.8, (0.98, 1.02))],
)
def test_restoring_runs_equal_the_pre_move_guard_in_the_same_environment(
    monkeypatch, height, bounds
):
    status, detail, states = _restoring_run(height, bounds)
    monkeypatch.setattr(kinematic_interval, "_VolumeGuard", _PreMoveVolumeGuard)
    created = _PreMoveVolumeGuard.instances
    old_status, old_detail, old_states = _restoring_run(height, bounds)
    assert _PreMoveVolumeGuard.instances > created  # the original guard really ran
    assert status == old_status == "converged"
    for key in ("status", "restoration_cycles", "accepted_step_models"):
        assert detail[key] == old_detail[key]
    assert detail["volume_guard"]["scope"] == old_detail["volume_guard"]["scope"]
    assert (
        detail["volume_guard"]["bounds_ratio"]
        == old_detail["volume_guard"]["bounds_ratio"]
    )
    assert detail["volume_guard"]["curve_ratio_range"] == pytest.approx(
        old_detail["volume_guard"]["curve_ratio_range"], rel=0, abs=SAME_ENVIRONMENT_ABS
    )
    assert detail["restoration_loss_A2"] == pytest.approx(
        old_detail["restoration_loss_A2"], rel=0, abs=SAME_ENVIRONMENT_ABS
    )
    assert len(states) == len(old_states)
    for new, old in zip(states, old_states, strict=True):
        np.testing.assert_allclose(new, old, rtol=0, atol=SAME_ENVIRONMENT_ABS)


# --- the scientific contract of a feasibility-only restoration --------------------
#
# The parity test above says the move changed nothing. It cannot say the result is
# right, and the numbers it compares are not unique: a feasibility search ends at
# whichever feasible point it reaches first. What every correct run must satisfy is
# stated here, measured from the restored path's own geometry and not from the
# solver's report.

#: Dense progress grid. It contains the knots (0, 0.2, 0.8, 1) and the crossing at 0.5.
DENSE_SAMPLES = 401
#: Å. Far below the 5e-3 Å clearance target, so it cannot hide a real contact.
CONTACT_TOLERANCE_A = 1e-9
#: Dimensionless volume ratio; the determinant is evaluated to round-off only.
RATIO_TOLERANCE = 1e-9
#: Fixed knots may not move beyond round-off of the stored state values.
KNOT_TOLERANCE = 1e-12
#: Deterministic floating-point perturbations of the input height (Å). Each one
#: changes the input below any physical meaning and moves the end point of the
#: search, so the contract is checked at several feasible points of one problem.
HEIGHT_PERTURBATIONS_A = (0.0, 1e-13, -1e-13)
#: (input height in Å, volume-ratio bounds). The two tight cases make the guard
#: work: the unconstrained search wants a ratio near 1.0017.
RESTORING_CASES = [
    (0.4, (0.97, 1.03)),
    (0.4, (0.995, 1.005)),
    (0.8, (0.98, 1.02)),
    (0.4, (0.999, 1.001)),
    (0.8, (0.9995, 1.0005)),
]


def _measure_path(source, restored, bounds, samples=DENSE_SAMPLES):
    """Independent check of ``restored`` against what ``source`` declared.

    Returns ``(violations, measured)``. It looks only at the path's geometry: the
    minimum-image distance of every declared contact pair, the cell volume ratio,
    the progress values and the fixed knots. It does not read the solver's report.
    """
    model = source.model
    cell = model.layout.slice_for("cell")
    chart = model.cell_chart
    reference_volume = abs(np.linalg.det(model.view.lattice))
    atom_ids = list(model.atom_ids)
    pairs = [
        (atom_ids.index(first), atom_ids.index(second), threshold)
        for (first, second), threshold in source.contact_policy.pair_thresholds.items()
    ]
    closest = {(first, second): np.inf for first, second, _ in pairs}
    ratios = []
    for lam in np.linspace(0.0, 1.0, samples):
        state = restored.evaluate(lam)
        lattice = chart.lattice(state.values[cell])
        positions = model.forward(state)
        ratios.append(abs(np.linalg.det(lattice)) / reference_volume)
        for first, second, _ in pairs:
            _, length = find_mic(
                (positions[second] - positions[first])[None, :], lattice, pbc=True
            )
            closest[(first, second)] = min(closest[(first, second)], float(length[0]))

    low, high = bounds
    violations = []
    for first, second, threshold in pairs:
        if closest[(first, second)] < threshold - CONTACT_TOLERANCE_A:
            violations.append(
                f"pair {first}-{second} comes within {closest[(first, second)]:.6f} A,"
                f" below its {threshold} A threshold"
            )
    if min(ratios) < low - RATIO_TOLERANCE or max(ratios) > high + RATIO_TOLERANCE:
        violations.append(
            f"volume ratio [{min(ratios):.9f}, {max(ratios):.9f}] leaves [{low}, {high}]"
        )
    if not np.array_equal(restored.lambdas, source.lambdas):
        violations.append("progress values changed")
    for index in (0, len(source.states) - 1):
        if not np.allclose(
            restored.states[index].values,
            source.states[index].values,
            rtol=0,
            atol=KNOT_TOLERANCE,
        ):
            violations.append(f"fixed knot {index} moved")
    return violations, {"closest_A": closest, "ratio_range": (min(ratios), max(ratios))}


@pytest.mark.parametrize("shift_A", HEIGHT_PERTURBATIONS_A)
@pytest.mark.parametrize("height,bounds", RESTORING_CASES)
def test_restoring_run_is_valid_at_whichever_feasible_point_it_stops(
    height, bounds, shift_A
):
    source = _crossing(height + shift_A, periodic=True)
    settings = IntervalContactOptions(
        0.1, feasibility_only=True, volume_ratio_bounds=bounds
    )
    run = optimize_kinematic_path(source, interval_contacts=settings)
    detail = run.solver.contact_report["interval_contacts"]

    violations, measured = _measure_path(source, run.path, bounds)
    assert violations == []
    # The search had something to repair: both pairs start inside their threshold.
    assert len(_measure_path(source, source, bounds)[0]) == 2
    assert run.solver.status.value == "converged"
    assert detail["status"] == "sampled"
    assert detail["clearance_target_reached"] is True
    loss_before, loss_after = detail["restoration_loss_A2"]
    assert loss_before > 0.0
    assert loss_after == 0.0
    assert 1 <= detail["restoration_cycles"] <= settings.max_cycles
    assert detail["volume_guard"]["scope"] == "interpolated_log_cell"
    assert detail["volume_guard"]["bounds_ratio"] == list(bounds)
    assert detail["volume_guard"]["curve_ratio_range"] == pytest.approx(
        measured["ratio_range"], rel=0, abs=RATIO_TOLERANCE
    )


def test_independent_check_rejects_paths_that_break_the_contract():
    source = _crossing(0.4, periodic=True)
    bounds = (0.97, 1.03)
    settings = IntervalContactOptions(
        0.1, feasibility_only=True, volume_ratio_bounds=bounds
    )
    restored = optimize_kinematic_path(source, interval_contacts=settings).path
    assert _measure_path(source, restored, bounds)[0] == []

    # A search that reports success without repairing anything: the contacts cross.
    unrepaired, _ = _measure_path(source, source, bounds)
    assert len(unrepaired) == 2 and all("below its" in item for item in unrepaired)

    # A guard that lets the cell leave its bound. The first knot is fixed at ratio 1,
    # so any path judged against bounds that exclude 1 must be refused.
    outside, _ = _measure_path(source, restored, (0.9, 0.9999))
    assert any("volume ratio" in item for item in outside)

    # A search that moves a fixed knot, or that renumbers the progress values.
    model = source.model
    nudge = np.zeros(tangent_size(model))
    nudge[tangent_slices(model)["cell"].start + 3] = 1e-3
    moved_states = [
        apply_tangent(model, restored.states[0], nudge),
        *restored.states[1:],
    ]
    moved = path_from_states(
        model,
        moved_states,
        lambdas=source.lambdas,
        contact_policy=source.contact_policy,
    )
    assert "fixed knot 0 moved" in _measure_path(source, moved, bounds)[0]
    renumbered = path_from_states(
        source.model,
        restored.states,
        lambdas=[0.0, 0.25, 0.75, 1.0],
        contact_policy=source.contact_policy,
    )
    assert "progress values changed" in _measure_path(source, renumbered, bounds)[0]
