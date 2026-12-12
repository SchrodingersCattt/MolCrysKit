"""``volume_ratio_bounds`` behaves exactly as before the shared ``VolumeRatioBound``.

``IntervalContactOptions.volume_ratio_bounds`` used to be implemented by a private
guard inside ``operations.kinematic_interval``. Its bound, acceptance test and
trace retraction now live in ``kinematics.cell_constraints.VolumeRatioBound``.
This module is the regression for that move. Three kinds of evidence:

* an independent restatement of the original retraction (``_legacy_retract``) is
  compared with the shared implementation over a seeded battery;
* the original guard class itself (``_PreMoveVolumeGuard``, a verbatim copy) is
  swapped in for the shared one and the restoring runs are executed twice in the
  same process, so the comparison holds on every platform;
* numbers recorded by running the *unmodified* module (main before the move) on the
  same synthetic scenarios: retractions, the seeded restoration, the option
  validation messages and the fixed-knot refusal. Solver outputs are compared with
  a tolerance far below any behavioural change but above platform round-off;
  discrete outcomes (status, cycles, labels, messages) are compared exactly.

The restoring runs with ``height=0.4`` are only a feasibility search: any point of
a feasible set ends it, and which one depends on round-off. Changing the height by
``1e-13`` already moves the final curve volume ratio by about ``1e-5`` to ``1e-4``
in the unmodified code, and the unmodified code on CI's Linux ends at ``1.00143``
where the Windows recording has ``1.00174``. Their final cells are therefore not
recorded values to pin; the same-environment comparison above is the oracle for
them, and the recorded run keeps only what holds on every platform (see
``ROUND_OFF_SENSITIVE_HEIGHTS``).
"""

import numpy as np
import pytest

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


#: height, bounds, recorded curve ratio range, recorded restoration loss, interior cells
RECORDED_RESTORATIONS = [
    (
        0.4,
        (0.97, 1.03),
        [1.0, 1.0017350727389367],
        [0.7320499999999996, 0.0],
        [
            [
                6.76342497667449e-05,
                0.00174439571116684,
                -7.84607218317201e-05,
                -0.0399987160784443,
                0.0,
                0.0,
            ],
            [
                6.76342497725979e-05,
                0.00174439571117269,
                -7.84607218434322e-05,
                0.0400012839215557,
                0.0,
                0.0,
            ],
        ],
    ),
    (
        0.4,
        (0.995, 1.005),
        [1.0, 1.001729324964831],
        [0.7320499999999996, 0.0],
        [
            [
                5.68657033803621e-06,
                0.00168576507555224,
                3.63797581769804e-05,
                -0.0399988699074846,
                0.0,
                0.0,
            ],
            [
                5.68657033801756e-06,
                0.00168576507555222,
                3.63797581770207e-05,
                0.0400011300925154,
                0.0,
                0.0,
            ],
        ],
    ),
    (
        0.8,
        (0.98, 1.02),
        [1.0, 1.001331858808209],
        [0.08405000000000043, 0.0],
        [
            [
                0.000367805036880027,
                0.000947399199965756,
                1.57684341397984e-05,
                -0.0399954464787417,
                0.0,
                0.0,
            ],
            [
                0.000367805036879617,
                0.000947399199965379,
                1.5768434140586e-05,
                0.0400041813147864,
                0.0,
                0.0,
            ],
        ],
    ),
]


#: Heights whose restoring search ends at a round-off dependent feasible point.
#: In the unmodified code a ``1e-13`` change of the height moves the final curve
#: volume ratio by about ``1e-5`` to ``1e-4``. The unmodified code on CI's Linux
#: (Python 3.11, NumPy 2.4.6, SciPy 1.17.1, the versions of the recording
#: environment) ends at ``1.0014294187`` and ``1.0014224834`` for the two
#: ``0.4`` cases where the Windows recording has ``1.0017350727`` and
#: ``1.0017293250``; the ``0.8`` case agrees to ``1e-15`` on both.
ROUND_OFF_SENSITIVE_HEIGHTS = (0.4,)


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


@pytest.mark.parametrize(
    "height,bounds,ratio_range,loss,interior", RECORDED_RESTORATIONS
)
def test_restoring_runs_match_the_runs_recorded_before_the_move(
    height, bounds, ratio_range, loss, interior
):
    path = _crossing(height, periodic=True)
    cell = _VolumeGuard(path.model, bounds).cell
    settings = IntervalContactOptions(
        0.1, feasibility_only=True, volume_ratio_bounds=bounds
    )
    run = optimize_kinematic_path(path, interval_contacts=settings)
    detail = run.solver.contact_report["interval_contacts"]
    assert run.solver.status.value == "converged"
    assert detail["status"] == "sampled"
    assert detail["restoration_cycles"] == 1
    assert detail["accepted_step_models"] == ["hinge"]
    assert detail["volume_guard"]["scope"] == "interpolated_log_cell"
    assert detail["volume_guard"]["bounds_ratio"] == list(bounds)
    assert detail["restoration_loss_A2"] == pytest.approx(loss, abs=SOLVER_ABS)
    cells = [state.values[cell] for state in run.path.states]
    np.testing.assert_allclose(cells[0], np.zeros(6), atol=SOLVER_ABS)
    np.testing.assert_allclose(
        cells[3], [0.0, 0.0, 0.0, 0.08, 0.0, 0.0], atol=SOLVER_ABS
    )
    if height in ROUND_OFF_SENSITIVE_HEIGHTS:
        # Which feasible point the search stops at depends on round-off, so the
        # recorded final cells are not portable (see the module docstring). What
        # holds on every platform is the bound itself, with the knots inside it.
        low, high = bounds
        observed = detail["volume_guard"]["curve_ratio_range"]
        assert 1.0 - SOLVER_ABS <= observed[0] <= observed[1] <= high + SOLVER_ABS
        ratios = [np.exp(np.sum(values[:3])) for values in cells]
        assert all(low - SOLVER_ABS <= ratio <= high + SOLVER_ABS for ratio in ratios)
        return
    assert detail["volume_guard"]["curve_ratio_range"] == pytest.approx(
        ratio_range, abs=SOLVER_ABS
    )
    np.testing.assert_allclose(cells[1:3], interior, rtol=0, atol=SOLVER_ABS)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        (
            dict(volume_ratio_bounds=(0.96, 1.03)),
            "volume_ratio_bounds requires feasibility_only",
        ),
        (
            dict(feasibility_only=True, volume_ratio_bounds=(1.03, 0.96)),
            "volume_ratio_bounds must be positive, finite and increasing",
        ),
        (
            dict(feasibility_only=True, volume_ratio_bounds=(0.0, 1.03)),
            "volume_ratio_bounds must be positive, finite and increasing",
        ),
        (
            dict(feasibility_only=True, volume_ratio_bounds=(0.9,)),
            "volume_ratio_bounds must be positive, finite and increasing",
        ),
        (
            dict(feasibility_only=True, volume_ratio_bounds=(0.9, float("inf"))),
            "volume_ratio_bounds must be positive, finite and increasing",
        ),
        (
            dict(feasibility_only=True, volume_ratio_bounds=("a", "b")),
            "volume_ratio_bounds requires two numbers",
        ),
    ],
)
def test_option_validation_messages_are_unchanged(kwargs, message):
    with pytest.raises(KinematicError) as caught:
        IntervalContactOptions(0.1, **kwargs)
    assert str(caught.value) == message


def test_a_fixed_knot_outside_the_bounds_is_still_refused():
    seeded, _, _ = _seeded_path()
    settings = IntervalContactOptions(
        0.1, feasibility_only=True, volume_ratio_bounds=(1.01, 1.02)
    )
    with pytest.raises(KinematicError) as caught:
        optimize_kinematic_path(seeded, interval_contacts=settings)
    assert str(caught.value) == "fixed knot 0 violates volume_ratio_bounds"


def test_the_interval_option_names_are_unchanged():
    assert "volume_ratio_bounds" in IntervalContactOptions.__dataclass_fields__
