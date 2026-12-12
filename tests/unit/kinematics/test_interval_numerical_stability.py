"""A feasibility-only restoration is judged by what it must satisfy, at any feasible end.

``optimize_kinematic_path(..., IntervalContactOptions(feasibility_only=True))``
stops at the first feasible path it reaches. The end state is therefore not
unique: moving the input by 1e-13 A moves the final minimum contact distance of
the periodic scenarios below by up to 5e-4 A, on one platform. A test that pins
the end state, the loss history or the iteration count of such a run passes only
where the arithmetic happens to agree with the recording (docs/numerical-testing.md).

What every correct run must satisfy is stated here and measured from the restored
path's own geometry, not from the solver's report: every declared contact pair
stays at or beyond its threshold at every sampled progress value, the fixed knots
and the progress values are untouched, and the solver says the run converged. The
scenarios are repeated at deterministic perturbations of the input that stay far
below any physical meaning, so the contract is checked at several feasible end
points of one problem.
"""

import numpy as np
import pytest
from ase.geometry import find_mic

from molcrys_kit.kinematics import apply_tangent, tangent_size, tangent_slices
from molcrys_kit.operations import (
    IntervalContactOptions,
    optimize_kinematic_path,
    path_from_states,
)

from .test_interval_budget import _crossing

pytestmark = pytest.mark.numerical_stability

#: Dense progress grid. It contains the knots (0, 0.2, 0.8, 1) and the crossing at 0.5.
DENSE_SAMPLES = 401
#: Å. Far below the 5e-3 Å clearance target, so it cannot hide a real contact.
CONTACT_TOLERANCE_A = 1e-9
#: Fixed knots may not move beyond round-off of the stored state values.
KNOT_TOLERANCE = 1e-12
#: Deterministic perturbations of the input height (Å): far below any physical
#: meaning, enough to move the end point of the search.
HEIGHT_PERTURBATIONS_A = (0.0, 1e-13, -1e-13)
#: (periodic, input height in Å). Both heights start with every declared pair inside
#: its 1.0 Å threshold (0.4 and 0.8 Å apart at the crossing).
SCENARIOS = [(False, 0.4), (False, 0.8), (True, 0.4), (True, 0.8)]


def _measure_path(source, restored, *, periodic, samples=DENSE_SAMPLES):
    """Independent check of ``restored`` against what ``source`` declared.

    Returns ``(violations, closest)`` where ``closest`` maps each declared pair to
    the shortest distance seen on the progress grid. It looks only at geometry:
    positions from the forward map, the cell from the cell chart, minimum images
    from ASE. It does not read the solver's report.
    """
    model = source.model
    atom_ids = list(model.atom_ids)
    pairs = [
        (atom_ids.index(first), atom_ids.index(second), threshold)
        for (first, second), threshold in source.contact_policy.pair_thresholds.items()
    ]
    cell = model.layout.slice_for("cell") if periodic else None
    closest = {(first, second): np.inf for first, second, _ in pairs}
    for lam in np.linspace(0.0, 1.0, samples):
        state = restored.evaluate(lam)
        positions = model.forward(state)
        lattice = model.cell_chart.lattice(state.values[cell]) if periodic else None
        for first, second, _ in pairs:
            separation = positions[second] - positions[first]
            if periodic:
                _, length = find_mic(separation[None, :], lattice, pbc=True)
                length = float(length[0])
            else:
                length = float(np.linalg.norm(separation))
            closest[(first, second)] = min(closest[(first, second)], length)

    violations = []
    for first, second, threshold in pairs:
        if closest[(first, second)] < threshold - CONTACT_TOLERANCE_A:
            violations.append(
                f"pair {first}-{second} comes within {closest[(first, second)]:.6f} A,"
                f" below its {threshold} A threshold"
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
    return violations, closest


@pytest.mark.parametrize("shift_A", HEIGHT_PERTURBATIONS_A)
@pytest.mark.parametrize("periodic,height", SCENARIOS)
def test_restoration_is_valid_at_whichever_feasible_point_it_stops(
    periodic, height, shift_A
):
    source = _crossing(height + shift_A, periodic=periodic)
    run = optimize_kinematic_path(
        source, interval_contacts=IntervalContactOptions(0.1, feasibility_only=True)
    )
    detail = run.solver.contact_report["interval_contacts"]

    # The search had something to repair: every declared pair starts inside its threshold.
    before, _ = _measure_path(source, source, periodic=periodic)
    assert len(before) == len(source.contact_policy.pair_thresholds)

    violations, _ = _measure_path(source, run.path, periodic=periodic)
    assert violations == []
    assert run.solver.status.value == "converged"
    assert detail["status"] == "sampled"
    assert detail["clearance_target_reached"] is True


@pytest.mark.parametrize("periodic,height", SCENARIOS)
def test_independent_check_rejects_paths_that_break_the_contract(periodic, height):
    source = _crossing(height, periodic=periodic)
    restored = optimize_kinematic_path(
        source, interval_contacts=IntervalContactOptions(0.1, feasibility_only=True)
    ).path
    assert _measure_path(source, restored, periodic=periodic)[0] == []

    # A search that reports success without repairing anything: the contacts cross.
    unrepaired, _ = _measure_path(source, source, periodic=periodic)
    assert unrepaired and all("below its" in item for item in unrepaired)

    # A search that moves a fixed knot.
    model = source.model
    slices = tangent_slices(model)
    nudge = np.zeros(tangent_size(model))
    nudge[slices["cell" if periodic else f"root:{model.layout.roots[1].body_id}"].start + 3] = 1e-3
    moved = path_from_states(
        model,
        [apply_tangent(model, restored.states[0], nudge), *restored.states[1:]],
        lambdas=source.lambdas,
        contact_policy=source.contact_policy,
    )
    assert "fixed knot 0 moved" in _measure_path(source, moved, periodic=periodic)[0]

    # A search that renumbers the progress values.
    renumbered = path_from_states(
        model,
        restored.states,
        lambdas=[0.0, 0.25, 0.75, 1.0],
        contact_policy=source.contact_policy,
    )
    assert "progress values changed" in _measure_path(source, renumbered, periodic=periodic)[0]
