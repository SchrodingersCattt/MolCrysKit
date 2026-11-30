"""Target schedules retain their declared branches and planar endpoints."""

import numpy as np
import pytest

from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.schedules import ObservableSchedule


def test_linear_schedule_preserves_waypoints_and_endpoints():
    schedule = ObservableSchedule(None, [0, 0], [2, 0], waypoints=([1, 1],))
    assert np.allclose(schedule.value(0.0), [0, 0])
    assert np.allclose(schedule.value(0.5), [1, 1])
    assert np.allclose(schedule.value(1.0), [2, 0])
    assert np.allclose(schedule.value(0.25), [0.5, 0.5])


def test_arc_schedule_keeps_radius_and_records_waypoint_branch():
    first = ObservableSchedule(
        None, [0, 0, 1], [0, 0, -1], method="arc", waypoints=([1, 0, 0],)
    )
    second = ObservableSchedule(
        None, [0, 0, 1], [0, 0, -1], method="arc", waypoints=([-1, 0, 0],)
    )
    assert first.value(0.5)[0] == pytest.approx(1.0)
    assert second.value(0.5)[0] == pytest.approx(-1.0)
    for value in np.linspace(0, 1, 11):
        assert np.linalg.norm(first.value(value)) == pytest.approx(1.0)


def test_antipodal_arc_requires_an_explicit_branch():
    with pytest.raises(KinematicError, match="antipodal"):
        ObservableSchedule(None, [0, 0, 1], [0, 0, -1], method="arc")


def test_arc_supports_planar_zero_and_rejects_invalid_progress():
    schedule = ObservableSchedule(None, [0, 0], [0.4, 0.0], method="arc")
    assert np.allclose(schedule.value(0.5), [0.2, 0.0])
    with pytest.raises(KinematicError, match="progress"):
        schedule.value(float("nan"))
