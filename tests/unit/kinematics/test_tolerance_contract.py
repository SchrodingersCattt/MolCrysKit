"""Non-finite tolerances cannot turn failed checks into accepted paths."""

from copy import copy
from dataclasses import fields, replace
from functools import lru_cache

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import (
    compare_kinematic_paths,
    validate_kinematic_path,
)
from molcrys_kit.kinematics import KinematicModel
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.tolerances import KinematicTolerances
from molcrys_kit.operations.kinematic_path import path_from_states


FIELDS = tuple(item.name for item in fields(KinematicTolerances))


@lru_cache(maxsize=1)
def simple_path():
    model = KinematicModel.from_structure(Atoms("C", positions=[[0, 0, 0]]))
    state = model.reference_state()
    return path_from_states(model, (state, state))


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1.0])
def test_invalid_tolerances_rejected_by_constructor_overrides_and_consumers(
    field, value
):
    with pytest.raises(KinematicError, match=field):
        KinematicTolerances(**{field: value})
    with pytest.raises(KinematicError, match=field):
        KinematicTolerances().with_overrides(**{field: value})

    corrupt = KinematicTolerances()
    object.__setattr__(corrupt, field, value)
    path = simple_path()
    with pytest.raises(KinematicError, match=field):
        validate_kinematic_path(path, tolerances=corrupt)
    with pytest.raises(KinematicError, match=field):
        compare_kinematic_paths(path, path, tolerances=corrupt)

    model = copy(path.model)
    model.tolerances = corrupt
    with pytest.raises(KinematicError, match=field):
        validate_kinematic_path(replace(path, model=model))


@pytest.mark.parametrize("field", FIELDS)
def test_zero_tolerance_remains_valid(field):
    assert getattr(KinematicTolerances(**{field: 0}), field) == 0
    assert getattr(KinematicTolerances().with_overrides(**{field: 0}), field) == 0


@pytest.mark.parametrize(
    "value", [True, False, np.bool_(True), "0.1", None, [0.1], 10**1000]
)
def test_non_scalar_or_unrepresentable_tolerances_are_typed_errors(value):
    with pytest.raises(KinematicError, match="position_A"):
        KinematicTolerances(position_A=value)


def test_all_zero_tolerances_validate_an_exact_stationary_path():
    zero = KinematicTolerances(**{field: 0.0 for field in FIELDS})
    report = validate_kinematic_path(simple_path(), tolerances=zero)
    assert report.accepted and report.status == "valid"
