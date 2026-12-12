"""Recorded end states of feasibility-only restorations, in one pinned environment.

A feasibility-only restoration stops at the first feasible point it reaches, so
its end state is a property of the arithmetic, not of the science: the same
input gives different, equally valid, final distances on another BLAS, another
SciPy or another operating system (docs/numerical-testing.md). The scientific
contract of these runs is tested everywhere by
``test_interval_numerical_stability.py``.

This module records the end states as a *change detector* for the one
environment that CI pins (``.github/reference-environment.txt``, job
``reference-environment``). It runs only when ``MCK_REFERENCE_ENVIRONMENT=1``.
There it fails when

* the environment is not the one the reference was recorded in (somebody moved
  a pin without regenerating), or
* a recorded value moved: a numerical library or the algorithm changed, which
  deserves a look even if every scientific test still passes.

Regenerate the reference only from the pinned CI job, never on a laptop::

    MCK_RECORD_NUMERICAL_REFERENCE=reference.json \\
        pytest tests/unit/kinematics/test_interval_reference_environment.py -k record

and commit the artifact the job uploads as
``tests/data/numerical_reference/interval_restoration.json``.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from molcrys_kit.operations import IntervalContactOptions, optimize_kinematic_path

from .test_interval_budget import _crossing
from .test_interval_numerical_stability import (
    HEIGHT_PERTURBATIONS_A,
    SCENARIOS,
    _measure_path,
)

REFERENCE_FILE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "numerical_reference"
    / "interval_restoration.json"
)
RECORD_VARIABLE = "MCK_RECORD_NUMERICAL_REFERENCE"
REFERENCE_VARIABLE = "MCK_REFERENCE_ENVIRONMENT"
#: Å. The same environment reproduces these values to the last bits; this bound
#: leaves room only for a different instruction schedule of the same library.
REFERENCE_TOLERANCE_A = 1e-9
#: The parts of the environment record that decide whether the reference applies.
REFERENCE_KEYS = ("system", "machine", "python_minor", "numpy", "scipy", "ase", "blas")

pytestmark = pytest.mark.reference_environment


def _identity(record):
    """The subset of the environment record that decides if a reference applies."""
    build = (record["blas"]["build"] or {}).get("blas") or {}
    return {
        "system": record["platform"].split("-")[0],
        "machine": record["machine"],
        "python_minor": ".".join(record["python"].split(".")[:2]),
        "numpy": record["libraries"]["numpy"],
        "scipy": record["libraries"]["scipy"],
        "ase": record["libraries"]["ase"],
        "blas": f"{build.get('name')} {build.get('version')}",
    }


def _case_key(periodic, height, shift_A):
    return f"periodic={periodic} height={height} shift={shift_A:+.0e}"


def _run_case(periodic, height, shift_A):
    source = _crossing(height + shift_A, periodic=periodic)
    run = optimize_kinematic_path(
        source, interval_contacts=IntervalContactOptions(0.1, feasibility_only=True)
    )
    detail = run.solver.contact_report["interval_contacts"]
    _, closest = _measure_path(source, run.path, periodic=periodic)
    return {
        "status": run.solver.status.value,
        "restoration_cycles": detail["restoration_cycles"],
        "closest_pair_distance_A": [float(value) for value in closest.values()],
    }


def _all_cases():
    return {
        _case_key(periodic, height, shift): _run_case(periodic, height, shift)
        for periodic, height in SCENARIOS
        for shift in HEIGHT_PERTURBATIONS_A
    }


@pytest.mark.skipif(
    not os.environ.get(RECORD_VARIABLE), reason=f"set {RECORD_VARIABLE} to record"
)
def test_record_reference(numerical_environment_record):
    payload = {
        "purpose": "change detector for feasibility-only restoration end states",
        "environment": _identity(numerical_environment_record),
        "cases": _all_cases(),
    }
    with open(os.environ[RECORD_VARIABLE], "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


@pytest.mark.skipif(
    os.environ.get(REFERENCE_VARIABLE) != "1",
    reason=f"runs only in the pinned reference environment ({REFERENCE_VARIABLE}=1)",
)
class TestPinnedReference:
    @pytest.fixture(scope="class")
    def reference(self):
        assert REFERENCE_FILE.is_file(), (
            f"{REFERENCE_FILE} is missing: record it with the pinned job "
            f"({RECORD_VARIABLE}) and commit the artifact"
        )
        return json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))

    def test_environment_is_the_one_the_reference_was_recorded_in(
        self, reference, numerical_environment_record
    ):
        recorded, current = reference["environment"], _identity(numerical_environment_record)
        differences = {
            key: (recorded.get(key), current.get(key))
            for key in REFERENCE_KEYS
            if recorded.get(key) != current.get(key)
        }
        assert not differences, (
            "the pinned environment changed (recorded, current): "
            f"{differences}. Regenerate the reference from the pinned job."
        )

    @pytest.mark.parametrize("shift_A", HEIGHT_PERTURBATIONS_A)
    @pytest.mark.parametrize("periodic,height", SCENARIOS)
    def test_recorded_end_state_is_reproduced(
        self, reference, periodic, height, shift_A
    ):
        expected = reference["cases"][_case_key(periodic, height, shift_A)]
        actual = _run_case(periodic, height, shift_A)
        assert actual["status"] == expected["status"]
        assert actual["restoration_cycles"] == expected["restoration_cycles"]
        np.testing.assert_allclose(
            actual["closest_pair_distance_A"],
            expected["closest_pair_distance_A"],
            rtol=0,
            atol=REFERENCE_TOLERANCE_A,
        )
