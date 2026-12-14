"""Recorded results of well-posed fits, in the one environment CI pins.

The values recorded here are *unique*: the fitted state of a rigid-body chain is
the minimiser of a smooth, strongly convex least-squares problem, so another
BLAS, another instruction set or one more solver iteration moves it by far less
than the tolerance below (measured: at most 6e-11 A under a 1e-13 A jitter of
the target, with identical results for forced OpenBLAS kernels). A change larger
than that is a change of the algorithm or of a numerical library, which deserves
a look even when every scientific test still passes.

What is *not* recorded here is the end state of a feasibility-only restoration.
That result is not unique, and a pinned software stack does not pin it: the CI
job that recorded it reproduced it in one run and landed on another valid
answer, 7e-4 A away, in the next, with identical library versions on an
identical image (hosted runners differ in CPU). Such a result is accepted by an
independent validator, ``test_interval_numerical_stability.py``, never by a
recorded value (docs/numerical-testing.md, section 6).

The comparison runs only when ``MCK_REFERENCE_ENVIRONMENT=1``, which the
``reference-environment`` job sets. There it fails when

* the environment is not the one the reference was recorded in (somebody moved
  a pin without regenerating), or
* a recorded value moved.

Regenerate the reference only from the pinned CI job, never on a laptop::

    MCK_RECORD_NUMERICAL_REFERENCE=reference.json \\
        pytest tests/unit/kinematics/test_reference_environment.py -k record

and commit the artifact the job uploads as
``tests/data/numerical_reference/rigid_chain_fit.json``.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    KinematicModel,
    apply_tangent,
    fit_state,
    tangent_size,
    tangent_slices,
)

REFERENCE_FILE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "numerical_reference"
    / "rigid_chain_fit.json"
)
RECORD_VARIABLE = "MCK_RECORD_NUMERICAL_REFERENCE"
REFERENCE_VARIABLE = "MCK_REFERENCE_ENVIRONMENT"
#: Å. About 170 times the largest change of a fitted position under a 1e-13 A
#: jitter of the target (5.8e-11 A), and 2e6 times smaller than the 0.02 A
#: perturbation the second case fits, so a real change of the fit is far above it.
REFERENCE_TOLERANCE_A = 1e-8
#: The parts of the environment record that decide whether the reference applies.
REFERENCE_KEYS = ("system", "machine", "python_minor", "numpy", "scipy", "ase", "blas")
#: Å. Zig-zag of four atoms with one rotatable bond; a hinge value of 0.6 rad.
ZIGZAG_A = np.array([[0, 0, 0], [1.2, 0.8, 0], [2.4, 0, 0], [3.6, 0.8, 0]], dtype=float)
HINGE_VALUE = 0.6
#: Å. Standard deviation of the seeded displacement that makes case two
#: non-representable, and its seed.
NOISE_SIGMA_A = 0.02
NOISE_SEED = 7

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


def _fit(target_positions, model):
    result = fit_state(model, Atoms("C4", positions=target_positions))
    return {
        "status": result.status.value,
        "residual_max_A": float(result.residuals.max_atom_A),
        "positions_A": model.forward(result.state).tolist(),
    }


def _all_cases():
    model = KinematicModel.from_structure(Atoms("C4", positions=ZIGZAG_A))
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)[f"joint:{model.joints[0].joint_id}"]] = HINGE_VALUE
    exact = model.forward(apply_tangent(model, model.reference_state(), step))
    noise = np.random.default_rng(NOISE_SEED).normal(size=exact.shape) * NOISE_SIGMA_A
    return {
        "representable_hinge": _fit(exact, model),
        "hinge_with_seeded_displacement": _fit(exact + noise, model),
    }


def _differences(actual, expected):
    """What differs between two recorded cases, in words; empty when they agree.

    Shape and finiteness are checked before the numeric tolerance. A NaN or
    Inf difference compares false under ``>``, so skipping that check would
    accept a broken reference.
    """
    found = []
    if actual["status"] != expected["status"]:
        found.append(f"status {actual['status']} != {expected['status']}")
    for key in ("residual_max_A", "positions_A"):
        left = np.asarray(actual[key], dtype=float)
        right = np.asarray(expected[key], dtype=float)
        if left.shape != right.shape:
            found.append(f"{key} shape {left.shape} != {right.shape}")
            continue
        if not (np.isfinite(left).all() and np.isfinite(right).all()):
            found.append(f"{key} is not finite")
            continue
        change = 0.0 if left.size == 0 else float(np.max(np.abs(left - right)))
        if change > REFERENCE_TOLERANCE_A:
            found.append(f"{key} moved by {change:.3e} A")
    return found


def test_the_comparison_notices_a_moved_value():
    """The comparison itself must fail for a change far above the tolerance."""
    recorded = _all_cases()["hinge_with_seeded_displacement"]
    assert _differences(recorded, recorded) == []
    moved = json.loads(json.dumps(recorded))
    moved["positions_A"][3][1] += 1e-6
    assert _differences(moved, recorded) == ["positions_A moved by 1.000e-06 A"]
    changed = {**recorded, "status": "representable"}
    assert _differences(changed, recorded)


def test_the_comparison_rejects_nonfinite_values_and_shape_mismatch():
    """NaN, Inf and a shape mismatch are differences, not silent agreements."""
    recorded = {
        "status": "ok",
        "residual_max_A": 1.0e-12,
        "positions_A": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    }
    assert _differences(recorded, recorded) == []

    nan_positions = {
        **recorded,
        "positions_A": [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0]],
    }
    assert _differences(nan_positions, recorded) == ["positions_A is not finite"]
    assert _differences(recorded, nan_positions) == ["positions_A is not finite"]
    assert _differences(nan_positions, nan_positions) == ["positions_A is not finite"]

    infinite = {**recorded, "residual_max_A": float("inf")}
    assert _differences(infinite, recorded) == ["residual_max_A is not finite"]
    assert _differences(
        {**recorded, "residual_max_A": float("-inf")}, recorded
    ) == ["residual_max_A is not finite"]

    short = {**recorded, "positions_A": [[0.0, 0.0, 0.0]]}
    assert _differences(short, recorded) == ["positions_A shape (1, 3) != (2, 3)"]
    wide = {**recorded, "residual_max_A": [1.0e-12, 0.0]}
    assert _differences(wide, recorded) == ["residual_max_A shape (2,) != ()"]


@pytest.mark.skipif(
    not os.environ.get(RECORD_VARIABLE), reason=f"set {RECORD_VARIABLE} to record"
)
def test_record_reference(numerical_environment_record):
    payload = {
        "purpose": "change detector for well-posed rigid-chain fits",
        "environment": _identity(numerical_environment_record),
        "tolerance_A": REFERENCE_TOLERANCE_A,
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

    def test_the_recorded_tolerance_is_the_one_in_force(self, reference):
        assert reference["tolerance_A"] == REFERENCE_TOLERANCE_A

    @pytest.mark.parametrize(
        "case", ["representable_hinge", "hinge_with_seeded_displacement"]
    )
    def test_recorded_result_is_reproduced(self, reference, case):
        assert _differences(_all_cases()[case], reference["cases"][case]) == []
