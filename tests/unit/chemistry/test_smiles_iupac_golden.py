"""Acceptance tests for the fixed SMILES-to-IUPAC golden cases.

The expected names are frozen reference strings. The name-equality test has
no wall-clock limit. The ``performance``-marked test starts its timer
immediately before each strict conversion and gives every individual case its
``max_seconds`` budget (one second).
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import pytest

from molcrys_kit import smiles_to_iupac


_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "chemistry_golden"
    / "smiles_iupac_golden_10.json"
)
_CASES: list[dict[str, Any]] = json.loads(_FIXTURE.read_text(encoding="utf-8"))["cases"]


def _convert(case: dict[str, Any]):
    result = None
    error: Exception | None = None
    try:
        result = smiles_to_iupac(case["smiles"], strict=True)
    except Exception as exc:  # Report the refusal with the case id below.
        error = exc
    return result, error


def _assert_reference_name(case: dict[str, Any], result, error) -> None:
    assert error is None, f"{case['id']}: strict conversion raised {error!r}"
    assert result is not None
    assert result.name == case["expected_iupac"]


# Defined first so that, in a full run, each timed call sees the same cold
# state the original single timed test did.
@pytest.mark.performance
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["id"])
def test_smiles_to_reference_iupac_within_case_budget(case: dict[str, Any]) -> None:
    start = perf_counter()
    result, error = _convert(case)  # Keep the independent timing gate active.
    elapsed = perf_counter() - start

    assert elapsed <= case["max_seconds"], (
        f"{case['id']}: {elapsed:.6f}s exceeds {case['max_seconds']:.3f}s"
    )
    _assert_reference_name(case, result, error)


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case["id"])
def test_smiles_to_reference_iupac(case: dict[str, Any]) -> None:
    result, error = _convert(case)
    _assert_reference_name(case, result, error)
