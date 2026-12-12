"""Smoke test for the IDPP scaling probe (shape, work count, loose wall time).

This is not a performance regression gate: see ``benchmarks/idpp_scaling.py``.
The wall-clock check lives in the ``performance``-marked test; the unmarked
test bounds the deterministic work instead.
"""

import pytest

from benchmarks.idpp_scaling import time_idpp_grid


def _assert_probe_row(rows):
    assert len(rows) == 1
    row = rows[0]
    assert row["atom_count"] == 4
    assert row["frame_count"] == 3
    assert row["pair_count"] == 6
    assert row["interior_frames"] == 1
    return row


def test_idpp_scaling_probe_reports_atom_and_frame_counts(monkeypatch):
    """Count pair-distance kernel calls instead of timing them.

    Today the probe makes 5 calls of ``idpp._distances`` (two endpoints, the
    initial objective and the L-BFGS-B evaluations with ``max_iterations=5``),
    each over the 6 unique pairs. Ignoring the iteration cap, or evaluating
    ordered or repeated pairs, breaks the bound.
    """
    from molcrys_kit.operations import idpp

    work = {"calls": 0, "pair_rows": 0}
    original = idpp._distances

    def counted(positions, cell, pbc, first, second):
        work["calls"] += 1
        work["pair_rows"] += len(first)
        return original(positions, cell, pbc, first, second)

    monkeypatch.setattr(idpp, "_distances", counted)
    rows = time_idpp_grid(atom_counts=(4,), frame_counts=(3,))
    monkeypatch.undo()

    row = _assert_probe_row(rows)
    assert 3 <= work["calls"] <= 20, work
    assert work["pair_rows"] == row["pair_count"] * work["calls"], work


@pytest.mark.performance
def test_idpp_scaling_probe_stays_within_loose_wall_time():
    rows = time_idpp_grid(atom_counts=(4,), frame_counts=(3,))
    row = _assert_probe_row(rows)
    assert row["seconds"] < 30.0
