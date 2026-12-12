"""A ratchet on two sources of avoidable CI noise in the tests (docs/numerical-testing.md).

* A test may not draw from an unseeded global random generator. Use
  ``np.random.default_rng(seed)``.
* A test file may not read the wall clock unless it carries
  ``pytest.mark.performance``: an elapsed-time limit is a performance test, not a
  correctness test.

Files that already did so when the rule was introduced are listed below. The list
may only shrink: a listed file that no longer matches fails the test, so a fix has
to remove its entry, and a new file cannot be added to it without a review of this
module.
"""

import ast
from pathlib import Path

import pytest

TESTS_ROOT = Path(__file__).resolve().parents[1]

GLOBAL_DRAWS = {
    "rand",
    "randn",
    "random",
    "random_sample",
    "randint",
    "normal",
    "uniform",
    "choice",
    "shuffle",
    "permutation",
}
STDLIB_DRAWS = {"random", "randint", "choice", "shuffle", "sample", "uniform", "gauss", "randrange"}
CLOCK_CALLS = {"perf_counter", "time", "monotonic", "process_time"}

#: Files that draw from a global generator without seeding it in the file.
UNSEEDED_RANDOM_ALLOWED = frozenset()
#: Files that read the wall clock without being marked ``performance``.
WALL_CLOCK_ALLOWED = frozenset()


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _findings(path):
    """``(draws_unseeded, reads_clock)`` for one test file."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [_dotted(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    # ``from time import perf_counter`` makes a bare ``perf_counter()`` a clock read too.
    calls += [
        f"time.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "time"
        for alias in node.names
        if alias.name in CLOCK_CALLS and alias.name in calls
    ]
    numpy_seeded = any(name in {"np.random.seed", "numpy.random.seed"} for name in calls)
    stdlib_seeded = "random.seed" in calls
    draws = any(
        (
            name.rsplit(".", 1)[0] in {"np.random", "numpy.random"}
            and name.rsplit(".", 1)[-1] in GLOBAL_DRAWS
            and not numpy_seeded
        )
        or (
            name.startswith("random.")
            and name.count(".") == 1
            and name.split(".")[1] in STDLIB_DRAWS
            and not stdlib_seeded
        )
        for name in calls
    )
    clock = any(
        name.startswith("time.") and name.split(".")[-1] in CLOCK_CALLS for name in calls
    ) and "pytest.mark.performance" not in source
    return draws, clock


def _scan():
    unseeded, clocked = set(), set()
    for path in sorted(TESTS_ROOT.rglob("test_*.py")):
        if path.resolve() == Path(__file__).resolve():
            continue
        draws, clock = _findings(path)
        relative = path.relative_to(TESTS_ROOT).as_posix()
        if draws:
            unseeded.add(relative)
        if clock:
            clocked.add(relative)
    return unseeded, clocked


@pytest.fixture(scope="module")
def scan():
    return _scan()


def test_no_new_test_draws_from_an_unseeded_global_generator(scan):
    unseeded, _ = scan
    new = sorted(unseeded - UNSEEDED_RANDOM_ALLOWED)
    assert not new, (
        "These tests draw from a global random generator that the file never seeds; "
        f"use np.random.default_rng(seed): {new}"
    )
    stale = sorted(UNSEEDED_RANDOM_ALLOWED - unseeded)
    assert not stale, f"Fixed already, remove from UNSEEDED_RANDOM_ALLOWED: {stale}"


def test_no_new_test_reads_the_wall_clock_outside_a_performance_test(scan):
    _, clocked = scan
    new = sorted(clocked - WALL_CLOCK_ALLOWED)
    assert not new, (
        "These tests read the wall clock but are not marked performance; assert a "
        f"deterministic work budget, or mark the timing test: {new}"
    )
    stale = sorted(WALL_CLOCK_ALLOWED - clocked)
    assert not stale, f"Fixed already, remove from WALL_CLOCK_ALLOWED: {stale}"


def test_the_scanner_recognises_what_it_is_meant_to_forbid(tmp_path):
    unseeded = tmp_path / "test_unseeded.py"
    unseeded.write_text("import numpy as np\n\ndef test_x():\n    np.random.randn(3)\n")
    seeded = tmp_path / "test_seeded.py"
    seeded.write_text(
        "import numpy as np\n\ndef test_x():\n    np.random.seed(1)\n    np.random.randn(3)\n"
    )
    rng = tmp_path / "test_rng.py"
    rng.write_text("import numpy as np\n\ndef test_x():\n    np.random.default_rng(1).normal(size=3)\n")
    stdlib = tmp_path / "test_stdlib.py"
    stdlib.write_text("import random\n\ndef test_x():\n    random.randint(0, 3)\n")
    clock = tmp_path / "test_clock.py"
    clock.write_text("import time\n\ndef test_x():\n    t = time.perf_counter()\n")
    bare = tmp_path / "test_bare.py"
    bare.write_text("from time import perf_counter\n\ndef test_x():\n    perf_counter()\n")
    marked = tmp_path / "test_marked.py"
    marked.write_text(
        "import time\nimport pytest\n\n@pytest.mark.performance\ndef test_x():\n    time.perf_counter()\n"
    )
    assert _findings(unseeded) == (True, False)
    assert _findings(seeded) == (False, False)
    assert _findings(rng) == (False, False)
    assert _findings(stdlib) == (True, False)
    assert _findings(clock) == (False, True)
    assert _findings(bare) == (False, True)
    assert _findings(marked) == (False, False)
