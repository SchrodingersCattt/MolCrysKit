"""The numerical environment record is complete, serialisable and reaches the report.

A numerical failure that cannot be compared with another run is of little use
(docs/numerical-testing.md, section 6). The record is produced by
``tests/conftest.py`` and printed in the pytest header; setting
``MCK_NUMERICAL_ENV_JSON`` also writes it as JSON, which CI uploads.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_KEYS = {
    "platform",
    "machine",
    "python",
    "libraries",
    "blas",
    "threads",
    "cpu_count",
    "usable_cpus",
    "cpu",
}


def test_record_names_platform_libraries_blas_threads_and_cpus(
    numerical_environment_record,
):
    record = numerical_environment_record
    assert set(record) == EXPECTED_KEYS
    assert record["libraries"]["numpy"] == np.__version__
    assert record["python"] == sys.version.split()[0]
    assert set(record["blas"]) == {"build", "runtime"}
    assert {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"} <= set(
        record["threads"]
    )
    assert record["usable_cpus"] >= 1
    assert set(record["cpu"]) == {"model", "simd"}
    assert isinstance(record["cpu"]["simd"], list)
    assert json.loads(json.dumps(record)) == record  # plain JSON types only


def test_header_and_json_file_are_written_by_a_pytest_run(tmp_path):
    target = tmp_path / "environment.json"
    environment = {**os.environ, "MCK_NUMERICAL_ENV_JSON": str(target)}
    environment.pop("PYTEST_ADDOPTS", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-p",
            "no:cacheprovider",
            "tests/unit/constants",
        ],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "numerical environment:" in completed.stdout
    assert "numerical libraries:" in completed.stdout
    assert "numerical blas:" in completed.stdout
    assert "numerical cpu:" in completed.stdout
    written = json.loads(target.read_text(encoding="utf-8"))
    assert set(written) == EXPECTED_KEYS
    assert written["libraries"]["numpy"] == np.__version__
