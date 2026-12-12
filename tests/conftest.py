"""
Shared pytest configuration and fixtures for MolCrysKit tests.
"""

import json
import os
import platform
import sys

import pytest
import numpy as np
from ase import Atoms

from molcrys_kit.structures.molecule import CrystalMolecule
from molcrys_kit.structures.crystal import MolecularCrystal


# ----- Numerical environment record -----
#
# A numerical test result is only comparable between runs if the library
# versions, the BLAS/LAPACK backend, the thread configuration and the platform
# are known. The record is printed in the pytest header of every run and, when
# MCK_NUMERICAL_ENV_JSON names a file, written there as JSON (CI uploads it).
# See docs/numerical-testing.md.

ENVIRONMENT_JSON_VARIABLE = "MCK_NUMERICAL_ENV_JSON"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
RECORDED_LIBRARIES = ("numpy", "scipy", "ase", "networkx", "spglib", "sympy")


def _library_version(name):
    try:
        module = __import__(name)
    except ImportError:
        return None
    return getattr(module, "__version__", "unknown")


def _blas_backends():
    """BLAS and LAPACK numpy was built against, and the loaded runtime libraries."""
    record = {"build": {}, "runtime": []}
    try:
        build = np.show_config(mode="dicts")["Build Dependencies"]
        for key in ("blas", "lapack"):
            entry = build.get(key, {})
            record["build"][key] = {
                field: entry.get(field) for field in ("name", "version", "found")
            }
    except Exception:  # numpy < 1.25 has no dict form; the record stays partial
        record["build"] = None
    try:
        from threadpoolctl import threadpool_info

        record["runtime"] = [
            {
                field: library.get(field)
                for field in (
                    "internal_api",
                    "version",
                    "num_threads",
                    "threading_layer",
                )
            }
            for library in threadpool_info()
        ]
    except ImportError:
        record["runtime"] = None  # threadpoolctl is optional
    return record


#: Instruction-set levels worth naming in a one-line header, strongest first.
SIMD_HEADLINE = ("AVX512F", "AVX2", "ASIMD", "NEON", "SSE41")


def _cpu():
    """CPU model and the SIMD features numpy enabled on it.

    Hosted runners of one image are not one machine: a different instruction set
    changes round-off, and a non-unique numerical result can land on another
    valid answer (docs/numerical-testing.md, section 6).
    """
    model = platform.processor() or None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:  # no /proc: Windows and macOS keep platform.processor()
        pass
    features = {}
    for module in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            features = __import__(module, fromlist=["__cpu_features__"]).__cpu_features__
            break
        except (ImportError, AttributeError):
            continue
    return {
        "model": model,
        "simd": sorted(name for name, enabled in features.items() if enabled),
    }


def numerical_environment():
    """Platform, library versions, BLAS backend, thread configuration and CPU."""
    try:
        usable_cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on Windows or macOS
        usable_cpus = os.cpu_count()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "libraries": {name: _library_version(name) for name in RECORDED_LIBRARIES},
        "blas": _blas_backends(),
        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "cpu_count": os.cpu_count(),
        "usable_cpus": usable_cpus,
        "cpu": _cpu(),
    }


def pytest_report_header(config):
    record = numerical_environment()
    build = (record["blas"]["build"] or {}).get("blas") or {}
    libraries = ", ".join(
        f"{name} {version}"
        for name, version in record["libraries"].items()
        if version is not None
    )
    threads = ", ".join(
        f"{name}={value}" for name, value in record["threads"].items() if value
    )
    simd = next((name for name in SIMD_HEADLINE if name in record["cpu"]["simd"]), "none")
    return [
        f"numerical environment: {record['platform']} ({record['machine']}), "
        f"python {record['python']}",
        f"numerical libraries: {libraries}",
        f"numerical blas: {build.get('name')} {build.get('version')}; "
        f"cpus {record['usable_cpus']}/{record['cpu_count']}; "
        f"threads: {threads or 'unset'}",
        f"numerical cpu: {record['cpu']['model']} ({simd})",
    ]


def pytest_sessionstart(session):
    path = os.environ.get(ENVIRONMENT_JSON_VARIABLE)
    if path and not hasattr(session.config, "workerinput"):  # not an xdist worker
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(numerical_environment(), handle, indent=2, sort_keys=True)


@pytest.fixture(scope="session")
def numerical_environment_record():
    """The environment record of this run, for tests that need to report it."""
    return numerical_environment()


#: Seconds added by each call of the fake clock below: far above float resolution
#: of ``time.monotonic()`` at any realistic uptime, far below any budget in a test.
FAKE_CLOCK_TICK_SECONDS = 1e-6


@pytest.fixture
def strictly_increasing_monotonic(monkeypatch):
    """Make ``time.monotonic`` advance on every call, on every platform.

    ``time.monotonic`` has a resolution of 15.6 ms on Windows up to Python 3.12
    (``GetTickCount64``). A deadline of ``start + 0`` is then not yet passed
    when it is checked with ``now > deadline`` a few microseconds later, so a
    test of a zero wall-clock budget sees the budget exhausted at one place or
    at another depending on where the clock tick falls. With this fixture each
    call returns a later time than the previous one, so a zero budget is
    exhausted at the first check, deterministically. The fake clock still
    follows real time, so durations stay meaningful.
    """
    import itertools
    import time

    real = time.monotonic
    ticks = itertools.count(1)
    monkeypatch.setattr(
        time, "monotonic", lambda: real() + next(ticks) * FAKE_CLOCK_TICK_SECONDS
    )


# ----- Paths -----
@pytest.fixture(scope="session")
def tests_dir():
    """Root of tests directory."""
    return os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="session")
def data_dir(tests_dir):
    """Path to tests/data."""
    return os.path.join(tests_dir, "data")


@pytest.fixture(scope="session")
def test_cif_path(data_dir):
    """Path to test CIF with full coordinates."""
    return os.path.join(data_dir, "test_full_coords.cif")


# ----- Lattices -----
@pytest.fixture
def cubic_lattice_10():
    """10 Å cubic lattice."""
    return np.eye(3) * 10.0


@pytest.fixture
def cubic_lattice_5():
    """5 Å cubic lattice."""
    return np.eye(3) * 5.0


# ----- Molecules (ASE Atoms) -----
@pytest.fixture
def water_atoms():
    """Single water molecule as ASE Atoms."""
    return Atoms(
        symbols=["O", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
    )


@pytest.fixture
def ch2_atoms():
    """CH2 fragment (C with 2 H)."""
    return Atoms(
        symbols=["C", "H", "H"],
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    )


@pytest.fixture
def co_molecule():
    """CO molecule."""
    return Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])


@pytest.fixture
def n2_molecule():
    """N2 molecule."""
    return Atoms("NN", positions=[[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])


# ----- Crystals -----
@pytest.fixture
def simple_crystal(cubic_lattice_10, co_molecule, n2_molecule):
    """Crystal with 2 CO and 4 N2 (for stoichiometry/defects tests)."""
    molecules = [
        CrystalMolecule(co_molecule),
        CrystalMolecule(Atoms("CO", positions=[[2.0, 0.0, 0.0], [3.2, 0.0, 0.0]])),
        CrystalMolecule(Atoms("NN", positions=[[0.0, 2.0, 0.0], [1.1, 2.0, 0.0]])),
        CrystalMolecule(Atoms("NN", positions=[[2.0, 2.0, 0.0], [3.1, 2.0, 0.0]])),
        CrystalMolecule(Atoms("NN", positions=[[0.0, 4.0, 0.0], [1.1, 4.0, 0.0]])),
        CrystalMolecule(Atoms("NN", positions=[[2.0, 4.0, 0.0], [3.1, 4.0, 0.0]])),
    ]
    return MolecularCrystal(cubic_lattice_10, molecules)


@pytest.fixture
def empty_crystal(cubic_lattice_10):
    """Crystal with no molecules."""
    return MolecularCrystal(cubic_lattice_10, [])


@pytest.fixture
def crystal_single_water(cubic_lattice_10, water_atoms):
    """Crystal with one water molecule."""
    return MolecularCrystal(cubic_lattice_10, [CrystalMolecule(water_atoms)])
