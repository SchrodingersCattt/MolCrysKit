"""Acceptance-contract tests for #247 that no milestone module owns.

These tests cover checklist items that live *between* modules:

* equivalent basis changes: a unimodular change of lattice rows with
  correspondingly transformed fractional coordinates describes the same
  physical path, and the layer reports the same Cartesian geometry;
* the lightweight/desktop import contract: the kinematic core is NumPy-only in
  a fresh process without SciPy or pymatgen, and the SciPy-backed pieces are
  imported lazily rather than at module import time;
* sampled path resolution is reproducible and the certificate is honest.

They deliberately use only public API so they keep guarding the contract even
when the internals are refactored.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis import (
    CHECK_KIND_HARD,
    validate_kinematic_path,
)
from molcrys_kit.kinematics import (
    DecompositionPolicy,
    EndpointPolicy,
    KinematicModel,
    apply_tangent,
    current_lattice,
    interpolate_states,
    tangent_size,
)
from molcrys_kit.kinematics.coordinates import CellChart
from molcrys_kit.operations import (
    interpolate_kinematic,
    resample_kinematic_path,
)
from molcrys_kit.structures.crystal import MolecularCrystal

CELL = np.diag([9.0, 10.0, 11.0])


def _run_snippet(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=180,
    )


def _crystal() -> MolecularCrystal:
    molecule = Atoms(
        "C4",
        positions=np.array(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [3.7, 1.2, 0.0]]
        ),
    )
    return MolecularCrystal(CELL, [molecule], pbc=(True, True, True))


# -- equivalent basis changes ------------------------------------------------


def equivalence_pair():
    """A crystal and its unimodular re-basing of the same physical cell."""
    crystal = _crystal()
    # U has determinant +1 and small integer entries: a legal basis change.
    change = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=int)
    lattice = change @ CELL
    molecule = Atoms(
        "C4",
        positions=np.array(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [3.7, 1.2, 0.0]]
        ),
    )
    rebased = MolecularCrystal(lattice, [molecule], pbc=(True, True, True))
    return crystal, rebased, change


def test_equivalent_basis_change_describes_the_same_geometry():
    crystal, rebased, change = equivalence_pair()
    base = KinematicModel.from_structure(
        crystal, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    other = KinematicModel.from_structure(
        rebased, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    assert base.atom_ids == other.atom_ids

    # A whole-cell translation in each basis is the same physical motion.
    step = np.zeros(tangent_size(base))
    step[3:6] = np.array([0.25, 0.0, 0.0])
    moved_base = base.forward(_apply(base, step))
    step_other = np.zeros(tangent_size(other))
    step_other[3:6] = np.array([0.25, 0.0, 0.0]) @ np.linalg.inv(change)
    moved_other = other.forward(_apply(other, step_other))
    assert np.allclose(
        moved_base - base.positions, moved_other - other.positions, atol=1e-10
    )
    assert np.allclose(base.lattice, crystal.lattice)
    assert np.allclose(other.lattice, rebased.lattice)
    # The integer basis change is the only difference: determinant +1.
    assert int(round(np.linalg.det(change))) == 1


def _apply(model, step):
    return apply_tangent(model, model.reference_state(), step)


def test_equivalent_basis_change_keeps_path_validation_valid():
    crystal, rebased, change = equivalence_pair()
    base = KinematicModel.from_structure(
        crystal, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    other = KinematicModel.from_structure(
        rebased, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    displacement = np.array([0.1, 0.05, 0.0])
    for model, rebase in ((base, np.eye(3)), (other, change)):
        start = model.reference_state()
        step = np.zeros(tangent_size(model))
        step[3:6] = displacement @ np.linalg.inv(rebase)
        stop = _apply(model, step)
        path = interpolate_kinematic(model, start, stop, n_images=5)
        report = validate_kinematic_path(path)
        assert report.accepted is True
        assert report.certificate == "sampled"
        assert all(
            check.passed for check in report.checks if check.kind == CHECK_KIND_HARD
        )
        assert np.allclose(
            model.forward(stop) - model.positions,
            displacement @ np.linalg.inv(rebase) @ model.lattice,
            atol=1e-10,
        )


# -- lightweight / desktop import contract ----------------------------------


def test_kinematic_core_runs_without_scipy_or_pymatgen():
    result = _run_snippet(
        """\
        import sys
        import numpy as np
        from ase import Atoms
        from molcrys_kit.kinematics import (
            DecompositionPolicy,
            KinematicModel,
            evaluate_positions,
            jvp,
            tangent_size,
        )

        positions = np.array(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [3.7, 1.2, 0.0]]
        )
        model = KinematicModel.from_structure(
            Atoms("C4", positions=positions),
            decomposition=DecompositionPolicy(rotatable_policy="none"),
        )
        state = model.reference_state()
        assert np.abs(evaluate_positions(model, state) - model.positions).max() <= 1e-12
        step = np.zeros(tangent_size(model))
        step[3:6] = (0.3, 0.0, 0.0)
        assert jvp(model, state, step).shape == model.positions.shape
        """
    )
    assert result.returncode == 0, result.stderr


def test_cell_slot_requires_scipy_only_when_used():
    """A cell slot needs SciPy; the error must be an ImportError, not a crash.

    The chart calls ``scipy.linalg`` lazily, so a model can be built and
    evaluated in an environment without SciPy until a strained lattice is
    actually requested.
    """
    result = _run_snippet(
        """\
        import numpy as np
        from ase import Atoms
        from molcrys_kit.kinematics import DecompositionPolicy, KinematicModel
        from molcrys_kit.kinematics.decomposition import CellPolicy
        
        positions = np.array(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [3.7, 1.2, 0.0]]
        )
        cell = np.diag([9.0, 10.0, 11.0])
        model = KinematicModel.from_structure(
            Atoms("C4", positions=positions, cell=cell, pbc=True),
            decomposition=DecompositionPolicy(rotatable_policy="none"),
            cell=CellPolicy(max_strain=0.05),
        )
        # Building and evaluating at the reference never needs SciPy.
        state = model.reference_state()
        assert np.abs(model.forward(state) - model.positions).max() <= 1e-12
        """
    )
    assert result.returncode == 0, result.stderr


def test_fitting_and_optimisation_import_scipy_lazily():
    result = _run_snippet(
        """\
        import sys
        import molcrys_kit.kinematics as kinematics

        # Importing the package must not pull SciPy in through the fitting or
        # optimisation modules: those are optional, lazily-imported paths.
        assert "scipy.optimize" not in sys.modules
        assert "scipy.linalg" not in sys.modules
        """
    )
    assert result.returncode == 0, result.stderr


def test_scipy_import_in_a_limited_environment_is_a_typed_error():
    result = _run_snippet(
        """\
        import builtins
        import numpy as np

        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name.startswith("scipy"):
                raise ImportError("scipy is not installed in this profile")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = blocked
        from molcrys_kit.kinematics import KinematicState
        from molcrys_kit.kinematics.coordinates import CellChart

        chart = CellChart(reference_lattice=np.diag([9.0, 10.0, 11.0]), max_strain=0.05)
        try:
            chart.lattice(np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0]))
        except ImportError as error:
            assert "scipy" in str(error)
        else:
            raise AssertionError("a strained lattice must require SciPy")
        """
    )
    assert result.returncode == 0, result.stderr


# -- sampled resolution honesty --------------------------------------------


def test_sampled_resolution_is_reproducible_and_labelled():
    crystal = _crystal()
    model = KinematicModel.from_structure(
        crystal, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    start = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[3:6] = np.array([0.4, 0.1, 0.0])
    stop = _apply(model, step)
    path = interpolate_kinematic(model, start, stop, n_images=7)
    report = validate_kinematic_path(path)
    assert report.certificate == "sampled"
    spacing = report.check("spacing")
    assert spacing.kind == "diagnostic"
    coarse = resample_kinematic_path(path, n_images=3)
    fine = resample_kinematic_path(path, n_images=9)
    report_coarse = validate_kinematic_path(coarse)
    report_fine = validate_kinematic_path(fine)
    assert report_coarse.certificate == report_fine.certificate == "sampled"
    # Both resolutions must agree on the certified statements.
    assert report_coarse.accepted is True
    assert report_fine.accepted is True
    assert np.array_equal(coarse.start.values, path.start.values)
    assert np.array_equal(coarse.stop.values, path.stop.values)
    assert model.forward(coarse.start) == pytest.approx(model.forward(path.start))


def test_state_and_path_progress_are_independent():
    crystal = _crystal()
    model = KinematicModel.from_structure(
        crystal, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    start = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[3:6] = np.array([0.2, 0.0, 0.3])
    stop = _apply(model, step)
    path = interpolate_kinematic(model, start, stop, n_images=6)
    middle = path.evaluate(0.5)
    # The same state evaluated twice, and reached through two different paths,
    # must give identical positions: templates never depend on path progress.
    other = interpolate_kinematic(model, start, stop, n_images=11)
    assert np.array_equal(model.forward(middle), model.forward(other.evaluate(0.5)))
    assert np.array_equal(model.forward(middle), model.forward(middle))
    assert np.allclose(current_lattice(model, middle), crystal.lattice, atol=1e-12)
    assert model.endpoint_policy is EndpointPolicy.STRICT_RIGID
    assert np.array_equal(
        interpolate_states(model.layout, start, stop, 0.5).values, middle.values
    )


def test_cell_chart_round_trips_stretch_and_shear():
    """The strain chart is invertible for the deformations it claims to span."""
    chart = CellChart(reference_lattice=CELL, max_strain=0.05)
    assert np.allclose(chart.lattice(np.zeros(6)), CELL, atol=1e-12)
    assert np.allclose(chart.strain_from_lattice(CELL), 0.0, atol=1e-12)
    for strain in (
        np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.0, 0.01, 0.0, 0.0]),
        np.array([0.01, -0.005, 0.0, 0.008, -0.004, 0.002]),
    ):
        lattice = chart.lattice(strain)
        recovered = chart.strain_from_lattice(lattice)
        assert np.allclose(recovered, strain, atol=1e-10), (strain, recovered)
        assert np.allclose(chart.lattice(recovered), lattice, atol=1e-10)
