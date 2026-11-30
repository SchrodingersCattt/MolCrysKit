"""Fresh-process import-order guard for the kinematic layer.

``molcrys_kit.kinematics`` must never import ``molcrys_kit.operations`` (that
direction would create the cycle documented in ``docs/kinematics.md``), and a
bare ``import molcrys_kit`` must stay free of the kinematic package.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap


def _run_snippet(code: str) -> subprocess.CompletedProcess:
    """Execute *code* in a completely fresh interpreter."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_importing_kinematics_does_not_import_operations():
    result = _run_snippet(
        """\
        import sys
        import molcrys_kit.kinematics

        offending = sorted(
            name
            for name in sys.modules
            if name == "molcrys_kit.operations"
            or name.startswith("molcrys_kit.operations.")
        )
        assert not offending, f"kinematics imported operations: {offending}"
        """
    )
    assert result.returncode == 0, result.stderr


def test_bare_package_import_does_not_import_kinematics():
    result = _run_snippet(
        """\
        import sys
        import molcrys_kit

        offending = sorted(
            name
            for name in sys.modules
            if name == "molcrys_kit.kinematics"
            or name.startswith("molcrys_kit.kinematics.")
        )
        assert not offending, f"bare import loaded kinematics: {offending}"
        """
    )
    assert result.returncode == 0, result.stderr


def test_kinematics_imports_and_evaluates_without_operations():
    result = _run_snippet(
        """\
        import sys
        import numpy as np
        from ase import Atoms

        from molcrys_kit.kinematics import (
            DecompositionPolicy,
            KinematicModel,
            evaluate_positions,
            tangent_size,
        )

        positions = np.array(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [3.7, 1.2, 0.0]]
        )
        model = KinematicModel.from_structure(Atoms("C4", positions=positions))
        state = model.reference_state()
        evaluated = evaluate_positions(model, state)
        assert np.abs(evaluated - model.positions).max() <= 1e-12
        assert tangent_size(model) > 0
        assert DecompositionPolicy().rotatable_policy == "single_bonds"

        offending = [
            name
            for name in sys.modules
            if name == "molcrys_kit.operations"
            or name.startswith("molcrys_kit.operations.")
        ]
        assert not offending, f"evaluation imported operations: {offending}"
        """
    )
    assert result.returncode == 0, result.stderr
