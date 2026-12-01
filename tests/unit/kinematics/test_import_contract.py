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


def test_lightweight_model_fk_and_jvp_without_desktop_packages():
    """Build and evaluate a real hinged model while optional imports are blocked."""
    result = _run_snippet(
        """\
        import importlib.abc
        import sys
        import networkx as nx
        import numpy as np

        class BlockDesktop(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {
                    'ase', 'scipy', 'pymatgen', 'spglib', 'defusedxml'
                }:
                    raise ModuleNotFoundError(fullname, name=fullname)

        sys.meta_path.insert(0, BlockDesktop())

        class MinimalMolecule:
            pbc = (False, False, False)
            info = {}
            arrays = {}
            def __init__(self):
                self.positions = np.array([
                    [0., 0., 0.], [1.5, 0., 0.],
                    [2.1, 1.3, 0.], [3.2, 1.8, 1.],
                ])
            def __len__(self):
                return len(self.positions)
            def get_positions(self):
                return self.positions.copy()
            def get_chemical_symbols(self):
                return ['C'] * len(self.positions)
            def get_graph(self):
                return nx.path_graph(len(self.positions))

        from molcrys_kit.kinematics import (
            CellPolicy, DecompositionPolicy, KinematicModel, apply_tangent,
            current_lattice, tangent_size, tangent_slices,
        )
        from molcrys_kit.compat.atoms import Atoms as CoreAtoms
        from molcrys_kit.structures.crystal import MolecularCrystal
        from molcrys_kit.structures.molecule import CrystalMolecule
        explicit_graph = MinimalMolecule()
        inferred_graph = CoreAtoms(['C'] * 4, positions=explicit_graph.positions)
        public_molecule = CrystalMolecule(inferred_graph)
        for molecule in (explicit_graph, inferred_graph, public_molecule):
            model = KinematicModel.from_structure(
                molecule, decomposition=DecompositionPolicy(rotatable_policy='all_bridges')
            )
            assert model.layout.joints
            state = model.reference_state()
            np.testing.assert_allclose(model.forward(state), molecule.positions, atol=1e-12)
            direction = np.linspace(-0.3, 0.4, tangent_size(model))
            analytic = model.jvp(state, direction)
            h = 1e-6
            numeric = (
                model.forward(apply_tangent(model, state, h * direction))
                - model.forward(apply_tangent(model, state, -h * direction))
            ) / (2 * h)
            np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)
        crystal = MolecularCrystal(np.eye(3) * 18, [inferred_graph])
        model = KinematicModel.from_structure(
            crystal, decomposition=DecompositionPolicy(rotatable_policy='none')
        )
        state = model.reference_state()
        np.testing.assert_allclose(model.forward(state), crystal.molecules[0].positions, atol=1e-12)
        assert np.isfinite(model.jvp(state, np.ones(tangent_size(model)))).all()
        variable = KinematicModel.from_structure(
            crystal, decomposition=DecompositionPolicy(rotatable_policy='none'),
            cell=CellPolicy(max_strain=0.05),
        )
        state = variable.reference_state()
        np.testing.assert_allclose(variable.forward(state), model.forward(model.reference_state()))
        np.testing.assert_array_equal(current_lattice(variable, state), crystal.lattice)
        np.testing.assert_array_equal(variable.cell_chart.strain_from_lattice(crystal.lattice), np.zeros(6))
        strain_step = np.zeros(tangent_size(variable))
        strain_step[tangent_slices(variable)['cell'].start] = 1.0
        assert np.isfinite(variable.jvp(state, strain_step)).all()
        try:
            current_lattice(variable, apply_tangent(variable, state, 0.01 * strain_step))
        except ModuleNotFoundError as exc:
            assert exc.name.startswith('scipy')
        else:
            raise AssertionError('nonzero cell strain must require SciPy')
        assert not any(name.split('.')[0] in {
            'ase', 'scipy', 'pymatgen', 'spglib', 'defusedxml'
        } for name in sys.modules)
        """
    )
    assert result.returncode == 0, result.stderr
