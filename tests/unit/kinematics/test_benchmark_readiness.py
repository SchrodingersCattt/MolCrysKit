"""Small end-to-end structures exercise the geometric benchmark interface."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write
from scipy.linalg import expm

from molcrys_kit.analysis import IntervalSampling, validate_kinematic_path
from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.kinematics import (
    CellPolicy,
    ContactPolicy,
    DecompositionPolicy,
    KinematicModel,
    SolverBudget,
    TrajectoryObjective,
    current_lattice,
    fit_state,
)
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import (
    interpolate_kinematic,
    optimize_kinematic_path,
)
from molcrys_kit.structures.crystal import MolecularCrystal

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def water_crystal():
    """Two complete water molecules in a non-orthogonal, right-handed cell."""
    water = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.9295, 0.0]])
    return MolecularCrystal(
        [[14.0, 0.0, 0.0], [2.0, 13.0, 0.0], [1.0, 1.5, 12.0]],
        [
            Atoms("OH2", positions=water + [2.0, 2.0, 2.0]),
            Atoms("OH2", positions=water + [8.0, 8.0, 6.0]),
        ],
        pbc=(True, True, True),
    )


def test_experimental_molecule_with_independent_small_endpoint_deformation(
    data_dir,
):
    """A real molecular geometry with a deliberately synthetic target change."""
    crystal = read_mol_crystal(Path(data_dir) / "cif" / "Acetaminophen_HXACAN.cif")
    initial = crystal.molecules[0].copy()
    initial.set_pbc(False)
    final = initial.copy()
    oxygen = initial.get_chemical_symbols().index("O")
    neighbor = next(iter(initial.get_graph().neighbors(oxygen)))
    final.positions[oxygen] += [0.06, -0.02, 0.01]
    assert (
        abs(
            initial.get_distance(oxygen, neighbor)
            - final.get_distance(oxygen, neighbor)
        )
        > 1e-3
    )

    decomposition = DecompositionPolicy(rotatable_policy="none")
    rigid = KinematicModel.from_structure(initial, decomposition=decomposition)
    assert not fit_state(rigid, final).accepted
    model = KinematicModel.from_structure_pair(
        initial, final, decomposition=decomposition
    )
    assert model.modes
    first, last = fit_state(model, initial), fit_state(model, final)
    assert first.accepted and last.accepted
    path = interpolate_kinematic(model, first.state, last.state, n_images=3)
    report = validate_kinematic_path(path)
    assert report.accepted, report.summary()
    images = path_to_ase_images(path)
    np.testing.assert_allclose(images[0].positions, initial.positions, atol=1e-6)
    np.testing.assert_allclose(images[-1].positions, final.positions, atol=1e-6)


def test_flexible_isolated_molecule_endpoints_path_validation_and_export(tmp_path):
    points = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.1, 1.3, 0.0], [3.2, 1.8, 1.0]]
    )
    model = KinematicModel.from_structure(Atoms("C4", positions=points))
    assert model.layout.joints
    first = model.reference_state()
    values = first.as_array()
    joint = model.layout.joints[0]
    values[model.layout.slice_for(f"joint:{joint.joint_id}")] += 0.35
    last = model.state_from_array(values)
    seed = interpolate_kinematic(model, first, last, n_images=2)
    endpoints = path_to_ase_images(seed)
    fits = [fit_state(model, endpoint) for endpoint in endpoints]
    assert all(fit.accepted for fit in fits)
    path = interpolate_kinematic(model, fits[0].state, fits[1].state, n_images=5)
    report = validate_kinematic_path(path)
    assert report.accepted, report.summary()
    images = path_to_ase_images(path)
    np.testing.assert_allclose(images[0].positions, endpoints[0].positions, atol=1e-6)
    np.testing.assert_allclose(images[-1].positions, endpoints[-1].positions, atol=1e-6)
    assert np.linalg.norm(images[2].positions - images[0].positions) > 1e-3
    outfile = tmp_path / "isolated.extxyz"
    write(outfile, images, format="extxyz")
    exported = read(outfile, index=":", format="extxyz")
    assert len(exported) == 5
    assert tuple(exported[-1].arrays[KEY_ATOM_ID]) == model.atom_ids
    np.testing.assert_allclose(
        exported[-1].positions, endpoints[-1].positions, atol=1e-6
    )


@pytest.mark.parametrize("variable_cell", [False, True])
def test_skew_crystal_fit_validate_and_export_with_rigid_molecules(
    tmp_path, variable_cell
):
    crystal = water_crystal()
    kwargs = {"decomposition": DecompositionPolicy(rotatable_policy="none")}
    if variable_cell:
        kwargs["cell"] = CellPolicy(max_strain=0.2)
    model = KinematicModel.from_structure(crystal, **kwargs)
    first = model.reference_state()
    values = first.as_array()
    root = model.layout.roots[0].body_id
    block = model.layout.slice_for(f"root:{root}")
    values[block.start + 4] += 0.02
    s = np.array([[0.02, 0.005, -0.003], [0.005, -0.01, 0.002], [-0.003, 0.002, 0.015]])
    if variable_cell:
        values[model.layout.slice_for("cell")] = [
            0.02,
            -0.01,
            0.015,
            0.01,
            -0.006,
            0.004,
        ]
    last = model.state_from_array(values)
    reference_cell = np.asarray(crystal.lattice)
    expected_cell = reference_cell @ expm(s) if variable_cell else reference_cell
    np.testing.assert_allclose(current_lattice(model, last), expected_cell, atol=1e-12)
    seed = interpolate_kinematic(model, first, last, n_images=2)
    endpoints = crystal_frames_from_path(seed)
    model = KinematicModel.from_structure_pair(
        *endpoints, mapping={atom: atom for atom in model.atom_ids}, **kwargs
    )
    fits = [fit_state(model, endpoint) for endpoint in endpoints]
    assert all(fit.accepted for fit in fits)
    path = interpolate_kinematic(model, fits[0].state, fits[1].state, n_images=21)
    report = validate_kinematic_path(path)
    assert report.accepted, report.summary()
    if not variable_cell:
        policy = ContactPolicy(default_min_separation_A=1.5)
        optimized = optimize_kinematic_path(
            path,
            objective=TrajectoryObjective(contact_policy=policy),
            budget=SolverBudget(max_iterations=20),
        )
        assert optimized.converged, optimized.solver.message
        assert optimized.path.contact_policy == policy
        optimized_report = validate_kinematic_path(optimized.path)
        assert optimized_report.accepted, optimized_report.summary()
        path = optimized.path
    sampled = validate_kinematic_path(
        path, interval_sampling=IntervalSampling(0.03, 20)
    )
    assert sampled.accepted and sampled.certificate == "sampled", sampled.summary()
    intervals = sampled.provenance["interval_sampling"]
    assert intervals["coverage_complete"] and intervals["evaluations"] == 20
    images = path_to_ase_images(path)
    np.testing.assert_allclose(images[-1].cell, expected_cell, atol=1e-10)
    np.testing.assert_allclose(
        images[-1].positions, endpoints[-1].to_ase().positions, atol=1e-6
    )
    for image in images:
        assert tuple(image.arrays[KEY_ATOM_ID]) == model.atom_ids
        assert tuple(image.pbc) == (True, True, True)
        for offset in (0, 3):
            # A changing cell translates each rigid molecule; it must not shear it.
            for i, j in ((0, 1), (0, 2), (1, 2)):
                assert image.get_distance(offset + i, offset + j) == pytest.approx(
                    crystal.molecules[offset // 3].get_distance(i, j), abs=1e-8
                )
    outfile = tmp_path / "crystal.extxyz"
    write(outfile, images, format="extxyz")
    exported = read(outfile, index=":", format="extxyz")
    assert len(exported) == 21
    assert all(tuple(image.arrays[KEY_ATOM_ID]) == model.atom_ids for image in exported)
    np.testing.assert_allclose(exported[-1].cell, expected_cell, atol=1e-8)
