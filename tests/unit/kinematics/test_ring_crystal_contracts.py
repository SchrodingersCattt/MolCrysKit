"""Synthetic crystal, branch and stereochemistry regressions for ring models."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.kinematics import (
    constraint_residuals,
    finite_difference_positions,
    jvp,
    tangent_size,
    vjp,
)
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.kinematics.observables import GeometrySnapshot
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule


def ring_points(size=6):
    theta = np.arange(size) * 2 * np.pi / size
    radius = 1.5 / (2 * np.sin(np.pi / size))
    return np.column_stack(
        (
            radius * np.cos(theta),
            radius * np.sin(theta),
            0.15 * (-1.0) ** np.arange(size),
        )
    )


def synthetic_crystal(*, marked=False):
    path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "cif"
        / "synthetic_substituted_heterocycle.cif"
    )
    atoms = read(path)
    if marked:
        labels = np.array(["specified"] + [""] * 7)
        atoms.set_array("stereochemistry", labels)
    return MolecularCrystal(
        atoms.cell.array, [atoms], pbc=tuple(bool(v) for v in atoms.pbc)
    )


def test_cell_crossing_ring_keeps_lifted_atoms_identity_pbc_and_invariants():
    cell = np.diag([10.0, 12.0, 14.0])
    pbc = (True, False, True)
    unwrapped = ring_points() + [9.5, 5.0, 5.0]
    wrapped = unwrapped.copy()
    wrapped[:, 0] %= cell[0, 0]
    atoms = Atoms("C6", positions=wrapped, cell=cell, pbc=pbc)
    atom_ids = np.array([f"ring_{index}" for index in range(6)])
    atoms.set_array(KEY_ATOM_ID, atom_ids)
    spectator = Atoms("O", positions=[[5.0, 10.0, 10.0]], cell=cell, pbc=pbc)
    spectator.set_array(KEY_ATOM_ID, np.array(["spectator_O"]))
    crystal = MolecularCrystal(
        cell, [CrystalMolecule(atoms, check_pbc=True), spectator], pbc=pbc
    )
    ring = build_ring_model(crystal, RingPolicy(tuple(atom_ids)))
    model = ring.model
    reference = model.reference_state()
    assert tuple(model.atom_ids) == (*tuple(atom_ids), "spectator_O")
    assert model.pbc == pbc
    assert np.allclose(model.lattice, cell)
    assert np.ptp(model.view.positions[:6, 0]) < 4.0
    assert np.allclose(model.forward(reference), model.view.positions, atol=1e-12)
    assert len(model.invariants) == 6
    assert not any(
        report.violated()
        for report in constraint_residuals(model, reference, model.invariants)
    )
    moved_values = reference.as_array()
    moved_values[model.layout.slice_for(f"mode:{ring.mode_id}")][0] = 0.05
    moved_state = model.state_from_array(moved_values)
    moved = model.forward(moved_state)
    assert np.allclose(moved[-1], model.view.positions[-1], atol=1e-12)
    path = interpolate_kinematic(model, reference, reference, n_images=3)
    assert validate_kinematic_path(path).accepted
    for frame in path_to_ase_images(path):
        assert tuple(frame.arrays[KEY_ATOM_ID]) == model.atom_ids
        assert tuple(frame.pbc) == pbc
        assert np.allclose(frame.cell.array, cell)
    for frame in crystal_frames_from_path(path):
        assert tuple(frame.to_ase().arrays[KEY_ATOM_ID]) == model.atom_ids
        assert frame.pbc == pbc
        assert np.allclose(frame.lattice, cell)
    moved_path = interpolate_kinematic(model, reference, moved_state, n_images=2)
    moved_report = validate_kinematic_path(moved_path)
    assert not moved_report.accepted
    assert not moved_report.check("constraint_satisfaction").passed
    assert moved_report.check("identity_preservation").passed
    for state, frame in zip(moved_path.states, path_to_ase_images(moved_path)):
        assert np.allclose(frame.positions, model.forward(state), atol=1e-12)
        assert tuple(frame.pbc) == pbc
        assert np.allclose(frame.cell.array, cell)


def test_multiple_branches_keep_anchors_and_internal_rigidity_under_shape_motion():
    points = ring_points()
    branch = np.vstack((points[0] + [1.5, 0, 0], points[0] + [3.0, 0, 0.2]))
    single = points[3] + [-1.4, 0, 0]
    structure = Atoms("C8F", positions=np.vstack((points, branch, single)))
    ring = build_ring_model(structure, RingPolicy(range(6)))
    model = ring.model
    assert sorted(len(body.atom_ids) for body in model.bodies) == [1, 2, 6]
    assert len(model.joints) == 2
    reference = model.reference_state()
    values = reference.as_array()
    block = model.layout.slice_for(f"mode:{ring.mode_id}")
    values[block] = 0.05 * np.sin(np.arange(block.stop - block.start) + 1)
    for index, joint in enumerate(model.joints):
        values[model.layout.slice_for(f"joint:{joint.joint_id}")] = (0.6, -0.4)[index]
    state = model.state_from_array(values)
    initial, moved = model.forward(reference), model.forward(state)
    assert np.linalg.norm(moved - initial) > 0.02
    for joint in model.joints:
        pivot, anchor = (
            model.global_index(atom_id) for atom_id in joint.chemical_anchor
        )
        assert np.linalg.norm(moved[pivot] - moved[anchor]) == pytest.approx(
            np.linalg.norm(initial[pivot] - initial[anchor]), abs=1e-10
        )
    branch_body = next(body for body in model.bodies if len(body.atom_ids) == 2)
    first, second = branch_body.global_indices
    assert np.linalg.norm(moved[first] - moved[second]) == pytest.approx(
        np.linalg.norm(initial[first] - initial[second]), abs=1e-10
    )
    step = np.linspace(-0.25, 0.3, tangent_size(model))
    analytic = jvp(model, state, step)
    numeric = finite_difference_positions(model, state, step, step_size=1e-6)
    assert np.allclose(analytic, numeric, atol=3e-7, rtol=2e-6)
    weights = np.arange(initial.size, dtype=float).reshape(initial.shape)
    assert np.sum(weights * analytic) == pytest.approx(
        vjp(model, state, weights) @ step, abs=1e-8
    )
    path = interpolate_kinematic(model, reference, state, n_images=2)
    assert not validate_kinematic_path(path).check("constraint_satisfaction").passed


def test_explicit_stereocenter_rejects_a_real_inverted_state():
    crystal = synthetic_crystal(marked=True)
    ring = build_ring_model(crystal, RingPolicy(range(6)))
    model = ring.model
    reference = model.reference_state()
    stereo = next(item for item in model.invariants if item.name.startswith("stereo_"))
    assert not constraint_residuals(model, reference, (stereo,))[0].violated()
    initial_positions = model.forward(reference)
    local_values = reference.as_array()
    shape_block = model.layout.slice_for(f"mode:{ring.mode_id}")
    local_values[shape_block] = 0.03 * np.cos(
        np.arange(shape_block.stop - shape_block.start)
    )
    local_state = model.state_from_array(local_values)
    local_positions = model.forward(local_state)
    assert not constraint_residuals(model, local_state, (stereo,))[0].violated()
    vectors = []
    moved_vectors = []
    for joint in model.joints:
        pivot, anchor = (
            model.global_index(atom_id) for atom_id in joint.chemical_anchor
        )
        vectors.append(initial_positions[anchor] - initial_positions[pivot])
        moved_vectors.append(local_positions[anchor] - local_positions[pivot])
        assert np.linalg.norm(moved_vectors[-1]) == pytest.approx(
            np.linalg.norm(vectors[-1]), abs=1e-10
        )
    assert len(vectors) == 2
    assert np.dot(*moved_vectors) == pytest.approx(np.dot(*vectors), abs=1e-10)
    # A large synthetic displacement is deliberate: this is an invalid
    # stereochemical state used to exercise independent refusal, not a pathway.
    displacement = 0.95 * np.array(
        [
            [-0.15461242, 0.91726775, 0.27671554],
            [0.91222339, -1.01023800, 0.32310224],
            [-0.04536531, 1.00455393, -0.41554379],
            [-1.48529442, -0.46530063, 0.53002416],
            [-0.07091072, 0.07078966, -0.16792159],
            [0.84395950, -0.51707271, -0.54637656],
        ]
    )
    geometry = model.body(ring.body_id).geometry
    values = reference.as_array()
    values[model.layout.slice_for(f"mode:{ring.mode_id}")] = np.einsum(
        "kij,ij->k", geometry.basis, displacement
    )
    inverted = model.state_from_array(values)
    original_snapshot = GeometrySnapshot(
        model.atom_ids, model.forward(reference), model.lattice, model.pbc
    )
    inverted_snapshot = GeometrySnapshot(
        model.atom_ids, model.forward(inverted), model.lattice, model.pbc
    )
    original_volume = stereo.observable.value(original_snapshot)[0]
    inverted_volume = stereo.observable.value(inverted_snapshot)[0]
    assert original_volume * inverted_volume < 0
    assert constraint_residuals(model, inverted, (stereo,))[0].violated()
    path = interpolate_kinematic(model, reference, inverted, n_images=2)
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert not report.check("constraint_satisfaction").passed


def test_stereo_requests_reject_undercoordinated_and_planar_centers():
    points = ring_points()
    with pytest.raises(UnsupportedStructureError, match="three or four"):
        build_ring_model(
            Atoms("C6", positions=points), RingPolicy(range(6), stereo_centers=(0,))
        )
    flat = points.copy()
    flat[:, 2] = 0
    planar_substituent = flat[0] + [1.5, 0, 0]
    with pytest.raises(KinematicError, match="degenerate reference volume"):
        build_ring_model(
            Atoms("C7", positions=np.vstack((flat, planar_substituent))),
            RingPolicy(range(6), stereo_centers=(0,)),
        )
    with pytest.raises(KinematicError, match="preserve_stereochemistry"):
        build_ring_model(
            Atoms("C7", positions=np.vstack((flat, planar_substituent))),
            RingPolicy(range(6), stereo_centers=(0,), preserve_stereochemistry=False),
        )
