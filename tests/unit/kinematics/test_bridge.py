"""Adapters between kinematic paths and ASE or crystal frames (M5).

Every fixture is a small hand-built structure: one rigid molecule, one
torsion-jointed chain and a two-molecule periodic crystal in a cubic cell.
Adapters must preserve stable atom ids, element order, cell/pbc and the
molecule partition, and must invalidate coordinate-dependent payloads instead
of attaching stale endpoint chemistry to an intermediate frame.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.kinematics import (
    DecompositionPolicy,
    EndpointRepresentationError,
    KinematicError,
    KinematicModel,
    KinematicState,
    current_lattice,
)
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
    positions_for_state,
    states_from_crystal_frames,
)
from molcrys_kit.operations.kinematic_path import (
    interpolate_kinematic,
    path_from_states,
)
from molcrys_kit.structures.crystal import MolecularCrystal

CELL_A = 20.0
MOLECULE_SEPARATION_A = 8.0


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Return a planar zig-zag carbon chain with ``length`` bonds."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def rigid_model() -> KinematicModel:
    """One rigid body with a single Cartesian root translation."""
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag()),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def joint_model() -> KinematicModel:
    """Two bodies joined by one torsion joint."""
    return KinematicModel.from_structure(Atoms("C4", positions=zigzag()))


def periodic_model() -> KinematicModel:
    """Two molecules ``8 A`` apart in a periodically repeated 20 A cell."""
    molecule = zigzag()
    crystal = MolecularCrystal(
        np.diag([CELL_A, CELL_A, CELL_A]),
        [
            Atoms("C4", positions=molecule),
            Atoms(
                "C4", positions=molecule + np.array([MOLECULE_SEPARATION_A, 0.0, 0.0])
            ),
        ],
        pbc=(True, True, True),
    )
    return KinematicModel.from_structure(
        crystal,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def root_block(model: KinematicModel, index: int = 0) -> slice:
    body_id = model.layout.roots[index].body_id
    return model.layout.slice_for(f"root:{body_id}")


def joint_block(model: KinematicModel, index: int = 0) -> slice:
    joint_id = model.layout.joints[index].joint_id
    return model.layout.slice_for(f"joint:{joint_id}")


def state_with(model: KinematicModel, block: slice, value) -> KinematicState:
    values = model.reference_state().as_array()
    values[block] = value
    return model.state_from_array(values)


def translated_path(model: KinematicModel, *, fraction: float = 0.1, n_images: int = 5):
    """Translate one root by ``fraction`` of the first cell vector."""
    start = model.reference_state()
    block = root_block(model)
    values = start.as_array()
    translation = np.array(start.values[block.start + 4 : block.start + 7], dtype=float)
    values[block.start + 4 : block.start + 7] = translation + np.array(
        [fraction, 0.0, 0.0]
    )
    stop = model.state_from_array(values)
    return interpolate_kinematic(model, start, stop, n_images=n_images)


def joint_path(model: KinematicModel, *, angle: float = 0.4, n_images: int = 5):
    """Rotate one torsion joint from the reference state."""
    start = model.reference_state()
    stop = state_with(model, joint_block(model), angle)
    return interpolate_kinematic(model, start, stop, n_images=n_images)


def deformed_atoms(offset: float = 0.2) -> Atoms:
    """A molecule whose last atom moved out of the rigid template."""
    positions = zigzag()
    positions[3] += np.array([0.0, 0.0, offset])
    return Atoms("C4", positions=positions)


# ── ASE images: identity, cell, pbc and order ────────────────────────


def test_ase_images_preserve_atom_order_symbols_cell_and_pbc():
    model = periodic_model()
    path = translated_path(model)
    template = model.structure.to_ase()
    images = path_to_ase_images(path, template=template)
    for image in images:
        assert np.array_equal(image.numbers, template.numbers)
        assert image.get_chemical_symbols() == template.get_chemical_symbols()
        assert np.allclose(np.asarray(image.cell), np.asarray(template.cell))
        assert np.array_equal(np.asarray(image.pbc), np.asarray(template.pbc))
        assert tuple(image.arrays[KEY_ATOM_ID]) == model.atom_ids


def test_ase_images_reproduce_forward_kinematics_per_frame():
    model = periodic_model()
    path = translated_path(model)
    images = path_to_ase_images(path)
    for image, state in zip(images, path.states):
        assert np.allclose(image.get_positions(), model.forward(state), atol=1e-12)


def test_ase_images_drop_stale_fractional_and_image_arrays():
    model = periodic_model()
    path = translated_path(model)
    template = model.structure.to_ase()
    count = len(template)
    for key in ("frac_x", "frac_y", "frac_z"):
        template.set_array(key, np.full(count, 0.5))
    template.set_array("image_shift", np.ones((count, 3), dtype=int))
    images = path_to_ase_images(path, template=template)
    for image in images:
        for key in ("frac_x", "frac_y", "frac_z", "image_shift"):
            assert key not in image.arrays
        # A frame-static payload survives.
        assert np.array_equal(
            np.asarray(image.arrays["molecule_index"]),
            np.asarray(template.arrays["molecule_index"]),
        )


def test_ase_images_drop_calculator_results_and_bond_records():
    model = periodic_model()
    path = translated_path(model)
    template = model.structure.to_ase()
    template.calc = SinglePointCalculator(template, energy=-1.0)
    template.info["_molcrys_bond_records"] = [{"left": 0, "right": 1}]
    images = path_to_ase_images(path, template=template)
    for image in images:
        assert image.calc is None
        assert "_molcrys_bond_records" not in image.info


def test_ase_images_record_frame_provenance():
    model = joint_model()
    path = joint_path(model, n_images=3)
    for index, image in enumerate(path_to_ase_images(path)):
        assert image.info["kinematic_frame_index"] == index
        assert image.info["kinematic_lambda"] == pytest.approx(path.lambdas[index])
        assert image.info["kinematic_path_source"] == path.source
        assert image.info["kinematic_branch_policy"] == path.branch_policy
        assert image.info["kinematic_approximate"] is False


def test_ase_images_default_template_comes_from_the_crystal():
    model = periodic_model()
    path = translated_path(model, fraction=0.0)
    image = path_to_ase_images(path)[0]
    assert "molecule_index" in image.arrays
    assert tuple(image.arrays[KEY_ATOM_ID]) == model.atom_ids


def test_ase_images_align_template_rows_by_atom_id():
    crystal = MolecularCrystal(
        np.eye(3) * 15.0,
        [
            Atoms("C2", positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
            Atoms("C2", positions=[[5.0, 0.0, 0.0], [6.4, 0.0, 0.0]]),
        ],
    )
    crystal.molecules[0].info["atom_indices"] = [0, 2]
    crystal.molecules[1].info["atom_indices"] = [1, 3]
    model = KinematicModel.from_structure(
        crystal,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    reordered = crystal.to_ase()
    assert tuple(reordered.arrays[KEY_ATOM_ID]) != model.atom_ids
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    image = path_to_ase_images(path, template=reordered)[0]
    assert tuple(image.arrays[KEY_ATOM_ID]) == model.atom_ids
    assert np.allclose(image.get_positions(), model.positions, atol=1e-12)


def test_ase_images_template_atom_count_mismatch_raises():
    model = rigid_model()
    path = translated_path(model, fraction=0.0)
    with pytest.raises(KinematicError, match="template has"):
        path_to_ase_images(path, template=Atoms("C3", positions=zigzag(3)))


def test_ase_images_rejects_a_non_atoms_template():
    model = rigid_model()
    path = translated_path(model, fraction=0.0)
    with pytest.raises(KinematicError, match="ase.Atoms"):
        path_to_ase_images(path, template=object())


def test_ase_images_do_not_mutate_the_template():
    model = periodic_model()
    path = translated_path(model)
    template = model.structure.to_ase()
    before = template.get_positions().copy()
    template.calc = SinglePointCalculator(template, energy=1.0)
    path_to_ase_images(path, template=template)
    assert np.array_equal(template.get_positions(), before)
    assert template.calc is not None


# ── crystal frames ───────────────────────────────────────────────────


def test_crystal_frames_preserve_partition_ids_cell_and_pbc():
    model = periodic_model()
    path = translated_path(model)
    template = model.structure
    template.molecules[0].info["bond_records"] = [{"left": 0, "right": 1}]
    template.molecules[0].get_graph()
    frames = crystal_frames_from_path(path, template=template)
    assert len(frames) == path.n_frames
    for frame in frames:
        assert len(frame.molecules) == len(template.molecules)
        assert np.allclose(frame.lattice, template.lattice)
        assert tuple(frame.pbc) == tuple(template.pbc)
        for molecule, source in zip(frame.molecules, template.molecules):
            assert np.array_equal(
                np.asarray(molecule.arrays[KEY_ATOM_ID]),
                np.asarray(source.arrays[KEY_ATOM_ID]),
            )
        # Coordinate-derived bond payloads never describe an intermediate frame.
        assert "bond_records" not in frame.molecules[0].info
        assert frame.molecules[0]._graph is None
    assert "bond_records" in template.molecules[0].info
    assert template.molecules[0]._graph is not None


def test_crystal_frames_reproduce_forward_kinematics():
    model = periodic_model()
    path = translated_path(model)
    frames = crystal_frames_from_path(path)
    for frame, state in zip(frames, path.states):
        flat = frame.to_ase()
        expected = model.forward(state)
        for atom_id, position in zip(model.atom_ids, expected):
            index = int(np.where(flat.arrays[KEY_ATOM_ID] == atom_id)[0][0])
            assert np.allclose(flat.positions[index], position, atol=1e-10)


def test_crystal_frames_record_metadata_provenance():
    model = periodic_model()
    path = translated_path(model, n_images=3)
    for index, frame in enumerate(crystal_frames_from_path(path)):
        assert frame.metadata["kinematic_frame_index"] == index
        assert frame.metadata["kinematic_lambda"] == pytest.approx(path.lambdas[index])
        assert frame.metadata["kinematic_path_source"] == path.source


def test_crystal_frames_require_a_crystal_template():
    model = periodic_model()
    path = translated_path(model)
    with pytest.raises(KinematicError, match="MolecularCrystal"):
        crystal_frames_from_path(path, template=model.structure.to_ase())


def test_crystal_frames_molecule_count_mismatch_raises():
    model = periodic_model()
    path = translated_path(model)
    template = MolecularCrystal(
        np.diag([CELL_A, CELL_A, CELL_A]),
        [Atoms("C4", positions=zigzag())],
    )
    with pytest.raises(KinematicError, match="molecules"):
        crystal_frames_from_path(path, template=template)


# ── exported frames carry the cell of their own state ────────────────


def variable_cell_model() -> KinematicModel:
    """Two molecules in a 20 A cell with a bounded cell-strain slot."""
    molecule = zigzag()
    crystal = MolecularCrystal(
        np.diag([CELL_A, CELL_A, CELL_A]),
        [
            Atoms("C4", positions=molecule),
            Atoms(
                "C4", positions=molecule + np.array([MOLECULE_SEPARATION_A, 0.0, 0.0])
            ),
        ],
        pbc=(True, True, True),
    )
    return KinematicModel.from_structure(
        crystal,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
        cell=CellPolicy(max_strain=0.05),
    )


def strained_path(model: KinematicModel, *, strain: float = 0.02, n_images: int = 5):
    """Translate one root and strain the cell along a direct path."""
    start = model.reference_state()
    values = start.as_array()
    block = root_block(model)
    values[block.start + 4 : block.start + 7] += np.array([0.05, 0.0, 0.0])
    values[model.layout.slice_for("cell")] = [strain, 0.0, 0.0, 0.0, 0.0, 0.0]
    stop = model.state_from_array(values)
    return interpolate_kinematic(model, start, stop, n_images=n_images)


def test_ase_images_export_the_state_cell_of_a_strained_path():
    model = variable_cell_model()
    path = strained_path(model)
    template = model.structure.to_ase()
    reference_cell = np.asarray(model.structure.lattice, dtype=float)
    images = path_to_ase_images(path, template=template)
    assert len(images) == path.n_frames
    for image, state in zip(images, path.states):
        lattice = current_lattice(model, state)
        assert np.allclose(np.asarray(image.cell), lattice, atol=1e-12)
        assert np.array_equal(np.asarray(image.pbc), np.asarray(model.pbc))
        assert np.array_equal(image.numbers, template.numbers)
        assert image.get_chemical_symbols() == template.get_chemical_symbols()
        assert tuple(image.arrays[KEY_ATOM_ID]) == model.atom_ids
        assert np.allclose(image.get_positions(), model.forward(state), atol=1e-12)
    # The path really strains the cell, so the last frame is not the template cell.
    assert np.allclose(np.asarray(images[0].cell), reference_cell, atol=1e-12)
    assert not np.allclose(np.asarray(images[-1].cell), reference_cell)
    assert np.asarray(images[-1].cell)[0, 0] == pytest.approx(
        CELL_A * np.exp(0.02), abs=1e-9
    )


def test_crystal_frames_export_the_state_cell_and_stay_consistent():
    model = variable_cell_model()
    path = strained_path(model)
    template = model.structure
    frames = crystal_frames_from_path(path, template=template)
    assert len(frames) == path.n_frames
    for frame, state in zip(frames, path.states):
        lattice = current_lattice(model, state)
        assert np.allclose(np.asarray(frame.lattice), lattice, atol=1e-12)
        assert tuple(frame.pbc) == tuple(model.pbc)
        assert len(frame.molecules) == len(template.molecules)
        for molecule, source in zip(frame.molecules, template.molecules):
            assert np.allclose(np.asarray(molecule.cell), lattice, atol=1e-12)
            assert tuple(bool(value) for value in molecule.pbc) == tuple(model.pbc)
            assert np.array_equal(
                np.asarray(molecule.arrays[KEY_ATOM_ID]),
                np.asarray(source.arrays[KEY_ATOM_ID]),
            )
    assert not np.allclose(np.asarray(frames[-1].lattice), np.asarray(template.lattice))
    # The flattened frame agrees with its own lattice and strained positions.
    flat = frames[-1].to_ase()
    assert np.allclose(np.asarray(flat.cell), np.asarray(frames[-1].lattice))
    assert np.allclose(flat.get_positions(), model.forward(path.stop), atol=1e-10)


def test_adapters_report_the_same_state_cell_for_every_frame():
    model = variable_cell_model()
    path = strained_path(model)
    images = path_to_ase_images(path)
    frames = crystal_frames_from_path(path)
    assert len(images) == len(frames) == path.n_frames
    for image, frame, state in zip(images, frames, path.states):
        assert np.allclose(
            np.asarray(image.cell), np.asarray(frame.lattice), atol=1e-12
        )
        assert np.allclose(
            np.asarray(image.cell), current_lattice(model, state), atol=1e-12
        )


def test_crystal_frame_verification_rejects_a_tampered_frame_cell(monkeypatch):
    """A frame cell that is not the state lattice is refused, not exported."""
    import molcrys_kit.operations.kinematic_bridge as bridge

    model = variable_cell_model()
    path = strained_path(model)
    original = bridge._frame_cell

    def stale_frame_cell(
        model_, state, *, template_cell=None, template_pbc=(False, False, False)
    ):
        cell, pbc = original(
            model_, state, template_cell=template_cell, template_pbc=template_pbc
        )
        if cell is not None:
            cell = np.asarray(cell, dtype=float) * 1.05
        return cell, pbc

    monkeypatch.setattr(bridge, "_frame_cell", stale_frame_cell)
    with pytest.raises(KinematicError, match="cell does not match the state lattice"):
        crystal_frames_from_path(path)


def test_crystal_frames_drop_stale_fractional_and_image_arrays():
    model = periodic_model()
    path = translated_path(model)
    template = model.structure
    count = len(template.molecules[0])
    template.molecules[0].set_array("frac_x", np.full(count, 0.5))
    template.molecules[0].set_array("image_shift", np.ones((count, 3), dtype=int))
    frames = crystal_frames_from_path(path, template=template)
    for frame in frames:
        for molecule in frame.molecules:
            for key in ("frac_x", "frac_y", "frac_z", "image_shift"):
                assert key not in molecule.arrays
    # The template keeps its own payload; only the exported frames are cleaned.
    assert "frac_x" in template.molecules[0].arrays
    assert "image_shift" in template.molecules[0].arrays


def test_fixed_cell_export_keeps_the_template_cell_exactly():
    """Backward compatibility: no cell slot means the reference cell."""
    model = periodic_model()
    path = translated_path(model)
    template = model.structure
    ase_template = template.to_ase()
    for state in path.states:
        assert np.array_equal(current_lattice(model, state), np.asarray(model.lattice))
    for image in path_to_ase_images(path):
        assert np.array_equal(np.asarray(image.cell), np.asarray(ase_template.cell))
        assert np.array_equal(np.asarray(image.pbc), np.asarray(ase_template.pbc))
    for frame in crystal_frames_from_path(path):
        assert np.array_equal(np.asarray(frame.lattice), np.asarray(template.lattice))
        for molecule in frame.molecules:
            assert np.array_equal(
                np.asarray(molecule.cell), np.asarray(template.lattice)
            )


# ── fitting frames back into the model ───────────────────────────────


def test_states_from_crystal_frames_round_trip_positions():
    model = periodic_model()
    path = translated_path(model)
    frames = crystal_frames_from_path(path)
    results = states_from_crystal_frames(
        model, frames, tolerance=model.tolerances.rigid_position_A
    )
    assert len(results) == path.n_frames
    for result, state in zip(results, path.states):
        assert result.accepted is True
        assert result.residuals.max_atom_A <= model.tolerances.rigid_position_A
        assert np.allclose(model.forward(result.state), model.forward(state), atol=1e-8)


def test_states_from_crystal_frames_reports_one_result_per_frame():
    model = joint_model()
    path = joint_path(model)
    frames = path_to_ase_images(path)
    results = states_from_crystal_frames(model, frames)
    assert len(results) == len(frames)
    joint_id = model.layout.joints[0].joint_id
    for result, state in zip(results, path.states):
        expected = float(state.values[joint_block(model)][0])
        assert result.diagnostics["joint_values"][joint_id] == pytest.approx(
            expected, abs=1e-7
        )


def test_states_from_crystal_frames_strict_refusal_raises():
    model = rigid_model()
    frames = [Atoms("C4", positions=zigzag()), deformed_atoms(0.3)]
    loose = states_from_crystal_frames(model, frames)
    assert loose[0].accepted is True
    assert loose[1].accepted is False
    assert loose[1].residuals.max_atom_A > model.tolerances.fit_position_A
    with pytest.raises(EndpointRepresentationError):
        states_from_crystal_frames(model, frames, strict=True)


def test_every_crystal_frame_round_trips_through_validation():
    model = periodic_model()
    path = translated_path(model)
    frames = crystal_frames_from_path(path)
    results = states_from_crystal_frames(model, frames)
    rebuilt = path_from_states(
        model, [result.state for result in results], lambdas=path.lambdas
    )
    report = validate_kinematic_path(rebuilt)
    assert report.accepted is True
    assert report.n_frames == len(frames)


def test_positions_for_state_still_matches_forward():
    model = periodic_model()
    state = translated_path(model).stop
    assert np.allclose(positions_for_state(model, state), model.forward(state))
