"""Strict rigid crystallographic path planning and generation."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.symmetry_path import (
    RIGID_MASS_WEIGHTED_RMSD_TOLERANCE_ANGSTROM,
)
from molcrys_kit.operations import (
    InterpolationMethod,
    RigidReachabilityError,
    SymmetryPathConfig,
    build_symmetry_path_plan,
    generate_collective_symmetry_path,
    interpolate_symmetry_path,
    transform_crystal_fractional,
)
from molcrys_kit.structures import CrystalMolecule, MolecularCrystal
from molcrys_kit.structures.symmetry import FractionalAffineOperation


def molecule(symbols="OHH", positions=None):
    if positions is None:
        positions = [[0, 0, 0], [0.95, 0, 0], [-0.24, 0.92, 0]]
    return CrystalMolecule(
        Atoms(symbols, positions=positions, pbc=False),
        check_pbc=False,
    )


def crystal(molecules, lattice=None):
    lattice = np.diag([10.0, 10.0, 10.0]) if lattice is None else lattice
    return MolecularCrystal(lattice, molecules, metadata={"tag": "start"})


def pair_distances(mol):
    positions = mol.get_positions()
    return np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)


def test_fractional_transform_preserves_whole_molecule_geometry():
    source = crystal([molecule()])
    operation = FractionalAffineOperation(
        [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [0, 0.5, 0]
    )
    target = transform_crystal_fractional(source, operation)
    np.testing.assert_allclose(
        pair_distances(target.molecules[0]), pair_distances(source.molecules[0])
    )
    assert target.metadata["fractional_affine_operation"]["translation"] == [
        0.0,
        0.5,
        0.0,
    ]


def test_fractional_transform_selects_one_nearest_image_for_whole_molecule():
    source_molecule = molecule(
        positions=[[9.8, 1.0, 1.0], [10.75, 1.0, 1.0], [9.56, 1.92, 1.0]]
    )
    source = crystal([source_molecule])
    translated_identity = FractionalAffineOperation(np.eye(3), [1, 0, 0])
    target = transform_crystal_fractional(source, translated_identity)
    np.testing.assert_allclose(
        target.molecules[0].get_positions(), source_molecule.get_positions()
    )
    np.testing.assert_allclose(
        pair_distances(target.molecules[0]), pair_distances(source_molecule)
    )


@pytest.mark.parametrize("method", list(InterpolationMethod))
def test_strict_rigid_plan_preserves_all_internal_distances_and_endpoints(method):
    source_molecule = molecule()
    start = crystal([source_molecule])
    operation = FractionalAffineOperation(
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [0.2, 0.1, 0.05]
    )
    plan = build_symmetry_path_plan(
        start,
        operation,
        config=SymmetryPathConfig(n_images=5, method=method),
    )
    target_molecule = plan.target.molecules[0]
    frames = interpolate_symmetry_path(plan)
    np.testing.assert_allclose(
        frames[0].molecules[0].get_positions(), source_molecule.get_positions()
    )
    np.testing.assert_allclose(
        frames[-1].molecules[0].get_positions(), target_molecule.get_positions()
    )
    reference = pair_distances(source_molecule)
    for frame in frames:
        np.testing.assert_allclose(
            pair_distances(frame.molecules[0]), reference, atol=1e-10
        )
        assert (
            abs(
                np.linalg.det(
                    plan.provenance.correspondence.molecule_matches[0].proper_rotation
                )
                - 1.0
            )
            < 1e-10
        )


def test_global_assignment_handles_reordered_identical_molecules():
    first = molecule(positions=np.asarray(molecule().get_positions()) + [1, 1, 1])
    second = molecule(positions=np.asarray(molecule().get_positions()) + [7, 1, 1])
    start = crystal([first, second])
    operation = FractionalAffineOperation(np.eye(3), [0.1, 0, 0])
    generated = transform_crystal_fractional(start, operation)
    target = crystal([generated.molecules[1], generated.molecules[0]])
    plan = build_symmetry_path_plan(
        start,
        operation,
        target=target,
        config=SymmetryPathConfig(n_images=3),
    )
    mapping = {
        match.source_molecule_index: match.target_molecule_index
        for match in plan.provenance.correspondence.molecule_matches
    }
    assert mapping == {0: 1, 1: 0}
    frames = interpolate_symmetry_path(plan)
    np.testing.assert_allclose(
        frames[-1].molecules[0].get_positions(),
        target.molecules[1].get_positions(),
    )
    np.testing.assert_allclose(
        frames[-1].molecules[1].get_positions(),
        target.molecules[0].get_positions(),
    )


def test_explicit_target_must_match_operation_endpoint():
    source_molecule = molecule()
    start = crystal([source_molecule])
    operation = FractionalAffineOperation(np.eye(3), [0.1, 0, 0])
    generated = transform_crystal_fractional(start, operation)
    deformed = generated.molecules[0].get_positions().copy()
    deformed[1, 0] += 1.0e-3
    target = crystal([molecule(positions=deformed)])
    with pytest.raises(ValueError, match="does not match the endpoint"):
        build_symmetry_path_plan(
            start,
            operation,
            target=target,
        )


def test_improper_operation_rejects_chiral_molecule_without_valid_permutation():
    chiral = molecule(
        "HCNO",
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.1, 0.0], [0.0, 0.0, 1.2]],
    )
    start = crystal([chiral])
    with pytest.raises(RigidReachabilityError, match="not rigid-reachable"):
        build_symmetry_path_plan(
            start,
            FractionalAffineOperation(-np.eye(3), [0.5, 0.5, 0.5]),
        )


def test_default_rmsd_threshold_is_centralized_and_configurable():
    assert (
        SymmetryPathConfig().tolerance.mass_weighted_rmsd_angstrom
        == RIGID_MASS_WEIGHTED_RMSD_TOLERANCE_ANGSTROM
    )


def test_unresolved_partial_occupancy_is_rejected_by_default():
    source_molecule = molecule()
    source_molecule.set_array("occupancy", np.array([1.0, 0.5, 0.5]))
    start = crystal([source_molecule])
    with pytest.raises(ValueError, match="resolve disorder"):
        build_symmetry_path_plan(start, FractionalAffineOperation(np.eye(3), [0, 0, 0]))


def test_pure_relabeling_operation_is_rejected_as_trivial_path():
    source_molecule = molecule()
    shifted = molecule(
        positions=np.asarray(source_molecule.get_positions()) + [5, 0, 0]
    )
    start = crystal([source_molecule, shifted])
    with pytest.raises(ValueError, match="no nontrivial physical path"):
        build_symmetry_path_plan(
            start, FractionalAffineOperation(np.eye(3), [0.5, 0, 0])
        )


def test_improper_operation_allowed_when_atom_permutation_has_proper_realization():
    # Linear symmetric molecule: inversion exchanges equivalent terminal atoms.
    source = molecule("HOH", [[-1, 0, 0], [0, 0, 0], [1, 0, 0]])
    start = crystal([source])
    inversion = FractionalAffineOperation(-np.eye(3), [0.5, 0.5, 0.5])
    frames = generate_collective_symmetry_path(
        start,
        inversion,
        config=SymmetryPathConfig(n_images=3, max_isomorphisms=128),
    )
    assert len(frames) == 3
    np.testing.assert_allclose(
        pair_distances(frames[1].molecules[0]), pair_distances(source)
    )


def test_provenance_is_json_serializable():
    source = crystal([molecule()])
    operation = FractionalAffineOperation(np.eye(3), [0.1, 0.0, 0.0])
    plan = build_symmetry_path_plan(source, operation)
    import json

    payload = plan.provenance.to_dict()
    assert payload["config"]["method"] == "slerp"
    json.dumps(payload)


def test_fractional_mirror_keeps_absolute_positions_on_an_open_axis():
    start = MolecularCrystal(
        np.eye(3) * 10,
        [molecule("He", [[1.0, 2.0, 8.0]])],
        pbc=(True, True, False),
    )
    mirror = FractionalAffineOperation(np.diag([1, 1, -1]), [2, 0, 0])
    target = transform_crystal_fractional(start, mirror)
    np.testing.assert_allclose(target.molecules[0].positions, [[1, 2, -8]])
    frames = generate_collective_symmetry_path(
        start, mirror, config=SymmetryPathConfig(n_images=3)
    )
    # The midpoint z is exactly 0 A, where a relative tolerance is empty; the
    # absolute 1e-10 A floor admits round-off of the interpolation (~1e-15 A
    # for 8 A coordinates) while a wrap through the open axis (10 A) or any
    # real displacement still fails.
    np.testing.assert_allclose(
        [frame.molecules[0].positions[0] for frame in frames],
        [[1, 2, 8], [1, 2, 0], [1, 2, -8]],
        atol=1e-10,
    )


def _triangle(positions, cell, shifts):
    """A declared three-contact graph, independent of bond perception."""
    source = crystal([molecule("CNO", positions)], np.diag(cell))
    graph = source.molecules[0].graph
    graph.clear_edges()
    for (left, right), shift in zip([(0, 1), (1, 2), (0, 2)], shifts):
        vector = positions[right] - positions[left] + shift @ source.lattice
        graph.add_edge(
            left,
            right,
            image_shift=np.asarray(shift),
            vector=vector,
            distance=np.linalg.norm(vector),
        )
    return source


@pytest.mark.parametrize("method", list(InterpolationMethod))
def test_split_ring_rotates_like_the_whole_ring_in_every_frame(method):
    cell = [10, 10, 10]
    positions = np.array([[0.2, 2, 6], [-1.2, 2, 6], [-0.5, 3.3, 6]])
    wrapped = positions % cell
    whole = _triangle(positions, cell, [(0, 0, 0)] * 3)
    split = _triangle(wrapped, cell, [(-1, 0, 0), (0, 0, 0), (-1, 0, 0)])
    assert split.get_connectivity_report().max_rank == 0
    turn = FractionalAffineOperation([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [0, 0, 0])
    config = SymmetryPathConfig(n_images=5, method=method)
    reference = generate_collective_symmetry_path(whole, turn, config=config)
    for target in (None, transform_crystal_fractional(whole, turn)):
        frames = generate_collective_symmetry_path(
            split, turn, target=target, config=config
        )
        for frame, expected in zip(frames, reference):
            np.testing.assert_allclose(
                frame.molecules[0].positions,
                expected.molecules[0].positions + (wrapped - positions),
                atol=1e-10,
            )
            np.testing.assert_allclose(
                [b.vector_A for b in frame.get_bond_records()],
                [b.vector_A for b in expected.get_bond_records()],
                atol=1e-10,
            )
    np.testing.assert_array_equal(split.molecules[0].positions, wrapped)


def test_chain_can_turn_about_its_period_even_when_split_along_another_axis():
    source = _triangle(
        np.array([[0, 9.5, 5], [1.25, 0.3, 5], [2.5, 9.5, 5]]),
        [3.8, 10, 10],
        [(0, 1, 0), (0, -1, 0), (-1, 0, 0)],
    )
    assert source.get_connectivity_report().components[0].translation_generators == (
        (1, 0, 0),
    )
    turn = FractionalAffineOperation(np.diag([1, -1, -1]), [0.1, 0, 0])
    lengths = [b.distance_A for b in source.get_bond_records()]
    for frame in generate_collective_symmetry_path(source, turn):
        np.testing.assert_allclose(
            [b.distance_A for b in frame.get_bond_records()], lengths, atol=1e-10
        )
    forbidden = FractionalAffineOperation(np.diag([-1, -1, 1]), [0.1, 0, 0])
    with pytest.raises(RigidReachabilityError, match="periodic"):
        build_symmetry_path_plan(source, forbidden)


def test_single_atom_chain_cannot_change_period_even_when_fit_is_identity():
    source = MolecularCrystal.from_ase(
        Atoms("C", positions=[[0.2, 0.2, 5]], cell=[1.4, 1.4, 10], pbc=True)
    )
    # Declare only the contacts along x in the square cell.
    info = source.molecules[0].info
    info["bond_records"] = [
        row for row in info["bond_records"] if row["right_image_shift"][0]
    ]
    turn = FractionalAffineOperation([[0, -1, 0], [1, 0, 0], [0, 0, 1]], [0, 0, 0.2])
    with pytest.raises(RigidReachabilityError, match="periodic"):
        build_symmetry_path_plan(source, turn)


@pytest.mark.parametrize("symbols", ["CO", "CC"])
def test_two_site_chain_fit_uses_its_period_to_resolve_the_rotation(symbols):
    source = MolecularCrystal.from_ase(
        Atoms(
            symbols,
            positions=[[0, 5, 5], [1.275, 5.8, 5]],
            cell=[2.55, 10, 10],
            pbc=True,
        )
    )
    initial = [record.distance_A for record in source.get_bond_records()]
    assert len(initial) == 2
    for rotation in (np.eye(3), np.diag([1, -1, -1])):
        operation = FractionalAffineOperation(rotation, [0.25, 0, 0])
        plan = build_symmetry_path_plan(source, operation)
        match = plan.provenance.correspondence.molecule_matches[0]
        np.testing.assert_allclose(match.proper_rotation, rotation, atol=1e-10)
        for frame in interpolate_symmetry_path(plan, n_images=5):
            np.testing.assert_allclose(
                [b.distance_A for b in frame.get_bond_records()], initial
            )
    if symbols == "CO":
        # At half a period the oxygen can use the other image to realize
        # inversion by a turn around x. Off the midpoint no image works.
        inversion = FractionalAffineOperation(-np.eye(3), [0.3, 0.1, 0])
        frames = generate_collective_symmetry_path(source, inversion)
        for frame in frames:
            np.testing.assert_allclose(
                [b.distance_A for b in frame.get_bond_records()], initial
            )
        asymmetric = MolecularCrystal.from_ase(
            Atoms(
                "CO",
                positions=[[0, 5, 5], [1.175, 5.8, 5]],
                cell=[2.55, 10, 10],
                pbc=True,
            )
        )
        assert len(asymmetric.get_bond_records()) == 2
        with pytest.raises(RigidReachabilityError, match="periodic"):
            build_symmetry_path_plan(asymmetric, inversion)


def test_explicit_target_must_keep_the_mapped_periodic_contacts():
    positions = np.array([[0, 5, 5], [1.25, 5.8, 5], [2.5, 5, 5]])
    cell = [3.8, 10, 10]
    start = _triangle(positions, cell, [(0, 0, 0), (0, 0, 0), (-1, 0, 0)])
    slide = FractionalAffineOperation(np.eye(3), [0, 0, 0.1])
    # Same positions, graph, and translation subgroup, but a different bond
    # reaches the next cell. Only the target with the original contacts works.
    wrong = _triangle(positions + [0, 0, 1], cell, [(1, 0, 0), (0, 0, 0), (0, 0, 0)])
    expected = transform_crystal_fractional(start, slide)
    assert wrong.get_connectivity_report() == expected.get_connectivity_report()
    assert build_symmetry_path_plan(start, slide, target=expected)
    with pytest.raises(RigidReachabilityError, match="periodic"):
        build_symmetry_path_plan(start, slide, target=wrong)


@pytest.mark.parametrize(
    "symbols, positions, period",
    [
        ("CO", [[0, 5, 5], [1.275, 5.8, 5]], 2.55),
        ("CC", [[0, 5, 5], [1.275, 5.8, 5]], 2.55),
        ("CNO", [[0, 5, 5], [1.25, 5.8, 5], [2.5, 5, 5]], 3.8),
    ],
)
def test_periodic_path_can_match_an_independently_wrapped_target(
    symbols, positions, period
):
    source = MolecularCrystal.from_ase(
        Atoms(symbols, positions=positions, cell=[period, 10, 10], pbc=True)
    )
    slide = FractionalAffineOperation.from_xyz("x,y,z+1/4")
    target = transform_crystal_fractional(source, slide)
    atoms = target.to_ase()
    atoms.wrap()
    wrapped = MolecularCrystal.from_ase_atoms(atoms)
    assert not np.allclose(
        wrapped.molecules[0].positions, target.molecules[0].positions
    )
    expected = generate_collective_symmetry_path(source, slide, target=target)
    actual = generate_collective_symmetry_path(source, slide, target=wrapped)
    for frame, reference in zip(actual, expected):
        np.testing.assert_allclose(
            frame.molecules[0].positions, reference.molecules[0].positions, atol=1e-10
        )
        np.testing.assert_allclose(
            [b.vector_A for b in frame.get_bond_records()],
            [b.vector_A for b in reference.get_bond_records()],
            atol=1e-10,
        )


def test_chain_reflection_can_exchange_sites_independently_of_atom_order():
    atoms = Atoms(
        "CCO",
        positions=[[1.3, 5.5, 5], [2.6, 5.5, 5], [0, 5, 5]],
        cell=[3.9, 10, 10],
        pbc=True,
    )
    mirror = FractionalAffineOperation.from_xyz("-x+1/8,y,z")
    for ordered in (atoms, atoms[[2, 0, 1]]):
        source = MolecularCrystal.from_ase(ordered)
        frames = generate_collective_symmetry_path(source, mirror)
        for frame in frames:
            slide = np.array([3.9 / 8, 0, 0]) * frame.metadata["path_lambda"]
            np.testing.assert_allclose(
                frame.molecules[0].positions,
                source.molecules[0].positions + slide,
                atol=1e-10,
            )
