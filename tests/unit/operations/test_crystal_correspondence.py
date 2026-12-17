"""Variable-cell crystal correspondence: cells, molecules, atoms, images.

Every fixture is a small synthetic cell with triatomic or single-atom molecules
that the test builds itself, so the expected correspondence is known by
construction.
"""

import itertools
import json

import numpy as np
import pytest
from ase import Atoms
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from molcrys_kit.constants.cell_correspondence import (
    CELL_CORRESPONDENCE_ORDER_DECIMALS,
)
from molcrys_kit.constants.symmetry_path import ASSIGNMENT_INFEASIBLE_COST
from molcrys_kit.operations import (
    CellCorrespondenceConfig,
    RigidReachabilityTolerance,
    SymmetryPathConfig,
    apply_cell_basis,
    build_symmetry_path_plan,
    enumerate_crystal_correspondences,
    transform_crystal_fractional,
)
from molcrys_kit.operations._correspondence_core import k_best_assignments
from molcrys_kit.operations._periodic_path_geometry import canonical_periodic_basis
from molcrys_kit.structures import CrystalMolecule, MolecularCrystal
from molcrys_kit.structures.symmetry import FractionalAffineOperation

IDENTITY = np.eye(3, dtype=int)
# C, N, O chain with different elements: its atom mapping is unique.
CNO = np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0], [2.169, 0.771, 0.0]])
WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399, 0.9266, 0.0]])
METHANE = np.array(
    [
        [0, 0, 0],
        [0.629, 0.629, 0.629],
        [-0.629, -0.629, 0.629],
        [-0.629, 0.629, -0.629],
        [0.629, -0.629, -0.629],
    ]
)


def molecule(symbols, positions):
    return CrystalMolecule(
        Atoms(symbols, positions=positions, pbc=False), check_pbc=False
    )


def centered(symbols, positions):
    masses = Atoms(symbols).get_masses()
    positions = np.asarray(positions, dtype=float)
    return positions - np.average(positions, axis=0, weights=masses)


def placed(symbols, local, rotation, com, order=None):
    """A rigid copy of ``local`` turned by ``rotation`` with its centre of mass at ``com``."""
    positions = centered(symbols, local) @ rotation + com
    if order is not None:
        symbols = (
            "".join(symbols[i] for i in order)
            if isinstance(symbols, str)
            else [symbols[i] for i in order]
        )
        positions = positions[order]
    return molecule(symbols, positions)


def turn(rotvec):
    return Rotation.from_rotvec(rotvec).as_matrix()


def mapping_of(candidate, source_index):
    for match in candidate.correspondence.molecule_matches:
        if match.source_molecule_index == source_index:
            return match
    raise AssertionError(f"no match for molecule {source_index}")


# A generic triclinic cell: no basis other than the identity stays within the
# strain bound, so its candidate list is a single cell.
TRICLINIC = np.array([[9.1, 0.3, 0.0], [1.7, 11.3, 0.4], [-2.4, 1.8, 13.4]])
CUBIC = 8.0 * np.eye(3)


def three_molecule_crystal(lattice=TRICLINIC):
    fractional = np.array([[0.2, 0.15, 0.25], [0.6, 0.35, 0.7], [0.3, 0.8, 0.5]])
    rotations = [turn([0.2, 0.1, 0.3]), turn([-0.4, 0.5, 0.1]), turn([0.1, -0.2, 0.9])]
    molecules = [
        placed("CNO", CNO, rotation, f @ lattice)
        for f, rotation in zip(fractional, rotations)
    ]
    return MolecularCrystal(lattice, molecules), fractional, rotations


def test_equal_cell_control_matches_the_fixed_cell_planner():
    source, _, _ = three_molecule_crystal()
    operation = FractionalAffineOperation(np.eye(3), [0.07, 0.04, 0.03])
    generated = transform_crystal_fractional(source, operation)
    # The endpoint lists the same molecules in another order.
    target = MolecularCrystal(
        generated.lattice, [generated.molecules[i] for i in (2, 0, 1)]
    )
    plan = build_symmetry_path_plan(
        source,
        operation,
        target=target,
        config=SymmetryPathConfig(max_isomorphisms=256),
    )
    result = enumerate_crystal_correspondences(
        source, target, config=CellCorrespondenceConfig(max_isomorphisms=256)
    )
    assert result.report.cells_within_strain_tolerance == 1
    first = result.candidates[0]
    assert first.cell.rank == 0
    np.testing.assert_array_equal(first.cell.matrix, IDENTITY)
    assert first.assignment_rank == 0 and first.assignment_cost_gap == 0.0
    expected = plan.provenance.correspondence.molecule_matches
    actual = first.correspondence.molecule_matches
    assert len(actual) == len(expected) == 3
    for ours, theirs in zip(actual, expected):
        assert ours.source_molecule_index == theirs.source_molecule_index
        assert ours.target_molecule_index == theirs.target_molecule_index
        np.testing.assert_array_equal(
            ours.atom_correspondence.source_to_target,
            theirs.atom_correspondence.source_to_target,
        )
        assert ours.atom_correspondence.method == theirs.atom_correspondence.method
        np.testing.assert_array_equal(
            ours.target_image_shift_fractional, theirs.target_image_shift_fractional
        )
        np.testing.assert_allclose(
            ours.proper_rotation, theirs.proper_rotation, atol=1e-9
        )
        np.testing.assert_allclose(
            ours.com_translation_cartesian, theirs.com_translation_cartesian, atol=1e-9
        )
        assert ours.mass_weighted_rmsd_angstrom == pytest.approx(
            theirs.mass_weighted_rmsd_angstrom, abs=1e-9
        )
        assert ours.max_bond_relative_error == pytest.approx(
            theirs.max_bond_relative_error, abs=1e-9
        )
    assert first.rigid_reachable
    assert first.cell.strain_norm == pytest.approx(0.0, abs=1e-12)


def test_equal_cell_control_with_a_proper_rotation_and_explicit_basis():
    lattice = np.diag([9.0, 9.0, 12.0])
    first = placed("CNO", CNO, turn([0.1, 0.2, 0.3]), [2.0, 2.5, 3.0])
    second = placed("CNO", CNO, turn([-0.3, 0.2, 0.5]), [6.0, 6.5, 8.0])
    source = MolecularCrystal(lattice, [first, second])
    quarter_turn = FractionalAffineOperation(
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [0.1, 0, 0.05]
    )
    plan = build_symmetry_path_plan(source, quarter_turn)
    result = enumerate_crystal_correspondences(
        source,
        plan.target,
        config=CellCorrespondenceConfig(basis_matrices=[IDENTITY]),
    )
    assert len(result.candidates) >= 1 and result.candidates[0].cell.rank == 0
    for ours, theirs in zip(
        result.candidates[0].correspondence.molecule_matches,
        plan.provenance.correspondence.molecule_matches,
    ):
        assert ours.target_molecule_index == theirs.target_molecule_index
        np.testing.assert_array_equal(
            ours.atom_correspondence.source_to_target,
            theirs.atom_correspondence.source_to_target,
        )
        np.testing.assert_allclose(
            ours.proper_rotation, theirs.proper_rotation, atol=1e-9
        )


def seeded_rotation(seed):
    """A reproducible proper rotation with a generic axis and angle."""
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    return turn(axis * rng.uniform(0.1, np.pi - 0.1))


def hencky_norm(source_lattice, candidate_lattice):
    """Norm of the principal Hencky strains between two cells, from the lattices alone."""
    deformation = np.linalg.solve(source_lattice, candidate_lattice)
    return float(np.linalg.norm(np.log(np.linalg.svd(deformation, compute_uv=False))))


def variable_cell_pair(
    shift_images=((1, 0, -1), (0, 0, 0), (-1, 1, 0)), offset=0.0, frame=None
):
    """A target built from the source by a known basis, strain, turn and relabeling.

    ``frame`` is the global rotation of the target's Cartesian frame relative to
    the source's; the default is one fixed generic turn.
    """
    source, fractional, rotations = three_molecule_crystal()
    strain = np.array([[0.03, 0.012, 0.0], [0.012, -0.02, 0.006], [0.0, 0.006, 0.015]])
    stretch = expm(strain)
    frame = turn([0.35, -0.5, 0.6]) if frame is None else np.asarray(frame, dtype=float)
    candidate_lattice = TRICLINIC @ stretch @ frame
    basis = np.array([[1, 1, 0], [0, 1, 0], [1, 0, 1]])
    own_lattice = np.rint(np.linalg.inv(basis)) @ candidate_lattice
    molecule_order = [2, 0, 1]
    atom_orders = {0: [1, 2, 0], 1: [2, 1, 0], 2: [0, 2, 1]}
    molecules = []
    for source_index in molecule_order:
        com = (
            fractional[source_index] + np.asarray(shift_images[source_index]) + offset
        ) @ candidate_lattice
        molecules.append(
            placed(
                "CNO",
                CNO,
                rotations[source_index] @ frame,
                com,
                order=atom_orders[source_index],
            )
        )
    target = MolecularCrystal(own_lattice, molecules)
    return (
        source,
        target,
        {
            "strain": strain,
            "stretch": stretch,
            "frame": frame,
            "basis": basis,
            "molecule_order": molecule_order,
            "atom_orders": atom_orders,
            "images": shift_images,
            "candidate_lattice": candidate_lattice,
        },
    )


def test_variable_cell_recovers_basis_strain_assignment_atoms_and_images():
    source, target, truth = variable_cell_pair()
    result = enumerate_crystal_correspondences(source, target)
    best = result.candidates[0]
    np.testing.assert_array_equal(np.rint(best.cell.matrix).astype(int), truth["basis"])
    np.testing.assert_allclose(
        best.cell.strain_norm,
        np.linalg.norm(np.linalg.eigvalsh(truth["strain"])),
        atol=1e-9,
    )
    np.testing.assert_allclose(best.cell.lattice_rotation, truth["frame"], atol=1e-9)
    np.testing.assert_allclose(
        best.cell.aligned_lattice, TRICLINIC @ truth["stretch"], atol=1e-9
    )
    assert best.cell.volume_ratio == pytest.approx(np.linalg.det(truth["stretch"]))
    assert best.assignment_rank == 0 and best.rigid_reachable
    assert best.ambiguous_molecules == ()
    for source_index, target_index in enumerate(np.argsort(truth["molecule_order"])):
        match = mapping_of(best, source_index)
        assert match.target_molecule_index == int(target_index)
        order = truth["atom_orders"][source_index]
        np.testing.assert_array_equal(
            match.atom_correspondence.source_to_target, np.argsort(order)
        )
        np.testing.assert_array_equal(
            match.target_image_shift_fractional,
            -np.asarray(truth["images"][source_index]),
        )
        # The molecule keeps its orientation relative to the cell.
        np.testing.assert_allclose(match.proper_rotation, np.eye(3), atol=1e-8)
        np.testing.assert_allclose(match.com_translation_cartesian, 0.0, atol=1e-8)
        assert match.mass_weighted_rmsd_angstrom < 1e-8
        assert match.max_bond_relative_error < 1e-8
    # Cells are ordered by the strain rounded to the ordering decimals, so two raw
    # values inside one rounding bucket may differ in either direction.
    strains = [item.cell.strain_norm for item in result.candidates]
    slack = 10.0**-CELL_CORRESPONDENCE_ORDER_DECIMALS
    assert all(b >= a - slack for a, b in zip(strains, strains[1:]))


def test_com_displacement_is_measured_in_the_mean_of_source_and_aligned_lattice():
    offset = np.array([0.01, -0.015, 0.008])
    source, target, truth = variable_cell_pair(offset=offset)
    best = enumerate_crystal_correspondences(source, target).candidates[0]
    mean_lattice = 0.5 * (TRICLINIC + best.cell.aligned_lattice)
    # The target sits ``offset`` away in fractional coordinates; the nearest image
    # of the source is the one that removes the integer shift.
    for source_index in range(3):
        match = mapping_of(best, source_index)
        np.testing.assert_allclose(
            match.com_translation_cartesian, offset @ mean_lattice, atol=1e-8
        )


def test_apply_cell_basis_renumbers_the_target_without_moving_atoms():
    source, target, truth = variable_cell_pair()
    best = enumerate_crystal_correspondences(source, target).candidates[0]
    moved = apply_cell_basis(target, best.cell)
    np.testing.assert_allclose(moved.lattice, truth["candidate_lattice"], atol=1e-9)
    for before, after in zip(target.molecules, moved.molecules):
        np.testing.assert_allclose(before.positions, after.positions)
    # The input is not touched.
    assert not np.allclose(target.lattice, truth["candidate_lattice"])
    again = apply_cell_basis(target, np.eye(3))
    assert again is not target
    np.testing.assert_allclose(again.lattice, target.lattice)
    with pytest.raises(ValueError, match="integer"):
        apply_cell_basis(target, [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="determinant"):
        apply_cell_basis(target, np.diag([1, 1, -1]))


def test_search_leaves_both_crystals_unchanged():
    source, target, _ = variable_cell_pair()
    before = [
        (crystal.lattice.copy(), [m.positions.copy() for m in crystal.molecules])
        for crystal in (source, target)
    ]
    enumerate_crystal_correspondences(source, target)
    for crystal, (lattice, positions) in zip((source, target), before):
        np.testing.assert_array_equal(crystal.lattice, lattice)
        for mol, saved in zip(crystal.molecules, positions):
            np.testing.assert_array_equal(mol.positions, saved)


def test_canonical_basis_alignment_of_periodic_path_is_a_candidate_cell():
    """The single basis the periodic-path module aligns to is one of the candidates.

    The claim is for the one relative orientation that ``variable_cell_pair``
    builds, with both endpoints given in a common Cartesian frame. It is not a
    claim for every global rotation of one endpoint: ``canonical_periodic_basis``
    breaks sign ties with Cartesian components, so its choice depends on the
    frame. The enumerator's own independence of the frame is tested separately.
    """
    source, target, truth = variable_cell_pair()
    pbc = (True, True, True)
    _, first = canonical_periodic_basis(source.lattice, pbc)
    _, last = canonical_periodic_basis(target.lattice, pbc)
    aligned = np.rint(np.linalg.inv(first)).astype(int) @ last
    result = enumerate_crystal_correspondences(source, target)
    matrices = [np.rint(item.cell.matrix).astype(int) for item in result.candidates]
    assert any(np.array_equal(aligned, matrix) for matrix in matrices)
    np.testing.assert_array_equal(aligned, truth["basis"])
    # Compared by the strain it implies as well as by the matrix.
    strain = hencky_norm(source.lattice, aligned @ target.lattice)
    assert strain <= result.config.max_cell_strain
    for item in result.candidates:
        if np.array_equal(np.rint(item.cell.matrix).astype(int), aligned):
            assert item.cell.strain_norm == pytest.approx(strain, abs=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 4, 9, 11, 14, 20, 24])
def test_variable_cell_search_does_not_depend_on_the_cartesian_frame(seed):
    """A global rotation of the target does not change which cell the search finds.

    The cell search reads the lattice metrics only. Under each seeded rotation the
    true basis is among the candidates, with the strain the lattices imply and the
    rotation that undoes the frame; ``canonical_periodic_basis`` offers no such
    guarantee because it breaks ties with Cartesian components.
    """
    frame = seeded_rotation(seed)
    source, target, truth = variable_cell_pair(frame=frame)
    config = CellCorrespondenceConfig()
    implied = hencky_norm(source.lattice, truth["basis"] @ target.lattice)
    assert implied <= config.max_cell_strain
    result = enumerate_crystal_correspondences(source, target, config=config)
    assert all(
        item.cell.strain_norm <= config.max_cell_strain for item in result.candidates
    )
    matching = [
        item
        for item in result.candidates
        if np.array_equal(np.rint(item.cell.matrix).astype(int), truth["basis"])
    ]
    assert matching
    for item in matching:
        assert item.cell.within_strain_tolerance
        assert item.cell.strain_norm == pytest.approx(implied, abs=1e-9)
        np.testing.assert_allclose(item.cell.lattice_rotation, frame, atol=1e-8)
    assert matching[0].rigid_reachable


def test_symmetric_atoms_report_every_equally_good_mapping():
    lattice = 10.0 * np.eye(3)
    source = MolecularCrystal(
        lattice,
        [placed(["C", "H", "H", "H", "H"], METHANE, np.eye(3), [3.0, 3.0, 3.0])],
    )
    target = MolecularCrystal(
        lattice,
        [
            placed(
                ["C", "H", "H", "H", "H"],
                METHANE,
                turn([0.3, 0.4, 0.2]),
                [3.5, 3.0, 3.0],
            )
        ],
    )
    config = CellCorrespondenceConfig(basis_matrices=[IDENTITY], max_atom_mappings=4)
    best = enumerate_crystal_correspondences(source, target, config=config).candidates[
        0
    ]
    atoms = best.alternatives[0]
    # The twelve proper rotations of a tetrahedron fit equally well.
    assert atoms.atom_mapping_count == 12
    assert len(atoms.atom_mappings) == 4
    assert not atoms.is_unique and best.ambiguous_molecules == (0,)
    chosen = best.correspondence.molecule_matches[0].atom_correspondence
    np.testing.assert_array_equal(
        atoms.atom_mappings[0].source_to_target, chosen.source_to_target
    )
    rmsd = [item.proper_fit_rmsd_angstrom for item in atoms.atom_mappings]
    assert max(rmsd) - min(rmsd) <= config.mapping_degeneracy_rmsd_angstrom
    assert len({tuple(item.source_to_target) for item in atoms.atom_mappings}) == 4
    assert atoms.atom_mappings_enumerated and atoms.atom_mapping_count_complete
    assert atoms.atom_mappings_truncated and not atoms.atom_mapping_search_truncated
    assert atoms.uniqueness == "ambiguous" and not atoms.is_unique
    assert atoms.ambiguity_evidence == "complete_search"
    # A search that stops at a smaller bound says so, and its count is not the total.
    capped = CellCorrespondenceConfig(basis_matrices=[IDENTITY], max_isomorphisms=5)
    shortened = enumerate_crystal_correspondences(source, target, config=capped)
    capped_atoms = shortened.candidates[0].alternatives[0]
    assert capped_atoms.atom_mappings_truncated and capped_atoms.atom_mapping_search_truncated
    assert not capped_atoms.atom_mapping_count_complete
    assert 1 < capped_atoms.atom_mapping_count < 12
    assert capped_atoms.uniqueness == "ambiguous"
    assert capped_atoms.ambiguity_evidence == "discovered_prefix"


def test_equally_near_images_are_reported_and_bounded():
    lattice = 8.0 * np.eye(3)
    source = MolecularCrystal(lattice, [molecule("He", [[1.0, 1.0, 1.0]])])
    # Half a cell away along x: two images are exactly as near.
    target = MolecularCrystal(lattice, [molecule("He", [[5.0, 1.0, 1.0]])])
    config = CellCorrespondenceConfig(basis_matrices=[IDENTITY])
    best = enumerate_crystal_correspondences(source, target, config=config).candidates[
        0
    ]
    images = best.alternatives[0]
    assert images.image_count == 2 and not images.is_unique
    assert {images.image_shifts[0], images.image_shifts[1]} == {(0, 0, 0), (-1, 0, 0)}
    np.testing.assert_allclose(images.image_displacements_angstrom, [4.0, 4.0])
    narrow = CellCorrespondenceConfig(
        basis_matrices=[IDENTITY], max_image_alternatives=1
    )
    only = enumerate_crystal_correspondences(source, target, config=narrow)
    reported = only.candidates[0].alternatives[0]
    assert reported.images_truncated and reported.image_count == 2
    assert len(reported.image_shifts) == 1
    # A target well inside the cell has one image within the window.
    near = MolecularCrystal(lattice, [molecule("He", [[1.5, 1.0, 1.0]])])
    unique = enumerate_crystal_correspondences(source, near, config=config).candidates[
        0
    ]
    assert unique.alternatives[0].image_count == 1
    assert unique.alternatives[0].image_shifts == ((0, 0, 0),)
    assert unique.alternatives[0].is_unique
    assert unique.alternatives[0].uniqueness == "unique"


def test_every_bound_reports_truncation_instead_of_dropping_silently():
    source = MolecularCrystal(CUBIC, [molecule("He", [[1.0, 1.0, 1.0]])])
    target = MolecularCrystal(CUBIC, [molecule("He", [[1.5, 1.0, 1.0]])])
    full = enumerate_crystal_correspondences(
        source,
        target,
        config=CellCorrespondenceConfig(max_cell_candidates=64, max_candidates=64),
    )
    # The 24 proper signed permutations of a cubic cell are all strain free.
    assert full.report.cells_within_strain_tolerance == 24
    assert len(full.candidates) == 24 and not full.report.truncated
    cut_cells = enumerate_crystal_correspondences(
        source, target, config=CellCorrespondenceConfig(max_cell_candidates=5)
    )
    assert cut_cells.report.cells_truncated and cut_cells.report.truncated
    assert cut_cells.report.cells_evaluated == 5
    assert cut_cells.report.cells_within_strain_tolerance == 24
    assert len(cut_cells.candidates) == 5
    cut_candidates = enumerate_crystal_correspondences(
        source,
        target,
        config=CellCorrespondenceConfig(max_cell_candidates=64, max_candidates=3),
    )
    assert cut_candidates.report.candidates_truncated
    assert cut_candidates.report.candidates_found == 24
    assert cut_candidates.report.candidates_returned == 3
    assert [item.rank for item in cut_candidates.candidates] == [0, 1, 2]


def test_assignment_truncation_names_the_cell():
    lattice = TRICLINIC
    two = [
        placed("CNO", CNO, turn([0.1, 0.2, 0.3]), np.array([0.2, 0.2, 0.3]) @ lattice),
        placed("CNO", CNO, turn([0.1, 0.2, 0.3]), np.array([0.7, 0.6, 0.5]) @ lattice),
    ]
    source = MolecularCrystal(lattice, two)
    target = MolecularCrystal(lattice, two[::-1])
    wide = enumerate_crystal_correspondences(source, target)
    assert [item.assignment_rank for item in wide.candidates] == [0, 1]
    assert wide.candidates[0].assignment_cost_gap == 0.0
    assert wide.candidates[1].assignment_cost_gap > 0.0
    assert {
        tuple(m.target_molecule_index for m in item.correspondence.molecule_matches)
        for item in wide.candidates
    } == {(1, 0), (0, 1)}
    narrow = enumerate_crystal_correspondences(
        source, target, config=CellCorrespondenceConfig(max_assignments_per_cell=1)
    )
    assert narrow.report.assignments_truncated_cells == (0,)
    assert narrow.report.truncated and len(narrow.candidates) == 1


def test_assignment_enumeration_is_exhaustive_ordered_and_starts_at_the_optimum():
    rng = np.random.default_rng(7)
    for size in (2, 3, 4, 5):
        for trial in range(4):
            costs = rng.uniform(0.0, 10.0, size=(size, size))
            if trial % 2:
                costs[rng.integers(0, size), rng.integers(0, size)] = (
                    ASSIGNMENT_INFEASIBLE_COST
                )
            brute = sorted(
                (
                    sum(costs[row, column] for row, column in enumerate(order)),
                    tuple(enumerate(order)),
                )
                for order in itertools.permutations(range(size))
                if all(
                    costs[row, column] < ASSIGNMENT_INFEASIBLE_COST
                    for row, column in enumerate(order)
                )
            )
            listed = k_best_assignments(costs, len(brute) + 3)
            assert [pairs for _, pairs in listed] == [pairs for _, pairs in brute]
            np.testing.assert_allclose([c for c, _ in listed], [c for c, _ in brute])
            rows, columns = linear_sum_assignment(costs)
            assert listed[0][1] == tuple(zip(rows.tolist(), columns.tolist()))
            assert len(k_best_assignments(costs, 2)) == min(2, len(brute))
    infeasible = np.full((2, 2), ASSIGNMENT_INFEASIBLE_COST)
    assert k_best_assignments(infeasible, 3) == []
    with pytest.raises(ValueError):
        k_best_assignments(np.zeros((2, 3)), 1)


def test_non_rigid_target_is_reported_where_the_fixed_cell_planner_refuses():
    lattice = 10.0 * np.eye(3)
    source = MolecularCrystal(lattice, [molecule("CNO", CNO + [2.0, 2.0, 2.0])])
    stretched = (CNO * [1.25, 1.0, 1.0]) + [2.0, 2.0, 2.0]
    target = MolecularCrystal(lattice, [molecule("CNO", stretched)])
    result = enumerate_crystal_correspondences(
        source, target, config=CellCorrespondenceConfig(basis_matrices=[IDENTITY])
    )
    candidate = result.candidates[0]
    assert not candidate.rigid_reachable
    assert (
        candidate.max_bond_relative_error
        > RigidReachabilityTolerance().max_bond_relative_error
    )
    loose = CellCorrespondenceConfig(
        basis_matrices=[IDENTITY],
        tolerance=RigidReachabilityTolerance(
            mass_weighted_rmsd_angstrom=10.0, max_bond_relative_error=10.0
        ),
    )
    assert (
        enumerate_crystal_correspondences(source, target, config=loose)
        .candidates[0]
        .rigid_reachable
    )


def test_explicit_bases_outside_the_strain_bound_are_not_counted_inside_it():
    source = MolecularCrystal(CUBIC, [molecule("He", [[1.0, 1.0, 1.0]])])
    target = MolecularCrystal(CUBIC, [molecule("He", [[1.2, 1.0, 1.0]])])
    shear = ((1, 5, 0), (0, 1, 0), (0, 0, 1))
    result = enumerate_crystal_correspondences(
        source,
        target,
        config=CellCorrespondenceConfig(basis_matrices=[IDENTITY, shear]),
    )
    assert result.report.cells_evaluated == 2
    assert result.report.basis_combinations_examined == 2
    assert [item.cell.within_strain_tolerance for item in result.candidates] == [
        True,
        False,
    ]
    assert result.report.cells_within_strain_tolerance == 1


def test_no_cell_within_the_strain_bound_gives_an_empty_audited_set():
    source = MolecularCrystal(CUBIC, [molecule("He", [[1.0, 1.0, 1.0]])])
    target = MolecularCrystal(2.5 * CUBIC, [molecule("He", [[1.0, 1.0, 1.0]])])
    result = enumerate_crystal_correspondences(source, target)
    assert result.candidates == ()
    assert result.report.cells_within_strain_tolerance == 0
    assert result.report.candidates_found == 0 and not result.report.truncated


def test_cells_without_a_feasible_molecule_assignment_are_listed_with_a_reason():
    lattice = TRICLINIC
    source = MolecularCrystal(lattice, [placed("CNO", CNO, np.eye(3), [3.0, 3.0, 3.0])])
    target = MolecularCrystal(
        lattice, [placed("OHH", WATER, np.eye(3), [3.0, 3.0, 3.0])]
    )
    result = enumerate_crystal_correspondences(source, target)
    assert result.candidates == ()
    assert [item.cell_rank for item in result.report.cell_rejections] == [0]
    assert "assignment" in result.report.cell_rejections[0].reason


def chain(period=3.8):
    """A one-dimensional chain whose last bond closes on the next cell."""
    return MolecularCrystal.from_ase(
        Atoms(
            "CNO",
            positions=[[0.0, 5.0, 5.0], [1.25, 5.8, 5.0], [2.5, 5.0, 5.0]],
            cell=[period, 10.0, 10.0],
            pbc=True,
        )
    )


def test_periodic_contacts_equal_cell_control_matches_the_fixed_cell_planner():
    source = chain()
    slide = FractionalAffineOperation.from_xyz("x,y,z+1/4")
    plan = build_symmetry_path_plan(source, slide)
    result = enumerate_crystal_correspondences(source, plan.target)
    first = result.candidates[0]
    ours = first.correspondence.molecule_matches[0]
    theirs = plan.provenance.correspondence.molecule_matches[0]
    np.testing.assert_array_equal(
        ours.atom_correspondence.source_to_target,
        theirs.atom_correspondence.source_to_target,
    )
    np.testing.assert_allclose(ours.proper_rotation, theirs.proper_rotation, atol=1e-9)
    np.testing.assert_allclose(
        ours.com_translation_cartesian, theirs.com_translation_cartesian, atol=1e-9
    )
    np.testing.assert_array_equal(
        ours.target_image_shift_fractional, theirs.target_image_shift_fractional
    )
    assert not first.alternatives[0].atom_mappings_enumerated
    assert first.alternatives[0].image_count == 1
    assert first.alternatives[0].uniqueness == "unknown"
    assert not first.alternatives[0].is_unique
    assert first.unresolved_molecules == (0,)
    assert first.ambiguous_molecules == ()
    # The cell is tetragonal. Settings that turn the chain about its own axis
    # keep the period and are candidates, as they are for finite molecules;
    # settings that reverse the chain cannot be matched and say so.
    for candidate in result.candidates:
        turn_of = candidate.correspondence.molecule_matches[0].proper_rotation
        np.testing.assert_allclose(turn_of[:, 0], [1.0, 0.0, 0.0], atol=1e-8)
        np.testing.assert_allclose(turn_of[0], [1.0, 0.0, 0.0], atol=1e-8)
    assert result.report.cell_rejections
    assert all(
        item.reason == "no feasible one-to-one molecule assignment"
        for item in result.report.cell_rejections
    )
    matched = len(result.candidates) + len(result.report.cell_rejections)
    assert matched == result.report.cells_evaluated


def test_periodic_contacts_follow_a_change_of_basis_into_the_source_cell():
    source = chain()
    inverse = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]])
    other_setting = source.transform_cell(matrix=inverse, wrap_mode="none")
    assert not np.allclose(other_setting.lattice, source.lattice)
    result = enumerate_crystal_correspondences(
        source, other_setting, config=CellCorrespondenceConfig(max_cell_strain=0.5)
    )
    best = result.candidates[0]
    np.testing.assert_array_equal(
        np.rint(best.cell.matrix).astype(int),
        np.linalg.inv(inverse).round().astype(int),
    )
    match = best.correspondence.molecule_matches[0]
    np.testing.assert_array_equal(match.atom_correspondence.source_to_target, [0, 1, 2])
    np.testing.assert_allclose(match.com_translation_cartesian, 0.0, atol=1e-8)
    np.testing.assert_allclose(match.proper_rotation, np.eye(3), atol=1e-8)


def test_result_is_json_serializable_and_carries_the_audit_trail():
    source, target, _ = variable_cell_pair()
    payload = enumerate_crystal_correspondences(source, target).to_dict()
    text = json.dumps(payload)
    assert json.loads(text)["report"]["truncated"] in (True, False)
    first = payload["candidates"][0]
    assert set(first) >= {
        "cell",
        "molecule_matches",
        "alternatives",
        "assignment_cost",
        "rigid_reachable",
    }
    assert set(first["cell"]) >= {"basis_matrix", "strain_norm", "lattice_rotation"}
    assert payload["config"]["max_basis_entry"] == 1


def test_explicit_basis_list_replaces_the_enumeration_and_flags_strain():
    source, target, truth = variable_cell_pair()
    wrong = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    config = CellCorrespondenceConfig(basis_matrices=[truth["basis"], wrong])
    result = enumerate_crystal_correspondences(source, target, config=config)
    assert result.report.cells_evaluated == 2
    assert not result.report.cells_truncated
    by_rank = {item.cell.rank: item for item in result.candidates}
    np.testing.assert_array_equal(np.rint(by_rank[0].cell.matrix), truth["basis"])
    assert by_rank[0].cell.within_strain_tolerance
    assert not by_rank[1].cell.within_strain_tolerance


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"max_basis_entry": 0}, "max_basis_entry"),
        ({"max_basis_entry": 9}, "must not exceed"),
        ({"max_candidates": 0}, "max_candidates"),
        ({"max_cell_strain": -1.0}, "max_cell_strain"),
        ({"image_window_angstrom": float("nan")}, "image_window"),
        ({"basis_matrices": [np.eye(3) * 2]}, "determinant"),
        ({"basis_matrices": [[[1.5, 0, 0], [0, 1, 0], [0, 0, 1]]]}, "integer"),
        ({"basis_matrices": [np.diag([1, 1, -1])]}, "determinant"),
        ({"basis_matrices": []}, "empty"),
    ],
)
def test_configuration_is_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CellCorrespondenceConfig(**kwargs)


def test_unusable_endpoints_raise_before_any_search():
    base = MolecularCrystal(CUBIC, [molecule("He", [[1.0, 1.0, 1.0]])])
    two = MolecularCrystal(
        CUBIC, [molecule("He", [[1.0, 1.0, 1.0]]), molecule("He", [[4.0, 4.0, 4.0]])]
    )
    with pytest.raises(ValueError, match="number of molecules"):
        enumerate_crystal_correspondences(base, two)
    slab = MolecularCrystal(
        CUBIC, [molecule("He", [[1.0, 1.0, 1.0]])], pbc=(True, True, False)
    )
    with pytest.raises(ValueError, match="all three axes"):
        enumerate_crystal_correspondences(slab, base)
    with pytest.raises(ValueError, match="all three axes"):
        enumerate_crystal_correspondences(base, slab)
    left_handed = MolecularCrystal(
        np.diag([8.0, 8.0, -8.0]), [molecule("He", [[1.0, 1.0, 1.0]])]
    )
    with pytest.raises(ValueError, match="right-handed"):
        enumerate_crystal_correspondences(base, left_handed)
    partial = molecule("OHH", WATER + [1, 1, 1])
    partial.set_array("occupancy", np.array([1.0, 0.5, 0.5]))
    disordered = MolecularCrystal(CUBIC, [partial])
    with pytest.raises(ValueError, match="resolve disorder"):
        enumerate_crystal_correspondences(disordered, disordered)
    allowed = enumerate_crystal_correspondences(
        disordered,
        disordered,
        config=CellCorrespondenceConfig(
            allow_partial_occupancy=True, basis_matrices=[IDENTITY]
        ),
    )
    assert allowed.candidates


def test_an_oversized_cell_search_is_refused_not_cut():
    source = MolecularCrystal(CUBIC, [molecule("He", [[1.0, 1.0, 1.0]])])
    target = MolecularCrystal(CUBIC, [molecule("He", [[1.5, 1.0, 1.0]])])
    config = CellCorrespondenceConfig(max_basis_entry=4, max_cell_strain=1.5)
    with pytest.raises(ValueError, match="basis combinations"):
        enumerate_crystal_correspondences(source, target, config=config)


@pytest.mark.parametrize(
    "rebase",
    [
        [[1, 2, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [3, 1, 0], [-2, 0, 1]],
    ],
)
def test_the_same_crystal_in_another_setting_is_found_with_default_bounds(rebase):
    """The entry bound applies between reduced cells, not between given ones."""
    source, _, _ = three_molecule_crystal()
    target = source.transform_cell(matrix=np.array(rebase), wrap_mode="none")
    result = enumerate_crystal_correspondences(source, target)
    best = result.candidates[0]
    expected = np.rint(np.linalg.inv(rebase)).astype(int)
    assert np.abs(expected).max() > 1  # outside the bound in the given setting
    np.testing.assert_array_equal(np.rint(best.cell.matrix).astype(int), expected)
    assert best.cell.strain_norm == pytest.approx(0.0, abs=1e-10)
    for match in best.correspondence.molecule_matches:
        assert match.target_molecule_index == match.source_molecule_index
        assert match.mass_weighted_rmsd_angstrom == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(
    "rebase", [np.eye(3, dtype=int), np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]])]
)
def test_periodic_contacts_follow_a_rigid_rotation_of_the_target(rebase):
    """The period is compared by shape, then the target is turned to fit it."""
    source = chain()
    rotation = turn([0.3, -0.2, 0.5])
    moved = source.transform_cell(matrix=rebase, wrap_mode="none").to_ase()
    target = MolecularCrystal.from_ase(
        Atoms(
            moved.get_chemical_symbols(),
            positions=moved.positions @ rotation,
            cell=np.array(moved.cell) @ rotation,
            pbc=True,
        )
    )
    result = enumerate_crystal_correspondences(
        source, target, config=CellCorrespondenceConfig(max_cell_strain=0.5)
    )
    best = result.candidates[0]
    match = best.correspondence.molecule_matches[0]
    assert best.cell.strain_norm == pytest.approx(0.0, abs=1e-10)
    assert match.mass_weighted_rmsd_angstrom == pytest.approx(0.0, abs=1e-8)
    # `lattice_rotation` carries the frame change, so the molecule, seen in the
    # source frame, has not turned.
    np.testing.assert_allclose(best.cell.lattice_rotation, rotation, atol=1e-8)
    np.testing.assert_allclose(match.proper_rotation, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(match.com_translation_cartesian, 0.0, atol=1e-8)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_atom_positions_are_refused(bad):
    source, _, _ = three_molecule_crystal()
    target, _, _ = three_molecule_crystal()
    target.molecules[0].positions[0, 0] = bad
    with pytest.raises(ValueError, match="positions must be finite"):
        enumerate_crystal_correspondences(source, target)
    with pytest.raises(ValueError, match="positions must be finite"):
        enumerate_crystal_correspondences(target, source)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"allow_partial_occupancy": "no"}, "allow_partial_occupancy"),
        ({"max_candidates": None}, "max_candidates"),
        ({"max_candidates": True}, "max_candidates"),
        ({"max_cell_candidates": float("inf")}, "max_cell_candidates"),
        ({"max_cell_strain": True}, "max_cell_strain"),
        ({"image_window_angstrom": None}, "image_window"),
    ],
)
def test_configuration_refuses_non_numbers_with_value_error(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CellCorrespondenceConfig(**kwargs)
