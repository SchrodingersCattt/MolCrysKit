"""Analytic equal-bond planar-to-chair counterexample for a declared C=C.

This synthetic, nonperiodic fixture has explicit H atoms and a declared finite
bond graph. It is a controlled geometry, not a relaxed or experimental molecule.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.analysis.sanity_check import (
    _SINGLE_CRYSTAL_CHECKS,
    check_topology_preservation,
    sanity_check,
)
from molcrys_kit.chemistry.models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    FiniteChemicalEntity,
)
from molcrys_kit.kinematics.constraints import constraint_residuals
from molcrys_kit.kinematics.observables import DihedralAngle, GeometrySnapshot
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.structures.molecule import CrystalMolecule

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


_BOND_A = 1.4


def _ring_points(height, bond_length=_BOND_A):
    """All six edges equal bond_length for any |height| < bond_length / 2."""
    angles = np.arange(6) * (np.pi / 3)
    radius = np.sqrt(bond_length**2 - 4 * height**2)
    return np.column_stack(
        (
            radius * np.cos(angles),
            radius * np.sin(angles),
            height * (-1.0) ** np.arange(6),
        )
    )


def _molecule(label):
    ring = _ring_points(0.0)
    positions = list(ring)
    symbols = ["C"] * 6
    attachments = []
    # F/F and F/H set opposite ligand priorities while the ring remains cis.
    for index, symbol in ((0, "F"), (1, "H" if label == "E" else "F")):
        radial = ring[index] / np.linalg.norm(ring[index])
        positions.append(ring[index] + (1.35 if symbol == "F" else 1.09) * radial)
        symbols.append(symbol)
        attachments.append((index, len(symbols) - 1))
    for index in range(2, 6):
        radial = ring[index] / np.linalg.norm(ring[index])
        for sign in (-1.0, 1.0):
            direction = radial / np.sqrt(3) + [0.0, 0.0, sign * np.sqrt(2 / 3)]
            positions.append(ring[index] + 1.09 * direction)
            symbols.append("H")
            attachments.append((index, len(symbols) - 1))
    atoms = Atoms(
        symbols, positions=np.asarray(positions) + 10.0, cell=[20, 20, 20], pbc=False
    )
    molecule = CrystalMolecule(atoms, check_pbc=False)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(atoms)))
    ring_edges = [(index, (index + 1) % 6) for index in range(6)]
    graph.add_edges_from((*ring_edges, *attachments))
    molecule._graph = graph
    ids = tuple(f"m0:a{index}" for index in range(len(atoms)))
    typed = tuple(
        ChemicalAtom(atom_id, symbol) for atom_id, symbol in zip(ids, symbols)
    )
    bonds = tuple(
        ChemicalBond(
            ids[first],
            ids[second],
            order=2.0 if (first, second) == (0, 1) else 1.0,
            kind=BondKind.COVALENT,
            stereochemistry=label if (first, second) == (0, 1) else None,
        )
        for first, second in (*ring_edges, *attachments)
    )
    molecule.chemical_entity = FiniteChemicalEntity("analytic_ring", typed, bonds)
    return molecule


def _state_for_ring(ring, target):
    """Align the analytic shape to the Cartesian chart gauge without fitting."""
    model = ring.model
    source = model.view.positions[:6]
    source = source - source.mean(axis=0)
    desired = target - target.mean(axis=0)
    left, _, right = np.linalg.svd(desired.T @ source)
    rotation = left @ np.diag([1, 1, np.linalg.det(left @ right)]) @ right
    delta = desired @ rotation - source
    basis = model.body(ring.body_id).geometry.basis
    coordinates = np.einsum("kij,ij->k", basis, delta)
    np.testing.assert_allclose(
        np.einsum("kij,k->ij", basis, coordinates), delta, atol=1e-10, rtol=0
    )
    values = model.reference_state().as_array()
    values[model.layout.slice_for("mode:ring_shape")] = coordinates
    return model.state_from_array(values)


def _observations(ring, state):
    model = ring.model
    reference = model.reference_state()
    ids = ring.atom_ids
    angle = DihedralAngle(ids[5], ids[0], ids[1], ids[2])
    initial = angle.value(GeometrySnapshot.from_state(model, reference))
    final = angle.value(GeometrySnapshot.from_state(model, state))
    delta = float(angle.residual(final, initial)[0])
    positions = model.forward(state)[:6]
    lengths = np.linalg.norm(np.roll(positions, -1, axis=0) - positions, axis=1)
    return initial[0], final[0], delta, lengths


@pytest.mark.parametrize("hand", [-1, 1])
def test_original_1_5_angstrom_counterexample_is_analytically_exact(hand):
    initial = _ring_points(0.0, 1.5)
    final = _ring_points(hand * 0.25, 1.5)
    np.testing.assert_allclose(
        np.linalg.norm(final[:, :2], axis=1), np.sqrt(2), atol=1e-14, rtol=0
    )
    for points in (initial, final):
        np.testing.assert_allclose(
            np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1),
            np.full(6, 1.5),
            atol=1e-14,
            rtol=0,
        )
    ids = tuple(str(index) for index in range(6))
    angle = DihedralAngle(ids[5], ids[0], ids[1], ids[2])
    before = angle.value(GeometrySnapshot(ids, initial, None, (False,) * 3))
    after = angle.value(GeometrySnapshot(ids, final, None, (False,) * 3))
    assert angle.residual(after, before)[0] == pytest.approx(
        hand * np.pi / 3, abs=1e-12, rel=0
    )


@pytest.mark.parametrize("label", ["E", "Z"])
def test_explicit_ez_labels_match_opposite_or_same_priority_sides(label):
    molecule = _molecule(label)
    symbols = molecule.get_chemical_symbols()
    assert symbols[6] == "F" and symbols[5] == "C"  # F > C on atom 0
    high_second = 2 if label == "E" else 7
    low_second = 7 if label == "E" else 2
    from ase.data import atomic_numbers

    assert atomic_numbers[symbols[high_second]] > atomic_numbers[symbols[low_second]]
    axis = molecule.positions[1] - molecule.positions[0]
    first_side = np.cross(axis, molecule.positions[6] - molecule.positions[0])
    second_side = np.cross(
        axis, molecule.positions[high_second] - molecule.positions[1]
    )
    side_product = float(np.dot(first_side, second_side))
    if label == "E":
        assert side_product < 0
    else:
        assert side_product > 0


def test_synthetic_cif_matches_the_analytic_reference_and_enforces_the_guard():
    from molcrys_kit.io.cif import read_mol_crystal

    filename = (
        Path(__file__).resolve().parents[2]
        / "data/cif/synthetic_analytic_unsaturated_ring.cif"
    )
    crystal = read_mol_crystal(str(filename))
    molecule = crystal.molecules[0]
    reference = _molecule(None)
    assert molecule.get_chemical_symbols() == reference.get_chemical_symbols()
    np.testing.assert_allclose(
        molecule.positions, reference.positions, atol=1e-10, rtol=0
    )
    ring = build_ring_model(crystal, RingPolicy(range(6)))
    bond = ring.model.provenance["ring_unsaturation_bonds"][0]
    assert bond["classification"] == "double" and bond["action"] == "reference_guard"
    state = _state_for_ring(ring, _ring_points(_BOND_A / 6))
    _, _, delta, lengths = _observations(ring, state)
    assert delta == pytest.approx(np.pi / 3, abs=1e-12, rel=0)
    np.testing.assert_allclose(lengths, _BOND_A, atol=1e-12, rtol=0)
    path = interpolate_kinematic(
        ring.model, ring.model.reference_state(), state, n_images=2
    )
    report = validate_kinematic_path(path)
    assert not report.accepted and not report.check("constraint_satisfaction").passed


@pytest.mark.parametrize("label", [None, "E", "Z"])
@pytest.mark.parametrize("hand", [-1, 1])
def test_planar_to_chair_default_rejects_60_degree_double_bond_twist(label, hand):
    molecule = _molecule(label)
    ring = build_ring_model(molecule, RingPolicy(range(6)))
    state = _state_for_ring(ring, _ring_points(hand * _BOND_A / 6))
    initial, final, delta, lengths = _observations(ring, state)
    np.testing.assert_allclose(lengths, _BOND_A, atol=1e-12, rtol=0)
    achieved = ring.model.forward(state)
    for first, second in molecule._graph.edges:
        before = np.linalg.norm(molecule.positions[first] - molecule.positions[second])
        after = np.linalg.norm(achieved[first] - achieved[second])
        assert after == pytest.approx(before, abs=1e-12, rel=0)
    assert initial == pytest.approx(0.0, abs=1e-12, rel=0)
    assert delta == pytest.approx(hand * np.pi / 3, abs=1e-12, rel=0)
    assert final == pytest.approx(hand * np.pi / 3, abs=1e-12, rel=0)
    ids = ring.atom_ids
    branch_angle = DihedralAngle(ring.model.atom_ids[6], ids[0], ids[1], ids[2])
    reference = GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    current = GeometrySnapshot.from_state(ring.model, state)
    reference_angle = branch_angle.value(reference)
    final_angle = branch_angle.value(current)
    assert abs(abs(reference_angle[0]) - np.pi) < 1e-12
    assert final_angle[0] == pytest.approx(-hand * 2 * np.pi / 3, abs=1e-12, rel=0)
    assert branch_angle.residual(final_angle, reference_angle)[0] == pytest.approx(
        hand * np.pi / 3, abs=1e-12, rel=0
    )
    reports = constraint_residuals(ring.model, state, ring.model.invariants)
    assert all(
        not item.violated() for item in reports if item.name.startswith("ring_bond_")
    )
    assert any(
        item.violated() for item in reports if item.name.startswith("ring_unsaturated_")
    )
    if label is not None:
        stereo = [item for item in reports if item.name.startswith("bond_stereo_")]
        assert stereo and all(not item.violated() for item in stereo)
    path = interpolate_kinematic(
        ring.model, ring.model.reference_state(), state, n_images=2
    )
    report = validate_kinematic_path(path)
    assert not report.accepted
    assert not report.check("constraint_satisfaction").passed


@pytest.mark.parametrize("label", [None, "E", "Z"])
@pytest.mark.parametrize(
    "bound,accepted",
    [(np.deg2rad(59.9), False), (np.deg2rad(60.1), True), (None, True)],
)
@pytest.mark.parametrize("hand", [-1, 1])
def test_explicit_torsion_bound_and_free_policy(label, bound, accepted, hand):
    molecule = _molecule(label)
    options = (
        {"unsaturated_torsion_policy": "free"}
        if bound is None
        else {"unsaturated_torsion_max_deviation_rad": bound}
    )
    ring = build_ring_model(
        molecule, RingPolicy(range(6), angle_policy="free", **options)
    )
    record = ring.model.provenance["ring_unsaturation_bonds"][0]
    assert record["classification"] == "double"
    assert record["action"] == (
        "explicitly_unrestricted" if bound is None else "bounded_deviation"
    )
    state = _state_for_ring(ring, _ring_points(hand * _BOND_A / 6))
    _, _, delta, lengths = _observations(ring, state)
    assert delta == pytest.approx(hand * np.pi / 3, abs=1e-12, rel=0)
    np.testing.assert_allclose(lengths, _BOND_A, atol=1e-12, rtol=0)
    path = interpolate_kinematic(
        ring.model, ring.model.reference_state(), state, n_images=2
    )
    report = validate_kinematic_path(path)
    assert report.accepted is accepted, report.summary()


@pytest.mark.parametrize("label", [None, "E", "Z"])
def test_analytic_reference_runs_full_sanity_suite_with_explicit_hydrogens(label):
    """Geometry-only checks do not establish planarity, energy or crystal packing."""
    molecule = _molecule(label)
    reference = molecule.get_chemical_formula(mode="hill")
    report = sanity_check(
        molecule, profile="complete-crystal", reference_formula=reference
    )
    names = [item.name for item in report.results]
    assert names == list(_SINGLE_CRYSTAL_CHECKS)
    assert "intramolecular_overlap" in names
    assert "covalent_degree" in names
    assert report.passed, report.summary()
    ring = build_ring_model(
        molecule, RingPolicy(range(6), unsaturated_torsion_policy="free")
    )
    state = _state_for_ring(ring, _ring_points(_BOND_A / 6))
    chair = molecule.copy()
    chair.positions[:] = ring.model.forward(state)
    chair_report = sanity_check(
        chair, profile="complete-crystal", reference_formula=reference
    )
    chair_names = [item.name for item in chair_report.results]
    assert chair_names == list(_SINGLE_CRYSTAL_CHECKS)
    assert "intramolecular_overlap" in chair_names
    assert "covalent_degree" in chair_names
    assert chair_report.passed, chair_report.summary()
    assert check_topology_preservation(molecule, chair).passed
