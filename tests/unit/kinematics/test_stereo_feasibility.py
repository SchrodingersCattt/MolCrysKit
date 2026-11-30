"""Scale-independent stereo guards for rigidly transported ring branches."""

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import STEREOCHEMISTRY_CONFIG
from molcrys_kit.kinematics._stereo_geometry import _NormalizedStereoVolume
from molcrys_kit.kinematics.constraints import constraint_residuals
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.kinematics.observables import GeometrySnapshot, GeometryTangent
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.structures.molecule import CrystalMolecule


def _points(angle):
    """Six 1.5 A edges; the central angle varies while all bonds stay exact."""
    r = 1.5
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([r, 0.0, 0.0])
    p2 = np.array([r, r, 0.0])
    p5 = np.array([-r * np.cos(angle), r * np.sin(angle), 0.0])
    p4 = p5 + [0.0, r, 0.0]
    vector = p4 - p2
    distance = np.linalg.norm(vector)
    midpoint = (p2 + p4) / 2
    height = np.sqrt(max(0.0, r * r - distance * distance / 4))
    p3 = midpoint + height * np.array([-vector[1], vector[0], 0.0]) / distance
    return np.array([p0, p1, p2, p3, p4, p5])


def _molecule(ring, branches=()):
    branches = tuple(
        (int(index), np.asarray(point, dtype=float), element)
        for index, point, element in branches
    )
    positions = (
        np.vstack([ring, *(point for _, point, _ in branches)]) if branches else ring
    )
    atoms = Atoms(
        "C6" + "".join(element for _, _, element in branches), positions=positions
    )
    molecule = CrystalMolecule(atoms, check_pbc=False)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(atoms)))
    graph.add_edges_from((index, (index + 1) % 6) for index in range(6))
    graph.add_edges_from((pivot, 6 + i) for i, (pivot, _, _) in enumerate(branches))
    molecule._graph = graph
    return molecule


def _state_for_ring(ring, points):
    """Place a desired exact-bond shape in the chart's rigid-motion gauge."""
    model = ring.model
    reference = model.reference_state()
    reference_positions = model.view.positions[:6]
    source = reference_positions - reference_positions.mean(axis=0)
    desired = np.asarray(points) - np.mean(points, axis=0)
    left, _, right = np.linalg.svd(desired.T @ source)
    desired = desired @ (left @ np.diag([1, 1, np.linalg.det(left @ right)]) @ right)
    difference = desired - source
    basis = model.body(ring.body_id).geometry.basis
    coefficients = np.einsum("kij,ij->k", basis, difference)
    assert np.allclose(
        np.einsum("kij,k->ij", basis, coefficients), difference, atol=1e-10
    )
    values = reference.as_array()
    values[model.layout.slice_for("mode:ring_shape")] = coefficients
    return model.state_from_array(values)


def _stereo_constraints(model, state, prefix="stereo_"):
    return [
        item
        for item in constraint_residuals(model, state, model.invariants)
        if item.name.startswith(prefix)
    ]


def test_normalized_volume_is_scale_independent_and_has_consistent_derivatives():
    ids = ("a", "b", "c", "d")
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 1.2, 0.0], [0.3, 0.1, 0.8]]
    )
    direction = np.array(
        [[0.2, 0.1, -0.2], [0.1, -0.3, 0.2], [-0.1, 0.2, 0.3], [0.3, -0.2, 0.1]]
    )
    observable = _NormalizedStereoVolume(ids)
    values = []
    for scale in (0.01, 1.0, 100.0):
        snapshot = GeometrySnapshot(ids, scale * points)
        tangent = GeometryTangent(scale * direction)
        values.append(observable.value(snapshot)[0])
        step = 1e-6
        plus = GeometrySnapshot(ids, scale * (points + step * direction))
        minus = GeometrySnapshot(ids, scale * (points - step * direction))
        numeric = (observable.value(plus) - observable.value(minus)) / (2 * step)
        analytic = observable.jvp(snapshot, tangent)
        assert analytic == pytest.approx(numeric, rel=1e-6, abs=1e-8)
        vjp = observable.vjp(snapshot, np.array([1.0]))
        assert np.sum(vjp.positions * tangent.positions) == pytest.approx(analytic[0])
    assert values == pytest.approx([values[0]] * len(values))


@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("neighbor_count", [3, 4])
def test_near_planar_reference_is_rejected_at_each_scale(scale, neighbor_count):
    ring = _points(0.9) * scale
    directions = [np.array([-1.0, -0.6, 0.0001]), np.array([0.6, -1.0, -0.0001])]
    branches = [
        (0, scale * direction, element)
        for direction, element in zip(directions[: neighbor_count - 2], "FH")
    ]
    with pytest.raises(
        KinematicError, match="degenerate reference volume after normalization"
    ):
        build_ring_model(
            _molecule(ring, branches), RingPolicy(range(6), stereo_centers=(0,))
        )


@pytest.mark.parametrize(
    "branches,target_angle",
    [
        ([(0, [-1.0, -0.6, 0.8], "F")], 0.0001),
        (
            [
                (
                    0,
                    [0.8196499543199119, -0.25179972793063893, -1.106693656527145],
                    "F",
                ),
                (
                    0,
                    [-0.8746831429890314, 0.15122938481717177, -0.6496607364914779],
                    "H",
                ),
            ],
            0.30060074074911786,
        ),
    ],
)
def test_each_frame_rejects_near_planarity_with_all_ring_bonds_exact(
    branches, target_angle
):
    ring = build_ring_model(
        _molecule(_points(0.9), branches),
        RingPolicy(range(6), stereo_centers=(0,), angle_policy="free"),
    )
    model = ring.model
    reference = model.reference_state()
    assert all(not item.violated() for item in _stereo_constraints(model, reference))
    state = _state_for_ring(ring, _points(target_angle))
    guard_reports = _stereo_constraints(model, state)
    assert guard_reports and any(item.violated() for item in guard_reports)
    assert all(
        not item.violated()
        for item in constraint_residuals(model, state, model.invariants)
        if item.name.startswith("ring_bond_")
    )
    report = validate_kinematic_path(
        interpolate_kinematic(model, state, state, n_images=2)
    )
    assert not report.accepted
    assert {check.name for check in report.failures} == {"constraint_satisfaction"}


def test_four_neighbor_flip_violates_every_reference_anchor():
    branches = [
        (0, [0.8196499543199119, -0.25179972793063893, -1.106693656527145], "F"),
        (0, [-0.8746831429890314, 0.15122938481717177, -0.6496607364914779], "H"),
    ]
    ring = build_ring_model(
        _molecule(_points(0.9), branches),
        RingPolicy(range(6), stereo_centers=(0,), angle_policy="free"),
    )
    model = ring.model
    state = _state_for_ring(ring, _points(0.28))
    assert all(item.violated() for item in _stereo_constraints(model, state))
    assert not validate_kinematic_path(
        interpolate_kinematic(model, state, state, n_images=2)
    ).accepted


def test_actual_cip_indeterminate_reference_is_refused():
    from molcrys_kit.chemistry.models import (
        BondKind,
        ChemicalAtom,
        ChemicalBond,
        Embedding,
        FiniteChemicalEntity,
    )
    from molcrys_kit.chemistry.stereo import assign_stereochemistry

    angle = np.arange(6) * np.pi / 3
    points = np.column_stack((1.5 * np.cos(angle), 1.5 * np.sin(angle), np.zeros(6)))
    branches = [
        (0, points[0] + [1.3, 0.6, 0.0], "F"),
        (0, points[0] + [0.8, -0.7, 0.0001], "H"),
    ]
    molecule = _molecule(points, branches)
    # A heteroatom makes the two ring ligands constitutionally distinct.
    molecule.numbers[2] = 7
    ids = tuple(f"m0:a{index}" for index in range(len(molecule)))
    atoms = tuple(
        ChemicalAtom(atom_id, element, stereochemistry="R" if index == 0 else None)
        for index, (atom_id, element) in enumerate(
            zip(ids, molecule.get_chemical_symbols())
        )
    )
    bonds = tuple(
        ChemicalBond(ids[int(i)], ids[int(j)], order=1.0, kind=BondKind.COVALENT)
        for i, j in molecule.get_graph().edges()
    )
    embedding = Embedding(
        tuple(
            (atom_id, tuple(position))
            for atom_id, position in zip(ids, molecule.positions)
        )
    )
    molecule.chemical_entity = FiniteChemicalEntity("example", atoms, bonds, embedding)
    descriptor = assign_stereochemistry(molecule.chemical_entity).for_atom(ids[0])
    assert descriptor.descriptor is None
    assert (
        abs(descriptor.signed_volume)
        < STEREOCHEMISTRY_CONFIG["MIN_NORMALIZED_TETRAHEDRAL_VOLUME"]
    )
    with pytest.raises(
        KinematicError, match="degenerate reference volume after normalization"
    ):
        build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))


def _typed_double_bond_molecule(ring, branches=()):
    from molcrys_kit.chemistry.models import (
        BondKind,
        ChemicalAtom,
        ChemicalBond,
        FiniteChemicalEntity,
    )

    molecule = _molecule(ring, branches)
    ids = tuple(f"m0:a{index}" for index in range(len(molecule)))
    atoms = tuple(
        ChemicalAtom(atom_id, element)
        for atom_id, element in zip(ids, molecule.get_chemical_symbols())
    )
    bonds = tuple(
        ChemicalBond(
            ids[int(i)],
            ids[int(j)],
            order=2.0 if {i, j} == {2, 3} else 1.0,
            kind=BondKind.COVALENT,
            stereochemistry="Z" if {i, j} == {2, 3} else None,
        )
        for i, j in molecule.get_graph().edges()
    )
    molecule.chemical_entity = FiniteChemicalEntity("alkene", atoms, bonds)
    return molecule


_EZ_AMBIGUOUS_POINTS = np.array(
    [
        [0.03240295510467153, 0.08713334671695927, 0.1126874922050628],
        [1.368366085101637, 0.222155421946857, -0.5558718238764793],
        [1.4675574944119159, 1.4279362855111981, 0.33083758732572094],
        [-0.022072293935175652, 1.5299311505802455, 0.47436512892342275],
        [-0.6821746759775317, 2.4367225139412896, -0.5216239738295387],
        [-1.0289094695175105, 1.1461020101859003, 0.15960558925181156],
    ]
)


def test_ez_near_orthogonal_is_rejected_at_reference_and_each_frame():
    ring = build_ring_model(
        _typed_double_bond_molecule(_points(0.9)),
        RingPolicy(range(6), angle_policy="free"),
    )
    model = ring.model
    state = _state_for_ring(ring, _EZ_AMBIGUOUS_POINTS)
    guards = [item for item in model.invariants if item.name.startswith("bond_stereo_")]
    assert len(guards) == 1
    value = guards[0].observable.value(GeometrySnapshot.from_state(model, state))[0]
    assert 0 < abs(value) < STEREOCHEMISTRY_CONFIG["MIN_DOUBLE_BOND_SIDE_COSINE"]
    assert all(
        not item.violated()
        for item in constraint_residuals(model, state, model.invariants)
        if item.name.startswith("ring_bond_")
    )
    report = validate_kinematic_path(
        interpolate_kinematic(model, state, state, n_images=2)
    )
    assert not report.accepted
    assert {check.name for check in report.failures} == {"constraint_satisfaction"}
    molecule = _typed_double_bond_molecule(_EZ_AMBIGUOUS_POINTS)
    with pytest.raises(
        UnsupportedStructureError, match="ambiguous explicit ligand pair"
    ):
        build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))


def test_ez_checks_every_explicit_ligand_pair():
    points = _points(0.9)
    axis = points[3] - points[2]
    axis /= np.linalg.norm(axis)
    left = points[1] - points[2]
    left -= np.dot(left, axis) * axis
    left /= np.linalg.norm(left)
    right = points[4] - points[3]
    right -= np.dot(right, axis) * axis
    right /= np.linalg.norm(right)
    branches = [(2, points[2] - 1.4 * left, "F"), (3, points[3] - 1.1 * right, "H")]
    ring = build_ring_model(
        _typed_double_bond_molecule(points, branches),
        RingPolicy(range(6), angle_policy="free"),
    )
    guards = [
        item for item in ring.model.invariants if item.name.startswith("bond_stereo_")
    ]
    assert len(guards) == 4
    assert len({item.name for item in guards}) == 4
    assert all(
        not item.violated()
        for item in _stereo_constraints(
            ring.model, ring.model.reference_state(), "bond_stereo_"
        )
    )
    branches[0] = (2, points[2] + [0.0, 0.0, 1.4], "F")
    with pytest.raises(
        UnsupportedStructureError, match="ambiguous explicit ligand pair"
    ):
        build_ring_model(
            _typed_double_bond_molecule(points, branches),
            RingPolicy(range(6), angle_policy="free"),
        )
    branches[0] = (2, points[2] - 1.4 * axis, "F")
    with pytest.raises(
        UnsupportedStructureError, match="degenerate explicit ligand pair"
    ):
        build_ring_model(
            _typed_double_bond_molecule(points, branches),
            RingPolicy(range(6), angle_policy="free"),
        )
