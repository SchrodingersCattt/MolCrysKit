"""Recorded unsaturated ring bonds constrain reference-relative geometry."""

from dataclasses import replace
from io import StringIO
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.chemistry.models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    CrystalChemistry,
    FiniteChemicalEntity,
    InferenceStatus,
)
from molcrys_kit.kinematics.constraints import constraint_residuals
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.kinematics.observables import GeometrySnapshot, GeometryTangent
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import KinematicPath, interpolate_kinematic
from molcrys_kit.structures.molecule import CrystalMolecule
from molcrys_kit.utils.geometry import rotation_exp_vector

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _points(angle):
    r = 1.5
    p0, p1, p2 = (
        np.array([0.0, 0.0, 0.0]),
        np.array([r, 0.0, 0.0]),
        np.array([r, r, 0.0]),
    )
    p5 = np.array([-r * np.cos(angle), r * np.sin(angle), 0.0])
    p4 = p5 + [0.0, r, 0.0]
    v = p4 - p2
    distance = np.linalg.norm(v)
    p3 = (p2 + p4) / 2 + np.sqrt(max(0.0, r * r - distance * distance / 4)) * np.array(
        [-v[1], v[0], 0.0]
    ) / distance
    return np.array([p0, p1, p2, p3, p4, p5])


_TWISTED_POINTS = np.array(
    [
        [0.03240295510467153, 0.08713334671695927, 0.1126874922050628],
        [1.368366085101637, 0.222155421946857, -0.5558718238764793],
        [1.4675574944119159, 1.4279362855111981, 0.33083758732572094],
        [-0.022072293935175652, 1.5299311505802455, 0.47436512892342275],
        [-0.6821746759775317, 2.4367225139412896, -0.5216239738295387],
        [-1.0289094695175105, 1.1461020101859003, 0.15960558925181156],
    ]
)


def _molecule(kind="double", *, typed=True):
    molecule = CrystalMolecule(Atoms("C6", positions=_points(0.9)), check_pbc=False)
    graph = nx.Graph()
    graph.add_nodes_from(range(6))
    graph.add_edges_from((i, (i + 1) % 6) for i in range(6))
    molecule._graph = graph
    if typed:
        ids = tuple(f"m0:a{i}" for i in range(6))
        atoms = tuple(ChemicalAtom(atom_id, "C") for atom_id in ids)
        bonds = []
        for i in range(6):
            order, aromatic = 1.0, False
            if kind == "double" and i == 2:
                order = 2.0
            elif kind == "aromatic":
                order, aromatic = 1.5, True
            elif kind == "delocalized" and i == 2:
                order = 1.5
            elif kind == "triple" and i == 2:
                order = 3.0
            elif kind == "unknown" and i == 2:
                order = None
            bonds.append(
                ChemicalBond(
                    ids[i],
                    ids[(i + 1) % 6],
                    order=order,
                    aromatic=aromatic,
                    kind=BondKind.COVALENT,
                )
            )
        molecule.chemical_entity = FiniteChemicalEntity(
            "synthetic", atoms, tuple(bonds)
        )
    return molecule


def _state_for_ring(ring, target):
    model = ring.model
    initial = model.reference_state()
    positions = model.view.positions[
        [model.global_index(atom_id) for atom_id in ring.atom_ids]
    ]
    source = positions - positions.mean(axis=0)
    desired = np.asarray(target) - np.asarray(target).mean(axis=0)
    left, _, right = np.linalg.svd(desired.T @ source)
    desired = desired @ (left @ np.diag([1, 1, np.linalg.det(left @ right)]) @ right)
    delta = desired - source
    basis = model.body(ring.body_id).geometry.basis
    coordinates = np.einsum("kij,ij->k", basis, delta)
    np.testing.assert_allclose(
        np.einsum("kij,k->ij", basis, coordinates), delta, atol=1e-10
    )
    values = initial.as_array()
    values[model.layout.slice_for("mode:ring_shape")] = coordinates
    return model.state_from_array(values)


def _report(ring, state):
    path = interpolate_kinematic(ring.model, state, state, n_images=2)
    return path, validate_kinematic_path(path)


@pytest.mark.parametrize("kind", ["double", "aromatic", "delocalized"])
def test_unlabeled_non_single_bond_rejects_twisted_nonzero_cp(kind):
    molecule = _molecule(kind)
    assert all(bond.stereochemistry is None for bond in molecule.chemical_entity.bonds)
    ring = build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))
    reference = ring.model.reference_state()
    state = _state_for_ring(ring, _TWISTED_POINTS)
    original_cp = ring.observable.value(
        GeometrySnapshot.from_state(ring.model, reference)
    )
    moved_cp = ring.observable.value(GeometrySnapshot.from_state(ring.model, state))
    assert np.linalg.norm(moved_cp - original_cp) > 1.0
    constraints = constraint_residuals(ring.model, state, ring.model.invariants)
    assert all(
        not item.violated()
        for item in constraints
        if item.name.startswith("ring_bond_")
    )
    assert any(
        item.violated()
        for item in constraints
        if item.name.startswith("ring_unsaturated_")
    )
    path, report = _report(ring, state)
    assert not report.accepted
    assert {item.name for item in report.failures} == {"constraint_satisfaction"}
    metadata = path_to_ase_images(path)[-1].info
    assert metadata["kinematic_ring_unsaturation_verified"] is False
    assert metadata["kinematic_ring_unsaturated_torsion_policy"] == "reference"
    assert any(
        record["classification"] == kind
        for record in metadata["kinematic_ring_unsaturation_bonds"]
    )


def test_explicit_free_and_bounded_torsions_are_honored_and_reported():
    molecule = _molecule()
    free = build_ring_model(
        molecule,
        RingPolicy(range(6), angle_policy="free", unsaturated_torsion_policy="free"),
    )
    free_state = _state_for_ring(free, _TWISTED_POINTS)
    path, report = _report(free, free_state)
    assert report.accepted
    assert not any(
        item.name.startswith("ring_unsaturated_") for item in free.model.invariants
    )
    assert any("explicitly disabled" in warning for warning in free.model.warnings)
    free_info = path_to_ase_images(path)[0].info
    assert free_info["kinematic_ring_unsaturation_verified"] is False
    assert any(
        item["action"] == "explicitly_unrestricted"
        for item in free_info["kinematic_ring_unsaturation_bonds"]
    )
    strict = build_ring_model(
        molecule,
        RingPolicy(
            range(6), angle_policy="free", unsaturated_torsion_max_deviation_rad=0.5
        ),
    )
    assert not _report(strict, _state_for_ring(strict, _TWISTED_POINTS))[1].accepted
    permissive = build_ring_model(
        molecule,
        RingPolicy(
            range(6), angle_policy="free", unsaturated_torsion_max_deviation_rad=2.0
        ),
    )
    state = _state_for_ring(permissive, _TWISTED_POINTS)
    assert _report(permissive, state)[1].accepted
    assert (
        permissive.model.provenance["ring_unsaturation_bonds"][2]["action"]
        == "bounded_deviation"
    )
    guard = next(
        item
        for item in permissive.model.invariants
        if item.name.startswith("ring_unsaturated_")
    )
    assert guard.kind.value == "inequality"
    assert guard.units == ("rad",)
    snap = GeometrySnapshot.from_state(permissive.model, state)
    direction = np.random.default_rng(7).normal(size=snap.positions.shape)
    tangent = GeometryTangent(direction)
    step = 1e-6
    plus = GeometrySnapshot(
        snap.atom_ids, snap.positions + step * direction, snap.lattice, snap.pbc
    )
    minus = GeometrySnapshot(
        snap.atom_ids, snap.positions - step * direction, snap.lattice, snap.pbc
    )
    numerical = (guard.observable.value(plus) - guard.observable.value(minus)) / (
        2 * step
    )
    analytic = guard.observable.jvp(snap, tangent)
    np.testing.assert_allclose(analytic, numerical, atol=1e-7, rtol=1e-6)
    cotangent = guard.observable.vjp(snap, np.array([1.0]))
    assert np.sum(cotangent.positions * direction) == pytest.approx(
        analytic[0], abs=1e-10
    )


def test_tiny_positive_bound_is_enforced_across_dihedral_branch_cut():
    bound = 1e-9
    ring = build_ring_model(
        _molecule(),
        RingPolicy(
            range(6), angle_policy="free", unsaturated_torsion_max_deviation_rad=bound
        ),
    )
    model = ring.model
    reference = model.reference_state()
    upper = next(item for item in model.invariants if item.name.endswith("_upper"))
    angle = upper.observable.observable
    reference_angle = angle.value(GeometrySnapshot.from_state(model, reference))[0]
    assert abs(abs(reference_angle) - np.pi) < 1e-12
    basis = model.body(ring.body_id).geometry.basis
    cartesian_direction = np.zeros((6, 3))
    cartesian_direction[4, 2] = 1.0
    mode_direction = np.einsum("kij,ij->k", basis, cartesian_direction)
    block = model.layout.slice_for("mode:ring_shape")

    def state_at(amount):
        values = reference.as_array()
        values[block] = amount * mode_direction
        return model.state_from_array(values)

    def measured(state):
        raw = angle.value(GeometrySnapshot.from_state(model, state))
        return float(angle.residual(raw, np.array([reference_angle]))[0]), float(raw[0])

    slope = measured(state_at(1e-6))[0] / 1e-6
    assert abs(slope) > 0.1
    crossed = False
    for target_delta, accepted in (
        (-1.01e-9, False),
        (-0.99e-9, True),
        (0.99e-9, True),
        (1.01e-9, False),
    ):
        state = state_at(target_delta / slope)
        actual_delta, raw_angle = measured(state)
        # Each probe is 1% from the bound. The placement through a finite-
        # difference slope and atan2 round-off must stay far below that margin,
        # and the probe must land on its intended side of the bound.
        assert np.sign(actual_delta) == np.sign(target_delta)
        assert abs(actual_delta - target_delta) <= 1e-3 * abs(target_delta)
        if accepted:
            assert abs(actual_delta) < bound
        else:
            assert abs(actual_delta) > bound
        crossed |= np.sign(raw_angle) != np.sign(reference_angle)
        _, report = _report(ring, state)
        assert report.accepted is accepted
        if not accepted:
            assert not report.check("constraint_satisfaction").passed
    assert crossed


@pytest.mark.parametrize("label", [None, "Z"])
@pytest.mark.parametrize("preserve_stereo", [False, True])
def test_unsaturated_guard_is_independent_of_ez_label(label, preserve_stereo):
    molecule = _molecule()
    entity = molecule.chemical_entity
    molecule.chemical_entity = replace(
        entity,
        bonds=tuple(
            replace(bond, stereochemistry=label) if bond.order == 2.0 else bond
            for bond in entity.bonds
        ),
    )
    ring = build_ring_model(
        molecule,
        RingPolicy(
            range(6), angle_policy="free", preserve_stereochemistry=preserve_stereo
        ),
    )
    assert any(
        item.name.startswith("ring_unsaturated_") for item in ring.model.invariants
    )
    assert not _report(ring, _state_for_ring(ring, _TWISTED_POINTS))[1].accepted


def test_explicit_cif_double_bond_allows_real_cp_change_with_periodic_substituents():
    from molcrys_kit.io.cif import read_mol_crystal

    path = (
        Path(__file__).resolve().parents[2] / "data/cif/synthetic_unsaturated_ring.cif"
    )
    crystal = read_mol_crystal(str(path))
    molecule = crystal.molecules[0]
    declared = [bond for bond in molecule.chemical_entity.bonds if bond.order == 2]
    assert len(declared) == 1 and declared[0].stereochemistry is None
    assert any(item.source.value == "explicit_cif" for item in declared[0].evidence)
    ring = build_ring_model(crystal, RingPolicy(range(6), angle_policy="free"))
    model = ring.model
    reference = model.reference_state()
    source = model.view.positions[:6].copy()
    axis = source[5] - source[2]
    axis /= np.linalg.norm(axis)
    states = []
    for angle in (0.0, 0.1, 0.2):
        rotation = rotation_exp_vector(axis * angle)
        target = source.copy()
        target[[0, 1]] = source[2] + (source[[0, 1]] - source[2]) @ rotation.T
        states.append(_state_for_ring(ring, target))
    initial_cp = ring.observable.value(GeometrySnapshot.from_state(model, reference))
    final_cp = ring.observable.value(GeometrySnapshot.from_state(model, states[-1]))
    assert np.linalg.norm(final_cp - initial_cp) > 0.1
    guards = [
        item for item in model.invariants if item.name.startswith("ring_unsaturated_")
    ]
    assert len(guards) == 4  # Both explicitly attached H atoms participate.
    for state in states:
        assert all(
            not item.violated()
            for item in constraint_residuals(model, state, model.invariants)
        )
    kpath = KinematicPath(model, tuple(states), np.array([0.0, 0.5, 1.0]))
    result = validate_kinematic_path(kpath)
    assert result.accepted and result.certificate == "sampled"
    assert result.check("identity_preservation").passed
    assert result.check("severe_overlap").passed
    assert result.check("periodic_contact").passed
    for ase_frame, frame in zip(
        path_to_ase_images(kpath), crystal_frames_from_path(kpath)
    ):
        assert tuple(ase_frame.arrays["mck_atom_id"]) == model.atom_ids
        assert tuple(ase_frame.pbc) == model.pbc == (True, True, True)
        np.testing.assert_allclose(ase_frame.cell.array, crystal.lattice)
        np.testing.assert_allclose(frame.lattice, crystal.lattice)
        metadata = ase_frame.info
        assert metadata["kinematic_ring_unsaturation_verified"] is False
        double = next(
            item
            for item in metadata["kinematic_ring_unsaturation_bonds"]
            if item["classification"] == "double"
        )
        assert double["action"] == "reference_guard"
        assert "explicit_cif" in double["evidence_sources"]
        assert len(double["dihedrals"]) == 4
        stream = StringIO()
        write(stream, ase_frame, format="extxyz")
        stream.seek(0)
        restored = read(stream, format="extxyz")
        assert restored.info["kinematic_ring_unsaturation_verified"] is False
        assert (
            restored.info["kinematic_ring_unsaturation_bonds"][3]["classification"]
            == "double"
        )


def test_unknown_types_are_not_silently_called_single_or_guarded():
    molecule = _molecule("unknown")
    ring = build_ring_model(molecule, RingPolicy(range(6)))
    records = ring.model.provenance["ring_unsaturation_bonds"]
    assert records[2]["classification"] == "unknown"
    assert records[2]["source"] == "typed_entity"
    assert records[2]["action"] == "unknown"
    assert records[0]["classification"] == "single"
    assert records[0]["action"] == "not_applicable"
    assert any("unknown" in warning for warning in ring.model.warnings)
    assert not any(
        item.name.startswith("ring_unsaturated_") for item in ring.model.invariants
    )
    atom_only = _molecule(typed=False)
    inferred = build_ring_model(atom_only, RingPolicy(range(6)))
    assert all(
        item["classification"] == "unknown"
        for item in inferred.model.provenance["ring_unsaturation_bonds"]
    )
    path = interpolate_kinematic(
        inferred.model,
        inferred.model.reference_state(),
        inferred.model.reference_state(),
        n_images=2,
    )
    info = path_to_ase_images(path)[0].info
    assert info["kinematic_ring_unsaturation_verified"] is False
    assert all(
        record["action"] == "unknown"
        for record in info["kinematic_ring_unsaturation_bonds"]
    )


def test_guard_preserves_a_strained_reference_without_claiming_it_is_valid():
    molecule = _molecule()
    molecule.positions[1, 2] += 0.8
    ring = build_ring_model(molecule, RingPolicy(range(6), angle_policy="free"))
    model = ring.model
    record = model.provenance["ring_unsaturation_bonds"][2]
    reference = record["dihedrals"][0]["reference_rad"]
    assert abs(np.sin(reference)) > 0.2
    assert model.provenance["ring_unsaturation_reference_assessment"] == "not_evaluated"
    assert all(
        not result.violated()
        for result in constraint_residuals(
            model, model.reference_state(), model.invariants
        )
        if result.name.startswith("ring_unsaturated_")
    )
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=2
    )
    info = path_to_ase_images(path)[0].info
    assert info["kinematic_ring_unsaturation_reference_assessment"] == "not_evaluated"
    assert info["kinematic_ring_unsaturation_verified"] is False


def test_explicit_graph_order_is_not_confused_with_geometry_inference():
    molecule = _molecule(typed=False)
    molecule._graph.edges[2, 3]["order"] = 2.0
    explicit = build_ring_model(molecule, RingPolicy(range(6)))
    record = explicit.model.provenance["ring_unsaturation_bonds"][2]
    assert record["classification"] == "double" and record["source"] == "typed_graph"
    assert any(
        item.name.startswith("ring_unsaturated_") for item in explicit.model.invariants
    )
    molecule._graph.graph["_molcrys_geometry_inferred"] = True
    inferred = build_ring_model(molecule, RingPolicy(range(6)))
    assert (
        inferred.model.provenance["ring_unsaturation_bonds"][2]["classification"]
        == "unknown"
    )
    assert not any(
        item.name.startswith("ring_unsaturated_") for item in inferred.model.invariants
    )


def test_conflicting_explicit_bond_declarations_are_not_silently_ignored():
    from molcrys_kit.structures.crystal import MolecularCrystal

    molecule = _molecule()
    molecule._graph.edges[2, 3]["order"] = 1.0
    with pytest.raises(KinematicError, match="conflicting typed ring bond"):
        build_ring_model(molecule, RingPolicy(range(6)))

    molecule = _molecule()
    crystal = MolecularCrystal(np.eye(3) * 20, [molecule], pbc=(False, False, False))
    entity = crystal.molecules[0].chemical_entity
    inconsistent = replace(
        entity,
        bonds=tuple(
            replace(bond, order=1.0) if bond.order == 2.0 else bond
            for bond in entity.bonds
        ),
    )
    crystal._set_chemistry(
        CrystalChemistry(
            components=(inconsistent,),
            atom_ids_by_global_index=tuple(atom.atom_id for atom in entity.atoms),
            status=InferenceStatus.CONFIRMED,
        )
    )
    with pytest.raises(KinematicError, match="conflicting typed ring bond"):
        build_ring_model(crystal, RingPolicy(range(6)))


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        np.nan,
        np.inf,
        -np.inf,
        np.pi,
        4.0,
        True,
        False,
        np.bool_(True),
        None,
        "0.2",
        [],
        {},
    ],
)
def test_invalid_torsion_deviation_is_rejected(value):
    with pytest.raises(KinematicError, match="deviation"):
        RingPolicy(range(6), unsaturated_torsion_max_deviation_rad=value)


@pytest.mark.parametrize("value", [0, 0.0, np.float32(0.2), np.float64(0.3)])
def test_finite_numeric_torsion_deviations_are_accepted(value):
    policy = RingPolicy(range(6), unsaturated_torsion_max_deviation_rad=value)
    assert policy.unsaturated_torsion_max_deviation_rad == pytest.approx(float(value))


def test_unsupported_triple_bond_requires_explicit_free_policy():
    molecule = _molecule("triple")
    with pytest.raises(UnsupportedStructureError, match="triple geometry"):
        build_ring_model(molecule, RingPolicy(range(6)))
    ring = build_ring_model(
        molecule, RingPolicy(range(6), unsaturated_torsion_policy="free")
    )
    record = ring.model.provenance["ring_unsaturation_bonds"][2]
    assert (
        record["classification"] == "triple"
        and record["action"] == "explicitly_unrestricted"
    )
    with pytest.raises(KinematicError, match="cannot also declare"):
        RingPolicy(
            range(6),
            unsaturated_torsion_policy="free",
            unsaturated_torsion_max_deviation_rad=0.5,
        )


@pytest.mark.parametrize("moved_index", [3, 6])
def test_independently_wrapped_periodic_reference_is_refused_without_mutation(
    moved_index,
):
    from molcrys_kit.io.cif import read_mol_crystal

    path = (
        Path(__file__).resolve().parents[2] / "data/cif/synthetic_unsaturated_ring.cif"
    )
    original = read_mol_crystal(str(path)).to_ase()
    baseline = build_ring_model(original, RingPolicy(range(6), angle_policy="free"))
    moved = original.copy()
    moved.positions[moved_index] += moved.cell.array[0]
    before_positions = moved.positions.copy()
    before_info = dict(moved.info)
    with pytest.raises(UnsupportedStructureError, match="not contiguous"):
        build_ring_model(moved, RingPolicy(range(6), angle_policy="free"))
    np.testing.assert_array_equal(moved.positions, before_positions)
    assert moved.info == before_info
    # A caller-provided continuous gauge is accepted and gives the same
    # reference torsions; no implicit nearest-image rewrite occurred.
    corrected = moved.copy()
    corrected.positions[moved_index] -= moved.cell.array[0]
    restored = build_ring_model(corrected, RingPolicy(range(6), angle_policy="free"))
    before = baseline.model.provenance["ring_unsaturation_bonds"]
    after = restored.model.provenance["ring_unsaturation_bonds"]
    assert [record["classification"] for record in before] == [
        record["classification"] for record in after
    ]
    angles_before = [
        item["reference_rad"] for record in before for item in record["dihedrals"]
    ]
    angles_after = [
        item["reference_rad"] for record in after for item in record["dihedrals"]
    ]
    np.testing.assert_allclose(angles_before, angles_after, atol=1e-12)
    assert (
        restored.model.provenance["ring_periodic_reference_contract"]
        == "contiguous_unique_nearest_image_required"
    )


def test_ambiguous_periodic_bond_image_and_nonzero_winding_are_refused():
    molecule = _molecule()
    molecule.set_cell(np.eye(3) * 3.0)
    molecule.set_pbc(True)
    with pytest.raises(UnsupportedStructureError, match="ambiguous bonded image"):
        build_ring_model(molecule, RingPolicy(range(6)))

    molecule = _molecule()
    molecule.set_cell(np.eye(3) * 20.0)
    molecule.set_pbc(True)
    entity = molecule.chemical_entity
    bonds = list(entity.bonds)
    bonds[0] = replace(bonds[0], atom2_image_shift=(1, 0, 0))
    molecule.chemical_entity = replace(entity, bonds=tuple(bonds))
    with pytest.raises(UnsupportedStructureError, match="nonzero bond winding"):
        build_ring_model(molecule, RingPolicy(range(6)))


def test_explicit_non_nearest_periodic_bond_is_never_silently_changed():
    from molcrys_kit.chemistry.models import Embedding

    molecule = _molecule()
    cell = np.eye(3) * 2.0
    molecule.set_cell(cell)
    molecule.set_pbc(True)
    entity = molecule.chemical_entity
    embedding = Embedding(
        coordinates_A=tuple(
            (atom.atom_id, tuple(position))
            for atom, position in zip(entity.atoms, molecule.positions)
        ),
        cell_A=tuple(tuple(row) for row in cell),
    )
    molecule.chemical_entity = replace(entity, embedding=embedding)
    before = molecule.positions.copy()
    with pytest.raises(UnsupportedStructureError, match="not contiguous"):
        build_ring_model(molecule, RingPolicy(range(6)))
    np.testing.assert_array_equal(molecule.positions, before)
