"""Reference E/Z checks use geometry and stable bond identities."""

from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from ase.io import read, write

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.chemistry.models import BondKind
from molcrys_kit.chemistry.stereo import assign_stereochemistry
from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.kinematics._bond_stereo_reference import _reference_bond_cip_checks
from molcrys_kit.kinematics.decomposition import structure_view
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.kinematics.observables import GeometrySnapshot
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_bridge import (
    crystal_frames_from_path,
    path_to_ase_images,
)
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures._chemistry_metadata import CHEMISTRY_INFO_KEY

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _crystal(label="Z"):
    path = Path(__file__).resolve().parents[2] / "data/cif/synthetic_ez_reference.cif"
    crystal = read_mol_crystal(str(path))
    molecule = crystal.molecules[0]
    entity = molecule.chemical_entity
    labeled = replace(
        entity,
        bonds=tuple(
            replace(bond, stereochemistry=label) if bond.order == 2.0 else bond
            for bond in entity.bonds
        ),
    )
    _attach(crystal, labeled)
    return crystal


def _attach(crystal, entity):
    crystal.molecules[0].chemical_entity = entity
    crystal._set_chemistry(replace(crystal.chemistry, components=(entity,)))


def _extxyz(atoms):
    stream = StringIO()
    write(stream, atoms, format="extxyz")
    stream.seek(0)
    return read(stream, format="extxyz")


def _input(crystal, form):
    if form == "crystal":
        return crystal
    atoms = crystal.to_ase()
    if form == "ase":
        return atoms
    if form == "extxyz":
        return _extxyz(atoms)
    if form == "reordered":
        order = [14, 3, 1, 7, 9, 12, 0, 5, 4, 2, 6, 8, 10, 11, 13]
        return _extxyz(atoms[order + list(range(15, len(atoms)))])
    raise AssertionError(form)


def _policy(crystal, **kwargs):
    ids = tuple(str(value) for value in crystal.molecules[0].arrays["mck_atom_id"][:6])
    return RingPolicy(ids, angle_policy="free", **kwargs)


def _double_descriptor(entity, embedding=None):
    return next(
        item
        for item in assign_stereochemistry(entity, embedding).descriptors
        if item.kind.value == "double_bond"
    )


@pytest.mark.parametrize("form", ["crystal", "ase", "extxyz", "reordered"])
def test_definite_wrong_ez_is_rejected_for_every_input_form(form):
    crystal = _crystal("E")
    assert _double_descriptor(crystal.molecules[0].chemical_entity).descriptor == "Z"
    with pytest.raises(
        KinematicError, match="declares E but reference geometry assigns Z"
    ):
        build_ring_model(_input(crystal, form), _policy(crystal))


@pytest.mark.parametrize("form", ["crystal", "ase", "extxyz", "reordered"])
def test_matching_ez_is_keyed_by_atom_identity_and_has_geometry_guards(form):
    crystal = _crystal("Z")
    model = build_ring_model(_input(crystal, form), _policy(crystal)).model
    checks = model.provenance["reference_bond_cip_checks"]
    assert checks == [
        {
            "atoms": ["atom~m0:a3", "atom~m0:a4"],
            "declared": "Z",
            "observed": "Z",
            "status": "matched",
            "reason": "coordinate-derived E/Z matches the declared bond",
        }
    ]
    assert model.provenance["stereochemistry_verified"] is False
    assert (
        len([item for item in model.invariants if item.name.startswith("bond_stereo_")])
        == 4
    )
    assert (
        len(
            [
                item
                for item in model.invariants
                if item.name.startswith("ring_unsaturated_")
            ]
        )
        == 4
    )
    state = model.reference_state()
    path = interpolate_kinematic(model, state, state, n_images=2)
    assert validate_kinematic_path(path).accepted
    frame = path_to_ase_images(path)[0]
    assert frame.info["kinematic_reference_bond_cip_checks"] == checks
    assert frame.info["kinematic_stereochemistry_verified"] is False
    assert _extxyz(frame).info["kinematic_reference_bond_cip_checks"] == checks
    if form == "crystal":
        frame = crystal_frames_from_path(path)[0]
        assert frame.metadata["kinematic_reference_bond_cip_checks"] == checks
        assert frame.metadata["kinematic_stereochemistry_verified"] is False


def test_reversed_bond_endpoints_do_not_change_ez_matching():
    crystal = _crystal("Z")
    entity = crystal.molecules[0].chemical_entity
    bonds = tuple(
        replace(bond, atom1_id=bond.atom2_id, atom2_id=bond.atom1_id)
        if bond.order == 2.0
        else bond
        for bond in entity.bonds
    )
    _attach(crystal, replace(entity, bonds=bonds))
    checks = build_ring_model(crystal, _policy(crystal)).model.provenance[
        "reference_bond_cip_checks"
    ]
    assert checks[0]["atoms"] == ["atom~m0:a3", "atom~m0:a4"]
    assert checks[0]["status"] == "matched" and checks[0]["observed"] == "Z"


def test_reference_check_uses_current_coordinates_not_a_stale_embedding():
    crystal = _crystal("Z")
    entity = crystal.molecules[0].chemical_entity
    coordinates = list(entity.embedding.coordinates_A)
    index = {atom_id: i for i, (atom_id, _) in enumerate(coordinates)}
    first, second = index["atom~m0:a2"], index["atom~m0:a13"]
    old_first, old_second = coordinates[first][1], coordinates[second][1]
    coordinates[first] = (coordinates[first][0], old_second)
    coordinates[second] = (coordinates[second][0], old_first)
    stale = replace(entity.embedding, coordinates_A=tuple(coordinates))
    _attach(crystal, replace(entity, embedding=stale))
    assert _double_descriptor(crystal.molecules[0].chemical_entity).descriptor == "E"
    check = build_ring_model(crystal, _policy(crystal)).model.provenance[
        "reference_bond_cip_checks"
    ][0]
    assert check["status"] == "matched" and check["observed"] == "Z"


def test_direction_tokens_do_not_count_as_independent_geometry():
    crystal = _crystal("E")
    entity = crystal.molecules[0].chemical_entity
    directional = {
        frozenset(("atom~m0:a2", "atom~m0:a3")),
        frozenset(("atom~m0:a4", "atom~m0:a5")),
    }
    entity = replace(
        entity,
        bonds=tuple(
            replace(bond, stereochemistry="/")
            if frozenset((bond.atom1_id, bond.atom2_id)) in directional
            else bond
            for bond in entity.bonds
        ),
    )
    _attach(crystal, entity)
    raw = _double_descriptor(entity)
    assert raw.descriptor == "E" and "directional bonds" in raw.reason
    with pytest.raises(
        KinematicError, match="declares E but reference geometry assigns Z"
    ):
        _reference_bond_cip_checks(structure_view(crystal))


@pytest.mark.parametrize("form", ["crystal", "ase", "extxyz", "reordered"])
def test_disabled_preservation_marks_reference_unchecked(form):
    crystal = _crystal("E")
    ring = build_ring_model(
        _input(crystal, form), _policy(crystal, preserve_stereochemistry=False)
    )
    check = ring.model.provenance["reference_bond_cip_checks"][0]
    assert check["status"] == "indeterminate" and check["observed"] is None
    assert "disabled" in check["reason"]
    assert ring.model.provenance["stereochemistry_verified"] is False
    assert not any(
        item.name.startswith("bond_stereo_") for item in ring.model.invariants
    )
    assert any(
        item.name.startswith("ring_unsaturated_") for item in ring.model.invariants
    )
    state = ring.model.reference_state()
    frame = path_to_ase_images(
        interpolate_kinematic(ring.model, state, state, n_images=2)
    )[0]
    assert frame.info["kinematic_reference_bond_cip_checks"] == [check]
    assert frame.info["kinematic_stereochemistry_verified"] is False


def test_unresolved_bond_order_is_not_guessed_for_cip():
    crystal = _crystal("E")
    entity = crystal.molecules[0].chemical_entity
    target = frozenset(("atom~m0:a0", "atom~m0:a1"))
    _attach(
        crystal,
        replace(
            entity,
            bonds=tuple(
                replace(bond, order=None)
                if frozenset((bond.atom1_id, bond.atom2_id)) == target
                else bond
                for bond in entity.bonds
            ),
        ),
    )
    check = build_ring_model(crystal, _policy(crystal)).model.provenance[
        "reference_bond_cip_checks"
    ][0]
    assert check["status"] == "indeterminate" and check["observed"] is None
    assert "orders" in check["reason"]


def test_unresolved_labeled_bond_order_is_indeterminate():
    crystal = _crystal("E")
    entity = crystal.molecules[0].chemical_entity
    _attach(
        crystal,
        replace(
            entity,
            bonds=tuple(
                replace(bond, order=None) if bond.order == 2.0 else bond
                for bond in entity.bonds
            ),
        ),
    )
    model = build_ring_model(crystal, _policy(crystal)).model
    check = model.provenance["reference_bond_cip_checks"][0]
    assert check["status"] == "indeterminate" and check["observed"] is None
    assert "order" in check["reason"]


def _remove_one_explicit_ligand(crystal, *, declared_h):
    entity = crystal.molecules[0].chemical_entity
    atoms = crystal.to_ase()
    del atoms.info[CHEMISTRY_INFO_KEY]
    index = list(map(str, atoms.arrays["mck_atom_id"])).index("atom~m0:a13")
    selected = atoms[[i for i in range(len(atoms)) if i != index]]
    selected.info.pop(CHEMISTRY_INFO_KEY, None)
    reduced = MolecularCrystal(crystal.lattice, [selected], pbc=crystal.pbc)
    graph_atoms = tuple(
        replace(atom, implicit_hydrogens=declared_h)
        if atom.atom_id == "atom~m0:a3"
        else atom
        for atom in entity.atoms
        if atom.atom_id != "atom~m0:a13"
    )
    bonds = tuple(
        bond
        for bond in entity.bonds
        if "atom~m0:a13" not in (bond.atom1_id, bond.atom2_id)
    )
    reduced.molecules[0].chemical_entity = replace(
        entity, atoms=graph_atoms, bonds=bonds, embedding=None
    )
    return reduced


@pytest.mark.parametrize(
    "declared_h, expected", [(None, "indeterminate"), (1, "matched")]
)
def test_implicit_hydrogen_requires_an_explicit_count(declared_h, expected):
    crystal = _remove_one_explicit_ligand(_crystal("Z"), declared_h=declared_h)
    model = build_ring_model(crystal, _policy(crystal)).model
    check = model.provenance["reference_bond_cip_checks"][0]
    assert check["status"] == expected
    if declared_h is None:
        assert check["observed"] is None and "hydrogen count" in check["reason"]
    else:
        assert check["observed"] == "Z"


def test_unmapped_explicit_hydrogen_count_is_indeterminate():
    crystal = _remove_one_explicit_ligand(_crystal("Z"), declared_h=None)
    entity = crystal.molecules[0].chemical_entity
    crystal.molecules[0].chemical_entity = replace(
        entity,
        atoms=tuple(
            replace(atom, explicit_hydrogens=1)
            if atom.atom_id == "atom~m0:a3"
            else atom
            for atom in entity.atoms
        ),
    )
    check = build_ring_model(crystal, _policy(crystal)).model.provenance[
        "reference_bond_cip_checks"
    ][0]
    assert check["status"] == "indeterminate" and check["observed"] is None
    assert "explicit hydrogen" in check["reason"]


def test_adjacent_double_bonds_with_same_descriptor_center_stay_distinct():
    crystal = _crystal("Z")
    entity = crystal.molecules[0].chemical_entity
    second_pair = frozenset(("atom~m0:a2", "atom~m0:a3"))
    bonds = tuple(
        replace(bond, order=2.0, stereochemistry="E")
        if frozenset((bond.atom1_id, bond.atom2_id)) == second_pair
        else bond
        for bond in entity.bonds
    )
    _attach(crystal, replace(entity, bonds=bonds))
    raw = [
        item
        for item in assign_stereochemistry(
            crystal.molecules[0].chemical_entity
        ).descriptors
        if item.kind.value == "double_bond"
    ]
    assert len(raw) == 2 and raw[0].center_atom_id == raw[1].center_atom_id
    checks = _reference_bond_cip_checks(structure_view(crystal))
    assert {tuple(check["atoms"]) for check in checks} == {
        ("atom~m0:a2", "atom~m0:a3"),
        ("atom~m0:a3", "atom~m0:a4"),
    }
    assert all(
        check["status"] == "indeterminate" and "cumulene" in check["reason"]
        for check in checks
    )


def test_cis_trans_labels_are_not_assumed_to_be_ez():
    crystal = _crystal("CIS")
    ring = build_ring_model(crystal, _policy(crystal))
    check = ring.model.provenance["reference_bond_cip_checks"][0]
    assert check["status"] == "indeterminate" and "ligand mapping" in check["reason"]


def _with_alkene_spectator(label):
    """A separate FHC=CHCl fragment with unambiguous E geometry."""
    from ase import Atoms
    from molcrys_kit.chemistry.models import (
        ChemicalAtom,
        ChemicalBond,
        FiniteChemicalEntity,
    )

    base = _crystal(None)
    positions = np.array(
        [
            [30.0, 30.0, 30.0],
            [31.34, 30.0, 30.0],
            [29.35, 31.20, 30.0],
            [32.24, 28.50, 30.0],
            [29.45, 29.05, 30.0],
            [31.89, 30.95, 30.0],
        ]
    )
    spectator = Atoms(["C", "C", "F", "Cl", "H", "H"], positions=positions)
    crystal = MolecularCrystal(
        np.eye(3) * 50.0, [base.molecules[0], spectator], pbc=(True, True, True)
    )
    molecule = crystal.molecules[1]
    ids = tuple(map(str, molecule.arrays["mck_atom_id"]))
    atoms = tuple(
        ChemicalAtom(atom_id, symbol)
        for atom_id, symbol in zip(ids, molecule.get_chemical_symbols())
    )
    edges = ((0, 1, 2.0), (0, 2, 1.0), (1, 3, 1.0), (0, 4, 1.0), (1, 5, 1.0))
    bonds = tuple(
        ChemicalBond(
            ids[i],
            ids[j],
            order=order,
            kind=BondKind.COVALENT,
            stereochemistry=label if order == 2.0 else None,
        )
        for i, j, order in edges
    )
    molecule.chemical_entity = FiniteChemicalEntity("E_alkene", atoms, bonds)
    return crystal


@pytest.mark.parametrize("form", ["crystal", "ase", "extxyz", "reordered"])
def test_real_e_geometry_matches_e_and_rejects_z(form):
    crystal = _with_alkene_spectator("E")
    model = build_ring_model(_input(crystal, form), _policy(crystal)).model
    checks = model.provenance["reference_bond_cip_checks"]
    assert len(checks) == 1
    assert checks[0]["declared"] == checks[0]["observed"] == "E"
    assert checks[0]["status"] == "matched"
    assert model.provenance["stereochemistry_verified"] is False
    assert any(item.name.startswith("bond_stereo_") for item in model.invariants)

    wrong = _with_alkene_spectator("Z")
    with pytest.raises(
        KinematicError, match="declares Z but reference geometry assigns E"
    ):
        build_ring_model(_input(wrong, form), _policy(wrong))


def test_equal_cip_ligands_remain_indeterminate():
    crystal = _with_alkene_spectator("E")
    molecule = crystal.molecules[1]
    entity = molecule.chemical_entity
    molecule.numbers[2] = 1
    molecule.positions[2] = [29.45, 30.95, 30.0]
    molecule._graph = None
    molecule.chemical_entity = replace(
        entity,
        atoms=tuple(
            replace(atom, element="H") if i == 2 else atom
            for i, atom in enumerate(entity.atoms)
        ),
    )
    model = build_ring_model(crystal, _policy(crystal)).model
    check = model.provenance["reference_bond_cip_checks"][0]
    assert check["status"] == "indeterminate" and check["observed"] is None
    assert "CIP-equivalent" in check["reason"]


def _with_historical_images(crystal, *, proven):
    """Represent the same finite graph using an old wrapped-coordinate gauge."""
    molecule = crystal.molecules[0]
    entity = molecule.chemical_entity
    ids = tuple(map(str, molecule.arrays["mck_atom_id"]))
    images = np.zeros((len(ids), 3), dtype=int)
    images[0, 0] = 1
    id_to_index = {atom_id: i for i, atom_id in enumerate(ids)}
    bonds = tuple(
        replace(
            bond,
            atom2_image_shift=tuple(
                images[id_to_index[bond.atom2_id]] - images[id_to_index[bond.atom1_id]]
            ),
        )
        for bond in entity.bonds
    )
    _attach(crystal, replace(entity, bonds=bonds))
    if proven:
        fractional = molecule.positions @ np.linalg.inv(crystal.lattice) - images
        for axis, key in enumerate(("frac_x", "frac_y", "frac_z")):
            molecule.arrays[key][:] = fractional[:, axis]
        for record in molecule.info["bond_records"]:
            left, right = int(record["left"]), int(record["right"])
            record["right_image_shift"] = (images[right] - images[left]).tolist()
    return crystal


def test_proven_historical_periodic_images_are_rebased_for_cip():
    crystal = _with_historical_images(_crystal("Z"), proven=True)
    entity = crystal.molecules[0].chemical_entity
    assert any(any(bond.atom2_image_shift) for bond in entity.bonds)
    ring = build_ring_model(crystal, _policy(crystal))
    check = ring.model.provenance["reference_bond_cip_checks"][0]
    assert check["status"] == "matched" and check["observed"] == "Z"
    state = ring.model.reference_state()
    frame = crystal_frames_from_path(
        interpolate_kinematic(ring.model, state, state, n_images=2)
    )[0]
    assert frame.metadata["kinematic_reference_bond_cip_checks"] == [check]


def test_unverified_periodic_images_are_not_treated_as_zero_for_cip():
    crystal = _with_historical_images(_crystal("Z"), proven=False)
    check = _reference_bond_cip_checks(structure_view(crystal))[0]
    assert check["status"] == "indeterminate" and check["observed"] is None
    assert "periodic bond images" in check["reason"]
    with pytest.raises(
        UnsupportedStructureError, match="bond-image provenance is ambiguous"
    ):
        build_ring_model(crystal, _policy(crystal))


def test_graph_only_ez_label_has_a_geometric_guard_but_no_false_cip_claim():
    crystal = _crystal(None)
    molecule = crystal.molecules[0].copy()
    molecule.chemical_entity = None
    graph = molecule.get_graph()
    graph.graph["_molcrys_geometry_inferred"] = False
    graph.edges[3, 4].update(order=2.0, kind="covalent", stereochemistry="E")
    ring = build_ring_model(molecule, _policy(crystal))
    check = ring.model.provenance["reference_bond_cip_checks"][0]
    assert check["declared"] == "E" and check["status"] == "indeterminate"
    assert "no compatible typed chemistry graph" in check["reason"]
    assert any(item.name.startswith("bond_stereo_") for item in ring.model.invariants)
    assert any(
        item.name.startswith("ring_unsaturated_") for item in ring.model.invariants
    )


def test_conflicting_ez_declarations_in_two_typed_sources_are_refused():
    crystal = _crystal("Z")
    entity = crystal.molecules[0].chemical_entity
    conflicting = replace(
        entity,
        bonds=tuple(
            replace(bond, stereochemistry="E") if bond.order == 2.0 else bond
            for bond in entity.bonds
        ),
    )
    crystal._set_chemistry(replace(crystal.chemistry, components=(conflicting,)))
    with pytest.raises(KinematicError, match="conflicting E/Z declarations"):
        build_ring_model(crystal, _policy(crystal))


def test_unknown_explicit_graph_stereo_is_not_silently_dropped():
    crystal = _crystal(None)
    molecule = crystal.molecules[0].copy()
    molecule.chemical_entity = None
    graph = molecule.get_graph()
    graph.graph["_molcrys_geometry_inferred"] = False
    graph.edges[3, 4].update(order=2.0, stereochemistry="unknown-token")
    with pytest.raises(KinematicError, match="unsupported graph bond stereochemistry"):
        build_ring_model(molecule, _policy(crystal))


@pytest.mark.parametrize("form", ["crystal", "extxyz"])
def test_public_ring_operation_exports_reference_cip_scope(form):
    from molcrys_kit.operations.ring_conformation import set_ring_conformation

    crystal = _crystal("Z")
    source = _input(crystal, form)
    policy = _policy(crystal)
    ring = build_ring_model(source, policy)
    target = ring.observable.value(
        GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    )
    result = set_ring_conformation(
        source, policy.atom_ids, target_cp=target, policy=policy, return_result=True
    )
    assert result.accepted, result.message
    metadata = result.structure.metadata if form == "crystal" else result.structure.info
    assert metadata["kinematic_reference_bond_cip_checks"][0]["status"] == "matched"
    assert metadata["kinematic_stereochemistry_verified"] is False


def test_ez_match_does_not_claim_the_reference_is_planar_or_chemically_valid():
    crystal = _crystal("Z")
    crystal.molecules[0].positions[2, 2] += 0.5
    ring = build_ring_model(crystal, _policy(crystal))
    model = ring.model
    check = model.provenance["reference_bond_cip_checks"][0]
    assert check["status"] == "matched" and check["observed"] == "Z"
    record = next(
        item
        for item in model.provenance["ring_unsaturation_bonds"]
        if item["classification"] == "double"
    )
    assert any(abs(np.sin(item["reference_rad"])) > 0.1 for item in record["dihedrals"])
    assert model.provenance["ring_unsaturation_reference_assessment"] == "not_evaluated"
    assert model.provenance["stereochemistry_verified"] is False
    state = model.reference_state()
    frame = path_to_ase_images(interpolate_kinematic(model, state, state, n_images=2))[
        0
    ]
    assert (
        frame.info["kinematic_ring_unsaturation_reference_assessment"]
        == "not_evaluated"
    )
    assert frame.info["kinematic_ring_unsaturation_verified"] is False
    assert frame.info["kinematic_stereochemistry_verified"] is False
