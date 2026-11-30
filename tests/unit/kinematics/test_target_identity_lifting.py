"""Complete endpoints keep chemistry and topology across periodic wrapping."""

from dataclasses import replace
from io import StringIO

import numpy as np
import networkx as nx
import pytest
from ase import Atoms
from ase.io import read, write

from molcrys_kit.chemistry.models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    FiniteChemicalEntity,
    InferenceStatus,
)
from molcrys_kit.constants.config import (
    KEY_ATOM_ID,
    KEY_FORMAL_CHARGE,
    KEY_FORMAL_CHARGE_KNOWN,
    KEY_ISOTOPE,
)
from molcrys_kit.kinematics import (
    DecompositionPolicy,
    KinematicModel,
    resolve_atom_mapping,
)
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics._target_lifting import lift_target_geometry
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule


def typed_crystal(
    *,
    atom_changes=None,
    bond_changes=None,
    bond_shifts=None,
    typed=True,
    pbc=(True, True, False),
):
    angles = np.arange(6) * (2 * np.pi / 6)
    positions = np.column_stack(
        (1.5 * np.cos(angles) + 3, 1.5 * np.sin(angles) + 3, np.full(6, 2.0))
    )
    # A terminal F tests propagation beyond the ring; O is another component.
    positions = np.vstack((positions, positions[0] + [1.35, 0, 0]))
    ring = Atoms(["C"] * 6 + ["F"], positions=positions)
    crystal = MolecularCrystal(
        np.diag([12.0, 12.0, 12.0]),
        [ring, Atoms("O", positions=[[8, 8, 8]])],
        pbc=pbc,
    )
    if not typed:
        return crystal
    for component_index, molecule in enumerate(crystal.molecules):
        ids = tuple(map(str, molecule.arrays[KEY_ATOM_ID]))
        atoms = []
        for index, (atom_id, element) in enumerate(
            zip(ids, molecule.get_chemical_symbols())
        ):
            fields = (
                {"isotope": 13, "formal_charge": 1, "stereochemistry": "R"}
                if component_index == 0 and index == 0
                else {}
            )
            if component_index == 0 and index == 0:
                fields.update(atom_changes or {})
            atoms.append(ChemicalAtom(atom_id=atom_id, element=element, **fields))
        edges = (
            [] if component_index else [(i, (i + 1) % 6) for i in range(6)] + [(0, 6)]
        )
        bonds = []
        for index, (first, second) in enumerate(edges):
            fields = (
                {"kind": BondKind.COVALENT, "order": 1.5, "aromatic": True}
                if index == 0
                else {"kind": BondKind.COVALENT, "order": 1.0}
            )
            if index == 0:
                fields.update(bond_changes or {})
            if bond_shifts is not None:
                fields["atom2_image_shift"] = bond_shifts.get(index, (0, 0, 0))
            bonds.append(ChemicalBond(ids[first], ids[second], **fields))
        molecule.chemical_entity = FiniteChemicalEntity(
            entity_id=f"synthetic:{component_index}",
            atoms=tuple(atoms),
            bonds=tuple(bonds),
            status=InferenceStatus.CONFIRMED,
        )
    return crystal


def flat_roundtrip(crystal):
    stream = StringIO()
    write(stream, crystal.to_ase(), format="extxyz")
    stream.seek(0)
    return read(stream, format="extxyz")


def wrapped_and_permuted(atoms):
    positions = atoms.get_positions()
    for index in range(len(atoms)):
        positions[index] += (
            np.array([(-1) ** index, (index % 3) - 1, 0]) @ atoms.cell.array
        )
    atoms.set_positions(positions)
    return atoms[[6, 3, 0, 7, 5, 1, 4, 2]]


@pytest.mark.parametrize("builder", ["fit", "pair"])
def test_typed_extxyz_wrapping_permutation_and_partition_are_preserved(builder):
    source = typed_crystal()
    target = wrapped_and_permuted(flat_roundtrip(typed_crystal()))
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    mapping = resolve_atom_mapping(model, target)
    lookup = {
        str(atom_id): index for index, atom_id in enumerate(target.arrays[KEY_ATOM_ID])
    }
    ordered = np.array(
        [target.positions[lookup[mapping[atom_id]]] for atom_id in model.atom_ids]
    )
    lifted = lift_target_geometry(model, ordered, target.cell.array, target.pbc, 1e-6)
    assert np.allclose(lifted, model.positions, atol=1e-10)
    if builder == "fit":
        assert model.fit(target).accepted
    else:
        pair = KinematicModel.from_structure_pair(
            source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
        )
        assert set(pair.pair_mapping) == set(model.atom_ids)


@pytest.mark.parametrize(
    "field,bad", [("isotope", 12), ("formal_charge", -1), ("stereochemistry", "S")]
)
def test_declared_atom_conflicts_are_rejected_after_target_permutation(field, bad):
    source = typed_crystal()
    target = wrapped_and_permuted(
        flat_roundtrip(typed_crystal(atom_changes={field: bad}))
    )
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    with pytest.raises(KinematicError, match=field):
        resolve_atom_mapping(model, target)
    with pytest.raises(KinematicError, match=field):
        KinematicModel.from_structure_pair(
            source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"kind": BondKind.COORDINATION},
        {"order": 2.0},
        {"aromatic": False},
        {"stereochemistry": "E"},
    ],
)
def test_known_bond_conflicts_are_rejected(changes):
    source = typed_crystal(bond_changes={"stereochemistry": "Z"})
    target = wrapped_and_permuted(flat_roundtrip(typed_crystal(bond_changes=changes)))
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    with pytest.raises(KinematicError, match="bond"):
        resolve_atom_mapping(model, target)
    with pytest.raises(KinematicError, match="bond"):
        KinematicModel.from_structure_pair(
            source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
        )


def test_unknown_bond_order_kind_and_stereo_are_not_guessed_from_default_false():
    source = typed_crystal(bond_changes={"stereochemistry": "Z"})
    unknown = {
        "kind": BondKind.UNKNOWN,
        "order": None,
        "aromatic": False,
        "stereochemistry": None,
    }
    target = wrapped_and_permuted(flat_roundtrip(typed_crystal(bond_changes=unknown)))
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    assert len(resolve_atom_mapping(model, target)) == len(model.atom_ids)
    assert KinematicModel.from_structure_pair(
        source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
    )


@pytest.mark.parametrize("unknown_is_source", [True, False])
def test_unknown_bond_role_does_not_conflict_with_known_non_covalent_role(
    unknown_is_source,
):
    unknown = {"kind": BondKind.UNKNOWN, "order": None, "aromatic": False}
    coordination = {"kind": BondKind.COORDINATION, "order": None, "aromatic": False}
    source = typed_crystal(bond_changes=unknown if unknown_is_source else coordination)
    target = flat_roundtrip(
        typed_crystal(bond_changes=coordination if unknown_is_source else unknown)
    )
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    assert len(resolve_atom_mapping(model, target)) == len(model.atom_ids)
    assert KinematicModel.from_structure_pair(
        source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
    )


def test_unknown_atom_isotope_charge_and_stereo_do_not_conflict_with_known_source():
    source = typed_crystal()
    target = wrapped_and_permuted(
        flat_roundtrip(
            typed_crystal(
                atom_changes={
                    "isotope": None,
                    "formal_charge": None,
                    "stereochemistry": None,
                }
            )
        )
    )
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    assert len(resolve_atom_mapping(model, target)) == len(model.atom_ids)
    assert KinematicModel.from_structure_pair(
        source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
    )


def test_explicit_ase_atom_arrays_do_not_replace_missing_bond_graph():
    source = typed_crystal(typed=False)
    isotope = np.zeros(len(source.molecules[0]), dtype=int)
    isotope[0] = 13
    charges = np.zeros(len(isotope), dtype=int)
    charges[0] = 1
    known = np.zeros(len(isotope), dtype=bool)
    known[0] = True
    source.molecules[0].set_array(KEY_ISOTOPE, isotope)
    source.molecules[0].set_array(KEY_FORMAL_CHARGE, charges)
    source.molecules[0].set_array(KEY_FORMAL_CHARGE_KNOWN, known)
    target = source.to_ase()
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    assert len(resolve_atom_mapping(model, target)) == len(model.atom_ids)
    target.set_array(KEY_ISOTOPE, np.r_[isotope, 0])
    target.set_array(KEY_FORMAL_CHARGE, np.r_[charges, 0])
    target.set_array(KEY_FORMAL_CHARGE_KNOWN, np.r_[known, False])
    target.arrays[KEY_ISOTOPE][0] = 12
    with pytest.raises(KinematicError, match="isotope"):
        resolve_atom_mapping(model, target)
    target.arrays[KEY_ISOTOPE][0] = 13
    target.arrays[KEY_FORMAL_CHARGE][0] = -1
    with pytest.raises(KinematicError, match="formal_charge"):
        resolve_atom_mapping(model, target)
    target.arrays[KEY_FORMAL_CHARGE_KNOWN][0] = False
    assert len(resolve_atom_mapping(model, target)) == len(model.atom_ids)


def test_explicit_nonperiodic_graph_is_not_replaced_by_geometry_inference():
    source = typed_crystal(pbc=(False, False, False))
    target = typed_crystal(pbc=(False, False, False))
    target.molecules[0].positions[1] += np.array([0, 0, 3.0])
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    assert len(resolve_atom_mapping(model, target)) == len(model.atom_ids)
    assert KinematicModel.from_structure_pair(
        source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
    )


def test_molecule_index_tampering_is_rejected_even_when_ids_and_elements_match():
    source = typed_crystal()
    target = flat_roundtrip(typed_crystal())
    target.arrays["molecule_index"][0] = 1
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    with pytest.raises(KinematicError, match="chemistry|partition|molecule"):
        resolve_atom_mapping(model, target)
    with pytest.raises(KinematicError, match="chemistry|partition|molecule"):
        KinematicModel.from_structure_pair(
            source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
        )


def test_pair_rejects_incompatible_pbc_and_nonfinite_coordinates():
    source = typed_crystal()
    target = flat_roundtrip(typed_crystal())
    target.pbc = False
    with pytest.raises(KinematicError, match="PBC"):
        KinematicModel.from_structure_pair(source, target)
    target.pbc = source.pbc
    target.positions[0, 0] = np.nan
    with pytest.raises(KinematicError, match="nonfinite"):
        KinematicModel.from_structure_pair(source, target)


def test_inferred_target_graph_checks_new_intercomponent_bonds():
    source = MolecularCrystal(
        np.diag([12.0] * 3),
        [Atoms("C", positions=[[1, 1, 1]]), Atoms("C", positions=[[5, 1, 1]])],
        pbc=(True, True, False),
    )
    target = source.to_ase()
    target.positions[1] = [2.4, 1, 1]
    model = KinematicModel.from_structure(source)
    with pytest.raises(KinematicError, match="topology"):
        resolve_atom_mapping(model, target)
    with pytest.raises(KinematicError, match="topology"):
        KinematicModel.from_structure_pair(source, target)


def test_declared_bond_shifts_allow_atom_gauge_but_reject_cycle_winding():
    source = typed_crystal()
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    # Reimaging atom 0 changes its three incident bonds but not cycle winding.
    gauge_shifts = {0: (-1, 0, 0), 5: (1, 0, 0), 6: (-1, 0, 0)}
    target = flat_roundtrip(typed_crystal(bond_shifts=gauge_shifts))
    assert len(resolve_atom_mapping(model, target)) == len(model.atom_ids)
    assert KinematicModel.from_structure_pair(
        source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    gauge_shifts[5] = (0, 0, 0)
    target = flat_roundtrip(typed_crystal(bond_shifts=gauge_shifts))
    with pytest.raises(KinematicError, match="winding"):
        resolve_atom_mapping(model, target)
    with pytest.raises(KinematicError, match="winding"):
        KinematicModel.from_structure_pair(
            source, target, decomposition=DecompositionPolicy(rotatable_policy="none")
        )


def test_explicit_alias_mapping_compares_chemistry_in_mapped_order():
    source, target = typed_crystal(), typed_crystal()
    mapping = {}
    for molecule in target.molecules:
        entity = molecule.chemical_entity
        ids = [atom.atom_id for atom in entity.atoms]
        aliases = [f"z{len(ids) - index}" for index in range(len(ids))]
        if len(ids) == 1:
            aliases = ["zz"]
        local = dict(zip(ids, aliases))
        mapping.update(local)
        molecule.set_array(KEY_ATOM_ID, np.asarray(aliases))
        molecule.chemical_entity = replace(
            entity,
            atoms=tuple(
                replace(atom, atom_id=local[atom.atom_id]) for atom in entity.atoms
            ),
            bonds=tuple(
                replace(
                    bond, atom1_id=local[bond.atom1_id], atom2_id=local[bond.atom2_id]
                )
                for bond in entity.bonds
            ),
        )
    model = KinematicModel.from_structure(
        source, decomposition=DecompositionPolicy(rotatable_policy="none")
    )
    assert resolve_atom_mapping(model, target, mapping=mapping) == mapping
    assert KinematicModel.from_structure_pair(
        source,
        target,
        mapping=mapping,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def test_graph_copy_preserves_inferred_marker_and_replacement_is_explicit():
    initial = CrystalMolecule(
        Atoms("C3", positions=[[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]])
    )
    initial.get_graph()
    copied = initial.copy()
    assert copied.get_graph().graph["_molcrys_geometry_inferred"] is True
    # A stale inferred cache does not hide a broken target bond.
    copied.positions[2, 0] = 5.0
    with pytest.raises(KinematicError, match="topology"):
        KinematicModel.from_structure_pair(initial, copied)
    # Replacing the graph discards the inference marker and declares topology.
    copied._graph = nx.Graph([(0, 1), (1, 2)])
    assert "_molcrys_geometry_inferred" not in copied.get_graph().graph
    assert KinematicModel.from_structure_pair(initial, copied)
    copied._graph = nx.Graph([(0, 1), (0, 2)])
    with pytest.raises(KinematicError, match="topology"):
        KinematicModel.from_structure_pair(initial, copied)


def test_periodic_cached_graph_is_reinferred_with_target_mic():
    atoms = Atoms(
        "C3",
        positions=[[1, 1, 1], [2.4, 1, 1], [3.8, 1, 1]],
        cell=[10, 10, 10],
        pbc=[True, False, False],
    )
    initial = CrystalMolecule(atoms, check_pbc=False)
    target = initial.copy()
    target.positions[1] += [10, 0, 0]
    assert len(target.build_graph().edges) == 0
    assert target.get_graph().graph["_molcrys_geometry_inferred"] is True
    model = KinematicModel.from_structure(initial)
    assert len(resolve_atom_mapping(model, target)) == 3
    assert KinematicModel.from_structure_pair(initial, target)


def test_explicit_non_covalent_graph_roles_are_filtered_from_topology():
    atoms = Atoms("C3", positions=[[0, 0, 0], [1.4, 0, 0], [2.8, 0, 0]])
    initial, target = CrystalMolecule(atoms), CrystalMolecule(atoms)
    initial._graph = nx.Graph()
    initial._graph.add_edge(0, 1, role="covalent")
    initial._graph.add_edge(1, 2, role="metallic")
    target._graph = nx.Graph()
    target._graph.add_edge(0, 1, role="covalent")
    assert KinematicModel.from_structure_pair(initial, target)
