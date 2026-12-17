"""Every operation must keep, or openly drop, each copy of the periodic bond data.

The contact of a bond is ``r_j - r_i + n @ A``. The integer ``n`` is stored in
several places, and each of them has to follow when coordinates, the lattice or
the atoms change. This matrix applies the public operations to annotated
crystals and checks every place on its own against the coordinates:

``graph``      ``CrystalMolecule.graph`` edge vectors and image shifts
``records``    ``MolecularCrystal.get_bond_records()``
``chemistry``  ``molecule.chemical_entity`` bonds and translation generators
``embedding``  the coordinates and cell stored with those entities
``crystal``    ``MolecularCrystal.chemistry``
``ase``        the same data after ``to_ase`` and ``from_ase_atoms``

A place is ``ok``, ``stale``, ``unreadable`` or ``dropped``. See
``docs/bond-frame-changes.md``.
"""

import inspect
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.geometry import cellpar_to_cell

from molcrys_kit import operations as ops
from molcrys_kit.chemistry import (
    analyze_periodic_topology,
    annotate_chemistry,
    integer_translation_basis,
)
from molcrys_kit.constants.config import KEY_ATOM_ID, KEY_LABEL
from molcrys_kit.io import read_mol_crystal
from molcrys_kit.structures import CrystalMolecule, MolecularCrystal
from molcrys_kit.structures.connectivity import classify_bond_role
from molcrys_kit.structures.symmetry import FractionalAffineOperation

COPIES = ("graph", "records", "chemistry", "embedding", "crystal", "ase")
TOL = 1e-3
HELIUM = [0.4, 1.5, 2.0]

# A bonded molecule (index 0) beside a helium atom (index 1) that operations
# which remove or replace a molecule can act on.
TOPOLOGIES = {
    "finite": (
        "OOHH",
        [[3.0, 5, 5], [4.45, 5, 5], [2.7, 5.9, 5], [4.75, 4.6, 5.8]],
        [10.0, 10, 11],
    ),
    "self": ("C", [[0.2, 5, 5]], [1.4, 10, 10]),
    "parallel": ("CC", [[0.1, 5, 5], [1.35, 5, 5]], [2.55, 10, 10]),
    "zigzag": ("CC", [[0, 5, 5], [1.275, 5.8, 5]], [2.55, 10, 10]),
}


def _crystal(topology):
    symbols, positions, lengths = TOPOLOGIES[topology]
    crystal = MolecularCrystal.from_ase(
        Atoms(
            symbols + "He",
            positions=positions + [HELIUM],
            cell=np.diag(lengths),
            pbc=True,
        )
    )
    # Labels identify the source site even when a copy gets a fresh atom ID.
    for molecule in crystal.molecules:
        molecule.arrays[KEY_LABEL] = molecule.arrays[KEY_ATOM_ID].copy()
    annotate_chemistry(crystal)
    return crystal


# --- reading each copy ------------------------------------------------------


def _contact(left, right, shift, role, vector):
    """Canonical direction, including self contacts to opposite images."""
    shift = np.asarray(shift)
    vector = np.asarray(vector, float)
    assert shift.shape == (3,) and np.array_equal(shift, np.rint(shift))
    if (right, left, tuple(-shift)) < (left, right, tuple(shift)):
        left, right, shift, vector = right, left, -shift, -vector
    return (left, right, tuple(map(int, shift)), role), vector


def _same_contacts(left, right):
    """One vector per distinct atom pair, image and role."""
    a, b = dict(left), dict(right)
    return (
        len(a) == len(left) == len(right) == len(b)
        and a.keys() == b.keys()
        and all(np.allclose(a[key], b[key], atol=TOL, rtol=0) for key in a)
    )


def _atom_positions(crystal):
    return {
        str(atom_id): position
        for molecule in crystal.molecules
        for atom_id, position in zip(
            molecule.arrays.get(KEY_ATOM_ID, ()), molecule.positions
        )
    }


def _entity_contacts(entity, positions, lattice):
    symbols = {atom.atom_id: atom.element for atom in entity.atoms}
    contacts = []
    for bond in entity.bonds:
        left, right = bond.atom1_id, bond.atom2_id
        shift = np.asarray(bond.atom2_image_shift)
        vector = positions[right] - positions[left] + shift @ lattice
        # Provisional annotations carry no explicit renderer role.
        role = bond.kind.value
        if role == "unknown":
            role = classify_bond_role(
                symbols[left], symbols[right], np.linalg.norm(vector)
            )
        contacts.append(_contact(left, right, shift, role, vector))
    return contacts


def _generators_follow_bonds(entity):
    topology = analyze_periodic_topology(
        tuple(atom.atom_id for atom in entity.atoms), entity.bonds
    )
    return getattr(
        entity, "periodic_rank", 0
    ) == topology.rank and integer_translation_basis(
        getattr(entity, "translation_generators", ())
    ) == integer_translation_basis(topology.translation_generators)


def _records_by_molecule(crystal):
    """Count every image from the stored positions, as chemistry and graph do."""
    sites = {site.global_index: site for site in crystal.get_site_records()}
    assert (
        len({site.site_id for site in sites.values()})
        == len(sites)
        == sum(map(len, crystal.molecules))
    )
    open_axes = ~np.asarray(crystal.pbc, bool)
    assert not any(
        np.any(np.asarray(site.image_shift)[open_axes]) for site in sites.values()
    )
    grouped = {}
    for record in crystal.get_bond_records():
        left = sites[record.left_global_index]
        right = sites[record.right_global_index]
        assert left.molecule_index == right.molecule_index == record.molecule_index
        assert (left.local_index, right.local_index) == (
            record.left_local_index,
            record.right_local_index,
        )
        assert not np.any(np.asarray(record.right_image_shift)[open_axes])
        shift = (
            np.subtract(record.right_image_shift, right.image_shift) + left.image_shift
        )
        assert np.isclose(record.distance_A, np.linalg.norm(record.vector_A), atol=TOL)
        grouped.setdefault(record.molecule_index, []).append(
            _contact(left.site_id, right.site_id, shift, record.role, record.vector_A)
        )
    return grouped


def _all_contacts(grouped):
    return [contact for rows in grouped.values() for contact in rows]


def _graph_state(crystal, grouped):
    # A simple graph represents each distinct non-self pair exactly once. Any
    # of its parallel contacts is valid, with the image and vector of that edge.
    for index, molecule in enumerate(crystal.molecules):
        ids = molecule.arrays[KEY_ATOM_ID]
        known = dict(grouped.get(index, ()))
        pairs = {(i, j) for i, j, _, _ in known if i != j}
        graph = molecule.graph
        if set(graph) != set(range(len(molecule))) or len(graph.edges) != len(pairs):
            return "stale"
        for first, second, data in graph.edges(data=True):
            i, j = sorted((first, second))
            shift = np.asarray(data.get("image_shift", (0, 0, 0)))
            # Some distance graphs only carry a distance and no cached vector.
            vector = (
                molecule.positions[j] - molecule.positions[i] + shift @ crystal.lattice
            )
            distance = np.linalg.norm(vector)
            role = data.get(
                "role",
                classify_bond_role(molecule[i].symbol, molecule[j].symbol, distance),
            )
            key, oriented = _contact(ids[i], ids[j], shift, role, vector)
            if (
                key[:2] not in pairs
                or key not in known
                or not np.allclose(oriented, known[key], atol=TOL)
                or not np.allclose(data.get("vector", vector), vector, atol=TOL)
                or not np.isclose(data["distance"], distance, atol=TOL)
            ):
                return "stale"
    return "ok"


def _records_state(crystal, grouped, expected):
    records = _all_contacts(grouped)
    if len(records) != expected or len(dict(records)) != expected:
        return "stale"
    positions = _atom_positions(crystal)
    for (left, right, shift, _), vector in records:
        if np.any(np.asarray(shift)[~np.asarray(crystal.pbc, bool)]):
            return "stale"
        separation = positions[right] - positions[left]
        if not np.allclose(
            vector, separation + np.asarray(shift) @ crystal.lattice, atol=TOL
        ):
            return "stale"
    return "ok"


def _chemistry_states(crystal, grouped):
    """The molecule entities: their graphs, and the geometry stored with them."""
    lattice = np.asarray(crystal.lattice, float)
    bonded = [(crystal.molecules[index], rows) for index, rows in grouped.items()]
    attached = [(m, rows) for m, rows in bonded if m.chemical_entity is not None]
    # An entity left on any molecule has to name that molecule's atoms.
    misnamed = any(
        {atom.atom_id for atom in m.chemical_entity.atoms}
        != {str(value) for value in m.arrays.get(KEY_ATOM_ID, ())}
        for m in crystal.molecules
        if m.chemical_entity is not None
    )
    if not attached:
        return ("stale", "stale") if misnamed else ("dropped", "dropped")
    graph = "ok" if len(attached) == len(bonded) and not misnamed else "stale"
    geometry = "ok"
    positions = _atom_positions(crystal)
    for molecule, rows in attached:
        entity = molecule.chemical_entity
        ids = {str(value) for value in molecule.arrays.get(KEY_ATOM_ID, ())}
        if {atom.atom_id for atom in entity.atoms} != ids or not (
            _same_contacts(_entity_contacts(entity, positions, lattice), rows)
            and _generators_follow_bonds(entity)
        ):
            graph = "stale"
        embedding = entity.embedding
        if embedding is None:
            continue
        embedded = dict(embedding.coordinates_A)
        if (
            set(embedded) != ids
            or any(
                not np.allclose(embedded[key], positions[key], atol=TOL) for key in ids
            )
            or embedding.cell_A is None
            or not np.allclose(embedding.cell_A, lattice, atol=TOL)
        ):
            geometry = "stale"
    if all(m.chemical_entity.embedding is None for m, _ in attached):
        geometry = "dropped"
    return graph, geometry


def _crystal_state(crystal, grouped):
    chemistry = crystal.chemistry
    if chemistry is None:
        return "dropped"
    lattice = np.asarray(crystal.lattice, float)
    positions = _atom_positions(crystal)
    named = {atom.atom_id for part in chemistry.components for atom in part.atoms}
    if named != set(positions):
        return "stale"
    contacts = [
        contact
        for part in chemistry.components
        for contact in _entity_contacts(part, positions, lattice)
    ]
    if not _same_contacts(contacts, _all_contacts(grouped)):
        return "stale"
    if not all(_generators_follow_bonds(part) for part in chemistry.components):
        return "stale"
    return "ok"


def _ase_state(crystal, grouped):
    restored = MolecularCrystal.from_ase_atoms(crystal.to_ase())
    records = _all_contacts(grouped)
    restored_rows = _records_by_molecule(restored)
    if (
        _records_state(restored, restored_rows, len(records)) != "ok"
        or _graph_state(restored, restored_rows) != "ok"
        or not _same_contacts(_all_contacts(restored_rows), records)
    ):
        return "stale"
    had = any(
        m.chemical_entity is not None and m.chemical_entity.bonds
        for m in crystal.molecules
    )
    entities = [
        m.chemical_entity
        for m in restored.molecules
        if m.chemical_entity is not None and m.chemical_entity.bonds
    ]
    if not entities:
        return "dropped" if had or records else "ok"
    positions = _atom_positions(restored)
    lattice = np.asarray(restored.lattice, float)
    contacts = [
        contact
        for entity in entities
        for contact in _entity_contacts(entity, positions, lattice)
    ]
    if not _same_contacts(contacts, records):
        return "stale"
    return "ok" if all(map(_generators_follow_bonds, entities)) else "stale"


def _states(crystal, expected):
    def read(function, *args):
        try:
            return function(crystal, *args)
        except Exception as error:  # a copy that cannot be read is not usable
            return f"unreadable ({type(error).__name__})"

    grouped = _records_by_molecule(crystal)
    chemistry, embedding = _chemistry_states(crystal, grouped)
    return {
        "graph": read(_graph_state, grouped),
        "records": read(_records_state, grouped, expected),
        "chemistry": chemistry,
        "embedding": embedding,
        "crystal": read(_crystal_state, grouped),
        "ase": read(_ase_state, grouped),
    }


# --- the operations ---------------------------------------------------------


@dataclass(frozen=True)
class Operation:
    function: str | None  # name in ``molcrys_kit.operations``, None for methods
    apply: object  # crystal -> crystal
    copies: int = 1  # replicas of the source contacts in the result
    rigid: object = True  # contact lengths unchanged: True, False or "finite"
    added: object = field(default=lambda source, result: 0)  # new contacts


def _in_place(call):
    def apply(crystal):
        np.random.seed(0)
        call(crystal)
        return crystal

    return apply


def _replace_in_crystal(crystal):
    crystal.molecules[0] = ops.rotate_fragment_about_bond(
        crystal.molecules[0], 0, 1, 30.0
    )
    return crystal


def _new_atoms(source, result):
    return sum(map(len, result.molecules)) - sum(map(len, source.molecules))


def _neon():
    return CrystalMolecule(Atoms("Ne", positions=[HELIUM]), check_pbc=False)


class Refused(Exception):
    """An operation returned a refusal instead of a crystal."""


def _chemical_edit(crystal):
    edit = ops.ChemicalEdit(
        _neon(),
        "He",
        0,
        0,
        ops.PlacementPolicy(0, 0),
        ops.ChemicalAtomMapping(),
    )
    result = ops.apply_chemical_edit(
        crystal,
        ops.CrystalInventory(("A", "B"), (0, 0)),
        ops.CrystalEditSpec(edit, role="B"),
        seed=1,
    )
    if result.crystal is None:
        raise Refused(result.provenance.get("reason"))
    return result.crystal


_PERMUTE = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
_STRAIN = [[1.05, 0, 0], [0, 1, 0], [0, 0, 1]]
_TWOFOLD = FractionalAffineOperation(np.diag([-1, -1, 1]), np.zeros(3))
_Z = np.array([0.0, 0.0, 1.0])


def _symmetry_path(crystal):
    plan = ops.build_symmetry_path_plan(crystal, _TWOFOLD)
    return ops.interpolate_symmetry_path(plan, n_images=3)[1]


OPERATIONS = {
    "copy": Operation(None, lambda c: c.copy()),
    "get_supercell": Operation(None, lambda c: c.get_supercell(2, 1, 1), copies=2),
    "transform_cell basis": Operation(
        None, lambda c: c.transform_cell(matrix=_PERMUTE)
    ),
    "apply_cell_basis": Operation(
        "apply_cell_basis", lambda c: ops.apply_cell_basis(c, _PERMUTE)
    ),
    "transform_cell strain": Operation(
        None, lambda c: c.transform_cell(matrix=_STRAIN), rigid=False
    ),
    "transform_cell rigid com": Operation(
        None,
        lambda c: c.transform_cell(
            matrix=_STRAIN, position_mode="rigid_fractional_com"
        ),
        rigid=False,
    ),
    "create_supercell": Operation(
        "create_supercell",
        lambda c: ops.create_supercell(c, (2, 1, 1)),
        copies=2,
    ),
    "assemble_replica_supercell": Operation(
        "assemble_replica_supercell",
        lambda c: ops.assemble_replica_supercell([c, c.copy()], (2, 1, 1), [0, 1]),
        copies=2,
    ),
    "reorient_crystal": Operation(
        "reorient_crystal", lambda c: ops.reorient_crystal(c, (0, 1, 0))[0]
    ),
    "generate_topological_slab": Operation(
        "generate_topological_slab",
        lambda c: ops.generate_topological_slab(c, (0, 0, 1), layers=1, vacuum=5.0),
    ),
    "generate_slabs_with_terminations": Operation(
        "generate_slabs_with_terminations",
        lambda c: ops.generate_slabs_with_terminations(
            c, (0, 0, 1), layers=1, min_vacuum_size=5.0
        )[0][0],  # (slab, termination) pairs
    ),
    "translate_atom": Operation(
        "translate_atom",
        lambda c: ops.translate_atom(c, 0, 0, np.array([0.0, 0.1, 0.0])),
        rigid=False,
    ),
    "translate_molecule": Operation(
        "translate_molecule",
        lambda c: ops.translate_molecule(c, 0, np.array([0.7, 0.0, 0.0])),
    ),
    "rotate_molecule": Operation(
        "rotate_molecule",
        lambda c: ops.rotate_molecule(c, 0, _Z, 30.0),
        rigid="finite",  # turning one cell's part of a chain stretches it
    ),
    "replace_molecule": Operation(
        "replace_molecule", lambda c: ops.replace_molecule(c, 1, _neon())
    ),
    "gaussian displacement, crystal": Operation(
        "apply_gaussian_displacement_crystal",
        _in_place(lambda c: ops.apply_gaussian_displacement_crystal(c, 0.05)),
        rigid=False,
    ),
    "gaussian displacement, molecule": Operation(
        "apply_gaussian_displacement_molecule",
        _in_place(
            lambda c: ops.apply_gaussian_displacement_molecule(c.molecules[0], 0.05)
        ),
        rigid=False,
    ),
    "directional displacement": Operation(
        "apply_directional_displacement",
        _in_place(
            lambda c: ops.apply_directional_displacement(
                c.molecules[0], np.array([1.0, 0.0, 0.0]), 0.3
            )
        ),
    ),
    "random rotation": Operation(
        "apply_random_rotation",
        _in_place(lambda c: ops.apply_random_rotation(c.molecules[0], 25.0)),
        rigid="finite",
    ),
    "rotate_molecule_at_center": Operation(
        "rotate_molecule_at_center",
        _in_place(lambda c: ops.rotate_molecule_at_center(c.molecules[0], _Z, 30.0)),
        rigid="finite",
    ),
    "rotate_molecule_at_com": Operation(
        "rotate_molecule_at_com",
        _in_place(lambda c: ops.rotate_molecule_at_com(c.molecules[0], _Z, 30.0)),
        rigid="finite",
    ),
    "rotate_fragment_about_bond": Operation(
        "rotate_fragment_about_bond", _replace_in_crystal
    ),
    "rotate_fragment_in_crystal": Operation(
        "rotate_fragment_in_crystal",
        lambda c: ops.rotate_fragment_in_crystal(c, 0, 0, 1, 30.0),
    ),
    "add_hydrogens": Operation(
        "add_hydrogens",
        lambda c: ops.add_hydrogens(c),
        rigid=False,
        added=_new_atoms,
    ),
    "remove_solvents": Operation(
        "remove_solvents", lambda c: ops.remove_solvents(c, ["He"])
    ),
    "generate_vacancy": Operation(
        "generate_vacancy",
        lambda c: ops.generate_vacancy(c, [{"species_id": "He_1", "count": 1}]),
    ),
    "carve_void": Operation(
        "carve_void",
        lambda c: ops.carve_void(
            c,
            ops.ImplicitShape.sphere(0.5),
            center=HELIUM,
            target_spec={"He_1": 1},
        ),
    ),
    "apply_chemical_edit": Operation("apply_chemical_edit", _chemical_edit),
    "transform_crystal_fractional": Operation(
        "transform_crystal_fractional",
        lambda c: ops.transform_crystal_fractional(c, _TWOFOLD),
    ),
    "interpolate_symmetry_path": Operation("interpolate_symmetry_path", _symmetry_path),
    "interpolate_crystal": Operation(
        "interpolate_crystal",
        lambda c: ops.interpolate_crystal(
            c, ops.translate_molecule(c, 0, np.array([0.2, 0.0, 0.0])), n_images=3
        )[1],
    ),
    "interpolate_crystal_vc": Operation(
        "interpolate_crystal_vc",
        lambda c: ops.interpolate_crystal_vc(
            c, c.transform_cell(matrix=_STRAIN), n_images=3
        )[1],
        rigid=False,
    ),
    "interpolate_coframe rigid": Operation(
        "interpolate_coframe",
        lambda c: ops.interpolate_coframe(
            c, ops.translate_molecule(c, 0, np.array([0.2, 0.0, 0.0])), n_images=3
        )[1],
    ),
    "interpolate_coframe conformational": Operation(
        None,
        lambda c: ops.interpolate_coframe(
            c,
            ops.translate_molecule(c, 0, np.array([0.2, 0.0, 0.0])),
            mode="conformational",
            # A pure translation has a near-identity fitted rotation; the
            # default method must handle it (rotation_to_axis_angle resolves
            # an angle of round-off size as zero).
            n_images=3,
        )[1],
        rigid=False,
    ),
    "interpolate_coframe variable cell": Operation(
        None,
        lambda c: ops.interpolate_coframe(
            c, c.transform_cell(matrix=_STRAIN), variable_cell=True, n_images=3
        )[1],
        rigid=False,
    ),
}

# Public functions that carry no attached chemistry into a new geometry.
OUT_OF_SCOPE = {
    **dict.fromkeys(
        (
            "partition_at_bond",
            "get_surface_basis",
            "enumerate_terminations",
            "resolve_desolvation_targets",
            "periodic_clash_diagnostics",
            "build_symmetry_path_plan",
            "enumerate_crystal_correspondences",
            "best_atom_mapping",
            "find_flipping_molecules",
            "match_molecules",
            "match_molecules_vc",
            "analyze_molecular_pose",
            "analyze_site_symmetry",
            "intermolecular_contacts",
            "prepare_construction_context",
            "prepare_context_from_cif",
            "read_statistical_disorder_companion",
            "legacy_workflow_targets",
            "path_restraint_target",
            "check_reactive_bond_invariant",
            "check_reactive_neb_band",
            "search_path_detours",
        ),
        "analysis or planning; returns no new geometry",
    ),
    **dict.fromkeys(
        (
            "build_molecular_crystal",
            "build_orientational_disorder",
            "build_symmetry_complete_crystal",
            "construct_molecular_crystal",
            "construct_statistical_disorder",
            "select_ordered_realization",
            "build_periodic_chains",
            "pack_molecules",
        ),
        "constructs a crystal from templates; no source chemistry to carry",
    ),
    **dict.fromkeys(
        ("carve_cluster", "carve_nanocluster"), "returns a cluster, not a crystal"
    ),
    "write_cf0": "writes files",
    "write_reactive_path": "writes files",
    "write_reactive_path_trajectory": "writes files",
    "lift_path": "re-images existing ASE frames by lattice translations; builds no crystal",
}

# Public functions that belong in the matrix and are not in it yet.
NOT_YET_COVERED = {
    **dict.fromkeys(
        (
            "interpolate_molecule",
            "interpolate_pose",
            "interpolate_molecule_with_internal_dofs",
            "positions_for_state",
        ),
        "returns bare molecules, poses or coordinates",
    ),
    **dict.fromkeys(
        ("set_ring_conformation", "interpolate_ring_conformation"),
        "needs a ring, which no topology here has",
    ),
    **dict.fromkeys(
        (
            "generate_collective_symmetry_path",
            "interpolate_periodic_paths",
            "interpolate_reactive_path",
            "interpolate_kinematic",
            "optimize_kinematic_path",
            "path_from_states",
            "resample_kinematic_path",
            "sample_path_frames",
            "crystal_frames_from_path",
            "states_from_crystal_frames",
            "path_to_ase_images",
            "compose_path_images",
            "refine_idpp_path",
            "build_reactive_endpoints",
            "interpolate_reactive_endpoints",
            "reactive_path_to_ase_images",
            "reactive_path_from_ase_images",
            "read_reactive_path_trajectory",
        ),
        "path generation needs its own endpoints and settings",
    ),
    "transfer_packing": "needs a template crystal and a packing plan",
}


def test_every_public_operation_is_classified():
    public = {
        name
        for name in ops.__all__
        if inspect.isfunction(getattr(ops, name))
        or inspect.isbuiltin(getattr(ops, name))
    }
    covered = {op.function for op in OPERATIONS.values() if op.function}
    listed = [covered, set(OUT_OF_SCOPE), set(NOT_YET_COVERED)]
    assert public - set().union(*listed) == set(), "classify these operations"
    assert set().union(*listed) - public == set(), "no longer public"
    assert sum(map(len, listed)) == len(set().union(*listed))


# --- expected results -------------------------------------------------------


class KnownGap(AssertionError):
    """Exactly the recorded copies are wrong; anything else is a new failure."""


ALL = tuple(TOPOLOGIES)
PERIODIC = ("self", "parallel", "zigzag")
CHAINS = ("parallel", "zigzag")
SUPERCELLS = ("get_supercell", "create_supercell")
SLABS = ("generate_topological_slab", "generate_slabs_with_terminations")
REMOVALS = ("generate_vacancy", "carve_void")
DROPPED = dict.fromkeys(("chemistry", "embedding", "crystal", "ase"), "dropped")
UNREADABLE = {"ase": "unreadable (ValueError)"}
# There is no second atom in the one-atom chain to rotate about.
NOT_APPLICABLE = {
    ("rotate_fragment_about_bond", "self"),
    ("rotate_fragment_in_crystal", "self"),
}


def _table(rules):
    """Merge rules of (operations, topologies, states, reason) per cell."""
    table = {}
    for names, topologies, states, reason in rules:
        for name in names:
            for topology in topologies:
                if (name, topology) in NOT_APPLICABLE:
                    continue
                merged, reasons = table.get((name, topology), ({}, []))
                table[name, topology] = ({**merged, **states}, reasons + [reason])
    return table


_PARTLY = "from_ase_atoms refuses a partly annotated crystal's own to_ase by design"

# What an operation is meant to do, other than keeping every copy.
INTENDED = _table(
    [
        (
            SUPERCELLS + ("assemble_replica_supercell",),
            PERIODIC,
            DROPPED,
            "only finite graphs are replicated",
        ),
        (("add_hydrogens",), ALL, DROPPED, "new atoms need a fresh annotation"),
        (SLABS + ("reorient_crystal",), ALL, DROPPED, "reports omitted chemistry"),
        (("replace_molecule",), ALL, UNREADABLE, _PARTLY),
        (("apply_chemical_edit",), ("finite",), UNREADABLE, _PARTLY),
        (
            ("transform_cell rigid com",),
            PERIODIC,
            {"raises": "ValueError"},
            "no finite centre of mass",
        ),
        (
            ("apply_chemical_edit",),
            PERIODIC,
            {"raises": "Refused"},
            "periodic frameworks are unsupported",
        ),
        (
            ("interpolate_coframe conformational",),
            CHAINS,
            {"raises": "CoFrameAmbiguousMappingError"},
            "equivalent atoms along a chain make the mapping ambiguous: refused, not guessed",
        ),
    ]
)

_EMBEDDING = {"embedding": "stale"}
_MOVED = "moves atoms and leaves the embedded coordinates behind"
_LEFT = "returns a crystal without crystal.chemistry; molecules keep theirs"

# Wrong today. Delete a rule, or a name in it, once the operation is fixed.
KNOWN_GAPS = _table(
    [
        (
            (
                "translate_atom",
                "translate_molecule",
                "gaussian displacement, crystal",
                "gaussian displacement, molecule",
                "directional displacement",
                "interpolate_symmetry_path",
                "interpolate_crystal",
                "interpolate_crystal_vc",
                "interpolate_coframe rigid",
                "interpolate_coframe variable cell",
            ),
            ALL,
            _EMBEDDING,
            _MOVED,
        ),
        (
            ("interpolate_coframe conformational",),
            ("finite", "self"),
            _EMBEDDING,
            _MOVED,
        ),
        (
            (
                "rotate_molecule",
                "random rotation",
                "rotate_molecule_at_center",
                "rotate_molecule_at_com",
            ),
            ("finite",) + CHAINS,
            _EMBEDDING,
            _MOVED,
        ),
        (
            ("rotate_fragment_about_bond", "rotate_fragment_in_crystal"),
            ("finite",),
            _EMBEDDING,
            _MOVED,
        ),
        (
            (
                "translate_atom",
                "translate_molecule",
                "rotate_molecule",
                "replace_molecule",
                "rotate_fragment_in_crystal",
                "remove_solvents",
                "interpolate_crystal_vc",
                "interpolate_coframe variable cell",
                *REMOVALS,
            ),
            ALL,
            {"crystal": "dropped"},
            _LEFT,
        ),
        (("apply_chemical_edit",), ("finite",), {"crystal": "dropped"}, _LEFT),
    ]
)


def _assert_replicas(source, result, repeats, translations=None):
    """Lift each source contact to its target atom and supercell image."""
    translations = translations or {}
    source_sites = {site.site_id: site for site in source.get_site_records()}
    assert len(result.get_site_records()) == len(source_sites) * np.prod(repeats)
    replicas = {}
    for site in result.get_site_records():
        original = source_sites[site.label]
        assert site.symbol == original.symbol
        delta = np.subtract(site.cartesian_position_A, original.cartesian_position_A)
        cell = np.rint(np.linalg.solve(source.lattice.T, delta)).astype(int)
        np.testing.assert_allclose(
            delta, cell @ source.lattice + translations.get(tuple(cell), 0), atol=TOL
        )
        replicas[original.site_id, tuple(cell)] = site.site_id
    assert set(replicas) == {
        (atom, cell) for atom in source_sites for cell in np.ndindex(repeats)
    }

    expected = []
    for (left, right, shift, role), vector in _all_contacts(
        _records_by_molecule(source)
    ):
        for cell in np.ndindex(repeats):
            image, target = np.divmod(np.add(cell, shift), repeats)
            # The translated replica in this fixture cannot witness a
            # contact reaching it at the position of the unshifted copy.
            if translations and not np.allclose(
                translations.get(cell, 0), translations.get(tuple(target), 0), atol=TOL
            ):
                continue
            expected.append(
                _contact(
                    replicas[left, cell],
                    replicas[right, tuple(target)],
                    image,
                    role,
                    vector,
                )
            )
    assert _same_contacts(_all_contacts(_records_by_molecule(result)), expected)


def _run(name, topology):
    operation = OPERATIONS[name]
    source = _crystal(topology)
    pristine = _crystal(topology)
    try:
        result = operation.apply(source)
    except Exception as error:
        return {"raises": type(error).__name__}
    records = _all_contacts(_records_by_molecule(pristine))
    expected = len(records) * operation.copies + operation.added(pristine, result)
    if operation.copies > 1:
        _assert_replicas(pristine, result, (operation.copies, 1, 1))
    else:
        # Comparing the copies to each other would miss a consistent rewire
        # in every copy. Only these two operations change the winding axes
        # of our fixtures (the chain lies along a).
        change = {
            "transform_cell basis": np.asarray(_PERMUTE).T,
            "apply_cell_basis": np.asarray(_PERMUTE).T,
            "transform_crystal_fractional": _TWOFOLD.rotation.T,
        }.get(name, np.eye(3, dtype=int))
        rigid = operation.rigid is True or (
            operation.rigid == "finite" and topology == "finite"
        )
        actual = dict(_all_contacts(_records_by_molecule(result)))
        for (left, right, shift, role), vector in records:
            key, _ = _contact(left, right, shift @ change, role, vector)
            assert key in actual
            if rigid:
                assert np.linalg.norm(actual[key]) == pytest.approx(
                    np.linalg.norm(vector), abs=TOL
                )
    return _states(result, expected)


def test_contact_identity_distinguishes_equal_vectors():
    shift = (1, 0, 0)
    vector = [1.0, 0.0, 0.0]

    def edge(left, right, image=shift, role="covalent"):
        return _contact(left, right, image, role, vector)

    edges = [edge("A", "B"), edge("C", "D")]
    reverse = _contact("B", "A", np.negative(shift), "covalent", np.negative(vector))
    assert _same_contacts(edges, [edges[1], reverse])
    assert not _same_contacts(edges, [edge("A", "D"), edge("C", "B")])
    assert not _same_contacts(edges, [edges[0], edge("C", "D", (0, 0, 0))])
    assert not _same_contacts(edges, [edges[0], edge("C", "D", role="coordination")])


@pytest.mark.parametrize("topology", ["finite", "parallel"])
def test_empty_graph_cannot_represent_bonded_pairs(topology):
    crystal = _crystal(topology)
    records = _records_by_molecule(crystal)
    crystal.molecules[0].graph.clear_edges()
    assert _graph_state(crystal, records) == "stale"


@pytest.mark.parametrize("attribute", ["distance", "vector", "image_shift", "role"])
def test_graph_edge_must_match_its_contact(attribute):
    crystal = _crystal("parallel")
    records = _records_by_molecule(crystal)
    edge = crystal.molecules[0].graph[0][1]
    edge[attribute] = {
        "distance": 8.0,
        "vector": np.negative(edge["vector"]),
        "image_shift": (-1, 0, 0),
        "role": "coordination",
    }[attribute]
    assert _graph_state(crystal, records) == "stale"


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_source_crystal_is_consistent(topology):
    crystal = _crystal(topology)
    records = crystal.get_bond_records()
    assert records
    assert _states(crystal, len(records)) == dict.fromkeys(COPIES, "ok")


@pytest.mark.parametrize("name", SUPERCELLS + ("assemble_replica_supercell",))
@pytest.mark.parametrize("topology", PERIODIC)
def test_supercell_says_what_chemistry_it_left_out(name, topology):
    result = OPERATIONS[name].apply(_crystal(topology))
    report = result.metadata["molcrys_supercell_chemistry"]
    assert report["finite_graphs"] == "partial"
    assert report["unavailable"]


def _what_a_supercell_holds(crystal):
    return {
        "formulas": sorted(
            Counter(m.get_chemical_formula() for m in crystal.molecules).items()
        ),
        "lattice": np.round(np.asarray(crystal.lattice, float), 6).tolist(),
        "pbc": tuple(bool(flag) for flag in crystal.pbc),
        "contacts": sorted(
            (round(record.distance_A, 3), record.role)
            for record in crystal.get_bond_records()
        ),
        "entities": sum(m.chemical_entity is not None for m in crystal.molecules),
        "chemistry": crystal.chemistry is not None,
    }


@pytest.mark.parametrize("topology", ALL)
def test_assembling_copies_of_one_crystal_equals_get_supercell(topology):
    crystal = _crystal(topology)
    cells = (2, 2, 1)
    repeated = crystal.get_supercell(*cells)
    assembled = ops.assemble_replica_supercell([crystal], cells, [0, 0, 0, 0])
    assert _what_a_supercell_holds(assembled) == _what_a_supercell_holds(repeated)
    for supercell in (repeated, assembled):
        _assert_replicas(crystal, supercell, cells)
        restored = MolecularCrystal.from_ase_atoms(supercell.to_ase())
        _assert_replicas(crystal, restored, cells)


@pytest.mark.parametrize("topology", ALL)
def test_each_replica_keeps_its_own_coordinates(topology):
    crystal = _crystal(topology)
    slid = ops.transform_crystal_fractional(
        crystal, FractionalAffineOperation(np.eye(3), np.array([0.0, 0.03, 0.0]))
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assembled = ops.assemble_replica_supercell([crystal, slid], (2, 1, 1), [0, 1])
    # Replicas that differ do not determine the contacts between their cells.
    # Those are left out and reported; every other record sits at its atoms.
    left_out = assembled.metadata["replica_supercell"].get("contacts_left_out", 0)
    assert bool(left_out) == (topology != "finite")
    assert any("left out" in str(warning.message) for warning in caught) == bool(
        left_out
    )
    _assert_replicas(
        crystal,
        assembled,
        (2, 1, 1),
        translations={(1, 0, 0): np.array([0.0, 0.03, 0.0]) @ crystal.lattice},
    )
    states = _states(assembled, len(assembled.get_bond_records()))
    assert states["records"] == "ok"
    if topology == "finite":
        # The chemistry of the second replica sits at its own coordinates.
        assert states == dict.fromkeys(COPIES, "ok")


@pytest.mark.parametrize(
    "pbc, rotation, kept",
    [
        ((True, True, False), [[0, 0, 1], [0, 1, 0], [1, 0, 0]], False),
        ((True, False, False), [[0, 1, 0], [1, 0, 0], [0, 0, 1]], False),
        ((True, True, False), [[0, 1, 0], [1, 0, 0], [0, 0, 1]], True),
        ((True, True, False), [[1, 0, 0], [0, -1, 0], [0, 0, -1]], True),
        ((True, True, True), [[0, 0, 1], [0, 1, 0], [1, 0, 0]], True),
    ],
)
def test_symmetry_operation_keeps_open_axes_open(pbc, rotation, kept):
    """An axis swap cannot move a lattice image onto an axis that has none."""
    atoms = Atoms(
        "CCO",
        positions=[[0, 5, 5], [1.25, 5.8, 5], [2.5, 5, 5]],
        cell=np.diag([3.8, 3.8, 3.8]),
        pbc=pbc,
    )
    crystal = MolecularCrystal.from_ase(atoms)
    annotate_chemistry(crystal)
    operation = FractionalAffineOperation(np.array(rotation), np.zeros(3))
    if not kept:
        with pytest.raises(ValueError, match="non-periodic"):
            ops.transform_crystal_fractional(crystal, operation)
        return
    result = ops.transform_crystal_fractional(crystal, operation)
    open_axes = ~np.asarray(result.pbc, bool)
    for record in result.get_bond_records():
        assert not np.any(np.asarray(record.right_image_shift)[open_axes])


_CELLS = {
    "cubic": np.eye(3) * 1.5,
    "monoclinic": cellpar_to_cell([1.5, 1.6, 1.7, 90, 105, 90]),
    "triclinic": cellpar_to_cell([1.5, 1.6, 1.7, 80, 95, 100]),
}


@pytest.mark.parametrize("hkl", [(0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 1)])
@pytest.mark.parametrize("cell", _CELLS)
def test_slab_keeps_or_counts_every_bond_end(cell, hkl):
    """A slab keeps a contact or counts it as dangling; no bond end is lost.

    ``slab_dangling_bonds`` counts the bond ends left open on atoms kept in the
    slab, one for each contact a surface cuts. Each kept contact has two ends, so
    ``2 * kept + dangling`` equals the ends the slab's atoms had in the crystal.
    """
    source = MolecularCrystal.from_ase(
        Atoms("C", scaled_positions=[[0.2, 0.2, 0.2]], cell=_CELLS[cell], pbc=True)
    )
    annotate_chemistry(source)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slab = ops.generate_topological_slab(source, hkl, layers=2, vacuum=5.0)
    atoms = sum(len(molecule) for molecule in slab.molecules)
    ends_in_crystal = 2 * len(source.get_bond_records()) * atoms
    kept = len(slab.get_bond_records())
    dangling = slab.metadata.get("slab_dangling_bonds", 0)
    assert 2 * kept + dangling == ends_in_crystal
    assert dangling > 0


@pytest.mark.parametrize("hkl", [(0, 0, 1), (1, 0, 0)])
def test_triclinic_slab_keeps_the_right_zigzag_contacts(hkl):
    """C1 and C2 are distinct. C2 contacts O1 one repeat further along a."""
    source = read_mol_crystal(
        Path(__file__).parents[2] / "data" / "cif" / "synthetic_mixed_zigzag_chain.cif"
    )
    layers = 3
    cut = hkl == (1, 0, 0)
    slab = ops.generate_topological_slab(source, hkl, layers=layers, vacuum=5.0)
    # In this cell (001) leaves a in the plane and (100) stacks along a.
    # Sort copies of each source label by height, independent of atom order.
    sites = slab.get_site_records()
    replicas = {}
    for original in source.get_site_records():
        copies = sorted(
            (s for s in sites if s.label == original.label),
            key=lambda s: s.cartesian_position_A[2],
        )
        assert len(copies) == layers
        for layer, site in enumerate(copies):
            assert site.symbol == original.symbol
            replicas[original.site_id, layer] = site.site_id

    # Compare full vectors in the frame where the first surface axis
    # points along x and the face normal points along z.
    a, b = (ops.get_surface_basis(*hkl, source.lattice).T @ source.lattice)[:2]
    x = a / np.linalg.norm(a)
    z = np.cross(a, b)
    z /= np.linalg.norm(z)
    rotation = np.column_stack((x, np.cross(z, x), z))
    expected = []
    for (left, right, shift, role), vector in _all_contacts(
        _records_by_molecule(source)
    ):
        for layer in range(layers):
            target = layer + shift[0] if cut else layer
            if 0 <= target < layers:
                image = (0, 0, 0) if cut else shift
                expected.append(
                    _contact(
                        replicas[left, layer],
                        replicas[right, target],
                        image,
                        role,
                        vector @ rotation,
                    )
                )
    grouped = _records_by_molecule(slab)
    actual = _all_contacts(grouped)
    assert _same_contacts(actual, expected)
    dangling = slab.metadata.get("slab_dangling_bonds", 0)
    assert dangling == (2 if cut else 0)
    assert 2 * len(actual) + dangling == 2 * layers * len(source.get_bond_records())
    assert _records_state(slab, grouped, len(expected)) == "ok"
    assert _graph_state(slab, grouped) == "ok"


# A rigid path turns each molecule while the lattice stays. The molecule can turn
# only about directions along which its periodic component does not repeat.
# Fragments of three non-collinear atoms, so that the best rotation is unique.
_TURN_X = [1, -1, -1]
_TURN_Y = [-1, 1, -1]
_TURN_Z = [-1, -1, 1]
_SLIDE = ([1, 1, 1], (0.1, 0.0, 0.0))
_FRAGMENTS = {
    "finite": ("CCO", [[3.0, 5, 5], [4.25, 5.8, 5], [5.5, 5, 5]], [10, 10, 10]),
    # The same fragment stored across the cell face, as one contiguous molecule.
    "finite across a face": (
        "CCO",
        [[9.2, 5, 5], [10.45, 5.8, 5], [11.7, 5, 5]],
        [10, 10, 10],
    ),
    "chain along x": ("CCO", [[0, 5, 5], [1.25, 5.8, 5], [2.5, 5, 5]], [3.8, 10, 10]),
    "layer in xy": (
        "CCN",
        [[0.2, 0.2, 5], [1.45, 0.6, 5], [0.6, 1.5, 5]],
        [2.5, 2.5, 10],
    ),
}


@pytest.mark.parametrize(
    "fragment, turn, allowed",
    [
        ("finite", _TURN_Z, True),
        ("finite across a face", _TURN_Z, True),
        ("finite across a face", _TURN_X, True),
        ("chain along x", _TURN_X, True),
        ("chain along x", _TURN_Y, False),
        ("chain along x", _TURN_Z, False),
        ("chain along x", _SLIDE[0], True),
        ("layer in xy", _TURN_X, False),
        ("layer in xy", _TURN_Z, False),
        ("layer in xy", _SLIDE[0], True),
    ],
)
def test_rigid_path_refuses_to_turn_a_periodic_direction(fragment, turn, allowed):
    symbols, positions, lengths = _FRAGMENTS[fragment]
    crystal = MolecularCrystal.from_ase(
        Atoms(
            symbols + "He",
            positions=positions + [HELIUM],
            cell=np.diag(lengths),
            pbc=True,
        )
    )
    annotate_chemistry(crystal)
    shift = _SLIDE[1] if turn == _SLIDE[0] else (0.0, 0.0, 0.0)
    operation = FractionalAffineOperation(np.diag(turn), np.array(shift))
    if allowed:
        assert ops.build_symmetry_path_plan(crystal, operation)
    else:
        with pytest.raises(ops.RigidReachabilityError, match="periodic"):
            ops.build_symmetry_path_plan(crystal, operation)


def _cases():
    for name in OPERATIONS:
        for topology in TOPOLOGIES:
            if (name, topology) in NOT_APPLICABLE:
                continue
            marks = ()
            if (name, topology) in KNOWN_GAPS:
                marks = pytest.mark.xfail(
                    raises=KnownGap,
                    strict=True,
                    reason="; ".join(KNOWN_GAPS[name, topology][1]),
                )
            yield pytest.param(name, topology, marks=marks, id=f"{name}-{topology}")


@pytest.mark.parametrize("name, topology", list(_cases()))
def test_bond_data_follows(name, topology):
    found = _run(name, topology)
    expected = INTENDED.get((name, topology), ({}, []))[0]
    if "raises" not in expected:
        expected = {**dict.fromkeys(COPIES, "ok"), **expected}
    if (name, topology) in KNOWN_GAPS:
        if found == {**expected, **KNOWN_GAPS[name, topology][0]}:
            raise KnownGap(found)
    assert found == expected
