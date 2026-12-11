"""Coordinate stereochemistry using a self-contained CIP digraph engine.

The implementation in this module does not call an external chemistry engine.
It constructs hierarchical ligand digraphs from stable atom identities and
applies IUPAC Blue Book 2013 sequence rules in rule order. It assigns ordinary
tetrahedral ``R``/``S`` centers and double-bond ``E``/``Z`` units using
sequence rules 1a, 1b, and 2, including multiple-bond and saturated-ring
duplicate nodes.

A carbocyclic aromatic bond contributes one duplicate node, the same
expansion as a double bond. That is not the P-92.1.4.4 average used for a
heteroatom in a mancude ring. A ring that is revisited still produces the
ordinary duplicate node. Sequence rules 3--5, unresolved bond orders, and any
other digraph the engine cannot rank stay indeterminate: a non-CIP ordering
is not published as ``R``/``S``.

An explicit OpenSMILES ``@``/``@@`` token is read in notation-neighbour
order. A bracket hydrogen occupies the slot immediately after the atomic
symbol: after the from-atom, or first when the chiral atom starts the
string. Directional ``/`` and ``\\`` bonds are compared after both markers
point away from the double bond, so an equivalent traversal keeps E/Z.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

import numpy as np
from ase.data import atomic_masses, atomic_numbers

from ..constants.config import STEREOCHEMISTRY_CONFIG
from .models import (
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    Embedding,
    Evidence,
    EvidenceSource,
    FiniteChemicalEntity,
    InferenceStatus,
    PeriodicChemicalEntity,
    DEFAULT_VALENCE,
)


class StereoKind(str, Enum):
    """Supported stereogenic-unit families."""

    TETRAHEDRAL = "tetrahedral"
    DOUBLE_BOND = "double_bond"


@dataclass(frozen=True)
class StereoDescriptor:
    """One auditable atom- or bond-level stereochemical conclusion."""

    kind: StereoKind
    center_atom_id: str
    descriptor: str | None
    cip_order: tuple[str, ...]
    status: InferenceStatus
    reason: str
    rules_applied: tuple[str, ...]
    signed_volume: float | None = None

    @property
    def is_assigned(self) -> bool:
        return self.descriptor is not None


@dataclass(frozen=True)
class StereoReport:
    """Stereochemical conclusions for one chemical entity and embedding."""

    entity_id: str
    descriptors: tuple[StereoDescriptor, ...]
    status: InferenceStatus
    evidence: tuple[Evidence, ...]
    warnings: tuple[str, ...] = ()

    def for_atom(self, atom_id: str) -> StereoDescriptor | None:
        """Return the descriptor record for one stable atom identity."""
        return next(
            (item for item in self.descriptors if item.center_atom_id == atom_id),
            None,
        )


@dataclass(frozen=True)
class _DigraphNode:
    element: str
    isotope: int | None
    duplicate_origin_depth: int | None
    children: tuple["_DigraphNode", ...] = ()


class _CIPIndeterminate(ValueError):
    pass


def assign_stereochemistry(
    entity: FiniteChemicalEntity | PeriodicChemicalEntity,
    embedding: Embedding | None = None,
) -> StereoReport:
    """Assign coordinate-supported tetrahedral ``R``/``S`` and alkene ``E``/``Z``.

    Near-planar geometry, unresolved bond orders, periodic-image ligands, or
    ligand ties that may require sequence rules 3--5 are reported as
    indeterminate rather than forced into an ``R``/``S`` label.
    """
    coordinates = embedding or entity.embedding
    atoms = {atom.atom_id: atom for atom in entity.atoms}
    adjacency = _adjacency(entity.bonds)
    evidence = Evidence(
        source=EvidenceSource.INFERRED,
        method="IUPAC_Blue_Book_2013_P-92_rules_1a_1b_2",
        detail="Hierarchical digraph with multiple-bond and ring duplicate nodes.",
    )
    descriptors: list[StereoDescriptor] = []
    warnings: list[str] = []

    for center in entity.atoms:
        incident = adjacency.get(center.atom_id, ())
        explicit_ligands = [
            (other_id, bond)
            for other_id, bond in incident
            if bond.kind not in {BondKind.IONIC, BondKind.METALLIC}
        ]
        implicit_count = int(center.implicit_hydrogens or 0)
        if len(explicit_ligands) + implicit_count != 4:
            continue
        # A centre carrying two or more implicit hydrogens cannot be
        # stereogenic.  Do not report it as an unresolved descriptor merely
        # because default-valence completion made the tetrahedral valence
        # explicit (terminal methyl groups are the common case).
        if implicit_count > 1 and center.stereochemistry not in {"@", "@@"}:
            continue
        descriptor = _assign_tetrahedral_center(
            center,
            explicit_ligands,
            implicit_count,
            atoms,
            adjacency,
            coordinates,
        )
        descriptors.append(descriptor)
        if descriptor.status is InferenceStatus.INDETERMINATE:
            warnings.append(f"{center.atom_id}: {descriptor.reason}")

    seen_double_bonds = set()
    for bond in entity.bonds:
        if bond.kind in {BondKind.IONIC, BondKind.METALLIC} or bond.order != 2.0:
            continue
        edge = frozenset((bond.atom1_id, bond.atom2_id))
        if edge in seen_double_bonds:
            continue
        seen_double_bonds.add(edge)
        descriptor = _assign_double_bond(bond, atoms, adjacency, coordinates)
        if descriptor is None:
            continue
        descriptors.append(descriptor)
        if descriptor.status is InferenceStatus.INDETERMINATE:
            warnings.append(f"{bond.atom1_id}={bond.atom2_id}: {descriptor.reason}")

    status = (
        InferenceStatus.INDETERMINATE
        if any(item.status is InferenceStatus.INDETERMINATE for item in descriptors)
        else InferenceStatus.INFERRED
    )
    return StereoReport(
        entity_id=entity.entity_id,
        descriptors=tuple(descriptors),
        status=status,
        evidence=(evidence,),
        warnings=tuple(warnings),
    )


def _assign_tetrahedral_center(
    center: ChemicalAtom,
    explicit_ligands: list[tuple[str, ChemicalBond]],
    implicit_count: int,
    atoms: dict[str, ChemicalAtom],
    adjacency: dict[str, tuple[tuple[str, ChemicalBond], ...]],
    embedding: Embedding | None,
) -> StereoDescriptor:
    rules = ("P-92.2.1 (1a)", "P-92.2.2 (1b)", "P-92.3 (2)")
    if any(any(bond.atom2_image_shift) for _, bond in explicit_ligands):
        return _indeterminate(center.atom_id, rules, "periodic-image CIP ligands are not expanded yet")
    if implicit_count > 1:
        return _indeterminate(center.atom_id, rules, "multiple indistinguishable implicit hydrogens")

    recorded = _chiral_neighbor_order(center)
    if recorded:
        known = {atom_id for atom_id, _ in explicit_ligands}
        # A bracket hydrogen is part of the OpenSMILES neighbour order. The
        # parser records it as ``<atom-id>:implicit-H`` at the notation slot
        # (after the from-atom, or first when the chiral atom starts the
        # string). Dropping that slot and appending the hydrogen would reverse
        # an equivalent traversal.
        ligand_ids = [
            atom_id
            for atom_id in recorded
            if atom_id in known or atom_id.endswith(":implicit-H")
        ]
        ligand_ids.extend(
            atom_id for atom_id, _ in explicit_ligands if atom_id not in ligand_ids
        )
    else:
        ligand_ids = [atom_id for atom_id, _ in explicit_ligands]
    if implicit_count and not any(
        atom_id.endswith(":implicit-H") for atom_id in ligand_ids
    ):
        ligand_ids.append(f"{center.atom_id}:implicit-H")
    try:
        priorities = [
            (
                _implicit_hydrogen_priority()
                if ligand_id.endswith(":implicit-H")
                else _ligand_priority(
                    center.atom_id,
                    ligand_id,
                    atoms,
                    adjacency,
                )
            )
            for ligand_id in ligand_ids
        ]
    except _CIPIndeterminate as exc:
        # Do not publish a cycle-cutting atomic-number order as R/S. That
        # ranking is not CIP and can invert an anomeric descriptor.
        return _indeterminate(
            center.atom_id,
            rules,
            f"CIP ranking is indeterminate ({exc}); a non-CIP ranking is not published as an R/S descriptor",
        )

    # A bracket atom's @/@@ token is an explicit stereochemical assertion.
    # OpenSMILES defines its orientation from the neighbour order in the
    # notation; the parser retains that order in the adjacency lists.  Use
    # CIP priorities to convert the token orientation into an R/S descriptor
    # without requiring a 3-D embedding.  The token itself is kept on the
    # ChemicalAtom, so callers can still emit a lossless SMILES.
    if center.stereochemistry in {"@", "@@"}:
        return _assign_explicit_tetrahedral(
            center,
            ligand_ids,
            priorities,
            rules,
        )

    if len(set(priorities)) != 4:
        tied = tuple(
            ligand_id
            for ligand_id, priority in zip(ligand_ids, priorities)
            if priorities.count(priority) > 1
        )
        return StereoDescriptor(
            kind=StereoKind.TETRAHEDRAL,
            center_atom_id=center.atom_id,
            descriptor=None,
            cip_order=tied,
            status=InferenceStatus.INDETERMINATE,
            reason="ligands remain tied after sequence rules 1a, 1b, and 2",
            rules_applied=rules,
        )

    ranked = sorted(
        zip(ligand_ids, priorities),
        key=lambda item: item[1],
        reverse=True,
    )
    cip_order = tuple(ligand_id for ligand_id, _ in ranked)
    if embedding is None:
        return _indeterminate(center.atom_id, rules, "3D embedding is unavailable", cip_order)

    try:
        center_position = np.asarray(embedding.position(center.atom_id), dtype=float)
        vectors = [
            _ligand_vector(ligand_id, center.atom_id, center_position, cip_order, embedding)
            for ligand_id in cip_order
        ]
    except (KeyError, ValueError) as exc:
        return _indeterminate(center.atom_id, rules, str(exc), cip_order)

    signed_volume = _normalized_tetrahedral_volume(vectors)
    threshold = STEREOCHEMISTRY_CONFIG["MIN_NORMALIZED_TETRAHEDRAL_VOLUME"]
    if not np.isfinite(signed_volume) or abs(signed_volume) < threshold:
        return StereoDescriptor(
            kind=StereoKind.TETRAHEDRAL,
            center_atom_id=center.atom_id,
            descriptor=None,
            cip_order=cip_order,
            status=InferenceStatus.INDETERMINATE,
            reason="tetrahedral coordinates are planar or numerically degenerate",
            rules_applied=rules,
            signed_volume=float(signed_volume),
        )
    return StereoDescriptor(
        kind=StereoKind.TETRAHEDRAL,
        center_atom_id=center.atom_id,
        descriptor="R" if signed_volume < 0.0 else "S",
        cip_order=cip_order,
        status=InferenceStatus.INFERRED,
        reason="assigned from CIP order and signed tetrahedral volume",
        rules_applied=rules,
        signed_volume=float(signed_volume),
    )


def _assign_double_bond(
    bond: ChemicalBond,
    atoms: dict[str, ChemicalAtom],
    adjacency: dict[str, tuple[tuple[str, ChemicalBond], ...]],
    embedding: Embedding | None,
) -> StereoDescriptor | None:
    left_id, right_id = bond.atom1_id, bond.atom2_id
    rules = (
        "P-92.2.1 (1a)",
        "P-92.2.2 (1b)",
        "P-92.3 (2)",
        "P-93.4 (E/Z)",
    )
    if any(bond.atom2_image_shift):
        return _stereo_indeterminate(
            StereoKind.DOUBLE_BOND,
            left_id,
            rules,
            "periodic-image double-bond geometry is not expanded yet",
        )
    left_ligands = _alkene_ligands(left_id, right_id, atoms, adjacency)
    right_ligands = _alkene_ligands(right_id, left_id, atoms, adjacency)
    if left_ligands is None or right_ligands is None:
        return None
    try:
        left_order, left_tied, left_top = _rank_alkene_ligands(
            left_id, left_ligands, atoms, adjacency
        )
        right_order, right_tied, right_top = _rank_alkene_ligands(
            right_id, right_ligands, atoms, adjacency
        )
    except _CIPIndeterminate as exc:
        return _stereo_indeterminate(
            StereoKind.DOUBLE_BOND,
            left_id,
            rules,
            str(exc),
        )
    cip_order = (*left_order, *right_order)
    if left_tied or right_tied:
        return _stereo_indeterminate(
            StereoKind.DOUBLE_BOND,
            left_id,
            rules,
            "one double-bond end has CIP-equivalent ligands",
            cip_order,
        )
    # Put an assigned descriptor on the alkene end whose highest ligand is
    # senior. Atom-id order is not chemical, and an unsymmetric acid otherwise
    # stores E/Z on opposite ends of two equivalent writings.
    center_id = left_id if left_top >= right_top else right_id
    # Directional bonds are stored in the direction they were written. Each
    # marker is turned to point from the alkene atom out to its ligand, and
    # the side of the CIP-senior ligand is read on each end: from its own
    # marker, or as the opposite of the junior ligand's marker when only that
    # one was written. Opposite senior sides are trans (E); equal sides are
    # cis (Z). Two ligands written on the same side of one end contradict
    # each other and give no descriptor.
    explicit = _explicit_double_bond_descriptor(
        left_id,
        right_id,
        adjacency,
        left_order[0],
        right_order[0],
    )
    if explicit is not None:
        descriptor, marker_reason = explicit
        if descriptor is None:
            return _stereo_indeterminate(
                StereoKind.DOUBLE_BOND,
                center_id,
                rules,
                marker_reason,
                cip_order,
            )
        return StereoDescriptor(
            kind=StereoKind.DOUBLE_BOND,
            center_atom_id=center_id,
            descriptor=descriptor,
            cip_order=cip_order,
            status=InferenceStatus.INFERRED,
            reason=marker_reason,
            rules_applied=rules,
        )
    if embedding is None:
        return _stereo_indeterminate(
            StereoKind.DOUBLE_BOND,
            center_id,
            rules,
            "3D embedding is unavailable",
            cip_order,
        )
    try:
        left = np.asarray(embedding.position(left_id), dtype=float)
        right = np.asarray(embedding.position(right_id), dtype=float)
        axis = right - left
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm <= 1.0e-12:
            raise ValueError("double-bond endpoints are coincident")
        axis /= axis_norm
        left_vector = _alkene_ligand_vector(
            left_order[0], left_id, right_id, left, embedding, adjacency
        )
        right_vector = _alkene_ligand_vector(
            right_order[0], right_id, left_id, right, embedding, adjacency
        )
        left_projection = left_vector - np.dot(left_vector, axis) * axis
        right_projection = right_vector - np.dot(right_vector, axis) * axis
        left_norm = float(np.linalg.norm(left_projection))
        right_norm = float(np.linalg.norm(right_projection))
        if min(left_norm, right_norm) <= 1.0e-8:
            raise ValueError("a high-priority ligand is collinear with the double bond")
        cosine = float(
            np.dot(left_projection, right_projection) / (left_norm * right_norm)
        )
    except (KeyError, ValueError) as exc:
        return _stereo_indeterminate(
            StereoKind.DOUBLE_BOND,
            center_id,
            rules,
            str(exc),
            cip_order,
        )
    if abs(cosine) < STEREOCHEMISTRY_CONFIG["MIN_DOUBLE_BOND_SIDE_COSINE"]:
        return _stereo_indeterminate(
            StereoKind.DOUBLE_BOND,
            center_id,
            rules,
            "double-bond side assignment is numerically ambiguous",
            cip_order,
        )
    return StereoDescriptor(
        kind=StereoKind.DOUBLE_BOND,
        center_atom_id=center_id,
        descriptor="Z" if cosine > 0.0 else "E",
        cip_order=cip_order,
        status=InferenceStatus.INFERRED,
        reason="assigned from endpoint CIP priorities and projected double-bond geometry",
        rules_applied=rules,
        signed_volume=cosine,
    )


def _assign_explicit_tetrahedral(center, ligand_ids, priorities, rules):
    """Resolve an explicit OpenSMILES @/@@ token using CIP priorities."""
    if len(ligand_ids) != 4 or len(set(priorities)) != 4:
        return _indeterminate(
            center.atom_id,
            rules,
            "explicit tetrahedral token has tied or incomplete ligands",
            ligand_ids,
        )
    ranked = [ligand_id for ligand_id, _ in sorted(
        zip(ligand_ids, priorities), key=lambda item: item[1], reverse=True
    )]
    # Number of pair swaps taking notation-neighbour order into CIP order.
    rank = {ligand_id: index for index, ligand_id in enumerate(ranked)}
    permutation = [rank[ligand_id] for ligand_id in ligand_ids]
    inversions = sum(
        permutation[i] > permutation[j]
        for i in range(len(permutation))
        for j in range(i + 1, len(permutation))
    )
    # For the OpenSMILES neighbour order, @@ is R at even parity and @ is S;
    # the permutation parity then maps this orientation onto CIP order.
    descriptor = "R" if center.stereochemistry == "@@" else "S"
    if inversions % 2:
        descriptor = "S" if descriptor == "R" else "R"
    return StereoDescriptor(
        kind=StereoKind.TETRAHEDRAL,
        center_atom_id=center.atom_id,
        descriptor=descriptor,
        cip_order=tuple(ranked),
        status=InferenceStatus.INFERRED,
        reason="resolved from explicit OpenSMILES @/@@ token and CIP priorities",
        rules_applied=rules,
    )


def _explicit_ligand_priority(ligand_id, atoms):
    if ligand_id.endswith(":implicit-H"):
        element = "H"
        isotope = None
    else:
        atom = atoms[ligand_id]
        element = atom.element
        isotope = atom.isotope
    return ((atomic_numbers.get(_normal_element(element), 0),), ((isotope or 0),),)


def _outward_marker(bond: ChemicalBond, alkene_id: str) -> str:
    """Return a slash as seen looking from the alkene atom toward the ligand."""
    marker = bond.stereochemistry or ""
    if bond.atom2_id == alkene_id:
        return "\\" if marker == "/" else "/"
    return marker


_CONTRADICTORY_MARKERS = object()


def _senior_side(alkene_id, partner_id, senior_id, adjacency):
    """Outward marker of the CIP-senior ligand on one alkene end.

    Returns ``None`` when no directional bond is written on this end, and
    ``_CONTRADICTORY_MARKERS`` when two ligands are written on the same side.
    """
    markers = {
        neighbor: _outward_marker(bond, alkene_id)
        for neighbor, bond in adjacency.get(alkene_id, ())
        if neighbor != partner_id and bond.stereochemistry in {"/", "\\"}
    }
    if not markers:
        return None
    if len(markers) > 1 and len(set(markers.values())) != len(markers):
        return _CONTRADICTORY_MARKERS
    if senior_id in markers:
        return markers[senior_id]
    # Only the junior ligand carries a marker; the senior ligand (possibly an
    # implicit hydrogen's partner) sits on the other side of the double bond.
    junior_marker = next(iter(markers.values()))
    return "\\" if junior_marker == "/" else "/"


def _explicit_double_bond_descriptor(
    left_id, right_id, adjacency, left_senior, right_senior
):
    """Return E/Z from explicit directional bonds, read on the CIP-senior ligands.

    ``None`` means no usable marker pair was written. A ``(None, reason)``
    result means the written markers contradict each other.
    """
    left_side = _senior_side(left_id, right_id, left_senior, adjacency)
    right_side = _senior_side(right_id, left_id, right_senior, adjacency)
    # A contradiction on one end is reported even when the other end carries
    # no marker: the written input is inconsistent, and falling through to a
    # geometric assignment would hide that.
    if left_side is _CONTRADICTORY_MARKERS or right_side is _CONTRADICTORY_MARKERS:
        return (
            None,
            "explicit directional bonds place two ligands of one double-bond "
            "end on the same side",
        )
    if left_side is None or right_side is None:
        return None
    return (
        ("E" if left_side != right_side else "Z"),
        "resolved from explicit OpenSMILES slash/backslash directional bonds "
        "on the CIP-senior ligands",
    )


def _alkene_ligands(center_id, partner_id, atoms, adjacency):
    explicit = [
        atom_id
        for atom_id, edge in adjacency.get(center_id, ())
        if atom_id != partner_id
        and edge.kind not in {BondKind.IONIC, BondKind.METALLIC}
    ]
    implicit_count = int(atoms[center_id].implicit_hydrogens or 0)
    # ``from_line_notation`` intentionally leaves unbracketed organic atoms'
    # default hydrogens unresolved.  For an alkene endpoint with one explicit
    # substituent, the valence table unambiguously supplies the second ligand
    # as an implicit hydrogen (e.g. C/C=C/C).
    if implicit_count == 0 and len(explicit) == 1:
        atom = atoms[center_id]
        target = DEFAULT_VALENCE.get(atom.element)
        bond_sum = sum(edge.order or 0.0 for _, edge in adjacency.get(center_id, ()))
        bond_sum += atom.explicit_hydrogens or 0
        inferred = max(0, int(round((target or bond_sum) - bond_sum)))
        if inferred:
            implicit_count = inferred
    if len(explicit) + implicit_count != 2 or implicit_count > 1:
        return None
    if implicit_count:
        explicit.append(f"{center_id}:implicit-H")
    return tuple(explicit)


def _rank_alkene_ligands(center_id, ligand_ids, atoms, adjacency):
    ranked = []
    for ligand_id in ligand_ids:
        priority = (
            _implicit_hydrogen_priority()
            if ligand_id.endswith(":implicit-H")
            else _ligand_priority(center_id, ligand_id, atoms, adjacency)
        )
        ranked.append((priority, ligand_id))
    ranked.sort(reverse=True)
    return tuple(item[1] for item in ranked), ranked[0][0] == ranked[1][0], ranked[0][0]


def _alkene_ligand_vector(
    ligand_id,
    center_id,
    partner_id,
    center_position,
    embedding,
    adjacency,
):
    if not ligand_id.endswith(":implicit-H"):
        return np.asarray(embedding.position(ligand_id), dtype=float) - center_position
    explicit = [
        atom_id
        for atom_id, _ in adjacency.get(center_id, ())
        if atom_id != partner_id
    ]
    if len(explicit) != 1:
        raise ValueError(f"implicit alkene hydrogen at {center_id} is indeterminate")
    return center_position - np.asarray(embedding.position(explicit[0]), dtype=float)


def _indeterminate(center_id, rules, reason, cip_order=()) -> StereoDescriptor:
    return _stereo_indeterminate(
        StereoKind.TETRAHEDRAL,
        center_id,
        rules,
        reason,
        cip_order,
    )


def _stereo_indeterminate(kind, center_id, rules, reason, cip_order=()):
    return StereoDescriptor(
        kind=kind,
        center_atom_id=center_id,
        descriptor=None,
        cip_order=tuple(cip_order),
        status=InferenceStatus.INDETERMINATE,
        reason=reason,
        rules_applied=rules,
    )


def _adjacency(bonds: tuple[ChemicalBond, ...]):
    result: dict[str, list[tuple[str, ChemicalBond]]] = {}
    for bond in bonds:
        result.setdefault(bond.atom1_id, []).append((bond.atom2_id, bond))
        result.setdefault(bond.atom2_id, []).append((bond.atom1_id, bond))
    return {atom_id: tuple(items) for atom_id, items in result.items()}


def _ligand_priority(center_id, ligand_id, atoms, adjacency):
    counter = [0]
    root = _build_digraph(
        ligand_id,
        parent_id=center_id,
        path=(center_id, ligand_id),
        atoms=atoms,
        adjacency=adjacency,
        depth=1,
        counter=counter,
    )
    rule_1a = _canonical_breadth_code(root, (_atomic_number,))
    rule_1b = _canonical_breadth_code(root, (_atomic_number, _duplicate_priority))
    rule_2 = _canonical_breadth_code(
        root,
        (_atomic_number, _duplicate_priority, _mass_number),
    )
    return (rule_1a, rule_1b, rule_2)


def _implicit_hydrogen_priority():
    root = _DigraphNode("H", None, None)
    return (
        _canonical_breadth_code(root, (_atomic_number,)),
        _canonical_breadth_code(root, (_atomic_number, _duplicate_priority)),
        _canonical_breadth_code(root, (_atomic_number, _duplicate_priority, _mass_number)),
    )


def _build_digraph(
    atom_id,
    *,
    parent_id,
    path,
    atoms,
    adjacency,
    depth,
    counter,
) -> _DigraphNode:
    counter[0] += 1
    if counter[0] > STEREOCHEMISTRY_CONFIG["MAX_CIP_DIGRAPH_NODES"]:
        raise _CIPIndeterminate("CIP digraph exceeds the configured node limit")
    atom = atoms[atom_id]
    children: list[_DigraphNode] = []
    for neighbor_id, bond in adjacency.get(atom_id, ()):
        multiplicity = _bond_multiplicity(bond)
        if neighbor_id == parent_id:
            for _ in range(multiplicity - 1):
                parent = atoms[parent_id]
                children.append(_duplicate_node(parent, depth - 1))
            continue
        neighbor = atoms[neighbor_id]
        if neighbor_id in path:
            origin_depth = path.index(neighbor_id)
            children.append(_duplicate_node(neighbor, origin_depth))
        else:
            children.append(
                _build_digraph(
                    neighbor_id,
                    parent_id=atom_id,
                    path=(*path, neighbor_id),
                    atoms=atoms,
                    adjacency=adjacency,
                    depth=depth + 1,
                    counter=counter,
                )
            )
        for _ in range(multiplicity - 1):
            children.append(_duplicate_node(neighbor, depth + 1))
    children.extend(
        _DigraphNode("H", None, None) for _ in range(int(atom.implicit_hydrogens or 0))
    )
    return _DigraphNode(atom.element, atom.isotope, None, tuple(children))


def _duplicate_node(atom: ChemicalAtom, origin_depth: int) -> _DigraphNode:
    return _DigraphNode(atom.element, atom.isotope, origin_depth)


def _chiral_neighbor_order(center: ChemicalAtom) -> tuple[str, ...] | None:
    """Heavy-neighbor order recorded while reading an OpenSMILES chiral atom."""
    for item in center.evidence:
        if item.method == "OpenSMILES chiral neighbor order" and item.detail:
            return tuple(item.detail.split())
    return None


def _bond_multiplicity(bond: ChemicalBond) -> int:
    # An aromatic bond contributes one duplicate node, the same expansion as
    # a double bond. That duplicate-atom picture is what ranks an aryl oxygen
    # above a saturated ring oxygen. It is not a cycle-cutting fallback, and
    # a digraph that still cannot be built does not publish an R/S letter.
    if bond.aromatic or (
        bond.order is not None and abs(float(bond.order) - 1.5) <= 1.0e-8
    ):
        return 2
    if bond.order is None:
        raise _CIPIndeterminate("bond order is unresolved")
    rounded = round(bond.order)
    if abs(bond.order - rounded) > 1.0e-8 or rounded not in {1, 2, 3}:
        raise _CIPIndeterminate(f"unsupported CIP bond order {bond.order}")
    return int(rounded)


def _canonical_breadth_code(root: _DigraphNode, selectors) -> tuple:
    @lru_cache(maxsize=None)
    def subtree_key(node: _DigraphNode):
        child_keys = sorted(
            (subtree_key(child) for child in node.children),
            reverse=True,
        )
        return tuple(selector(node) for selector in selectors) + (tuple(child_keys),)

    levels = []
    frontier = [root]
    while frontier:
        levels.append(tuple(tuple(selector(node) for selector in selectors) for node in frontier))
        next_frontier = []
        for node in frontier:
            next_frontier.extend(
                sorted(node.children, key=subtree_key, reverse=True)
            )
        frontier = next_frontier
    return tuple(levels)


def _normal_element(element: str) -> str:
    return "H" if element in {"D", "T"} else element


def _atomic_number(node: _DigraphNode) -> int:
    return int(atomic_numbers[_normal_element(node.element)])


def _duplicate_priority(node: _DigraphNode) -> int:
    if node.duplicate_origin_depth is None:
        return 0
    return STEREOCHEMISTRY_CONFIG["MAX_CIP_DIGRAPH_NODES"] - node.duplicate_origin_depth


def _mass_number(node: _DigraphNode) -> float:
    # CIP sequence rule 2 ranks explicitly specified nuclides by mass number;
    # ASE's standard atomic mass is used only as the common value for otherwise
    # identical, isotope-unspecified nodes, not as an isotope mass substitute.
    if node.isotope is not None:
        return float(node.isotope)
    if node.element == "D":
        return 2.0
    if node.element == "T":
        return 3.0
    return float(atomic_masses[_atomic_number(node)])


def _ligand_vector(ligand_id, center_id, center_position, cip_order, embedding):
    if not ligand_id.endswith(":implicit-H"):
        return np.asarray(embedding.position(ligand_id), dtype=float) - center_position
    explicit = [
        np.asarray(embedding.position(other_id), dtype=float) - center_position
        for other_id in cip_order
        if other_id != ligand_id
    ]
    unit_vectors = [vector / np.linalg.norm(vector) for vector in explicit]
    direction = -np.sum(unit_vectors, axis=0)
    norm = float(np.linalg.norm(direction))
    if norm <= 1.0e-12:
        raise ValueError(f"implicit hydrogen direction at {center_id} is indeterminate")
    return direction / norm


def _normalized_tetrahedral_volume(vectors) -> float:
    reference = vectors[3]
    edges = [np.asarray(vector, dtype=float) - reference for vector in vectors[:3]]
    norms = [float(np.linalg.norm(edge)) for edge in edges]
    if any(norm <= 1.0e-12 for norm in norms):
        return 0.0
    return float(np.linalg.det(np.vstack(edges)) / np.prod(norms))


__all__ = [
    "StereoDescriptor",
    "StereoKind",
    "StereoReport",
    "assign_stereochemistry",
]
