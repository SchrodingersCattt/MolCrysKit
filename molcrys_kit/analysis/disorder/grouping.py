"""Which partially occupied sites form which alternative, and who bonds whom.

**Experimental.** :func:`group_disorder` answers once, for a whole structure,
the question a viewer or a model builder has about a disordered crystal: which
sites are ordered, which belong to the alternatives of which assembly, and
which contacts are bonds.

Rules
-----
* Sites of one alternative bond; two alternatives of one assembly never do.
  Atoms of different assemblies may bond, and every alternative bonds to
  ordered atoms.
* A CIF disorder group (PART) is used as written and is never inferred. A
  positive group may bond to its symmetry images, unless the images lie on top
  of each other; a negative group does not bond to them.
* Alternatives of *different* assemblies that hold atoms too close to
  coexist (the overlap distance below, or two neighbours of a fully occupied
  centre closer in angle than ``IMPOSSIBLE_ANGLE_CENTRE_DEG``) exclude each
  other with all their atoms. Their assemblies are merged (``"A+B"``), so that
  the identifiers alone still say who may bond; alternatives that bond and may
  coexist share one (``"A/1+B/1"``). A fully occupied site that this would cut
  off from a neighbour becomes ordered. The assembly's ``reason`` says so;
  ``ambiguous`` is set only if two groups that could bond ended up apart.
  Symmetry copies cannot always be listed this way; such bonds are lost.
* Only partially occupied sites without a group are inferred, from geometry:
  sites that cannot both be occupied go to different alternatives, and the
  split that keeps the most plausible bonds and angles wins. Element names
  enter only through covalent radii and the metal flag. Different species
  sharing one position (a solid solution) are alternatives of each other.
* Around an atom that is certainly there, two neighbours closer in angle than
  ``MIN_ANGLE_CENTRE_DEG`` are taken to exclude each other. If that leaves no
  consistent split, the limit drops to ``IMPOSSIBLE_ANGLE_CENTRE_DEG``, the
  usual angle terms choose among the splits, and the assembly is marked
  ``ambiguous``.
* The search is bounded and deterministic. When the answer is a compromise,
  or another one scores nearly as well, the assembly is marked ``ambiguous``.
  The flag is a heuristic: it can be raised for a correct split, and a wrong
  split can go unflagged.
* Without any periodic axis nothing is inferred; only the groups as written
  apply.

This differs from
:func:`~molcrys_kit.io.cif.identify_molecules`, which forbids a bond between
*any* two different non-zero groups whatever their assembly, and between one
group's symmetry images. That function is unchanged.

Relation to :class:`~molcrys_kit.analysis.disorder.DisorderModel`
-----------------------------------------------------------------
The grouping describes sites; it does not choose an occupancy realisation and
is not the solver: the resolver reads its sites to choose an alternative as a
whole, and keeps its own exclusion graph and search. It
is intended as the future input of the decision model, not as a second model
beside it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ...compat.atoms import _complete_cell
from ...constants.config import (
    DISORDER_GROUPING_CONFIG as CONFIG,
    KEY_ASSEMBLY,
    KEY_DISORDER_GROUP,
    KEY_LABEL,
    KEY_OCCUPANCY,
    KEY_SITE_SYMMETRY_ORDER,
    KEY_SYM_OP_INDEX,
)
from ...io.cif import (
    DisorderInfo,
    _build_molecule_graph,
    identify_molecules,
    scan_cif_disorder,
)
from ...structures.crystal import MolecularCrystal
from ._grouping_conservation import solve_fragments
from ._grouping_geometry import Geometry, SiteImages, split_overlapping_images
from ._grouping_reconcile import reconcile
from ._grouping_search import Record, assign

try:
    from ase import Atoms
except ImportError:  # phone / minimal install
    from ...compat.atoms import Atoms

__all__ = [
    "Assembly",
    "Bond",
    "Conflict",
    "DisorderGrouping",
    "SiteAssignment",
    "group_disorder",
]

_BLANK = ("", ".", "?")
_DISTORTED = (
    "a consistent split exists only if a strongly distorted angle around a "
    "shared centre is accepted"
)


@dataclass(frozen=True)
class SiteAssignment:
    """One atom. Both identifiers are ``None`` for an ordered atom."""

    site_index: int
    assembly_id: Optional[str]
    alternative_id: Optional[str]
    occupancy: float


@dataclass(frozen=True)
class Assembly:
    """A set of competing alternatives.

    ``source`` is ``"part"`` when a positive CIF disorder group names any of
    them, ``"symmetry"`` when they are symmetry images of each other (negative
    or self-overlapping groups, or an inferred split that follows the
    operations), and ``"inferred"`` when geometry alone separates them.
    ``assembly_id`` is the CIF assembly (``""`` when blank), ``site<n>`` for an
    inferred one, or a ``"+"`` join of merged ones. ``reason`` explains an
    ambiguity or a merge; it can be set while ``ambiguous`` is false.
    ``shared_site`` marks an inferred assembly whose alternatives are only
    different species on one position (a solid solution): there is no grouping
    a user could have written differently.
    """

    assembly_id: str
    source: str
    ambiguous: bool = False
    reason: Optional[str] = None
    shared_site: bool = False


@dataclass(frozen=True)
class Bond:
    """A bond to the lattice image ``right_image_shift`` of atom ``right``.

    Same convention as ``molecule.info["bond_records"]``: ``left <= right``
    and the bond vector is ``r[right] + right_image_shift @ cell - r[left]``.
    """

    left: int
    right: int
    right_image_shift: tuple[int, int, int]


@dataclass(frozen=True)
class Conflict:
    """Two atoms that do not belong together (``left < right``).

    ``kind`` is ``"overlap"`` (too close to both be there), ``"crowded"``
    (both near a common centre, or two light atoms in contact, at a geometry
    no molecule has), found while inferring or between assemblies, or
    ``"dropped_bond"`` (within
    bonding distance but in different alternatives of one assembly).
    """

    left: int
    right: int
    kind: str


@dataclass(frozen=True)
class DisorderGrouping:
    """Result of :func:`group_disorder`; indices follow the input atom order.

    ``incomplete`` lists ``(site, sum)`` for fully occupied non-metal centres
    whose neighbour occupancies do not add up to a whole number: the model
    holds no complete set of neighbours there.
    """

    sites: tuple[SiteAssignment, ...]
    assemblies: tuple[Assembly, ...]
    bonds: tuple[Bond, ...]
    conflicts: tuple[Conflict, ...]
    incomplete: tuple[tuple[int, float], ...] = ()

    def may_bond(self, left: int, right: int) -> bool:
        """False only for two different alternatives of one assembly."""
        return _compatible(self.sites[left], self.sites[right])

    def explicit_bonds(self) -> list[tuple[int, int, dict]]:
        """``bonds`` in the form ``identify_molecules(explicit_bonds=)`` takes."""
        return [
            (b.left, b.right, {"image_shift": b.right_image_shift}) for b in self.bonds
        ]

    def identify_molecules(self, atoms, *, max_atoms: Optional[int] = None) -> list:
        """Molecules of ``atoms`` built from ``bonds`` and nothing else.

        ``atoms`` is the grouped structure (``Atoms`` or ``MolecularCrystal``),
        with the same atom order and positions. ``identify_molecules`` applies
        its own disorder-group rule to explicit bonds, which would drop valid
        ones, so the groups are hidden from it and restored on the result.
        """
        if isinstance(atoms, MolecularCrystal):
            atoms = atoms.to_ase()
        if len(atoms) != len(self.sites):
            raise ValueError(
                f"grouping has {len(self.sites)} sites but atoms has {len(atoms)}"
            )
        molecules = identify_molecules(
            _without_groups(atoms),
            max_atoms=max_atoms,
            explicit_bonds=self.explicit_bonds(),
            explicit_bonds_only=True,
        )
        if KEY_DISORDER_GROUP in atoms.arrays:
            groups = atoms.arrays[KEY_DISORDER_GROUP]
            for molecule in molecules:
                molecule.set_array(
                    KEY_DISORDER_GROUP, groups[list(molecule.info["atom_indices"])]
                )
        return molecules


@dataclass(frozen=True)
class _Site:
    element: str
    frac: np.ndarray
    occupancy: float
    assembly: str
    group: str
    label: str
    sym_op: int
    site_symmetry_order: int


def group_disorder(
    structure,
    *,
    bond_thresholds: Optional[dict] = None,
    bond_scale: float = 1.0,
    explicit_bonds: Optional[List[tuple]] = None,
) -> DisorderGrouping:
    """Group the partially occupied sites of ``structure`` (experimental).

    Parameters
    ----------
    structure : ase.Atoms, MolecularCrystal, DisorderInfo, or CIF path
        Full-cell atoms. From ``Atoms``, the arrays ``occupancy``,
        ``disorder_group``, ``assembly``, ``label``, ``sym_op_index`` and
        ``site_symmetry_order`` are read when present; ``pbc`` says which axes
        repeat. A path is read with ``scan_cif_disorder``, whose atom order
        ``read_mol_crystal`` shares.
    bond_thresholds, bond_scale, explicit_bonds
        As for :func:`~molcrys_kit.io.cif.identify_molecules`. They shape
        ``bonds``; the grouping itself is always inferred with the default
        distance rule, so changing a display threshold cannot regroup sites.
        Explicit bonds that join two alternatives are removed as well.

    Returns
    -------
    DisorderGrouping
    """
    atoms = _as_atoms(structure)
    sites = _read_sites(atoms)
    records: dict[int, Record] = {}
    for index, site in enumerate(sites):
        record = _tag_record(site)
        if record is not None:
            records[index] = record

    excluded: dict[tuple[int, int], str] = {}
    doubts: dict[str, list[str]] = {}
    shared_names: set[str] = set()
    incomplete: list = []
    notes: dict[str, tuple[str, bool]] = {}
    periodic = bool(atoms.get_pbc().any())
    # Only inference and clashes between assemblies need the neighbour search.
    if sites and (periodic or len({r.assembly for r in records.values()}) > 1):
        # Without a periodic axis the site coordinates are already Cartesian.
        cell = np.asarray(atoms.get_cell(), dtype=float)
        shared = SiteImages(
            sites, _complete_cell(cell) if periodic else np.eye(3), atoms.get_pbc()
        )
        if periodic:
            solved, incomplete, narrow = solve_fragments(shared, sites, records)
            records.update(solved)
            excluded, doubts, shared_names = _infer(shared, sites, records)
            doubts.update(narrow)
        merged, overlaps, crowded, notes = reconcile(shared, records)
        excluded.update(dict.fromkeys(overlaps, "overlap"))
        excluded.update(dict.fromkeys(crowded, "crowded"))
        for index, record in records.items():
            if index not in merged:
                continue
            found = doubts.pop(record.assembly, None)
            if found is not None:
                kept = doubts.setdefault(merged[index].assembly, [])
                kept.extend(r for r in found if r not in kept)
        records = merged

    assignments = tuple(
        SiteAssignment(
            index,
            records[index].assembly if index in records else None,
            records[index].alternative if index in records else None,
            site.occupancy,
        )
        for index, site in enumerate(sites)
    )
    bonds, dropped = _bonds(
        atoms, assignments, bond_thresholds, bond_scale, explicit_bonds
    )
    conflicts = dict.fromkeys(dropped, "dropped_bond")
    conflicts.update(excluded)
    return DisorderGrouping(
        sites=assignments,
        assemblies=_assemblies(records, doubts, notes, shared_names),
        bonds=bonds,
        conflicts=tuple(
            Conflict(left, right, conflicts[(left, right)])
            for left, right in sorted(conflicts)
        ),
        incomplete=tuple(incomplete),
    )


def _as_atoms(structure) -> Atoms:
    if isinstance(structure, Atoms):
        return structure
    if isinstance(structure, MolecularCrystal):
        return structure.to_ase()
    if isinstance(structure, (str, os.PathLike)):
        structure = scan_cif_disorder(os.fspath(structure))
    if not isinstance(structure, DisorderInfo):
        raise TypeError(
            "structure must be ase.Atoms, MolecularCrystal, DisorderInfo or a "
            f"CIF path, not {type(structure).__name__}"
        )
    info = structure
    if info.lattice_matrix is None:
        raise ValueError("the disorder input carries no lattice")
    lattice = np.asarray(info.lattice_matrix, dtype=float)
    atoms = Atoms(
        symbols=list(info.symbols),
        positions=np.asarray(info.frac_coords, dtype=float) @ lattice,
        cell=lattice,
        pbc=info.pbc,
    )
    n = len(atoms)
    for key, values, dtype in (
        (KEY_OCCUPANCY, info.occupancies, float),
        (KEY_DISORDER_GROUP, info.disorder_groups, int),
        (KEY_ASSEMBLY, info.assemblies, str),
        (KEY_LABEL, info.labels, str),
        (KEY_SYM_OP_INDEX, info.sym_op_indices, int),
        (KEY_SITE_SYMMETRY_ORDER, info.site_symmetry_order, int),
    ):
        if n and len(values) == n:
            atoms.set_array(key, np.asarray(values, dtype=dtype))
    return atoms


def _token(value) -> str:
    """A CIF assembly or group tag as text; ``"."`` when blank."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    if isinstance(value, bytes):
        value = value.decode()
    return str("." if value is None else value).strip() or "."


def _read_sites(atoms: Atoms) -> list[_Site]:
    n = len(atoms)
    arrays = atoms.arrays
    symbols = atoms.get_chemical_symbols()

    def column(key, default):
        return arrays[key] if key in arrays else [default] * n

    occupancy = column(KEY_OCCUPANCY, 1.0)
    groups = column(KEY_DISORDER_GROUP, 0)
    assemblies = column(KEY_ASSEMBLY, "")
    labels = arrays[KEY_LABEL] if KEY_LABEL in arrays else symbols
    sym_ops = column(KEY_SYM_OP_INDEX, 0)
    orders = column(KEY_SITE_SYMMETRY_ORDER, 1)
    if atoms.get_pbc().any():
        frac = atoms.get_scaled_positions(wrap=False)
    else:
        frac = atoms.get_positions()
    return [
        _Site(
            element=symbols[i],
            frac=frac[i],
            occupancy=float(occupancy[i]),
            assembly=_token(assemblies[i]),
            group=_token(groups[i]),
            label=str(labels[i]),
            sym_op=int(sym_ops[i]),
            site_symmetry_order=int(orders[i] or 1),
        )
        for i in range(n)
    ]


def _tag_record(site: _Site) -> Optional[Record]:
    """The alternative the CIF tags name, if any."""
    if site.group in _BLANK or site.group == "0":
        return None
    assembly = "" if site.assembly in _BLANK else site.assembly
    if site.group.startswith("-") and len(site.group) > 1:
        # SHELX negative PART: no bonds to the symmetry equivalents.
        return Record(assembly, f"{site.group}@{site.sym_op}", "symmetry")
    return Record(assembly, site.group, "cif_part")


def _infer(shared, sites, records):
    """Add the records geometry implies; return exclusions, doubts, shared sites."""
    split_overlapping_images(shared, sites, records)
    pool = [
        index
        for index, site in enumerate(sites)
        if site.occupancy < CONFIG["FULL_OCCUPANCY"] and index not in records
    ]
    doubts: dict[str, list[str]] = {}
    if len(pool) < 2:
        return {}, doubts, set()
    shared_names: set[str] = set()
    geometry = Geometry(shared, pool)
    geometry.find_exclusions()
    taken = {record.assembly for record in records.values()}
    budget = [CONFIG["TOTAL_NODE_LIMIT"]]
    excluded = dict(geometry.excluded)
    relaxed = None
    for number, members in enumerate(geometry.assemblies()):
        name = f"site{number}"
        while name in taken:
            name += "'"
        found, reasons, broken, same = assign(sites, geometry, members, name, budget)
        if same:
            shared_names.add(name)
        if broken and geometry.centres:
            if relaxed is None:
                relaxed = Geometry(shared, pool, CONFIG["IMPOSSIBLE_ANGLE_CENTRE_DEG"])
                relaxed.find_exclusions()
            retried = assign(sites, relaxed, members, name, budget)
            # One alternative alone would mean that nothing competes after all.
            if not retried[2] and len({r.alternative for r in retried[0].values()}) > 1:
                found, reasons = retried[0], [_DISTORTED, *retried[1]]
                inside = set(members)
                for pair in [p for p in excluded if inside.issuperset(p)]:
                    if pair not in relaxed.excluded:
                        del excluded[pair]
        records.update(found)
        if found and reasons:
            doubts[name] = reasons
    return excluded, doubts, shared_names


def _assemblies(records, doubts, notes, shared_names) -> tuple[Assembly, ...]:
    provenances: dict[str, set[str]] = {}
    for index in sorted(records):
        record = records[index]
        provenances.setdefault(record.assembly, set()).add(record.provenance)
    result = []
    for name, found in provenances.items():
        source = (
            "part"
            if "cif_part" in found
            else "symmetry"
            if "symmetry" in found
            else "inferred"
        )
        reasons = list(doubts.get(name, ()))
        ambiguous = bool(reasons)
        if name in notes:
            note, doubtful = notes[name]
            reasons.append(note)
            ambiguous |= doubtful
        result.append(
            Assembly(
                name,
                source,
                ambiguous,
                "; ".join(reasons) if reasons else None,
                name in shared_names,
            )
        )
    return tuple(result)


def _compatible(left: SiteAssignment, right: SiteAssignment) -> bool:
    return (
        left.alternative_id is None
        or right.alternative_id is None
        or left.assembly_id != right.assembly_id
        or left.alternative_id == right.alternative_id
    )


def _without_groups(atoms: Atoms) -> Atoms:
    blank = atoms.copy()
    if KEY_DISORDER_GROUP in blank.arrays:
        del blank.arrays[KEY_DISORDER_GROUP]
    return blank


def _bonds(atoms, assignments, bond_thresholds, bond_scale, explicit_bonds):
    """MCK's distance bonds in one pass, split into kept and dropped."""
    graph = _build_molecule_graph(
        _without_groups(atoms),
        bond_thresholds=bond_thresholds,
        bond_scale=bond_scale,
        explicit_bonds=explicit_bonds,
    )
    bonds: list[Bond] = []
    dropped: list[tuple[int, int]] = []
    for record in graph.graph["bond_records"]:
        left, right = record["left"], record["right"]
        if _compatible(assignments[left], assignments[right]):
            shift = tuple(int(v) for v in record["right_image_shift"])
            bonds.append(Bond(left, right, shift))
        else:
            dropped.append((left, right))
    return tuple(bonds), dropped
