"""Reactive endpoints from one periodic frame and a declared reaction.

A *declared reaction* is a list of explicit bond changes plus the electron
bookkeeping that goes with them: which atoms change formal charge and which
atoms gain or lose an unpaired electron. :func:`build_reactive_endpoints`
applies such a declaration to any periodic frame and returns two endpoints
with one cell, one atom order, the bond changes and a bookkeeping record,
ready for :func:`~molcrys_kit.operations.interpolate_reactive_path`.

The builder is geometric and declarative. It does not infer a mechanism, does
not choose an electronic state and does not relax anything. It checks that the
declaration and the two geometries agree and refuses, with a named state, what
it cannot express:

``unbalanced_charge``
    formal charges do not sum to the declared total charge, or the reaction
    does not conserve charge;
``unmatched_formula``
    the product frame has another composition;
``undeclared_topology_change``
    a bond differs between the endpoints and is not in the declared list;
``declared_bond_change_not_observed``
    a declared pair is not in its declared state in one of the geometries;
``cell_pbc_mismatch``
    the product frame has another cell or other periodic directions;
``missing_atom_mapping``
    a product frame was supplied without a usable atom mapping;
``inconsistent_charge_multiplicity``
    the multiplicity cannot belong to the electron count or to the declared
    radical sites;
``no_product_geometry``
    the declaration has no placement rule and no product frame was supplied;
``invalid_declaration``
    indices, elements or counts in the declaration are not usable.

``DeclaredReaction.atom_transfer``, ``DeclaredReaction.proton_transfer`` and
``DeclaredReaction.bond_cleavage`` are short constructors over the same
record. They add no code path of their own: elements and bond lengths come
from their arguments and from the covalent radii in
:mod:`molcrys_kit.constants`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np
from ase import Atoms

from ..constants import get_atomic_radius, has_atomic_radius
from ..constants.config import MIN_PERIODIC_CELL_VOLUME_A3
from ..constants.reactive_handoff import (
    REACTIVE_ENDPOINTS_SCHEMA,
    REACTIVE_FIXED_CELL_TOLERANCE_A,
    REACTIVE_PLACEMENT_MIN_DIRECTION_A,
    REACTIVE_PROVENANCE_DIGEST_DECIMALS,
)
from ..structures.crystal import MolecularCrystal
from ._path_core import materialize_atoms_frame, minimum_image_displacement
from .reactive_handoff import electron_count, spin_parity_problem
from .reactive_path import (
    BondChange,
    FreeAtomArc,
    ImageShift,
    ReactivePathConfig,
    ReactivePathResult,
    RigidGroup,
    _fit_rigid_group,
    _reactant_bonded_pairs,
    interpolate_reactive_path,
)

_BUILDER = "molcrys_kit.operations.build_reactive_endpoints"
_IDENTITY_ARRAY = "atom_id"


class ReactiveEndpointError(ValueError):
    """The declared reaction cannot be turned into two valid endpoints.

    ``state`` is a stable machine-readable name of the refusal.
    """

    state = "invalid_declaration"


class UnbalancedChargeError(ReactiveEndpointError):
    """Formal charges and the declared total charge do not balance."""

    state = "unbalanced_charge"


class FormulaMismatchError(ReactiveEndpointError):
    """The two frames do not have the same composition."""

    state = "unmatched_formula"


class UndeclaredTopologyChangeError(ReactiveEndpointError):
    """A bond changes between the endpoints without being declared."""

    state = "undeclared_topology_change"


class DeclaredBondChangeError(ReactiveEndpointError):
    """A declared bond change is not present in the endpoint geometries."""

    state = "declared_bond_change_not_observed"


class CellMismatchError(ReactiveEndpointError):
    """The frames differ in cell or periodic directions."""

    state = "cell_pbc_mismatch"


class MissingAtomMappingError(ReactiveEndpointError):
    """A product frame came without a complete, element-preserving mapping."""

    state = "missing_atom_mapping"


class ChargeMultiplicityError(ReactiveEndpointError):
    """Electron count, radical sites and multiplicity cannot belong together."""

    state = "inconsistent_charge_multiplicity"


class UnsupportedReactionError(ReactiveEndpointError):
    """No product geometry can be produced for this declaration."""

    state = "no_product_geometry"


@dataclass(frozen=True)
class AtomPlacement:
    """Place one atom at a bond distance from an anchor in the product.

    The atom is put on the minimum-image line from ``anchor_index`` toward
    ``toward_index``. ``distance_A`` defaults to the sum of the covalent radii
    of the atom and its anchor. All other atoms keep their coordinates.
    """

    atom_index: int
    anchor_index: int
    toward_index: int
    distance_A: float | None = None


@dataclass(frozen=True)
class DeclaredReaction:
    """Explicit bond changes and the electron bookkeeping that goes with them.

    ``formal_charge_changes`` are ``(atom index, change)`` pairs and must sum
    to zero. ``radical_changes`` are ``(atom index, change)`` pairs in the
    number of unpaired electrons formally located on that atom.
    ``placements`` give an optional rule for the product geometry; they are
    used only when no product frame is supplied. ``expected_elements`` are
    ``(atom index, symbol)`` pairs checked against the frame. Indices refer to
    the reactant atom order.
    """

    bond_changes: tuple[BondChange, ...]
    formal_charge_changes: tuple[tuple[int, int], ...] = ()
    radical_changes: tuple[tuple[int, int], ...] = ()
    placements: tuple[AtomPlacement, ...] = ()
    expected_elements: tuple[tuple[int, str], ...] = ()
    name: str = "declared_reaction"

    @classmethod
    def atom_transfer(
        cls,
        donor: int,
        atom: int,
        acceptor: int,
        *,
        transferred_charge: int = 0,
        bond_length_A: float | None = None,
        expected_element: str | None = None,
        radical_changes: Sequence[tuple[int, int]] = (),
        name: str = "atom_transfer",
    ) -> "DeclaredReaction":
        """One atom leaves its donor and binds to an acceptor.

        The donor-atom bond is broken and the acceptor-atom bond is formed.
        ``transferred_charge`` is the formal charge the atom takes along: the
        donor's formal charge drops by it and the acceptor's rises by it. The
        product places the atom on the acceptor-donor line at
        ``bond_length_A`` from the acceptor.
        """
        charge = int(transferred_charge)
        changes = ((int(donor), -charge), (int(acceptor), charge)) if charge else ()
        return cls(
            bond_changes=(
                BondChange(int(donor), int(atom), True, False),
                BondChange(int(atom), int(acceptor), False, True),
            ),
            formal_charge_changes=changes,
            radical_changes=tuple((int(i), int(d)) for i, d in radical_changes),
            placements=(AtomPlacement(int(atom), int(acceptor), int(donor), bond_length_A),),
            expected_elements=((int(atom), expected_element),) if expected_element else (),
            name=name,
        )

    @classmethod
    def proton_transfer(
        cls,
        donor: int,
        hydrogen: int,
        acceptor: int,
        *,
        bond_length_A: float | None = None,
    ) -> "DeclaredReaction":
        """Transfer of a hydrogen that carries a formal charge of +1.

        Closed shell: no radical site changes. Donor and acceptor may be any
        element with a covalent radius.
        """
        return cls.atom_transfer(
            donor,
            hydrogen,
            acceptor,
            transferred_charge=1,
            bond_length_A=bond_length_A,
            expected_element="H",
            name="proton_transfer",
        )

    @classmethod
    def bond_cleavage(
        cls,
        atom_i: int,
        atom_j: int,
        *,
        electrons: str,
        electron_pair_to: int | None = None,
    ) -> "DeclaredReaction":
        """One bond is broken and the fate of its electron pair is stated.

        ``electrons='heterolytic'`` sends both electrons to
        ``electron_pair_to``, whose formal charge drops by one while the other
        atom's rises by one; no radical site appears. ``'homolytic'`` leaves
        one unpaired electron on each atom and no formal charge change. The
        product geometry is not guessed: supply a product frame.
        """
        first, second = int(atom_i), int(atom_j)
        change = (BondChange(first, second, True, False),)
        if electrons == "heterolytic":
            if electron_pair_to is None or int(electron_pair_to) not in (first, second):
                raise ReactiveEndpointError(
                    "a heterolytic cleavage must name electron_pair_to as one of "
                    "the two bond atoms"
                )
            keeper = int(electron_pair_to)
            other = second if keeper == first else first
            return cls(
                change,
                formal_charge_changes=((keeper, -1), (other, 1)),
                name="heterolytic_bond_cleavage",
            )
        if electrons == "homolytic":
            if electron_pair_to is not None:
                raise ReactiveEndpointError(
                    "a homolytic cleavage splits the pair; electron_pair_to does not apply"
                )
            return cls(
                change,
                radical_changes=((first, 1), (second, 1)),
                name="homolytic_bond_cleavage",
            )
        raise ReactiveEndpointError("electrons must be 'heterolytic' or 'homolytic'")

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready record of the declaration."""
        return {
            "name": self.name,
            "bond_changes": [
                {
                    "atoms": [int(change.atom_i), int(change.atom_j)],
                    "reactant_bonded": bool(change.reactant_bonded),
                    "product_bonded": bool(change.product_bonded),
                }
                for change in self.bond_changes
            ],
            "formal_charge_changes": [[int(i), int(d)] for i, d in self.formal_charge_changes],
            "radical_changes": [[int(i), int(d)] for i, d in self.radical_changes],
            "placements": [
                {
                    "atom_index": int(item.atom_index),
                    "anchor_index": int(item.anchor_index),
                    "toward_index": int(item.toward_index),
                    "distance_A": None if item.distance_A is None else float(item.distance_A),
                }
                for item in self.placements
            ],
            "expected_elements": [[int(i), str(s)] for i, s in self.expected_elements],
        }


@dataclass(frozen=True)
class ReactiveElectronicState:
    """Declared electronic state of the reactant cell.

    ``total_charge`` is the charge of the whole periodic cell.
    ``multiplicity`` is ``2S + 1`` of the surface the path is meant for; one
    value applies to both endpoints. ``formal_charges`` maps atom indices to
    nonzero formal charges; every other atom is declared neutral, and a
    fragment's charge is the sum over its atoms. ``radical_sites`` lists atom
    indices that carry an unpaired electron in the reactant; repeat an index
    for more than one.
    """

    total_charge: int = 0
    multiplicity: int = 1
    formal_charges: Mapping[int, int] = field(default_factory=dict)
    radical_sites: tuple[int, ...] = ()


@dataclass(frozen=True)
class ReactiveBookkeeping:
    """Charge and spin bookkeeping of both endpoints.

    Fragments are the connected components of the perceived bond graph, each a
    tuple of reactant atom indices ordered by their smallest index. Fragment
    charges are sums of the declared formal charges. ``unrestricted`` is true
    when a radical site exists at either endpoint or the multiplicity is not
    one, which an external calculator must honour with a spin-polarized
    treatment.
    """

    total_charge: int
    multiplicity: int
    n_electrons: int
    reactant_fragments: tuple[tuple[int, ...], ...]
    product_fragments: tuple[tuple[int, ...], ...]
    reactant_fragment_charges: tuple[int, ...]
    product_fragment_charges: tuple[int, ...]
    reactant_formal_charges: tuple[tuple[int, int], ...]
    product_formal_charges: tuple[tuple[int, int], ...]
    reactant_radical_sites: tuple[int, ...]
    product_radical_sites: tuple[int, ...]
    unrestricted: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready record. ``charge`` repeats ``total_charge`` for export."""
        return {
            "charge": self.total_charge,
            "total_charge": self.total_charge,
            "multiplicity": self.multiplicity,
            "n_electrons": self.n_electrons,
            "unrestricted": self.unrestricted,
            "reactant": {
                "fragments": [list(item) for item in self.reactant_fragments],
                "fragment_charges": list(self.reactant_fragment_charges),
                "formal_charges": [list(item) for item in self.reactant_formal_charges],
                "radical_sites": list(self.reactant_radical_sites),
                "radical_count": len(self.reactant_radical_sites),
            },
            "product": {
                "fragments": [list(item) for item in self.product_fragments],
                "fragment_charges": list(self.product_fragment_charges),
                "formal_charges": [list(item) for item in self.product_formal_charges],
                "radical_sites": list(self.product_radical_sites),
                "radical_count": len(self.product_radical_sites),
            },
        }


@dataclass
class ReactiveEndpoints:
    """Two endpoints in one cell and one atom order, with their declarations.

    The product is stored in the reactant atom order, so
    ``product_index_by_reactant`` is the identity. The mapping of a supplied
    product frame is kept in ``provenance``. ``candidate_rigid_groups`` are
    the connected pieces left when the changing bonds are removed; pieces that
    move rigidly become rigid groups in :func:`interpolate_reactive_endpoints`.
    """

    reactant: MolecularCrystal
    product: MolecularCrystal
    product_index_by_reactant: tuple[int, ...]
    bond_changes: tuple[BondChange, ...]
    bookkeeping: ReactiveBookkeeping
    candidate_rigid_groups: tuple[tuple[int, ...], ...]
    provenance: dict[str, Any]
    bond_scale: float = 1.0


def _index(value: Any, n_atoms: int, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ReactiveEndpointError(f"{label} must be an integer atom index")
    if value < 0 or value >= n_atoms:
        raise ReactiveEndpointError(f"{label} {int(value)} is out of range")
    return int(value)


def _integer(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ReactiveEndpointError(f"{label} must be an integer")
    return int(value)


def _flat_frame(frame: MolecularCrystal | Atoms, label: str) -> tuple[MolecularCrystal | None, Atoms]:
    """Return the crystal (when one was given) and its flat atom-ordered frame."""
    if isinstance(frame, MolecularCrystal):
        return frame, frame.to_ase()
    if isinstance(frame, Atoms):
        atoms = frame.copy()
        atoms.calc = None
        return None, atoms
    raise ReactiveEndpointError(
        f"{label} must be a MolecularCrystal or ase.Atoms, got {type(frame).__name__}"
    )


def _require_periodic_cell(atoms: Atoms, label: str) -> None:
    cell = np.asarray(atoms.cell, dtype=float)
    if not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) <= MIN_PERIODIC_CELL_VOLUME_A3:
        raise CellMismatchError(f"{label} needs a finite, non-singular cell")
    if not np.all(np.isfinite(atoms.positions)):
        raise ReactiveEndpointError(f"{label} has non-finite coordinates")


def _frame_digest(atoms: Atoms) -> str:
    decimals = REACTIVE_PROVENANCE_DIGEST_DECIMALS
    record = {
        "numbers": [int(value) for value in atoms.numbers],
        "pbc": [bool(value) for value in atoms.pbc],
        "cell": (np.round(np.asarray(atoms.cell, dtype=float), decimals) + 0.0).tolist(),
        "positions": (np.round(atoms.positions, decimals) + 0.0).tolist(),
    }
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()


def _fragments(n_atoms: int, bonded: set[tuple[int, int]]) -> tuple[tuple[int, ...], ...]:
    graph = nx.Graph()
    graph.add_nodes_from(range(n_atoms))
    graph.add_edges_from(bonded)
    return tuple(
        sorted((tuple(sorted(component)) for component in nx.connected_components(graph)))
    )


def _validate_reaction(
    reaction: DeclaredReaction, symbols: Sequence[str]
) -> dict[tuple[int, int], BondChange]:
    if not isinstance(reaction, DeclaredReaction):
        raise ReactiveEndpointError("reaction must be a DeclaredReaction")
    n_atoms = len(symbols)
    if not reaction.bond_changes:
        raise ReactiveEndpointError("a declared reaction needs at least one bond change")
    declared: dict[tuple[int, int], BondChange] = {}
    for change in reaction.bond_changes:
        if not isinstance(change, BondChange):
            raise ReactiveEndpointError("bond_changes must contain BondChange objects")
        atom_i = _index(change.atom_i, n_atoms, "BondChange atom")
        atom_j = _index(change.atom_j, n_atoms, "BondChange atom")
        if atom_i == atom_j:
            raise ReactiveEndpointError("BondChange atoms must be distinct")
        if not isinstance(change.reactant_bonded, (bool, np.bool_)) or not isinstance(
            change.product_bonded, (bool, np.bool_)
        ):
            raise ReactiveEndpointError("BondChange bonded states must be booleans")
        if bool(change.reactant_bonded) == bool(change.product_bonded):
            raise ReactiveEndpointError("a BondChange must change the bonded state")
        pair = tuple(sorted((atom_i, atom_j)))
        if pair in declared:
            raise ReactiveEndpointError(f"duplicate BondChange for atom pair {pair}")
        declared[pair] = change
    for atom, symbol in reaction.expected_elements:
        index = _index(atom, n_atoms, "expected element atom")
        if symbols[index] != symbol:
            raise ReactiveEndpointError(
                f"{reaction.name} expects atom {index} to be {symbol}, found {symbols[index]}"
            )
    return declared


def _bookkeeping(
    reaction: DeclaredReaction,
    state: ReactiveElectronicState,
    numbers: Sequence[int],
    reactant_fragments: tuple[tuple[int, ...], ...],
    product_fragments: tuple[tuple[int, ...], ...],
) -> ReactiveBookkeeping:
    n_atoms = len(numbers)
    total_charge = _integer(state.total_charge, "total_charge")
    charges = np.zeros(n_atoms, dtype=int)
    for atom, value in dict(state.formal_charges).items():
        charges[_index(atom, n_atoms, "formal charge atom")] = _integer(value, "formal charge")
    if int(charges.sum()) != total_charge:
        raise UnbalancedChargeError(
            f"declared formal charges sum to {int(charges.sum())}, but the declared "
            f"total charge of the cell is {total_charge}"
        )
    deltas = np.zeros(n_atoms, dtype=int)
    for atom, value in reaction.formal_charge_changes:
        deltas[_index(atom, n_atoms, "formal charge change atom")] += _integer(
            value, "formal charge change"
        )
    if int(deltas.sum()) != 0:
        raise UnbalancedChargeError(
            f"the declared reaction changes the total charge by {int(deltas.sum())}; "
            "formal charge changes must sum to zero"
        )
    product_charges = charges + deltas

    radicals = np.zeros(n_atoms, dtype=int)
    for atom in state.radical_sites:
        radicals[_index(atom, n_atoms, "radical site")] += 1
    product_radicals = radicals.copy()
    for atom, value in reaction.radical_changes:
        product_radicals[_index(atom, n_atoms, "radical change atom")] += _integer(
            value, "radical change"
        )
    if np.any(product_radicals < 0):
        raise ReactiveEndpointError(
            "the declared reaction removes an unpaired electron from an atom that has none"
        )

    multiplicity = state.multiplicity
    problem = spin_parity_problem(numbers, total_charge, multiplicity)
    if problem:
        raise ChargeMultiplicityError(problem)
    unpaired = int(multiplicity) - 1
    for label, count in (("reactant", int(radicals.sum())), ("product", int(product_radicals.sum()))):
        if unpaired > count or (count - unpaired) % 2:
            raise ChargeMultiplicityError(
                f"multiplicity {int(multiplicity)} needs {unpaired} unpaired electrons, "
                f"but the {label} declares {count} radical sites; declare the radical "
                "sites of the state the path is computed on"
            )

    def sites(counts: np.ndarray) -> tuple[int, ...]:
        return tuple(int(atom) for atom in range(n_atoms) for _ in range(int(counts[atom])))

    def nonzero(values: np.ndarray) -> tuple[tuple[int, int], ...]:
        return tuple((int(atom), int(values[atom])) for atom in np.flatnonzero(values))

    return ReactiveBookkeeping(
        total_charge=total_charge,
        multiplicity=int(multiplicity),
        n_electrons=electron_count(numbers, total_charge),
        reactant_fragments=reactant_fragments,
        product_fragments=product_fragments,
        reactant_fragment_charges=tuple(
            int(charges[list(fragment)].sum()) for fragment in reactant_fragments
        ),
        product_fragment_charges=tuple(
            int(product_charges[list(fragment)].sum()) for fragment in product_fragments
        ),
        reactant_formal_charges=nonzero(charges),
        product_formal_charges=nonzero(product_charges),
        reactant_radical_sites=sites(radicals),
        product_radical_sites=sites(product_radicals),
        unrestricted=bool(unpaired or radicals.sum() or product_radicals.sum()),
    )


def _placed_positions(
    reaction: DeclaredReaction,
    symbols: Sequence[str],
    positions: np.ndarray,
    lattice: np.ndarray,
    pbc: Sequence[bool],
) -> np.ndarray:
    if not reaction.placements:
        raise UnsupportedReactionError(
            f"{reaction.name} declares no placement rule, so its product geometry "
            "is not generated; supply product_frame with an atom mapping"
        )
    product = np.array(positions, dtype=float, copy=True)
    n_atoms = len(symbols)
    seen: set[int] = set()
    for item in reaction.placements:
        if not isinstance(item, AtomPlacement):
            raise ReactiveEndpointError("placements must contain AtomPlacement objects")
        atom = _index(item.atom_index, n_atoms, "placement atom")
        anchor = _index(item.anchor_index, n_atoms, "placement anchor")
        toward = _index(item.toward_index, n_atoms, "placement direction atom")
        if len({atom, anchor, toward}) != 3:
            raise ReactiveEndpointError("a placement needs three distinct atoms")
        if atom in seen:
            raise ReactiveEndpointError(f"atom {atom} is placed more than once")
        seen.add(atom)
        if item.distance_A is None:
            for symbol in (symbols[atom], symbols[anchor]):
                if not has_atomic_radius(symbol):
                    raise ReactiveEndpointError(
                        f"no covalent radius for {symbol}; pass a bond length"
                    )
            distance = get_atomic_radius(symbols[atom]) + get_atomic_radius(symbols[anchor])
        else:
            distance = float(item.distance_A)
        if not np.isfinite(distance) or distance <= 0:
            raise ReactiveEndpointError("a placement distance must be positive and finite")
        direction, _ = minimum_image_displacement(
            positions[toward] - positions[anchor], lattice, pbc
        )
        length = float(np.linalg.norm(direction))
        if length <= REACTIVE_PLACEMENT_MIN_DIRECTION_A:
            raise ReactiveEndpointError(
                "placement anchor and direction atom coincide; no direction is defined"
            )
        product[atom] = positions[anchor] + direction / length * distance
    return product


def _resolve_product_mapping(
    mapping: Sequence[int] | str | None,
    reactant_atoms: Atoms,
    product_atoms: Atoms,
) -> tuple[int, ...]:
    count = len(reactant_atoms)
    if isinstance(mapping, str):
        if mapping != "identity":
            raise MissingAtomMappingError(
                "product_index_by_reactant must be a sequence of indices or 'identity'"
            )
        resolved = tuple(range(count))
    elif mapping is not None:
        raw = tuple(mapping)
        if any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            for value in raw
        ):
            raise MissingAtomMappingError("product_index_by_reactant must contain integers")
        resolved = tuple(int(value) for value in raw)
    else:
        reactant_ids = reactant_atoms.arrays.get(_IDENTITY_ARRAY)
        product_ids = product_atoms.arrays.get(_IDENTITY_ARRAY)
        if reactant_ids is None or product_ids is None:
            raise MissingAtomMappingError(
                "a product frame needs an atom mapping: pass product_index_by_reactant "
                "(or 'identity' when both frames share one atom order), or give both "
                f"frames a unique {_IDENTITY_ARRAY!r} array"
            )
        lookup = {str(value): index for index, value in enumerate(product_ids)}
        if len(lookup) != len(product_ids) or len({str(v) for v in reactant_ids}) != count:
            raise MissingAtomMappingError(f"{_IDENTITY_ARRAY!r} values must be unique")
        try:
            resolved = tuple(lookup[str(value)] for value in reactant_ids)
        except KeyError:
            raise MissingAtomMappingError(
                f"the frames do not share the same {_IDENTITY_ARRAY!r} values"
            ) from None
    if len(resolved) != count or sorted(resolved) != list(range(count)):
        raise MissingAtomMappingError(
            "the atom mapping must be a permutation of all atom indices"
        )
    reactant_symbols = reactant_atoms.get_chemical_symbols()
    product_symbols = product_atoms.get_chemical_symbols()
    wrong = [i for i, j in enumerate(resolved) if reactant_symbols[i] != product_symbols[j]]
    if wrong:
        raise MissingAtomMappingError(
            f"the atom mapping does not preserve elements at reactant indices {wrong[:8]}"
        )
    return resolved


def _crystal_from_flat(atoms: Atoms, fragments: tuple[tuple[int, ...], ...], label: str) -> MolecularCrystal:
    """Wrap a flat frame as a crystal without changing its atom order."""
    flat = atoms.copy()
    owner = np.empty(len(flat), dtype=int)
    for fragment_index, fragment in enumerate(fragments):
        owner[list(fragment)] = fragment_index
    flat.set_array("molecule_index", owner)
    if _IDENTITY_ARRAY not in flat.arrays:
        flat.set_array(_IDENTITY_ARRAY, np.arange(len(flat), dtype=int))
    crystal = MolecularCrystal.from_ase_atoms(flat)
    back = crystal.to_ase()
    if back.get_chemical_symbols() != flat.get_chemical_symbols() or not np.allclose(
        back.positions, flat.positions, atol=REACTIVE_FIXED_CELL_TOLERANCE_A, rtol=0.0
    ):
        raise ReactiveEndpointError(
            f"the {label} frame changed its atom order or coordinates in the crystal "
            "container; pass a MolecularCrystal so indices refer to its flat order"
        )
    return crystal


def build_reactive_endpoints(
    frame: MolecularCrystal | Atoms,
    reaction: DeclaredReaction,
    *,
    electronic_state: ReactiveElectronicState,
    product_frame: MolecularCrystal | Atoms | None = None,
    product_index_by_reactant: Sequence[int] | str | None = None,
    bond_scale: float = 1.0,
    source: str | None = None,
) -> ReactiveEndpoints:
    """Build two mapped endpoints from one periodic frame and a declaration.

    ``frame`` is the reactant. Atom indices in ``reaction`` and
    ``electronic_state`` refer to its flat atom order: the row order of an ASE
    ``Atoms`` object, or of ``frame.to_ase()`` for a ``MolecularCrystal``.

    The product geometry comes from one of two sources. Without
    ``product_frame`` the reaction's placement rules move the named atoms and
    leave every other coordinate unchanged. With ``product_frame`` that
    geometry is validated and used; it needs an atom mapping, given as
    ``product_index_by_reactant`` (or ``'identity'``) or through a unique
    ``atom_id`` array on both frames. Bond changes are then checked against
    both geometries: every declared pair must be in its declared state, and no
    other pair may change. Bonds follow the covalent-radius rule of the
    reactive interpolator, scaled by ``bond_scale``.

    ``electronic_state`` declares the total charge of the cell, the
    multiplicity of the path, nonzero formal charges and reactant radical
    sites. The returned bookkeeping lists fragments, fragment charges and
    radical sites at both endpoints.

    ``source`` is an optional label recorded in the provenance, together with
    hashes of both geometries. The record has no time stamp. Refusals raise a
    :class:`ReactiveEndpointError` subclass whose ``state`` names the reason.
    Endpoints are geometric constructions; relax them with the calculator of
    the later path optimization before reading anything into an energy.
    """
    if not isinstance(electronic_state, ReactiveElectronicState):
        raise ReactiveEndpointError("electronic_state must be a ReactiveElectronicState")
    if not np.isfinite(bond_scale) or bond_scale <= 0:
        raise ReactiveEndpointError("bond_scale must be positive and finite")
    reactant_crystal, reactant_atoms = _flat_frame(frame, "frame")
    _require_periodic_cell(reactant_atoms, "frame")
    symbols = reactant_atoms.get_chemical_symbols()
    lattice = np.asarray(reactant_atoms.cell, dtype=float)
    pbc = tuple(bool(value) for value in reactant_atoms.pbc)
    positions = np.asarray(reactant_atoms.positions, dtype=float)
    declared = _validate_reaction(reaction, symbols)

    if product_frame is None:
        if product_index_by_reactant is not None:
            raise ReactiveEndpointError(
                "product_index_by_reactant applies only to a supplied product_frame"
            )
        product_positions = _placed_positions(reaction, symbols, positions, lattice, pbc)
        source_mapping = tuple(range(len(symbols)))
        geometry_source = "declared_placements"
    else:
        _, product_atoms = _flat_frame(product_frame, "product_frame")
        _require_periodic_cell(product_atoms, "product_frame")
        if tuple(bool(v) for v in product_atoms.pbc) != pbc or not np.allclose(
            np.asarray(product_atoms.cell, dtype=float),
            lattice,
            atol=REACTIVE_FIXED_CELL_TOLERANCE_A,
            rtol=0.0,
        ):
            raise CellMismatchError(
                "the product frame must have the cell and the periodic directions "
                "of the reactant frame; a fixed-cell path does not transform cells"
            )
        if sorted(product_atoms.get_chemical_symbols()) != sorted(symbols):
            raise FormulaMismatchError(
                f"reactant {reactant_atoms.get_chemical_formula()} and product "
                f"{product_atoms.get_chemical_formula()} differ in composition"
            )
        source_mapping = _resolve_product_mapping(
            product_index_by_reactant, reactant_atoms, product_atoms
        )
        product_positions = np.asarray(product_atoms.positions, dtype=float)[
            np.asarray(source_mapping, dtype=int)
        ]
        geometry_source = "supplied_product_frame"

    reactant_bonds = _reactant_bonded_pairs(symbols, positions, lattice, pbc, bond_scale)
    product_bonds = _reactant_bonded_pairs(symbols, product_positions, lattice, pbc, bond_scale)
    for pair, change in sorted(declared.items()):
        observed = (pair in reactant_bonds, pair in product_bonds)
        expected = (bool(change.reactant_bonded), bool(change.product_bonded))
        if observed != expected:
            raise DeclaredBondChangeError(
                f"declared bond change {list(pair)} is {expected[0]}->{expected[1]}, "
                f"but the geometries show {observed[0]}->{observed[1]}"
            )
    undeclared = sorted((reactant_bonds ^ product_bonds) - set(declared))
    if undeclared:
        raise UndeclaredTopologyChangeError(
            "bonds change outside the declared list: "
            f"{[list(pair) for pair in undeclared[:8]]}"
        )

    reactant_fragments = _fragments(len(symbols), reactant_bonds)
    product_fragments = _fragments(len(symbols), product_bonds)
    bookkeeping = _bookkeeping(
        reaction, electronic_state, reactant_atoms.numbers, reactant_fragments, product_fragments
    )

    if reactant_crystal is None:
        reactant_crystal = _crystal_from_flat(reactant_atoms, reactant_fragments, "reactant")
        reactant_flat = reactant_crystal.to_ase()
    else:
        reactant_flat = reactant_atoms
    product_flat = materialize_atoms_frame(reactant_flat, product_positions)
    for key in ("molecule_index", "mck_molecule_id"):
        if key in product_flat.arrays:
            del product_flat.arrays[key]
    product_crystal = _crystal_from_flat(product_flat, product_fragments, "product")

    kept = (reactant_bonds & product_bonds) - set(declared)
    candidates = tuple(
        piece for piece in _fragments(len(symbols), kept) if len(piece) > 1
    )
    provenance = {
        "schema": REACTIVE_ENDPOINTS_SCHEMA,
        "builder": _BUILDER,
        "source": source,
        "reaction": reaction.to_dict(),
        "product_geometry": geometry_source,
        "source_product_index_by_reactant": list(source_mapping),
        "bond_scale": float(bond_scale),
        "reactant_sha256": _frame_digest(reactant_flat),
        "product_sha256": _frame_digest(product_flat),
    }
    return ReactiveEndpoints(
        reactant=reactant_crystal,
        product=product_crystal,
        product_index_by_reactant=tuple(range(len(symbols))),
        bond_changes=tuple(reaction.bond_changes),
        bookkeeping=bookkeeping,
        candidate_rigid_groups=candidates,
        provenance=provenance,
        bond_scale=float(bond_scale),
    )


def _default_rigid_groups(
    endpoints: ReactiveEndpoints, config: ReactivePathConfig
) -> list[RigidGroup]:
    """Candidate pieces that pass the interpolator's own rigid-fit test."""
    reactant = endpoints.reactant.to_ase()
    product = endpoints.product.to_ase()
    lattice = np.asarray(reactant.cell, dtype=float)
    symbols = reactant.get_chemical_symbols()
    groups: list[RigidGroup] = []
    for index, piece in enumerate(endpoints.candidate_rigid_groups):
        group = RigidGroup(tuple(piece), name=f"piece-{index}")
        try:
            _fit_rigid_group(
                group,
                reactant.positions,
                product.positions,
                lattice,
                reactant.pbc,
                config.rigid_fit_tolerance_A,
                stationary_tolerance_A=min(
                    config.stationary_tolerance_A, config.endpoint_tolerance_A
                ),
                symbols=symbols,
                bond_scale=config.bond_scale,
            )
        except ValueError:
            continue
        groups.append(group)
    if not groups:
        # The interpolator needs one group. A single atom is trivially rigid
        # and moves on the same straight line as a free atom.
        groups.append(RigidGroup((0,), name="single-atom"))
    return groups


def interpolate_reactive_endpoints(
    endpoints: ReactiveEndpoints,
    *,
    config: ReactivePathConfig | None = None,
    rigid_groups: Sequence[RigidGroup] | None = None,
    free_atom_arcs: Sequence[FreeAtomArc] = (),
    rigid_group_image_shifts: Sequence[ImageShift | None] | None = None,
) -> ReactivePathResult:
    """Interpolate built endpoints and record their electronic state.

    This calls :func:`interpolate_reactive_path` with the endpoints' mapping
    and bond changes. Without ``rigid_groups``, every candidate piece that
    passes the interpolator's rigid-fit tolerance moves as a rigid group and
    all remaining atoms move on straight minimum-image lines. Pass groups
    explicitly to choose another partition.

    The result's metadata gains ``electronic_state`` and
    ``endpoint_provenance``, which the handoff export writes onto the images.
    The path is a geometric initial guess, not a minimum-energy path.
    """
    if not isinstance(endpoints, ReactiveEndpoints):
        raise ReactiveEndpointError("expected ReactiveEndpoints")
    if config is None:
        config = ReactivePathConfig(bond_scale=endpoints.bond_scale)
    groups = (
        list(rigid_groups)
        if rigid_groups is not None
        else _default_rigid_groups(endpoints, config)
    )
    result = interpolate_reactive_path(
        endpoints.reactant,
        endpoints.product,
        rigid_groups=groups,
        product_index_by_reactant=endpoints.product_index_by_reactant,
        bond_changes=endpoints.bond_changes,
        config=config,
        rigid_group_image_shifts=rigid_group_image_shifts,
        free_atom_arcs=free_atom_arcs,
    )
    result.metadata["electronic_state"] = endpoints.bookkeeping.to_dict()
    result.metadata["endpoint_provenance"] = json.loads(json.dumps(endpoints.provenance))
    return result


__all__ = [
    "AtomPlacement",
    "CellMismatchError",
    "ChargeMultiplicityError",
    "DeclaredBondChangeError",
    "DeclaredReaction",
    "FormulaMismatchError",
    "MissingAtomMappingError",
    "ReactiveBookkeeping",
    "ReactiveElectronicState",
    "ReactiveEndpointError",
    "ReactiveEndpoints",
    "UnbalancedChargeError",
    "UndeclaredTopologyChangeError",
    "UnsupportedReactionError",
    "build_reactive_endpoints",
    "interpolate_reactive_endpoints",
]
