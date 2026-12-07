"""Declared atom/image topology for kinematics with changing endpoint bonds."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, NamedTuple

import numpy as np

from ..constants.config import KINEMATICS_CONSERVED_BOND_TOLERANCE_A, KEY_ATOM_ID
from .constraints import DistanceConstraint
from .contact_policy import ContactPolicy, _canonical_image
from .decomposition import ComponentView, StructureView
from .errors import EndpointRepresentationError, KinematicError

if TYPE_CHECKING:
    from ..periodic import PeriodicQuotientGraph
    from ..periodic._lattice import ImageShift

_ZERO = (0, 0, 0)


class _Edge(NamedTuple):
    first: str
    second: str
    image: ImageShift


_Order = str | float | None


@dataclass(frozen=True)
class ConservedBond:
    """One declared pair/image identity with measurements at both endpoints.

    The shift moves the second atom. An absent bond has a null order at that
    endpoint. Membership of the successive graphs distinguishes absent bonds
    from present bonds whose orders are unspecified.
    """

    atom_ids: tuple[str, str]
    image_of_second: ImageShift
    endpoint_orders: tuple[_Order, _Order]
    endpoint_distances_A: tuple[float, float]
    endpoint_edge_ids: tuple[tuple[str, ...], tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "atom_ids": list(self.atom_ids),
            "image_of_second": list(self.image_of_second),
            "endpoint_orders": list(self.endpoint_orders),
            "endpoint_distances_A": list(self.endpoint_distances_A),
            "endpoint_edge_ids": [list(ids) for ids in self.endpoint_edge_ids],
        }


@dataclass(frozen=True)
class ConservedSkeleton:
    """Two mapped quotient graphs and their common kinematic skeleton.

    Edge identities use the common cell supplied by the caller. The image
    gauge moves each atom from that cell's representatives into the model's
    working coordinates. It is applied to both endpoints.
    """

    endpoint_graphs: tuple[PeriodicQuotientGraph, PeriodicQuotientGraph]
    E_keep: tuple[ConservedBond, ...]
    E_break: tuple[ConservedBond, ...]
    E_form: tuple[ConservedBond, ...]
    E_order: tuple[ConservedBond, ...]
    ambiguous_orders: tuple[ConservedBond, ...]
    image_gauge: Mapping[str, ImageShift]
    atom_mapping: Mapping[str, str]
    endpoint_input_gauges: tuple[Mapping[str, ImageShift], Mapping[str, ImageShift]]
    endpoint_input_bases: tuple[Any, Any]
    reactive_stereocenters: tuple[str, ...] = ()

    @property
    def E_rxn(self) -> tuple[ConservedBond, ...]:
        """Declared breaking and forming edges, each at its named image."""
        return (*self.E_break, *self.E_form)

    def model_image(self, bond: ConservedBond) -> ImageShift:
        """Return the shift on the second atom in the model's working gauge."""
        from ..periodic._lattice import add, sub

        first, second = bond.atom_ids
        return add(bond.image_of_second, sub(self.image_gauge[first], self.image_gauge[second]))

    def _excluded_images(self) -> set[tuple[str, str, ImageShift]]:
        from ..periodic._lattice import neg

        return {
            _canonical_image(*bond.atom_ids, neg(self.model_image(bond)))
            for bond in (*self.E_keep, *self.E_rxn)
        }

    def contact_policy(self, base: ContactPolicy | None = None) -> ContactPolicy:
        """Compile contact rules from the caller's common cell into the model.

        Exact covalent and reaction images are exempt. Other images of those
        pairs remain screened. Image cutoffs supplied in ``base`` move with
        the owning atom representatives. The resulting policy disables
        graph-distance and whole-pair exemptions.
        """
        from ..periodic._lattice import add, sub

        base = base if base is not None else ContactPolicy()
        if not isinstance(base, ContactPolicy):
            raise KinematicError("base must be a ContactPolicy")
        if base.excluded_atom_pairs:
            raise KinematicError("a conserved skeleton requires image-specific contact exclusions")
        excluded = self._excluded_images()

        def working(first, second, shift):
            if first not in self.image_gauge or second not in self.image_gauge:
                raise KinematicError("a contact image references an atom outside the conserved skeleton")
            return _canonical_image(first, second, add(shift, sub(self.image_gauge[second], self.image_gauge[first])))

        if any(working(*key) not in excluded for key in base.excluded_atom_image_pairs):
            raise KinematicError("a contact exclusion does not name a declared covalent or reaction image")
        image_cutoffs = {}
        for key, threshold in base.image_pair_thresholds.items():
            effective_key = working(*key)
            if effective_key not in excluded:
                image_cutoffs[effective_key] = threshold
        return ContactPolicy(
            default_min_separation_A=base.default_min_separation_A,
            pair_thresholds=base.pair_thresholds, graph_distance_exclusion=None,
            excluded_atom_image_pairs=sorted(excluded), image_pair_thresholds=image_cutoffs,
        )

    def validate_contact_policy(self, policy: ContactPolicy) -> None:
        """Require the exact exclusions in the working coordinate gauge."""
        if (not isinstance(policy, ContactPolicy) or policy.graph_distance_exclusion is not None or policy.excluded_atom_pairs
                or set(policy.excluded_atom_image_pairs) != self._excluded_images()):
            raise KinematicError("use conserved_skeleton.contact_policy(...) to compile the path's contact rules")

    def audit_observed_graph(self, observed, *, model_gauge: bool = True) -> dict[str, Any]:
        """Check an independently obtained covalent graph against the declaration.

        The caller supplies the graph perceived with its own documented bond
        criteria. A forming or breaking edge may be present or absent. A
        retained edge must be present at the exact image.
        """
        from ..periodic._lattice import undirected_shift

        graph, _embedding, attributes = _graph_data(observed)
        if set(graph.node_ids) != set(self.image_gauge) or graph.pbc != self.endpoint_graphs[0].pbc:
            raise KinematicError("an observed graph must use the same identities and periodic axes")
        actual = set(_keyed_bonds(graph, attributes))

        def key(bond):
            shift = self.model_image(bond) if model_gauge else bond.image_of_second
            return _Edge(*undirected_shift(*bond.atom_ids, shift))

        keep = {key(bond) for bond in self.E_keep}
        reaction = {key(bond) for bond in self.E_rxn}
        missing = sorted(keep - actual)
        extra = sorted(actual - keep - reaction)
        return {
            "passed": not missing and not extra,
            "missing_keep": missing,
            "undeclared_bonds": extra,
            "observed_reaction_edges": sorted(actual & reaction),
        }

    def reaction_edge_distances(self, positions: Mapping[str, Any], lattice: Any = None) -> tuple[float, ...]:
        """Measure the declared changing edges in model coordinates."""
        distances = []
        for bond in self.E_rxn:
            first, second = bond.atom_ids
            displacement = np.asarray(positions[second]) - positions[first]
            shift = self.model_image(bond)
            if any(shift):
                if lattice is None:
                    raise KinematicError("a reaction edge with a periodic image requires a lattice")
                displacement = displacement + np.asarray(shift) @ lattice
            distance = float(np.linalg.norm(displacement))
            if displacement.shape != (3,) or not np.isfinite(distance):
                raise KinematicError("reaction edge positions must be finite Cartesian 3-vectors")
            distances.append(distance)
        return tuple(distances)

    def to_dict(self) -> dict[str, Any]:
        """Report graph identities, measured distances, and working gauges."""
        records = {
            key: [bond.to_dict() | {"model_image_of_second": list(self.model_image(bond))}
                  for bond in getattr(self, key)]
            for key in ("E_keep", "E_break", "E_form", "E_order", "ambiguous_orders")
        }
        return {
            "topology_mode": "conserved_skeleton",
            "image_convention": "r_j + image_of_second @ row_cell - r_i",
            "endpoint_graphs": [graph.to_dict() for graph in self.endpoint_graphs],
            "image_gauge": {atom: list(shift) for atom, shift in self.image_gauge.items()},
            "atom_mapping": dict(self.atom_mapping),
            "endpoint_input_gauges": [{atom: list(shift) for atom, shift in item.items()}
                                     for item in self.endpoint_input_gauges],
            "endpoint_input_bases": [None if basis is None else [list(row) for row in basis]
                                     for basis in self.endpoint_input_bases],
            "reactive_stereocenters": list(self.reactive_stereocenters),
            **records,
        }


def _bond_order(raw: Any, *, aromatic: bool = False, resonance: object = None) -> _Order:
    if aromatic or isinstance(raw, str) and raw.strip().lower() in {"ar", "aromatic"}:
        return "aromatic"
    if resonance:
        return f"resonance:{resonance}" if isinstance(resonance, str) else "delocalized"
    if raw is None:
        return None
    if isinstance(raw, str):
        label = raw.strip().lower()
        labels = {"single": 1., "double": 2., "triple": 3., "quadruple": 4.,
                  "delocalised": "delocalized", "delocalized": "delocalized"}
        if label in {"", "unknown", "unspecified", "?"}:
            return None
        if label in labels:
            return labels[label]
        try:
            raw = float(label)
        except ValueError:
            raise KinematicError(f"unknown declared bond order {raw!r}") from None
    if isinstance(raw, bool) or not isinstance(raw, Real) or not np.isfinite(raw) or raw <= 0.:
        raise KinematicError("a declared bond order must be positive and finite")
    return float(raw)


def _graph_data(supplied):
    from ..periodic import PeriodicQuotientGraph
    from ..periodic.adapters import CallerGraphProvenance, ChemicalGraphProvenance, PeriodicGraphAdaptation

    if isinstance(supplied, PeriodicQuotientGraph):
        return supplied, None, {}
    if not isinstance(supplied, PeriodicGraphAdaptation):
        raise KinematicError("endpoint_graphs must contain PeriodicQuotientGraph or PeriodicGraphAdaptation objects")
    attributes = {}
    if isinstance(supplied.provenance, CallerGraphProvenance):
        attributes = {
            edge_id: {item.key: item.to_dict()["value"] for item in fields}
            for edge_id, fields in supplied.provenance.edge_attributes
        }
    elif isinstance(supplied.provenance, ChemicalGraphProvenance):
        attributes = {
            record["edge_id"]: record for record in supplied.provenance.to_dict()["bonds"]
        }
    return supplied.graph, supplied.embedding, attributes


def _common_embedding(view, supplied, basis, gauges):
    from ..periodic import PeriodicEmbedding, apply_node_gauge, apply_unimodular_basis

    graph, embedded, attributes = _graph_data(supplied)
    if set(graph.node_ids) != set(view.atom_ids) or len(view.atom_ids) != len(graph.nodes):
        raise KinematicError("each declared endpoint lattice graph must cover exactly the endpoint atom IDs")
    if graph.pbc != tuple(view.pbc):
        raise KinematicError("endpoint graph and structure have different periodic axes")
    if any(view.pbc) and view.lattice is None:
        raise KinematicError("periodic conserved skeleton endpoints require nonsingular cells")
    embedding = PeriodicEmbedding(
        tuple(zip(view.atom_ids, map(tuple, view.positions), strict=True)),
        None if view.lattice is None else tuple(map(tuple, view.lattice)),
    )
    if embedded is not None:
        if ((embedded.lattice_A is None) != (embedding.lattice_A is None)
                or (embedded.lattice_A is not None and not np.allclose(embedded.lattice_A, view.lattice, atol=1e-7, rtol=0.))
                or any(not np.allclose(embedded.position(atom), embedding.position(atom), atol=1e-7, rtol=0.)
                       for atom in view.atom_ids)):
            raise KinematicError("declared graph embedding and endpoint geometry disagree")
    try:
        if basis is not None:
            transformed = apply_unimodular_basis(graph, basis, embedding)
            if any(value for i, row in enumerate(basis) for j, value in enumerate(row)
                   if graph.pbc[i] != graph.pbc[j]):
                raise KinematicError("an endpoint basis change mixes periodic and nonperiodic axes")
            graph, embedding = transformed.graph, transformed.embedding
        if gauges:
            transformed = apply_node_gauge(graph, gauges, embedding)
            graph, embedding = transformed.graph, transformed.embedding
    except ValueError as error:
        raise KinematicError(f"incompatible declared endpoint lattice gauge: {error}") from error
    return graph, embedding, attributes


def _keyed_bonds(graph, attributes):
    from ..periodic._lattice import undirected_shift

    keyed = {}
    for edge in graph.edges:
        key = _Edge(*undirected_shift(edge.source, edge.target, edge.image_shift))
        if key.first == key.second and not any(key.image):
            raise KinematicError("a declared covalent edge cannot link an atom to its zero image")
        metadata = attributes.get(edge.edge_id, {})
        role = metadata.get("kind", metadata.get("role"))
        if role not in (None, "unknown", "covalent"):
            raise KinematicError("conserved skeleton endpoint graphs must declare covalent edges")
        order = _bond_order(metadata.get("order"), aromatic=metadata.get("aromatic", False),
                            resonance=metadata.get("resonance_group"))
        prior, evidence = keyed.get(key, (None, ()))
        if prior is not None and order is not None and prior != order:
            raise KinematicError(f"conflicting bond orders on a repeated periodic covalent edge {key!r}")
        keyed[key] = order if order is not None else prior, (*evidence, edge.edge_id)
    return keyed


def _unfold(atom_ids, keys):
    from ..periodic._lattice import add, neg

    adjacency = {atom: [] for atom in atom_ids}
    for first, second, shift in sorted(keys):
        adjacency[first].append((second, shift))
        adjacency[second].append((first, neg(shift)))
    gauges = {}
    groups = []
    for root in sorted(atom_ids):
        if root in gauges:
            continue
        gauges[root] = _ZERO
        members = []
        queue = deque([root])
        while queue:
            current = queue.popleft()
            members.append(current)
            for neighbor, shift in adjacency[current]:
                if neighbor not in gauges:
                    gauges[neighbor] = add(gauges[current], shift)
                    queue.append(neighbor)
        groups.append(tuple(members))
    order = {atom: index for index, atom in enumerate(atom_ids)}
    groups = [tuple(sorted(group, key=order.__getitem__)) for group in groups]
    return MappingProxyType(gauges), tuple(sorted(groups, key=lambda group: order[group[0]]))


@dataclass(frozen=True)
class _Fragment:
    graph: Any
    chemical_entity: Any

    def get_graph(self):
        return self.graph


def _working_view(original, ids, mapped_ids, embedding, groups, isotope, stereo, topology):
    import networkx as nx

    from ..chemistry.models import BondKind, ChemicalAtom, ChemicalBond, FiniteChemicalEntity
    from ..structures._chemistry_metadata import CHEMISTRY_INFO_KEY

    lattice = None if embedding.lattice_A is None else np.asarray(embedding.lattice_A)
    coordinates = {}
    for atom in ids:
        position = np.array(embedding.position(atom), dtype=float)
        if lattice is not None:
            position += np.asarray(topology.image_gauge[atom]) @ lattice
        coordinates[atom] = position
    symbol = dict(zip(original.atom_ids, original.symbols, strict=True))
    index = {atom: i for i, atom in enumerate(ids)}
    owner = {atom: i for i, group in enumerate(groups) for atom in group}
    internal = [[] for _ in groups]
    for bond in topology.E_keep:
        if not any(topology.model_image(bond)):
            internal[owner[bond.atom_ids[0]]].append(bond)
    components = []
    for number, group in enumerate(groups):
        local = {atom: i for i, atom in enumerate(group)}
        graph = nx.Graph()
        graph.add_nodes_from(range(len(group)))
        atoms = tuple(ChemicalAtom(mapped_ids[atom], symbol[mapped_ids[atom]],
                                   isotope=isotope.get(atom), stereochemistry=stereo.get(atom))
                      for atom in group)
        typed = []
        for bond in internal[number]:
            first, second = bond.atom_ids
            graph.add_edge(local[first], local[second], role="covalent", image_shift=_ZERO)
            orders = bond.endpoint_orders
            # Only a single bond at both endpoints is a known rotor candidate.
            known = [order for order in orders if isinstance(order, float)]
            ringlike = any(isinstance(order, str) for order in orders)
            order = max(known) if len(known) == 2 or (known and max(known) > 1.) else None
            typed.append(ChemicalBond(mapped_ids[first], mapped_ids[second], order=order,
                                      kind=BondKind.COVALENT, aromatic=ringlike))
        fragment = _Fragment(nx.freeze(graph), FiniteChemicalEntity(f"fragment-{number}", atoms, tuple(typed)))
        components.append(ComponentView(
            number, fragment, tuple(mapped_ids[atom] for atom in group),
            tuple(symbol[mapped_ids[atom]] for atom in group),
            np.asarray([coordinates[atom] for atom in group]),
            tuple(index[atom] for atom in group), finite_graph_rank=0,
        ))
    # The original endpoint may carry chemistry for the complete reactive graph.
    # Working views instead carry the authoritative skeleton on each component.
    template = original.structure
    if hasattr(template, "to_ase"):
        template = template.to_ase()
    if CHEMISTRY_INFO_KEY in getattr(template, "info", {}):
        template = template.copy()
        template.info.pop(CHEMISTRY_INFO_KEY)
    names = tuple(mapped_ids[atom] for atom in ids)
    if KEY_ATOM_ID in getattr(template, "arrays", {}):
        template = template.copy()
        # Conversion of a crystal can preserve an interleaved import order.
        template_ids = set(map(str, template.arrays[KEY_ATOM_ID]))
        if template_ids != set(names):
            raise KinematicError("the endpoint export template has different atom IDs")
    return StructureView(
        template, names, tuple(symbol[atom] for atom in names),
        np.asarray([coordinates[atom] for atom in ids]), lattice, original.pbc,
        tuple(components), {atom: i for i, atom in enumerate(names)}, preserve_image_branches=True,
    )


def _distance(embedding, key):
    first, second, shift = key
    delta = np.asarray(embedding.position(second)) - embedding.position(first)
    if any(shift):
        delta += np.asarray(shift) @ np.asarray(embedding.lattice_A)
    return float(np.linalg.norm(delta))


def prepare_conserved_pair(
    view, target, mapping, endpoint_graphs, *, gauges=None, bases=None, reactive_stereocenters=(),
):
    from ..periodic import relabel_nodes
    from ..periodic._lattice import exact_shift
    from ._mapping import validate_endpoint_mapping
    from ._target_lifting import _declared_graph
    from .ring import _marked_stereocenters

    if mapping is None:
        raise KinematicError("conserved_skeleton requires an explicit complete atom mapping")
    validate_endpoint_mapping(view.atom_ids, target.atom_ids, view.symbols, target.symbols, mapping)
    if view.pbc != target.pbc:
        raise KinematicError("conserved skeleton endpoints must use the same periodic axes")
    if endpoint_graphs is None or len(endpoint_graphs) != 2:
        raise KinematicError("conserved_skeleton requires exactly two endpoint_graphs")
    gauges = (None, None) if gauges is None else gauges
    bases = (None, None) if bases is None else bases
    if len(gauges) != 2 or len(bases) != 2:
        raise KinematicError("endpoint_gauges and endpoint_basis_changes each describe both endpoints")
    left, a, left_meta = _common_embedding(view, endpoint_graphs[0], bases[0], gauges[0])
    right, b, right_meta = _common_embedding(target, endpoint_graphs[1], bases[1], gauges[1])
    if any(embed.lattice_A is not None and np.linalg.det(embed.lattice_A) <= 0. for embed in (a, b)):
        raise KinematicError("conserved skeleton endpoints require a right-handed common cell basis")
    reversed_mapping = {value: atom for atom, value in mapping.items()}
    relabelled = relabel_nodes(right, reversed_mapping, b)
    right, b = relabelled.graph, relabelled.embedding
    first, second = _keyed_bonds(left, left_meta), _keyed_bonds(right, right_meta)
    kept = first.keys() & second.keys()
    gauge, groups = _unfold(view.atom_ids, kept)
    variable = tuple(sorted(set(reactive_stereocenters)))
    if not set(variable) <= set(view.atom_ids):
        raise KinematicError("reactive_stereocenters references an unknown initial atom ID")
    start_atoms = _declared_graph(view)[0]
    finish_atoms = _declared_graph(target)[0]
    marked_start = set(_marked_stereocenters(view))
    marked_finish_raw = set(_marked_stereocenters(target))
    if not marked_finish_raw <= set(reversed_mapping):
        raise KinematicError("a marked final stereocenter is missing from the atom mapping")
    marked_finish = {reversed_mapping[atom] for atom in marked_finish_raw}
    isotopes, stereo = {}, {}
    unknown = {"", ".", "?", "none", "nan", "unknown", "unspecified", "0"}

    def stereo_label(payload):
        label = payload.get("stereochemistry")
        if label is None or str(label).strip().lower() in unknown:
            return None
        return label

    def graph_neighbors(graph, atom):
        return frozenset(
            edge.target if edge.source == atom else edge.source
            for edge in graph.edges
            if atom in (edge.source, edge.target)
        )

    for atom, destination in mapping.items():
        start = start_atoms.get(atom, {})
        finish = finish_atoms.get(destination, {})
        if start.get("isotope") != finish.get("isotope"):
            raise KinematicError(f"isotope mismatch for mapped atoms {atom!r} and {destination!r}")
        isotopes[atom] = start.get("isotope")
        start_label = stereo_label(start)
        finish_label = stereo_label(finish)
        fixed = atom not in variable and (
            atom in marked_start or atom in marked_finish or start_label is not None or finish_label is not None
        )
        if not fixed:
            continue
        if graph_neighbors(left, atom) != graph_neighbors(right, atom):
            raise KinematicError(
                f"stereocenter {atom!r} changes coordination neighbors between endpoints; "
                "declare it in reactive_stereocenters or keep the same observable neighbors"
            )
        stereo[atom] = start_label or finish_label or "declared"

    def record(key):
        before, after = first.get(key, (None, ())), second.get(key, (None, ()))
        distances = _distance(a, key), _distance(b, key)
        if not np.isfinite(distances).all():
            raise KinematicError("declared endpoint bond distances must be finite")
        return ConservedBond(key[:2], key.image, (before[0], after[0]), distances, (before[1], after[1]))

    all_records = {key: record(key) for key in first.keys() | second.keys()}
    unknown = {key for key in kept if None in all_records[key].endpoint_orders}
    changed = {key for key in kept - unknown if first[key][0] != second[key][0]}

    def records(keys):
        return tuple(all_records[key] for key in sorted(keys))

    topology = ConservedSkeleton(
        (left, right), records(kept), records(first.keys()-second.keys()),
        records(second.keys()-first.keys()), records(changed), records(unknown), gauge,
        MappingProxyType(dict(mapping)),
        tuple(MappingProxyType({atom: exact_shift(shift) for atom, shift in (part or {}).items()}) for part in gauges),
        tuple(None if basis is None else tuple(tuple(map(int, row)) for row in basis) for basis in bases),
        variable,
    )
    working_left = _working_view(view, view.atom_ids, {atom: atom for atom in view.atom_ids}, a,
                                 groups, isotopes, stereo, topology)
    working_right = _working_view(target, view.atom_ids, mapping, b, groups, isotopes, stereo, topology)
    return working_left, working_right, topology


def conserved_invariants(view, topology, flexibility, bond_tolerance=None):
    from .observables import GeometrySnapshot
    from .ring_system import _atom_stereo_invariants
    from .ring import _marked_stereocenters

    tol = KINEMATICS_CONSERVED_BOND_TOLERANCE_A if bond_tolerance is None else _bond_tolerance(bond_tolerance)
    initial = GeometrySnapshot(view.atom_ids, view.positions, view.lattice, view.pbc)
    invariants = _atom_stereo_invariants(view, set(_marked_stereocenters(view)), initial)
    maximum = flexibility.max_bond_length_change_A
    if maximum is None:
        maximum = 2 * flexibility.max_local_displacement_A
    for bond in topology.E_keep:
        reference, final = map(float, bond.endpoint_distances_A)
        low, high = sorted((reference, final))
        if reference <= 0. or low <= 0. or high - low > maximum:
            raise EndpointRepresentationError(message=f"conserved bond {bond.atom_ids!r} exceeds its endpoint length bound")
        soft = (max(0., low - tol), high + tol)
        hard = (max(0., reference - maximum), reference + maximum)
        lo, hi = max(soft[0], hard[0]), min(soft[1], hard[1])
        if lo >= hi:
            raise EndpointRepresentationError(
                message=(
                    f"conserved bond {bond.atom_ids!r} has an empty allowed interval "
                    f"after intersecting the tolerance envelope with max_bond_length_change_A"
                )
            )
        image = topology.model_image(bond)
        name = f"conserved_bond:{bond.atom_ids[0]}:{bond.atom_ids[1]}:{image}"
        if lo == hi:
            invariants.append(DistanceConstraint(*bond.atom_ids, tolerance=0., target=lo, image_shift=image, name=name))
        else:
            invariants.append(DistanceConstraint(*bond.atom_ids, tolerance=0., bounds=(lo, hi),
                                                 image_shift=image, name=name))
    return tuple(invariants)


def _bond_tolerance(value):
    tol = float(value)
    if not np.isfinite(tol) or tol < 0.:
        raise KinematicError("conserved_bond_tolerance_A must be finite and non-negative")
    return tol


def _bridge_torsion_change(view, target, mapping, graph, first, second) -> float:
    """Largest mapped endpoint torsion change over neighbors of a bridge."""
    changes = []
    for left in sorted(set(graph[first]) - {second}):
        for right in sorted(set(graph[second]) - {first}):
            atoms = (left, first, second, right)
            angles = []
            for positions in (view.positions_of(atoms), target.positions_of([mapping[atom] for atom in atoms])):
                axis = positions[2] - positions[1]
                length = np.linalg.norm(axis)
                if length == 0.:
                    break
                axis /= length
                before, after = positions[0]-positions[1], positions[3]-positions[2]
                before -= axis*(axis @ before)
                after -= axis*(axis @ after)
                if np.linalg.norm(before)*np.linalg.norm(after) == 0.:
                    break
                angles.append(float(np.arctan2(axis @ np.cross(before, after), before @ after)))
            if len(angles) == 2:
                delta = angles[1]-angles[0]
                changes.append(abs(float(np.arctan2(np.sin(delta), np.cos(delta)))))
    return max(changes, default=0.)


def _reaction_bridge_candidates(view, target, mapping, topology, policy):
    from .decomposition import _both_sides_nontrivial

    if policy.rotatable_policy != "single_bonds" or policy.max_rotatable_bonds is not None:
        return ()
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(view.atom_ids)
    graph.add_edges_from(bond.atom_ids for bond in topology.E_keep if not any(topology.model_image(bond)))
    bridges = {frozenset(edge) for edge in nx.bridges(graph)}
    protected = {frozenset(pair) for pair in (*policy.forbid_joints, *policy.exclude_atom_pairs, *policy.force_joints)}
    centers = {atom for bond in topology.E_rxn for atom in bond.atom_ids}
    if not centers:
        centers = {atom for bond in topology.E_order for atom in bond.atom_ids}
    distances = nx.multi_source_dijkstra_path_length(graph, centers) if centers else {}
    choices = []
    for bond in topology.E_order:
        first, second = bond.atom_ids
        identity = frozenset(bond.atom_ids)
        if (1. not in bond.endpoint_orders or any(topology.model_image(bond))
                or identity not in bridges or identity in protected
                or not _both_sides_nontrivial(graph, first, second)):
            continue
        nearby = min(distances.get(first, np.inf), distances.get(second, np.inf))
        rotation = _bridge_torsion_change(view, target, mapping, graph, first, second)
        choices.append((nearby, -rotation, first, second))
    return tuple((first, second) for _, _, first, second in sorted(choices))


def build_reactive_decomposition(view, target, mapping, topology, decomposition, flexibility, cell, search_budget):
    """Retry a refused reaction fit with bounded, declared bridge choices."""
    from .decomposition import DecompositionPolicy, build_decomposition

    policy = decomposition if decomposition is not None else DecompositionPolicy()

    def fit(specification):
        return build_decomposition(
            view, policy=specification, flexibility=flexibility, cell=cell,
            pair=target, pair_mapping=mapping,
        )

    def record(result, added, rejected):
        settings = {
            "max_retries": search_budget, "added_joints": [list(pair) for pair in added],
            "rejected_attempts": rejected,
        }
        return replace(result, provenance=dict(result.provenance) | {"reaction_joint_search": settings})

    try:
        result = fit(policy)
    except EndpointRepresentationError as initial_error:
        if not search_budget:
            raise
        candidates = _reaction_bridge_candidates(view, target, mapping, topology, policy)
        if not candidates:
            raise
        rejected = [{"added_joints": [], "reason": str(initial_error)}]
        # The complete set represents equivalent reactive fragments together.
        # Later trials prioritize nearby bridges with larger mapped rotations.
        trials = (candidates, candidates[:max(1, len(candidates)//2)], candidates[:1])
        for added in tuple(dict.fromkeys(trials))[:search_budget]:
            proposal = replace(policy, force_joints=(*policy.force_joints, *added))
            try:
                result = fit(proposal)
            except EndpointRepresentationError as error:
                rejected.append({"added_joints": [list(pair) for pair in added], "reason": str(error)})
                continue
            return record(result, added, rejected)
        raise EndpointRepresentationError(
            message=f"{initial_error}; {len(rejected)-1} reaction bridge retries refused: {rejected[-1]['reason']}"
        ) from initial_error
    return record(result, (), [])


__all__ = ["ConservedBond", "ConservedSkeleton"]
