"""Constrained models for explicitly classified non-monocyclic ring systems.

``build_ring_model`` remains the monocyclic entry point and still refuses
fused or bridged chords and multi-link attachments. This module accepts only
the topologies named below. The result is a geometric constraint model: bond
lengths, reference torsions, and declared stereochemical guards. It is not an
energy, a nudged elastic band, or a transition-state prediction, and
``stereochemistry_verified`` stays false.

Supported topologies, each ring at least three atoms, one molecular component:

* ``fused`` — exactly two rings whose atom-set intersection is exactly two
  atoms that are adjacent in both cycles and share that graph edge.
* ``spiro`` — exactly two rings whose intersection is exactly one atom, and
  that atom has four distinct ring neighbours (two from each cycle).
* ``bridged`` — either exactly two rings whose intersection is exactly two
  atoms that are not adjacent in either cycle, or three rings whose common
  intersection is exactly those two bridgeheads. A third ring on the two-ring
  pattern is accepted only when it is a cycle formed by one bridge path from
  each of the first two rings. Three rings are also accepted when they are the
  three pairings of three internally disjoint bridge paths (a norbornane-like
  system). Passing two rings that share a whole bridge is not this rule.
* ``polycycle`` — an alias. The system must be one of the three topologies
  above. The recorded kind is the classification, never the alias. A fused
  system is not relabelled as bridged.

Still refused: any other kind string, a ring shorter than three atoms, atoms in different
components, a missing cycle bond, an extra chord inside a declared ring, an
undeclared bond whose both ends lie in the ring-system union, a branch with
two or more links into the union, a periodic reference that fails the
contiguous nearest-image helper, a custom reference state, and a non-default
decomposition policy.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD,
    KINEMATICS_POSITION_TOL_A,
    STEREOCHEMISTRY_CONFIG,
)
from .constraints import ConstraintKind, DistanceConstraint
from .decomposition import (
    CellPolicy,
    DecompositionPolicy,
    DecompositionResult,
    _component_graph,
    _reject_non_finite,
    _typed_bond_lookup,
    _typed_is_single,
    structure_view,
)
from .errors import KinematicError, KinematicModelError, UnsupportedStructureError
from .ring import RingModel, RingPolicy, _angles, _ids, _marked_stereocenters


_CHEMICAL_SCOPE = (
    "geometric constraint model of a classified ring system; "
    "not an energy, NEB, or transition-state prediction"
)

_KINDS = frozenset({"fused", "spiro", "bridged", "polycycle"})

# Taken from the first ring policy. Every other ring must carry the same values.
_MATCHED_FIELDS = (
    "bond_policy",
    "angle_policy",
    "attachment_policy",
    "untyped_attachment_policy",
    "preserve_stereochemistry",
    "unsaturated_torsion_policy",
    "unsaturated_torsion_max_deviation_rad",
    "bond_tolerance_A",
)


@dataclass(frozen=True)
class RingSystemPolicy:
    """Declared rings and the topology the caller claims they form.

    Each :class:`RingPolicy` lists one ring in cyclic order. Chemical fields
    are read from the first policy; every later policy must match
    ``bond_policy``, ``angle_policy``, ``attachment_policy``,
    ``untyped_attachment_policy``, ``preserve_stereochemistry``,
    ``unsaturated_torsion_policy``, ``unsaturated_torsion_max_deviation_rad``,
    and ``bond_tolerance_A``. ``stereo_centers`` may differ and are unioned.
    ``bond_bounds_A``, ``bond_targets_A``, ``bond_weight``, and
    ``angle_weight`` are taken from the first policy only. For ``scheduled``
    and ``bounded`` bonds, ``bond_bounds_A`` has one interval per unique cycle
    edge in ring-then-cyclic order, not one interval per atom of the first
    ring. Geometry stays Cartesian.

    The returned :class:`RingModel` uses the first ring as
    ``atom_ids``, ``angles_rad``, and the Cremer–Pople observable. Later rings
    are recorded on the model provenance (``ring_atom_blocks``) and their
    cycle edges are still constrained. ``active_dofs`` follows the single
    Cartesian mode of the union body.
    """

    rings: tuple[RingPolicy, ...]
    kind: str

    def __post_init__(self) -> None:
        rings = tuple(self.rings)
        object.__setattr__(self, "rings", rings)
        if not rings:
            raise KinematicError("a ring system requires at least one ring policy")
        if any(not isinstance(ring, RingPolicy) for ring in rings):
            raise KinematicError("ring system rings must be RingPolicy values")
        if not isinstance(self.kind, str) or self.kind not in _KINDS:
            raise UnsupportedStructureError(
                f"ring system topology {self.kind!r} is not supported"
            )
        primary = rings[0]
        if primary.geometry != "cartesian":
            raise UnsupportedStructureError(
                "only the Cartesian ring geometry is implemented"
            )
        for other in rings[1:]:
            for field in _MATCHED_FIELDS:
                if getattr(other, field) != getattr(primary, field):
                    raise KinematicError(f"ring system policies disagree on {field}")


def _cycle_adjacent(ring: Sequence[int], left: int, right: int) -> bool:
    index = ring.index(left)
    count = len(ring)
    return ring[(index + 1) % count] == right or ring[(index - 1) % count] == right


def _cycle_neighbors(ring: Sequence[int], atom: int) -> tuple[int, int]:
    index = ring.index(atom)
    count = len(ring)
    return ring[(index - 1) % count], ring[(index + 1) % count]


def _two_paths(
    ring: Sequence[int], head: int, other: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The two inclusive arcs of ``ring`` from ``head`` to ``other``."""
    start = ring.index(head)
    rotated = tuple(ring[start:]) + tuple(ring[:start])
    stop = rotated.index(other)
    forward = rotated[: stop + 1]
    backward = (head,) + rotated[:stop:-1] + (other,)
    return forward, backward


def _path_key(path: Sequence[int]) -> tuple[int, ...]:
    interior = tuple(path[1:-1])
    return min(interior, interior[::-1])


def _shared_in_order(ring: Sequence[int], shared: set[int]) -> tuple[int, ...]:
    return tuple(atom for atom in ring if atom in shared)


def _classify_rings(
    rings: Sequence[Sequence[int]],
) -> tuple[str, tuple[int, ...]] | None:
    """Return the classified kind and bridgehead or shared atoms, if supported."""
    if len(rings) == 2:
        first, second = rings
        shared = set(first) & set(second)
        if len(shared) == 1:
            atom = next(iter(shared))
            left = _cycle_neighbors(first, atom)
            right = _cycle_neighbors(second, atom)
            neighbours = set(left) | set(right)
            if len(neighbours) != 4 or atom in neighbours:
                return None
            return "spiro", (atom,)
        if len(shared) == 2:
            ordered = _shared_in_order(first, shared)
            left, right = ordered
            adjacent = _cycle_adjacent(first, left, right) and _cycle_adjacent(
                second, left, right
            )
            if adjacent:
                return "fused", ordered
            separated = not _cycle_adjacent(first, left, right) and not _cycle_adjacent(
                second, left, right
            )
            if separated:
                return "bridged", ordered
        return None
    if len(rings) != 3:
        return None
    common = set(rings[0]) & set(rings[1]) & set(rings[2])
    if len(common) != 2:
        return None
    heads = _shared_in_order(rings[0], common)
    if any(_cycle_adjacent(ring, heads[0], heads[1]) for ring in rings):
        return None
    pairs: list[frozenset[tuple[int, ...]]] = []
    for ring in rings:
        paths = _two_paths(ring, heads[0], heads[1])
        if set(ring) != set(paths[0]) | set(paths[1]):
            return None
        pairs.append(frozenset((_path_key(paths[0]), _path_key(paths[1]))))
    if len(set(pairs)) != 3:
        return None
    interior_atoms = [
        atom for key in {key for pair in pairs for key in pair} for atom in key
    ]
    if len(interior_atoms) != len(set(interior_atoms)):
        return None
    counts: dict[tuple[int, ...], int] = {}
    for pair in pairs:
        for key in pair:
            counts[key] = counts.get(key, 0) + 1
    if len(counts) == 3 and all(value == 2 for value in counts.values()):
        return "bridged", heads
    # Two edge-disjoint cycles plus one cycle assembled from one path of each.
    for index, left in enumerate(pairs):
        for offset, right in enumerate(pairs[index + 1 :], start=index + 1):
            if not left.isdisjoint(right):
                continue
            if set(rings[index]) & set(rings[offset]) != set(heads):
                continue
            others = [
                pair
                for pair_index, pair in enumerate(pairs)
                if pair_index not in {index, offset}
            ]
            third = others[0]
            if (
                len(third & left) == 1
                and len(third & right) == 1
                and third <= left | right
            ):
                return "bridged", heads
    return None


def _checked_ring_topology(
    graph: Any,
    ring_local: Sequence[Sequence[int]],
    requested: str,
) -> tuple[str, tuple[int, ...], set[int]]:
    """Classify the declared cycles and check them against the induced bond graph."""
    for local in ring_local:
        edges = tuple(
            (local[index], local[(index + 1) % len(local)])
            for index in range(len(local))
        )
        if not all(graph.has_edge(*edge) for edge in edges):
            raise KinematicError(
                f"ring system topology {requested!r} requires ring atoms in bonded cyclic order"
            )
        if graph.subgraph(set(local)).number_of_edges() != len(local):
            raise UnsupportedStructureError(
                f"ring system topology {requested!r} has extra chords inside a declared ring"
            )
    classified_result = _classify_rings(ring_local)
    if classified_result is None:
        raise UnsupportedStructureError(
            f"ring system topology {requested!r} is outside the supported "
            "fused, spiro, and bridged scope"
        )
    classified, shared_local = classified_result
    if requested != "polycycle" and requested != classified:
        raise UnsupportedStructureError(
            f"ring system topology {requested!r} does not match classified topology {classified!r}"
        )
    union_local = {atom for ring in ring_local for atom in ring}
    declared_edges = {
        frozenset((ring[index], ring[(index + 1) % len(ring)]))
        for ring in ring_local
        for index in range(len(ring))
    }
    induced = {
        frozenset((int(left), int(right)))
        for left, right in graph.subgraph(union_local).edges()
    }
    if induced != declared_edges:
        raise UnsupportedStructureError(
            f"ring system topology {classified!r} has an undeclared bond in the ring-system union"
        )
    if classified == "spiro":
        pivot = shared_local[0]
        ring_neighbours = {
            neighbour
            for ring in ring_local
            for neighbour in _cycle_neighbors(ring, pivot)
        }
        graph_neighbours = {
            int(node) for node in graph.neighbors(pivot) if node in union_local
        }
        if graph_neighbours != ring_neighbours or len(ring_neighbours) != 4:
            raise UnsupportedStructureError(
                f"ring system topology {classified!r} requires four distinct ring neighbours at the shared atom"
            )
    if classified == "bridged":
        for head in shared_local:
            degree = sum(1 for node in graph.neighbors(head) if node in union_local)
            if degree < 3:
                raise UnsupportedStructureError(
                    f"ring system topology {classified!r} requires bridgehead atoms of degree at least 3"
                )
    if classified == "fused":
        if not graph.has_edge(shared_local[0], shared_local[1]):
            raise UnsupportedStructureError(
                f"ring system topology {classified!r} requires the shared atoms to be bonded"
            )
    return classified, shared_local, union_local


def _attachment_branches(
    graph: Any,
    union_local: set[int],
    classified: str,
) -> list[tuple[set[int], tuple[int, int] | None]]:
    """Find external components and their single attachment to the ring body."""
    import networkx as nx

    external = graph.subgraph(set(graph.nodes) - union_local)
    branches = []
    for nodes in nx.connected_components(external):
        links = [
            (ring, other)
            for ring in union_local
            for other in nodes
            if graph.has_edge(ring, other)
        ]
        if len(links) > 1:
            raise UnsupportedStructureError(
                f"ring system topology {classified!r} does not support a branch with multiple links into the union"
            )
        branches.append((set(nodes), links[0] if links else None))
    branches.sort(key=lambda item: min(item[0]))
    return branches


def _unique_edges(
    rings: Sequence[Sequence[str]],
) -> tuple[tuple[str, str], ...]:
    seen: set[frozenset[str]] = set()
    edges: list[tuple[str, str]] = []
    for ring in rings:
        count = len(ring)
        for index, source in enumerate(ring):
            target = ring[(index + 1) % count]
            key = frozenset((source, target))
            if key in seen:
                continue
            seen.add(key)
            edges.append((source, target))
    return tuple(edges)


def _typed_bonds(view: Any) -> dict[frozenset[str], Any]:
    """Typed entity bonds plus explicit graph E/Z declarations."""
    from types import SimpleNamespace

    from ._bond_stereo_reference import _graph_stereo_bonds

    typed = _typed_bond_lookup(view)
    unknown = {"", ".", "?", "NONE", "UNKNOWN", "UNSPECIFIED"}
    for declared in _graph_stereo_bonds(view):
        key = frozenset((declared.atom1_id, declared.atom2_id))
        existing = typed.get(key)
        if existing is None:
            typed[key] = declared
        elif (
            str(getattr(existing, "stereochemistry", "") or "").strip().upper()
            in unknown
        ):
            typed[key] = SimpleNamespace(
                atom1_id=existing.atom1_id,
                atom2_id=existing.atom2_id,
                stereochemistry=declared.stereochemistry,
                order=getattr(existing, "order", None),
                kind=getattr(existing, "kind", None),
                aromatic=getattr(existing, "aromatic", False),
            )
    return typed


def _atom_stereo_invariants(view: Any, centers: set[str], snapshot: Any) -> list[Any]:
    """Reference-relative tetrahedral guards, copied from the monocyclic builder."""
    from ._stereo_geometry import _NormalizedStereoVolume
    from .observable_constraints import ObservableConstraint

    invariants: list[Any] = []
    floor = float(STEREOCHEMISTRY_CONFIG["MIN_NORMALIZED_TETRAHEDRAL_VOLUME"])
    for center in sorted(centers):
        owner = view.component_of_atom(center)
        owner_graph = _component_graph(
            view, owner, require_finite=True, allow_image_shifts=True
        )
        neighbors = sorted(owner_graph.neighbors(owner.local_index(center)))
        if len(neighbors) not in (3, 4):
            raise UnsupportedStructureError(
                f"stereocenter {center!r} must have three or four explicit neighbors"
            )
        neighbor_ids = [owner.atom_ids[index] for index in neighbors]
        if len(neighbors) == 3:
            vertices = [(center, *neighbor_ids)]
        else:
            vertices = [
                (
                    neighbor_ids[i],
                    *(item for j, item in enumerate(neighbor_ids) if j != i),
                )
                for i in range(4)
            ]
        for index, atom_ids in enumerate(vertices):
            observable = _NormalizedStereoVolume(atom_ids)
            volume = float(np.asarray(observable.value(snapshot)).reshape(-1)[0])
            if abs(volume) < floor:
                raise KinematicError(
                    f"stereocenter {center!r} has a degenerate reference volume after normalization"
                )
            sign = float(np.sign(volume))
            name = f"stereo_{center}"
            if len(vertices) > 1:
                name += f"_anchor{index}"
            invariants.append(
                ObservableConstraint(
                    observable,
                    target=np.array([sign * floor]),
                    tolerance=0.0,
                    units=observable.units,
                    kind=ConstraintKind.INEQUALITY,
                    signs=np.array([sign]),
                    name=name,
                )
            )
    return invariants


def _bond_stereo_invariants(
    view: Any, typed_bonds: dict[frozenset[str], Any], snapshot: Any
) -> tuple[list[Any], list[tuple[str, str, str]]]:
    """Reference-relative double-bond guards, copied from the monocyclic builder."""
    from .observable_constraints import ObservableConstraint
    from .observables import DihedralAngle
    from .transformed_observable import CosineObservable

    invariants: list[Any] = []
    guarded: list[tuple[str, str, str]] = []
    unknown = {"", ".", "?", "NONE", "NAN", "UNKNOWN", "UNSPECIFIED"}
    floor = float(STEREOCHEMISTRY_CONFIG["MIN_DOUBLE_BOND_SIDE_COSINE"])
    for bond in typed_bonds.values():
        label = str(getattr(bond, "stereochemistry", None)).strip().upper()
        if label in unknown:
            continue
        if label not in {"E", "Z", "CIS", "TRANS"}:
            raise UnsupportedStructureError(
                f"bond stereochemistry encoding {label!r} is unsupported"
            )
        first, second = str(bond.atom1_id), str(bond.atom2_id)
        if first not in view.index_of or second not in view.index_of:
            raise KinematicError("typed stereochemical bond refers to an unknown atom")
        owner = view.component_of_atom(first)
        if view.component_of_atom(second).index != owner.index:
            raise UnsupportedStructureError(
                "stereochemical bond spans different components"
            )
        owner_graph = _component_graph(
            view, owner, require_finite=True, allow_image_shifts=True
        )
        left, right = owner.local_index(first), owner.local_index(second)
        left_neighbors = sorted(i for i in owner_graph.neighbors(left) if i != right)
        right_neighbors = sorted(i for i in owner_graph.neighbors(right) if i != left)
        guards = []
        for anchor in left_neighbors:
            for partner in right_neighbors:
                if anchor == partner:
                    raise UnsupportedStructureError(
                        f"bond stereochemistry on {first}-{second} has a shared explicit ligand"
                    )
                observable = CosineObservable(
                    DihedralAngle(
                        owner.atom_ids[anchor], first, second, owner.atom_ids[partner]
                    )
                )
                try:
                    value = float(observable.value(snapshot)[0])
                except KinematicError as exc:
                    raise UnsupportedStructureError(
                        f"bond stereochemistry on {first}-{second} has a degenerate explicit ligand pair"
                    ) from exc
                if abs(value) < floor:
                    raise UnsupportedStructureError(
                        f"bond stereochemistry on {first}-{second} has an ambiguous explicit ligand pair"
                    )
                sign = float(np.sign(value))
                guards.append(
                    ObservableConstraint(
                        observable,
                        target=np.array([sign * floor]),
                        tolerance=0.0,
                        units=("dimensionless",),
                        kind=ConstraintKind.INEQUALITY,
                        signs=np.array([sign]),
                        name=(
                            f"bond_stereo_{first}_{second}_ligand_"
                            f"{owner.atom_ids[anchor]}_{owner.atom_ids[partner]}"
                        ),
                    )
                )
        if not guards:
            raise UnsupportedStructureError(
                f"bond stereochemistry on {first}-{second} has no nondegenerate explicit neighbors"
            )
        invariants.extend(guards)
        guarded.append((first, second, label))
    return invariants, guarded


def _unsaturation_for_rings(
    view: Any,
    component: Any,
    graph: Any,
    ring_ids: Sequence[tuple[str, ...]],
    ring_local: Sequence[tuple[int, ...]],
    typed_bonds: dict[frozenset[str], Any],
    snapshot: Any,
    policy: RingPolicy,
) -> tuple[list[Any], list[dict], list[str]]:
    """Reuse the monocyclic unsaturation contract once per declared cycle edge."""
    from ._ring_unsaturation import _ring_unsaturation_contract

    seen: set[frozenset[str]] = set()
    records: list[dict] = []
    invariants: list[Any] = []
    disabled = False
    for ring_index, (ids, local) in enumerate(zip(ring_ids, ring_local)):
        built, found, warnings = _ring_unsaturation_contract(
            view,
            component,
            graph,
            ids,
            local,
            typed_bonds,
            snapshot,
            policy=policy.unsaturated_torsion_policy,
            max_deviation_rad=float(policy.unsaturated_torsion_max_deviation_rad),
        )
        if any("explicitly disabled" in warning for warning in warnings):
            disabled = True
        cursor = 0
        for record in found:
            names = [
                name
                for dihedral in record["dihedrals"]
                for name in dihedral["constraints"]
            ]
            block = list(built[cursor : cursor + len(names)])
            cursor += len(names)
            edge = frozenset(record["atoms"])
            if edge in seen:
                continue
            seen.add(edge)
            renamed = []
            for dihedral in record["dihedrals"]:
                updated = dict(dihedral)
                updated["constraints"] = tuple(
                    f"r{ring_index}_{name}" for name in dihedral["constraints"]
                )
                renamed.append(updated)
            stored = dict(record)
            stored["dihedrals"] = renamed
            records.append(stored)
            invariants.extend(
                replace(item, name=f"r{ring_index}_{item.name}") for item in block
            )
        if cursor != len(built):
            raise KinematicError(
                "ring unsaturation constraints did not match their coverage records"
            )
    warnings: list[str] = []
    unknown = [
        f"{record['atoms'][0]}-{record['atoms'][1]}"
        for record in records
        if record["action"] == "unknown"
    ]
    if unknown:
        warnings.append(
            "ring bond order is unknown for "
            + ", ".join(unknown)
            + "; no unsaturation torsion was inferred"
        )
    if disabled:
        warnings.append(
            "reference-torsion guards for declared non-single ring bonds were explicitly disabled"
        )
    return invariants, records, warnings


def _validate_reference(model: Any, view: Any) -> None:
    from .constraints import constraint_residuals

    state = model.reference_state()
    positions = np.asarray(model.forward(state), dtype=float)
    reference = np.asarray(view.positions, dtype=float)
    if positions.shape != reference.shape or not np.allclose(
        positions, reference, atol=KINEMATICS_POSITION_TOL_A, rtol=0.0
    ):
        raise KinematicModelError(
            "ring system reference forward positions do not match the input coordinates"
        )
    bonds = tuple(
        item for item in model.invariants if isinstance(item, DistanceConstraint)
    )
    if any(report.violated() for report in constraint_residuals(model, state, bonds)):
        raise KinematicModelError(
            "ring system bond constraints are violated at the reference state"
        )


def build_ring_system_model(
    structure: Any,
    policy: RingSystemPolicy,
    *,
    cell: CellPolicy | None = None,
    decomposition: DecompositionPolicy | None = None,
    reference_state: Any = None,
) -> RingModel:
    """Build one supported fused, spiro, or bridged ring-system model.

    The flexible body is the union of the declared ring atoms. A branch
    outside that union is transported only when it meets the union in exactly
    one graph link; the attachment frame is the cyclic triad of the earliest
    ring that owns the pivot. Cremer–Pople coordinates, ``atom_ids``, and
    ``angles_rad`` on the returned :class:`RingModel` describe the first ring.
    ``active_dofs`` is the union body's Cartesian mode.
    """
    from ._bond_stereo_reference import _reference_bond_cip_checks
    from ._ring_unsaturation import _require_contiguous_periodic_reference
    from ._stereo_reference import _reference_atom_cip_checks
    from .attachments import ThreeAtomAttachmentFrame
    from .body_geometry import CartesianGeometry
    from .joint_constraints import FixedJointConstraint
    from .model import BodySpec, EndpointPolicy, JointSpec, KinematicModel
    from .observables import (
        AtomDistance,
        BondAngle,
        CremerPopleObservable,
        GeometrySnapshot,
    )
    from .tasks import ObservableTarget

    if not isinstance(policy, RingSystemPolicy):
        raise KinematicError("policy must be a RingSystemPolicy")
    if reference_state is not None:
        raise UnsupportedStructureError(
            "custom reference_state is not supported for ring models"
        )
    if decomposition is not None and decomposition != DecompositionPolicy():
        raise UnsupportedStructureError(
            "the ring builder does not yet apply non-default decomposition overrides"
        )
    requested = policy.kind
    primary = policy.rings[0]
    view = structure_view(structure)
    _reject_non_finite(view, DecompositionPolicy())
    ring_ids = tuple(_ids(view, ring.atom_ids) for ring in policy.rings)
    for ids in ring_ids:
        if len(ids) < 3:
            raise UnsupportedStructureError(
                f"ring system topology {requested!r} needs cycles of at least three atoms"
            )
    component = view.component_of_atom(ring_ids[0][0])
    if any(
        view.component_of_atom(atom_id).index != component.index
        for ids in ring_ids
        for atom_id in ids
    ):
        raise KinematicError(
            f"ring system topology {requested!r} requires ring atoms in one molecular component"
        )
    graph = _component_graph(
        view, component, require_finite=True, allow_image_shifts=True
    )
    _require_contiguous_periodic_reference(view, component, graph)
    ring_local = tuple(
        tuple(component.local_index(atom_id) for atom_id in ids) for ids in ring_ids
    )
    classified, shared_local, union_local = _checked_ring_topology(
        graph, ring_local, requested
    )
    branches = _attachment_branches(graph, union_local, classified)

    union_ids: list[str] = []
    seen_ids: set[str] = set()
    for ids in ring_ids:
        for atom_id in ids:
            if atom_id in seen_ids:
                continue
            seen_ids.add(atom_id)
            union_ids.append(atom_id)
    union_ids_t = tuple(union_ids)
    indices = tuple(view.index_of[atom_id] for atom_id in union_ids_t)
    positions = np.asarray(view.positions[list(indices)], dtype=float)
    centroid = positions.mean(axis=0)
    local_positions = positions - centroid
    geometry = CartesianGeometry(local_positions)
    id_by_local = {
        local: component.atom_ids[local] for ring in ring_local for local in ring
    }
    ring_body = BodySpec(
        body_id="ring000",
        atom_ids=union_ids_t,
        global_indices=indices,
        parent_id=None,
        joint_id=None,
        local_positions=local_positions,
        is_root=True,
        provenance="declared ring-system Cartesian shape",
        geometry=geometry,
    )
    bodies = [ring_body]
    joints = []
    fixed_joints: list[str] = []
    warnings: list[str] = []
    typed_bonds = _typed_bonds(view)
    for branch_index, (nodes, link) in enumerate(branches):
        local = sorted(nodes)
        atom_ids = tuple(component.atom_ids[index] for index in local)
        global_indices = tuple(component.global_indices[index] for index in local)
        coords = view.positions[list(global_indices)]
        child_center = coords.mean(axis=0)
        body_id = f"branch{branch_index:03d}"
        joint_id = f"ring_joint{branch_index:03d}" if link else None
        bodies.append(
            BodySpec(
                body_id=body_id,
                atom_ids=atom_ids,
                global_indices=global_indices,
                parent_id=ring_body.body_id if link else None,
                joint_id=joint_id,
                local_positions=coords - child_center,
                is_root=link is None,
                provenance="rigid branch attached to declared ring system"
                if link
                else "independent rigid component",
            )
        )
        if not link:
            continue
        ring_index, child_index = link
        pivot = component.atom_ids[ring_index]
        anchor = component.atom_ids[child_index]
        owner = next(ring for ring in ring_local if ring_index in ring)
        previous, following = _cycle_neighbors(owner, ring_index)
        pivot_xyz = view.positions[view.index_of[pivot]]
        anchor_xyz = view.positions[view.index_of[anchor]]
        joints.append(
            JointSpec(
                joint_id=joint_id,
                kind="torsion",
                parent_body_id=ring_body.body_id,
                child_body_id=body_id,
                axis_parent=anchor_xyz - pivot_xyz,
                pivot_parent=pivot_xyz - centroid,
                period=2.0 * np.pi,
                bounds=None,
                chemical_anchor=(pivot, anchor),
                parent_attachment=ThreeAtomAttachmentFrame(
                    (pivot, id_by_local[following], id_by_local[previous])
                ),
                provenance="ring attachment",
                rationale="transport the branch with the ring-system frame",
            )
        )
        bond_type = _typed_is_single(typed_bonds.get(frozenset((pivot, anchor))))
        if (
            bond_type is False
            or len(atom_ids) == 1
            or (bond_type is None and primary.untyped_attachment_policy == "fixed")
        ):
            fixed_joints.append(joint_id)
        if bond_type is None:
            warnings.append(
                f"ring attachment {pivot}-{anchor} has unknown bond order; "
                f"torsion is {'fixed' if joint_id in fixed_joints else 'allowed by policy'}"
            )
    for other in view.components:
        if other.index == component.index:
            continue
        coords = view.positions[list(other.global_indices)]
        bodies.append(
            BodySpec(
                body_id=f"component{other.index:03d}",
                atom_ids=other.atom_ids,
                global_indices=other.global_indices,
                parent_id=None,
                joint_id=None,
                local_positions=coords - coords.mean(axis=0),
                is_root=True,
                provenance="unmodified structure component",
            )
        )

    edges = _unique_edges(ring_ids)
    edge_lengths = np.asarray(
        [
            float(
                np.linalg.norm(
                    view.positions[view.index_of[source]]
                    - view.positions[view.index_of[target]]
                )
            )
            for source, target in edges
        ],
        dtype=float,
    )
    bounds = None if primary.bond_bounds_A is None else tuple(primary.bond_bounds_A)
    if bounds is not None and len(bounds) != len(edges):
        raise KinematicError(
            "bond_bounds_A must contain one interval per unique ring-system bond"
        )
    if bounds is not None:
        for index, interval in enumerate(bounds):
            if len(interval) != 2:
                raise KinematicError("each ring bond bound must have two values")
            lower, upper = map(float, interval)
            if not np.isfinite([lower, upper]).all() or lower <= 0 or lower >= upper:
                raise KinematicError(
                    "ring bond bounds must be finite, positive and ordered"
                )
            if not lower <= edge_lengths[index] <= upper:
                raise KinematicError(
                    "ring reference bond length lies outside its declared bounds"
                )
    invariants: list[Any] = []
    for index, (source, target) in enumerate(edges):
        kwargs = (
            {"target": float(edge_lengths[index])}
            if primary.bond_policy == "fixed"
            else {"bounds": tuple(bounds[index])}
        )
        invariants.append(
            DistanceConstraint(
                source,
                target,
                tolerance=primary.bond_tolerance_A,
                name=f"ring_bond_{index}",
                **kwargs,
            )
        )
    invariants.extend(
        FixedJointConstraint(
            joint_id,
            tolerance=KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD,
            name=f"fixed_{joint_id}",
        )
        for joint_id in fixed_joints
    )
    centers: set[str] = set()
    for ring_policy in policy.rings:
        centers.update(_ids(view, ring_policy.stereo_centers))
    if primary.preserve_stereochemistry:
        centers.update(_marked_stereocenters(view))
    if centers and not primary.preserve_stereochemistry:
        raise KinematicError(
            "declared stereo centers require preserve_stereochemistry=True"
        )
    snapshot = GeometrySnapshot(view.atom_ids, view.positions, view.lattice, view.pbc)
    if centers:
        invariants.extend(_atom_stereo_invariants(view, centers, snapshot))
    guarded_bonds: list[tuple[str, str, str]] = []
    if primary.preserve_stereochemistry:
        bond_invariants, guarded_bonds = _bond_stereo_invariants(
            view, typed_bonds, snapshot
        )
        invariants.extend(bond_invariants)
    unsaturated_invariants, unsaturated_records, unsaturated_warnings = (
        _unsaturation_for_rings(
            view,
            component,
            graph,
            ring_ids,
            ring_local,
            typed_bonds,
            snapshot,
            primary,
        )
    )
    invariants.extend(unsaturated_invariants)
    warnings.extend(unsaturated_warnings)
    reference_cip_checks = (
        _reference_atom_cip_checks(view) if primary.preserve_stereochemistry else {}
    )
    reference_bond_checks = _reference_bond_cip_checks(
        view, enabled=primary.preserve_stereochemistry
    )
    mode = geometry.as_mode(ring_body.body_id, "ring_shape")
    first_positions = np.asarray(
        view.positions[[view.index_of[atom_id] for atom_id in ring_ids[0]]],
        dtype=float,
    )
    angles = _angles(first_positions)
    default_objectives: list[Any] = []
    if primary.angle_policy == "compliant" and primary.angle_weight > 0.0:
        for ring_index, ids in enumerate(ring_ids):
            ring_points = np.asarray(
                view.positions[[view.index_of[atom_id] for atom_id in ids]],
                dtype=float,
            )
            ring_angles = _angles(ring_points)
            count = len(ids)
            default_objectives.extend(
                ObservableTarget(
                    BondAngle(ids[i - 1], ids[i], ids[(i + 1) % count]),
                    [ring_angles[i]],
                    mode="soft",
                    weight=primary.angle_weight,
                    name=f"ring_angle_{ring_index}_{i}",
                )
                for i in range(count)
            )
    if primary.bond_policy == "bounded":
        targets = (
            edge_lengths
            if primary.bond_targets_A is None
            else np.asarray(primary.bond_targets_A, dtype=float)
        )
        if (
            np.asarray(targets).shape != edge_lengths.shape
            or not np.isfinite(targets).all()
        ):
            raise KinematicError(
                "bond_targets_A must have one finite value per unique ring-system bond"
            )
        for index, target in enumerate(targets):
            if not bounds[index][0] <= target <= bounds[index][1]:
                raise KinematicError("bond target lies outside its declared bounds")
            default_objectives.append(
                ObservableTarget(
                    AtomDistance(edges[index][0], edges[index][1]),
                    [target],
                    mode="soft",
                    weight=primary.bond_weight,
                    name=f"ring_stretch_{index}",
                )
            )
    cell_chart = None
    if cell is not None and cell.enabled:
        if not view.is_periodic or view.lattice is None:
            raise KinematicError(
                "a variable-cell ring model requires a periodic lattice"
            )
        from .coordinates import CellChart

        cell_chart = CellChart(view.lattice, max_strain=cell.max_strain)
    shared_atoms = tuple(component.atom_ids[index] for index in shared_local)
    result = DecompositionResult(
        bodies=tuple(bodies),
        joints=tuple(joints),
        modes=(mode,),
        cell_chart=cell_chart,
        provenance={
            "ring_size": len(union_ids_t),
            "shape_dimension": 3 * len(union_ids_t) - 6,
            "bond_constraint_count": len(edges),
            "feasible_dimension": (
                3 * len(union_ids_t) - 6 - len(edges)
                if primary.bond_policy == "fixed"
                else None
            ),
            "feasible_dimension_assumption": (
                "independent fixed bond-length constraints"
                if primary.bond_policy == "fixed"
                else "bond lengths are not all fixed equality constraints"
            ),
            "ring_chart": "cartesian",
            "ring_atoms": union_ids_t,
            "ring_bond_edges": edges,
            "ring_system_kind": classified,
            "ring_system_requested_kind": requested,
            "ring_atom_blocks": ring_ids,
            "shared_atoms": shared_atoms,
            "ring_sizes": tuple(len(ids) for ids in ring_ids),
            "chemical_scope": _CHEMICAL_SCOPE,
            "ring_bond_policy": primary.bond_policy,
            "ring_unsaturated_torsion_policy": primary.unsaturated_torsion_policy,
            "ring_unsaturated_torsion_max_deviation_rad": float(
                primary.unsaturated_torsion_max_deviation_rad
            ),
            "ring_unsaturation_bonds": tuple(unsaturated_records),
            "ring_unsaturation_reference_assessment": "not_evaluated",
            "ring_periodic_reference_contract": (
                "contiguous_unique_nearest_image_required"
                if any(view.pbc)
                else "not_periodic"
            ),
            "ring_stereo_centers": tuple(sorted(centers)),
            "ring_bond_stereochemistry": tuple(guarded_bonds),
            "stereo_volume_normalization": "all_explicit_neighbor_anchors",
            "stereo_volume_min": STEREOCHEMISTRY_CONFIG[
                "MIN_NORMALIZED_TETRAHEDRAL_VOLUME"
            ],
            "stereo_bond_cosine_min": STEREOCHEMISTRY_CONFIG[
                "MIN_DOUBLE_BOND_SIDE_COSINE"
            ],
            "stereo_bond_ligands": "all_explicit_neighbor_pairs",
            "stereochemistry_verified": False,
            "reference_atom_cip_checks": reference_cip_checks,
            "reference_bond_cip_checks": reference_bond_checks,
            "fixed_joint_ids": tuple(fixed_joints),
        },
        warnings=tuple(warnings),
    )
    model = KinematicModel.from_decomposition(
        view,
        result,
        endpoint_policy=EndpointPolicy.BOUNDED_FLEXIBILITY,
        invariants=tuple(invariants),
        default_objectives=tuple(default_objectives),
        reference_state=reference_state,
    )
    _validate_reference(model, view)
    return RingModel(
        model,
        primary,
        ring_ids[0],
        ring_body.body_id,
        mode.mode_id,
        edge_lengths.copy(),
        angles,
        CremerPopleObservable(ring_ids[0]),
    )
