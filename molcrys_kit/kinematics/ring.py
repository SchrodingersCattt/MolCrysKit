"""Compile supported monocyclic rings into general kinematic models.

This module constructs ordinary bodies, local modes, attachment frames and
constraints. It does not implement a separate ring-specific numerical solver.
Only isolated 5--7 membered cycles are currently supported; additional fused,
spiro and bridged connections are refused before a model is built.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_CONSTRAINT_POSITION_TOL_A,
    KINEMATICS_POSITION_TOL_A,
)
from .constraints import ConstraintKind, DistanceConstraint
from .decomposition import (
    CellPolicy,
    DecompositionPolicy,
    DecompositionResult,
    _component_graph,
    _reject_non_finite,
    structure_view,
)
from .errors import KinematicError, UnsupportedStructureError
from .forward import tangent_slices
from .model import BodySpec, EndpointPolicy, JointSpec, KinematicModel
from .observable_constraints import ObservableConstraint


@dataclass(frozen=True)
class RingPolicy:
    """Declared model and bond contract for a single flexible cycle.

    ``atom_ids`` may contain stable model ids or zero-based flat indices in
    cyclic order. ``fixed`` retains every reference bond length. ``bounded``
    and ``scheduled`` require one explicit admissible interval per ring bond;
    scheduled exact targets are supplied by the continuation problem.
    ``stereo_centers`` augments any declared atom stereochemistry on input.
    """

    atom_ids: Sequence[str | int]
    geometry: str = "cartesian"
    bond_policy: str = "fixed"
    bond_bounds_A: Sequence[tuple[float, float]] | None = None
    angle_policy: str = "compliant"
    angle_weight: float = 1.0
    attachment_policy: str = "transport"
    preserve_stereochemistry: bool = True
    stereo_centers: Sequence[str | int] = ()
    bond_tolerance_A: float = KINEMATICS_CONSTRAINT_POSITION_TOL_A

    def __post_init__(self) -> None:
        object.__setattr__(self, "atom_ids", tuple(self.atom_ids))
        object.__setattr__(self, "stereo_centers", tuple(self.stereo_centers))
        if self.geometry != "cartesian":
            raise UnsupportedStructureError(
                "only the Cartesian ring geometry is implemented"
            )
        if self.bond_policy not in {"fixed", "scheduled", "bounded"}:
            raise KinematicError("ring bond_policy must be fixed, scheduled or bounded")
        if self.angle_policy not in {"compliant", "free"}:
            raise KinematicError("ring angle_policy must be compliant or free")
        if self.attachment_policy != "transport":
            raise UnsupportedStructureError(
                "only transported substituent attachments are implemented"
            )
        if not np.isfinite(self.angle_weight) or self.angle_weight < 0:
            raise KinematicError("ring angle_weight must be finite and non-negative")
        if not np.isfinite(self.bond_tolerance_A) or self.bond_tolerance_A <= 0:
            raise KinematicError("ring bond tolerance must be finite and positive")
        if self.bond_policy != "fixed" and self.bond_bounds_A is None:
            raise KinematicError(
                "scheduled and bounded bonds require explicit bond_bounds_A"
            )


@dataclass(frozen=True, eq=False)
class RingModel:
    """A generic model plus the declared ring's observable and regularization data."""

    model: KinematicModel
    policy: RingPolicy
    atom_ids: tuple[str, ...]
    body_id: str
    mode_id: str
    bond_lengths_A: np.ndarray
    angles_rad: np.ndarray
    observable: Any

    def active_dofs(
        self, *, include_root: bool = False, include_joints: bool = False
    ) -> tuple[int, ...]:
        """Select the ring shape, optionally its root pose and substituent joints."""
        slices = tangent_slices(self.model)
        keys = [f"mode:{self.mode_id}"]
        if include_root:
            keys.append(f"root:{self.body_id}")
        if include_joints:
            keys.extend(f"joint:{joint.joint_id}" for joint in self.model.joints)
        return tuple(
            index
            for key in keys
            for index in range(slices[key].start, slices[key].stop)
        )


def _ids(view: Any, atoms: Sequence[str | int]) -> tuple[str, ...]:
    result = []
    for atom in atoms:
        if isinstance(atom, (int, np.integer)) and not isinstance(
            atom, (bool, np.bool_)
        ):
            if int(atom) < 0 or int(atom) >= view.n_atoms:
                raise KinematicError(f"ring atom index {atom} is outside the structure")
            result.append(view.atom_ids[int(atom)])
        else:
            name = str(atom)
            if name not in view.index_of:
                raise KinematicError(f"ring atom id {name!r} is outside the structure")
            result.append(name)
    if len(set(result)) != len(result):
        raise KinematicError("ring atom ids must be unique")
    return tuple(result)


def _angles(points: np.ndarray) -> np.ndarray:
    values = []
    for index in range(len(points)):
        left = points[index - 1] - points[index]
        right = points[(index + 1) % len(points)] - points[index]
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= KINEMATICS_POSITION_TOL_A**2:
            raise KinematicError("ring contains a degenerate bond angle")
        values.append(
            float(np.arccos(np.clip(np.dot(left, right) / denominator, -1.0, 1.0)))
        )
    return np.asarray(values)


def _marked_stereocenters(view: Any) -> tuple[str, ...]:
    marked = []
    unknown = {"", ".", "?", "none", "nan", "unknown", "unspecified", "0"}
    for component in view.components:
        arrays = getattr(component.source, "arrays", {})
        labels = next(
            (
                arrays[key]
                for key in ("stereochemistry", "cip_code", "stereo")
                if key in arrays
            ),
            None,
        )
        if labels is not None:
            marked.extend(
                atom_id
                for atom_id, label in zip(component.atom_ids, labels)
                if str(label).strip().lower() not in unknown
            )
    return tuple(marked)


def build_ring_model(
    structure: Any,
    policy: RingPolicy,
    *,
    cell: CellPolicy | None = None,
    decomposition: DecompositionPolicy | None = None,
    reference_state: Any = None,
) -> RingModel:
    """Build one 5--7 membered ring model with transported rigid branches."""
    import networkx as nx

    from .attachments import ThreeAtomAttachmentFrame
    from .body_geometry import CartesianGeometry
    from .observables import CremerPopleObservable, GeometrySnapshot, SignedVolume

    if not isinstance(policy, RingPolicy):
        raise KinematicError("policy must be a RingPolicy")
    if decomposition is not None and decomposition != DecompositionPolicy():
        raise UnsupportedStructureError(
            "the ring builder does not yet apply non-default decomposition overrides"
        )
    view = structure_view(structure)
    _reject_non_finite(view, DecompositionPolicy())
    ring_ids = _ids(view, policy.atom_ids)
    if len(ring_ids) not in (5, 6, 7):
        raise UnsupportedStructureError(
            "the current ring builder supports 5--7 membered cycles"
        )
    component = view.component_of_atom(ring_ids[0])
    if any(
        view.component_of_atom(atom_id).index != component.index for atom_id in ring_ids
    ):
        raise KinematicError("ring atoms must belong to one molecular component")
    graph = _component_graph(
        view, component, require_finite=True, allow_image_shifts=True
    )
    ring_local = tuple(component.local_index(atom_id) for atom_id in ring_ids)
    ring_set = set(ring_local)
    edges = tuple(
        (ring_local[i], ring_local[(i + 1) % len(ring_local)])
        for i in range(len(ring_local))
    )
    if not all(graph.has_edge(*edge) for edge in edges):
        raise KinematicError("ring atoms must be listed in bonded cyclic order")
    if graph.subgraph(ring_set).number_of_edges() != len(ring_ids):
        raise UnsupportedStructureError("fused or bridged ring chords are unsupported")
    external = graph.subgraph(set(graph.nodes) - ring_set)
    branches = []
    for nodes in nx.connected_components(external):
        links = [
            (ring, other)
            for ring in ring_set
            for other in nodes
            if graph.has_edge(ring, other)
        ]
        if len(links) > 1:
            raise UnsupportedStructureError(
                "fused, spiro or bridged ring attachments are unsupported"
            )
        branches.append((set(nodes), links[0] if links else None))
    branches.sort(key=lambda item: min(item[0]))
    indices = tuple(view.index_of[atom_id] for atom_id in ring_ids)
    positions = np.asarray(view.positions[list(indices)], dtype=float)
    centroid = positions.mean(axis=0)
    geometry = CartesianGeometry(positions - centroid)
    ring_body = BodySpec(
        body_id="ring000",
        atom_ids=ring_ids,
        global_indices=indices,
        parent_id=None,
        joint_id=None,
        local_positions=positions - centroid,
        is_root=True,
        provenance="declared monocyclic Cartesian shape",
        geometry=geometry,
    )
    bodies = [ring_body]
    joints = []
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
                provenance="rigid branch attached to declared ring"
                if link
                else "independent rigid component",
            )
        )
        if link:
            ring_index, child_index = link
            pivot = component.atom_ids[ring_index]
            anchor = component.atom_ids[child_index]
            ring_position = ring_local.index(ring_index)
            next_id = ring_ids[(ring_position + 1) % len(ring_ids)]
            previous_id = ring_ids[(ring_position - 1) % len(ring_ids)]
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
                        (pivot, next_id, previous_id)
                    ),
                    provenance="ring attachment",
                    rationale="transport the branch with the ring frame",
                )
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
    lengths = np.linalg.norm(np.roll(positions, -1, axis=0) - positions, axis=1)
    bounds = None if policy.bond_bounds_A is None else tuple(policy.bond_bounds_A)
    if bounds is not None and len(bounds) != len(ring_ids):
        raise KinematicError("bond_bounds_A must contain one interval per ring bond")
    if bounds is not None:
        for index, interval in enumerate(bounds):
            if len(interval) != 2:
                raise KinematicError("each ring bond bound must have two values")
            lower, upper = map(float, interval)
            if not np.isfinite([lower, upper]).all() or lower <= 0 or lower >= upper:
                raise KinematicError(
                    "ring bond bounds must be finite, positive and ordered"
                )
            if not lower <= lengths[index] <= upper:
                raise KinematicError(
                    "ring reference bond length lies outside its declared bounds"
                )
    invariants: list[Any] = []
    for index, source in enumerate(ring_ids):
        target = ring_ids[(index + 1) % len(ring_ids)]
        kwargs = (
            {"target": float(lengths[index])}
            if policy.bond_policy == "fixed"
            else {"bounds": tuple(bounds[index])}
        )
        invariants.append(
            DistanceConstraint(
                source,
                target,
                tolerance=policy.bond_tolerance_A,
                name=f"ring_bond_{index}",
                **kwargs,
            )
        )
    centers = set(_ids(view, policy.stereo_centers))
    if policy.preserve_stereochemistry:
        centers.update(_marked_stereocenters(view))
    if centers and not policy.preserve_stereochemistry:
        raise KinematicError(
            "declared stereo centers require preserve_stereochemistry=True"
        )
    snapshot = GeometrySnapshot(view.atom_ids, view.positions, view.lattice, view.pbc)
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
        vertices = [center, *neighbor_ids] if len(neighbors) == 3 else neighbor_ids
        observable = SignedVolume(*vertices)
        volume = float(np.asarray(observable.value(snapshot)).reshape(-1)[0])
        floor = KINEMATICS_POSITION_TOL_A**3
        if abs(volume) <= floor:
            raise KinematicError(
                f"stereocenter {center!r} has a degenerate reference volume"
            )
        sign = float(np.sign(volume))
        invariants.append(
            ObservableConstraint(
                observable,
                target=np.array([sign * floor]),
                tolerance=0.0,
                units=("A^3",),
                kind=ConstraintKind.INEQUALITY,
                signs=np.array([sign]),
                name=f"stereo_{center}",
            )
        )
    mode = geometry.as_mode(ring_body.body_id, "ring_shape")
    cell_chart = None
    if cell is not None and cell.enabled:
        if not view.is_periodic or view.lattice is None:
            raise KinematicError(
                "a variable-cell ring model requires a periodic lattice"
            )
        from .coordinates import CellChart

        cell_chart = CellChart(view.lattice, max_strain=cell.max_strain)
    result = DecompositionResult(
        bodies=tuple(bodies),
        joints=tuple(joints),
        modes=(mode,),
        cell_chart=cell_chart,
        provenance={
            "ring_atoms": ring_ids,
            "ring_bond_policy": policy.bond_policy,
            "ring_stereo_centers": tuple(sorted(centers)),
        },
    )
    model = KinematicModel.from_decomposition(
        view,
        result,
        endpoint_policy=EndpointPolicy.BOUNDED_FLEXIBILITY,
        invariants=tuple(invariants),
        reference_state=reference_state,
    )
    return RingModel(
        model,
        policy,
        ring_ids,
        ring_body.body_id,
        mode.mode_id,
        lengths.copy(),
        _angles(positions),
        CremerPopleObservable(ring_ids),
    )
