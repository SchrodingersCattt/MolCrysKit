"""Compile supported monocyclic rings into general kinematic models.

This module constructs ordinary bodies, local modes, attachment frames and
constraints. It does not implement a separate ring-specific numerical solver.
A cycle of three or more atoms is a Cartesian body with distance constraints.
Three atoms and fixed bond lengths have no internal degree of freedom and use
a rigid chart. Larger cycles, and a triangle whose bond lengths are not all
fixed, keep the flexible Cartesian chart. Fused, spiro and bridged attachments
are refused here; classified systems use :mod:`ring_system`.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD,
    KINEMATICS_CONSTRAINT_POSITION_TOL_A,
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
from .errors import KinematicError, UnsupportedStructureError
from .forward import tangent_slices
from .model import BodySpec, EndpointPolicy, JointSpec, KinematicModel
from .joint_constraints import FixedJointConstraint
from .observable_constraints import ObservableConstraint


@dataclass(frozen=True)
class RingPolicy:
    """Declared model and bond contract for a single flexible cycle.

    ``atom_ids`` may contain stable model ids or zero-based flat indices in
    cyclic order. ``fixed`` retains every reference bond length. ``bounded``
    and ``scheduled`` require one explicit admissible interval per ring bond;
    scheduled exact targets are supplied by the continuation problem.
    ``stereo_centers`` augments any declared atom stereochemistry on input.
    Tetrahedral guards use scale-independent volumes and conservatively check
    all four anchors when four neighbours are explicit. Double-bond guards
    check every explicit ligand pair. They preserve the reference orientation;
    they do not assign or reassign CIP descriptors.

    Declared double, aromatic and delocalized ring bonds also keep each
    explicit neighboring torsion at its reference value by default. Set
    ``unsaturated_torsion_max_deviation_rad`` to a positive bound to permit
    a controlled deviation, or explicitly choose ``"free"`` to disable this
    guard. Unknown bond orders are reported, not inferred from geometry.
    """

    atom_ids: Sequence[str | int]
    geometry: str = "cartesian"
    bond_policy: str = "fixed"
    bond_bounds_A: Sequence[tuple[float, float]] | None = None
    angle_policy: str = "compliant"
    angle_weight: float = 1.0
    attachment_policy: str = "transport"
    untyped_attachment_policy: str = "fixed"
    preserve_stereochemistry: bool = True
    stereo_centers: Sequence[str | int] = ()
    bond_tolerance_A: float = KINEMATICS_CONSTRAINT_POSITION_TOL_A
    bond_weight: float = 1.0
    bond_targets_A: Sequence[float] | None = None
    unsaturated_torsion_policy: str = "reference"
    unsaturated_torsion_max_deviation_rad: float = 0.0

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
        if self.untyped_attachment_policy not in {"fixed", "allow"}:
            raise KinematicError("untyped_attachment_policy must be fixed or allow")
        if not isinstance(
            self.unsaturated_torsion_policy, str
        ) or self.unsaturated_torsion_policy not in {"reference", "free"}:
            raise KinematicError("unsaturated_torsion_policy must be reference or free")
        raw_deviation = self.unsaturated_torsion_max_deviation_rad
        if (
            isinstance(raw_deviation, (bool, np.bool_))
            or not isinstance(raw_deviation, Real)
            or not np.isfinite(raw_deviation)
            or not 0 <= raw_deviation < np.pi
        ):
            raise KinematicError(
                "unsaturated_torsion_max_deviation_rad must be finite and in [0, pi)"
            )
        object.__setattr__(
            self, "unsaturated_torsion_max_deviation_rad", float(raw_deviation)
        )
        if (
            self.unsaturated_torsion_policy == "free"
            and self.unsaturated_torsion_max_deviation_rad != 0.0
        ):
            raise KinematicError(
                "free unsaturated torsions cannot also declare a deviation bound"
            )
        if not np.isfinite(self.angle_weight) or self.angle_weight < 0:
            raise KinematicError("ring angle_weight must be finite and non-negative")
        if not np.isfinite(self.bond_weight) or self.bond_weight <= 0:
            raise KinematicError("ring bond_weight must be finite and positive")
        if not np.isfinite(self.bond_tolerance_A) or self.bond_tolerance_A <= 0:
            raise KinematicError("ring bond tolerance must be finite and positive")
        if self.bond_policy != "fixed" and self.bond_bounds_A is None:
            raise KinematicError(
                "scheduled and bounded bonds require explicit bond_bounds_A"
            )
        if self.bond_policy == "fixed" and self.bond_bounds_A is not None:
            raise KinematicError("fixed bonds do not accept bond_bounds_A")
        if self.bond_policy != "bounded" and self.bond_targets_A is not None:
            raise KinematicError(
                "bond_targets_A on RingPolicy applies only to bounded bonds"
            )


@dataclass(frozen=True, eq=False)
class RingModel:
    """A generic model plus the declared ring's observable and regularization data."""

    model: KinematicModel
    policy: RingPolicy
    atom_ids: tuple[str, ...]
    body_id: str
    mode_id: str | None
    bond_lengths_A: np.ndarray
    angles_rad: np.ndarray
    observable: Any

    def active_dofs(
        self, *, include_root: bool = False, include_joints: bool = False
    ) -> tuple[int, ...]:
        """Select the ring shape, optionally its root pose and substituent joints."""
        slices = tangent_slices(self.model)
        keys = [] if self.mode_id is None else [f"mode:{self.mode_id}"]
        if include_root:
            keys.append(f"root:{self.body_id}")
        if include_joints:
            fixed = set(self.model.provenance.get("fixed_joint_ids", ()))
            keys.extend(
                f"joint:{joint.joint_id}"
                for joint in self.model.joints
                if joint.joint_id not in fixed
            )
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
    entities = list(
        getattr(getattr(view.structure, "chemistry", None), "components", ()) or ()
    )
    for component in view.components:
        arrays = getattr(component.source, "arrays", {})
        for key in ("stereochemistry", "cip_code", "stereo"):
            if key in arrays:
                marked.extend(
                    atom_id
                    for atom_id, label in zip(component.atom_ids, arrays[key])
                    if str(label).strip().lower() not in unknown
                )
        entity = getattr(component.source, "chemical_entity", None)
        if entity is not None and not any(entity is existing for existing in entities):
            entities.append(entity)
    for entity in entities:
        for atom in getattr(entity, "atoms", ()) or ():
            label = getattr(atom, "stereochemistry", None)
            if str(label).strip().lower() in unknown:
                continue
            atom_id = str(getattr(atom, "atom_id", ""))
            if atom_id not in view.index_of:
                raise KinematicError(
                    f"typed stereocenter {atom_id!r} is not in the model"
                )
            marked.append(atom_id)
    return tuple(marked)


def build_ring_model(
    structure: Any,
    policy: RingPolicy,
    *,
    cell: CellPolicy | None = None,
    decomposition: DecompositionPolicy | None = None,
    reference_state: Any = None,
) -> RingModel:
    """Build one cycle of at least three atoms with transported rigid branches."""
    import networkx as nx

    from .attachments import ThreeAtomAttachmentFrame
    from .body_geometry import CartesianGeometry
    from ._stereo_geometry import _NormalizedStereoVolume
    from ._stereo_reference import _reference_atom_cip_checks
    from ._bond_stereo_reference import _graph_stereo_bonds, _reference_bond_cip_checks
    from ._ring_unsaturation import (
        _require_contiguous_periodic_reference,
        _ring_unsaturation_contract,
    )
    from .observables import (
        AtomDistance,
        BondAngle,
        CremerPopleObservable,
        DihedralAngle,
        GeometrySnapshot,
    )
    from .tasks import ObservableTarget
    from .transformed_observable import CosineObservable

    if not isinstance(policy, RingPolicy):
        raise KinematicError("policy must be a RingPolicy")
    if reference_state is not None:
        raise UnsupportedStructureError(
            "custom reference_state is not supported for ring models"
        )
    if decomposition is not None and decomposition != DecompositionPolicy():
        raise UnsupportedStructureError(
            "the ring builder does not yet apply non-default decomposition overrides"
        )
    view = structure_view(structure)
    _reject_non_finite(view, DecompositionPolicy())
    ring_ids = _ids(view, policy.atom_ids)
    if len(ring_ids) < 3:
        raise UnsupportedStructureError("a kinematic cycle needs at least three atoms")
    component = view.component_of_atom(ring_ids[0])
    if any(
        view.component_of_atom(atom_id).index != component.index for atom_id in ring_ids
    ):
        raise KinematicError("ring atoms must belong to one molecular component")
    graph = _component_graph(
        view, component, require_finite=True, allow_image_shifts=True
    )
    _require_contiguous_periodic_reference(view, component, graph)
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
    centered = positions - centroid
    # A triangle with every bond length fixed has d_feasible = 3*3-6-3 = 0.
    rigid_chart = len(ring_ids) == 3 and policy.bond_policy == "fixed"
    if rigid_chart:
        from .body_geometry import RigidGeometry

        geometry = RigidGeometry(centered)
        mode = None
    else:
        geometry = CartesianGeometry(centered)
        mode = geometry.as_mode("ring000", "ring_shape")
    ring_body = BodySpec(
        body_id="ring000",
        atom_ids=ring_ids,
        global_indices=indices,
        parent_id=None,
        joint_id=None,
        local_positions=centered,
        is_root=True,
        provenance=(
            "declared monocyclic rigid chart"
            if rigid_chart
            else "declared monocyclic Cartesian shape"
        ),
        geometry=geometry,
    )
    bodies = [ring_body]
    joints = []
    fixed_joints = []
    warnings = []
    typed_bonds = _typed_bond_lookup(view)
    reference_bond_checks = _reference_bond_cip_checks(
        view, enabled=policy.preserve_stereochemistry
    )
    # A caller-supplied graph can declare E/Z independently of an entity.
    # Preserve its geometric guard even if CIP cannot be established without
    # a complete chemical graph; inferred graphs never supply declarations.
    for declared in _graph_stereo_bonds(view):
        key = frozenset((declared.atom1_id, declared.atom2_id))
        existing = typed_bonds.get(key)
        if existing is None:
            typed_bonds[key] = declared
        elif str(getattr(existing, "stereochemistry", "") or "").strip().upper() in {
            "",
            ".",
            "?",
            "NONE",
            "UNKNOWN",
            "UNSPECIFIED",
        }:
            from types import SimpleNamespace

            typed_bonds[key] = SimpleNamespace(
                atom1_id=existing.atom1_id,
                atom2_id=existing.atom2_id,
                stereochemistry=declared.stereochemistry,
                order=getattr(existing, "order", None),
                kind=getattr(existing, "kind", None),
                aromatic=getattr(existing, "aromatic", False),
            )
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
            bond_type = _typed_is_single(typed_bonds.get(frozenset((pivot, anchor))))
            if (
                bond_type is False
                or len(atom_ids) == 1
                or (bond_type is None and policy.untyped_attachment_policy == "fixed")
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
    invariants.extend(
        FixedJointConstraint(
            joint_id,
            tolerance=KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD,
            name=f"fixed_{joint_id}",
        )
        for joint_id in fixed_joints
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
        if len(neighbors) == 3:
            vertices = [(center, *neighbor_ids)]
        else:
            # Any ligand can be the lowest-priority reference; without CIP
            # ranking, check all four possible normalizations conservatively.
            vertices = [
                (
                    neighbor_ids[i],
                    *(item for j, item in enumerate(neighbor_ids) if j != i),
                )
                for i in range(4)
            ]
        floor = float(STEREOCHEMISTRY_CONFIG["MIN_NORMALIZED_TETRAHEDRAL_VOLUME"])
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
    guarded_bonds = []
    if policy.preserve_stereochemistry:
        unknown = {"", ".", "?", "NONE", "NAN", "UNKNOWN", "UNSPECIFIED"}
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
                raise KinematicError(
                    "typed stereochemical bond refers to an unknown atom"
                )
            owner = view.component_of_atom(first)
            if view.component_of_atom(second).index != owner.index:
                raise UnsupportedStructureError(
                    "stereochemical bond spans different components"
                )
            owner_graph = _component_graph(
                view, owner, require_finite=True, allow_image_shifts=True
            )
            left, right = owner.local_index(first), owner.local_index(second)
            left_neighbors = sorted(
                i for i in owner_graph.neighbors(left) if i != right
            )
            right_neighbors = sorted(
                i for i in owner_graph.neighbors(right) if i != left
            )
            guards = []
            floor = float(STEREOCHEMISTRY_CONFIG["MIN_DOUBLE_BOND_SIDE_COSINE"])
            for a in left_neighbors:
                for d in right_neighbors:
                    if a == d:
                        raise UnsupportedStructureError(
                            f"bond stereochemistry on {first}-{second} has a shared explicit ligand"
                        )
                    observable = CosineObservable(
                        DihedralAngle(
                            owner.atom_ids[a], first, second, owner.atom_ids[d]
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
                                f"{owner.atom_ids[a]}_{owner.atom_ids[d]}"
                            ),
                        )
                    )
            if not guards:
                raise UnsupportedStructureError(
                    f"bond stereochemistry on {first}-{second} has no nondegenerate explicit neighbors"
                )
            invariants.extend(guards)
            guarded_bonds.append((first, second, label))
    unsaturated_invariants, unsaturated_records, unsaturated_warnings = (
        _ring_unsaturation_contract(
            view,
            component,
            graph,
            ring_ids,
            ring_local,
            typed_bonds,
            snapshot,
            policy=policy.unsaturated_torsion_policy,
            max_deviation_rad=float(policy.unsaturated_torsion_max_deviation_rad),
        )
    )
    invariants.extend(unsaturated_invariants)
    warnings.extend(unsaturated_warnings)
    reference_cip_checks = (
        _reference_atom_cip_checks(view) if policy.preserve_stereochemistry else {}
    )
    angles = _angles(positions)
    default_objectives: list[Any] = []
    if policy.angle_policy == "compliant" and policy.angle_weight > 0.0:
        default_objectives.extend(
            ObservableTarget(
                BondAngle(
                    ring_ids[i - 1], ring_ids[i], ring_ids[(i + 1) % len(ring_ids)]
                ),
                [angles[i]],
                mode="soft",
                weight=policy.angle_weight,
                name=f"ring_angle_{i}",
            )
            for i in range(len(ring_ids))
        )
    if policy.bond_policy == "bounded":
        targets = (
            lengths
            if policy.bond_targets_A is None
            else np.asarray(policy.bond_targets_A, dtype=float)
        )
        if np.asarray(targets).shape != lengths.shape or not np.isfinite(targets).all():
            raise KinematicError(
                "bond_targets_A must have one finite value per ring bond"
            )
        for index, target in enumerate(targets):
            if not bounds[index][0] <= target <= bounds[index][1]:
                raise KinematicError("bond target lies outside its declared bounds")
            default_objectives.append(
                ObservableTarget(
                    AtomDistance(
                        ring_ids[index], ring_ids[(index + 1) % len(ring_ids)]
                    ),
                    [target],
                    mode="soft",
                    weight=policy.bond_weight,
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
    result = DecompositionResult(
        bodies=tuple(bodies),
        joints=tuple(joints),
        modes=() if mode is None else (mode,),
        cell_chart=cell_chart,
        provenance={
            "ring_size": len(ring_ids),
            "shape_dimension": 3 * len(ring_ids) - 6,
            "bond_constraint_count": len(ring_ids),
            "feasible_dimension": (
                3 * len(ring_ids) - 6 - len(ring_ids)
                if policy.bond_policy == "fixed"
                else None
            ),
            "feasible_dimension_assumption": (
                "independent fixed bond-length constraints"
                if policy.bond_policy == "fixed"
                else "bond lengths are not all fixed equality constraints"
            ),
            "ring_chart": "rigid" if mode is None else "cartesian",
            "reference_angles_rad": tuple(float(value) for value in angles),
            "ring_atoms": ring_ids,
            "ring_bond_edges": tuple(
                (ring_ids[index], ring_ids[(index + 1) % len(ring_ids)])
                for index in range(len(ring_ids))
            ),
            "ring_bond_policy": policy.bond_policy,
            "ring_unsaturated_torsion_policy": policy.unsaturated_torsion_policy,
            "ring_unsaturated_torsion_max_deviation_rad": float(
                policy.unsaturated_torsion_max_deviation_rad
            ),
            "ring_unsaturation_bonds": unsaturated_records,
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
    return RingModel(
        model,
        policy,
        ring_ids,
        ring_body.body_id,
        None if mode is None else mode.mode_id,
        lengths.copy(),
        angles,
        CremerPopleObservable(ring_ids),
    )
