"""Immutable kinematic models: bodies, joints, local modes and typed state.

A :class:`KinematicModel` is the geometry-only intermediate representation of
*how a structure is allowed to move*. It owns

* the reference structure view (stable atom ids, positions, cell, pbc),
* a disjoint and total partition of the atoms into bodies,
* a rooted forest of joints with parent-frame axes and pivots,
* declared local deformation modes (bounded shape modes or free local DOFs),
* an optional bounded cell-strain chart,
* the frozen coordinate layout of the product manifold.

Contract details live in ``docs/kinematics.md``. In particular: the chemical
graph stays authoritative, a kinematic edge is a parameterisation and not a
chemical-bond assertion, a kinematic core must not import
``molcrys_kit.operations``, and evaluation is single valued - templates never
depend on path progress.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

from .body_geometry import BodyGeometry
from .coordinates import (
    CellChart,
    CoordinateLayout,
    JointSlot,
    KinematicState,
    LocalModeSlot,
    RootSlot,
)
from .errors import KinematicModelError
from .tolerances import DEFAULT_TOLERANCES, KinematicTolerances

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .attachments import AttachmentFrame
    from .decomposition import DecompositionResult, StructureView
    from .inverse import FitResult
    from .conserved_skeleton import ConservedSkeleton


class EndpointPolicy(str, Enum):
    """Declared representability contract of a model's endpoints."""

    STRICT_RIGID = "strict_rigid"
    BOUNDED_FLEXIBILITY = "bounded_flexibility"
    BOUNDED_APPROXIMATION = "bounded_approximation"


def _path_is_approximate(model: Any, declared: bool = False) -> bool:
    """One approximation label for construction, validation and export."""
    policy = getattr(model, "endpoint_policy", None)
    return (
        bool(declared)
        or getattr(policy, "value", policy)
        == EndpointPolicy.BOUNDED_APPROXIMATION.value
    )


class JointKind(str, Enum):
    """Supported joint parameterisations."""

    TORSION = "torsion"
    REVOLUTE = "revolute"
    PRISMATIC = "prismatic"


@dataclass(frozen=True, eq=False)
class JointSpec:
    """One oriented joint between a parent and a child body.

    ``axis_parent`` and ``pivot_parent`` are expressed in the parent body
    frame, so they are invariant under root motion. ``chemical_anchor`` records
    the atom-id pair that motivated the joint (None for an override). Optional
    attachment frames are evaluated on the parent and child body geometries;
    either frame may be omitted to use a fixed reference-local frame.
    """

    joint_id: str
    kind: str
    parent_body_id: str
    child_body_id: str
    axis_parent: np.ndarray
    pivot_parent: np.ndarray
    period: float | None
    bounds: tuple[float, float] | None
    provenance: str = "decomposition"
    chemical_anchor: tuple[str, str] | None = None
    rationale: str = ""
    parent_attachment: "AttachmentFrame | None" = None
    child_attachment: "AttachmentFrame | None" = None

    def __post_init__(self) -> None:
        axis = np.array(self.axis_parent, dtype=float, copy=True)
        pivot = np.array(self.pivot_parent, dtype=float, copy=True)
        norm = float(np.linalg.norm(axis))
        if norm <= 0.0:
            raise KinematicModelError(f"joint {self.joint_id!r} has a zero axis")
        axis = axis / norm
        if pivot.shape != (3,):
            raise KinematicModelError(f"joint {self.joint_id!r} pivot must be (3,)")
        axis.setflags(write=False)
        pivot.setflags(write=False)
        object.__setattr__(self, "axis_parent", axis)
        object.__setattr__(self, "pivot_parent", pivot)
        if self.period is not None and self.period <= 0.0:
            raise KinematicModelError(
                f"joint {self.joint_id!r} period must be positive"
            )
        if self.bounds is not None and self.bounds[0] >= self.bounds[1]:
            raise KinematicModelError(f"joint {self.joint_id!r} has empty bounds")


@dataclass(frozen=True, eq=False)
class LocalModeSpec:
    """One declared local deformation block on a body.

    ``basis`` has shape ``(k, n_local, 3)``: body-local displacements for each
    of the ``k`` mode coordinates. ``kind="bounded_shape"`` marks a pair-derived
    shape mode (standard endpoint workflow); ``kind="free"`` marks an explicit
    caller-declared local degree of freedom. Both are geometry only.
    """

    mode_id: str
    body_id: str
    basis: np.ndarray
    kind: str = "bounded_shape"
    bounds: tuple[float, float] | None = None
    provenance: str = ""
    interpolation: Literal["linear", "smoothstep"] = "linear"

    def __post_init__(self) -> None:
        if self.interpolation not in {"linear", "smoothstep"}:
            raise KinematicModelError(f"unknown local mode interpolation {self.interpolation!r}")
        basis = np.array(self.basis, dtype=float, copy=True)
        if basis.ndim != 3 or basis.shape[2] != 3:
            raise KinematicModelError(
                f"mode {self.mode_id!r} basis must be (k, n_local, 3)"
            )
        if basis.shape[0] < 1:
            raise KinematicModelError(f"mode {self.mode_id!r} has no coordinates")
        if not np.isfinite(basis).all():
            raise KinematicModelError(f"mode {self.mode_id!r} basis must be finite")
        basis.setflags(write=False)
        object.__setattr__(self, "basis", basis)


@dataclass(frozen=True, eq=False)
class BodySpec:
    """One rigid or flexible body with a disjoint atom-id ownership set.

    ``local_positions`` is the body-local reference template
    ``x_i^ref - c_b^ref`` in Angstrom; the body frame is identity-oriented at
    the reference structure, so the same numbers also serve as the reference
    Cartesian offsets. An optional ``geometry`` is either an affine chart,
    which declares the same local-mode basis held in the coordinate layout and
    is never added to the positions a second time, or a nonlinear chart
    evaluated through its ``value``, ``jvp`` and ``vjp`` methods.
    """

    body_id: str
    atom_ids: tuple[str, ...]
    global_indices: tuple[int, ...]
    parent_id: str | None
    joint_id: str | None
    local_positions: np.ndarray
    is_root: bool
    provenance: str = "decomposition"
    geometry: "BodyGeometry | None" = None

    def __post_init__(self) -> None:
        template = np.array(self.local_positions, dtype=float, copy=True)
        if template.shape != (len(self.atom_ids), 3):
            raise KinematicModelError(
                f"body {self.body_id!r} template shape {template.shape} does not "
                f"match {len(self.atom_ids)} owned atoms"
            )
        template.setflags(write=False)
        object.__setattr__(self, "local_positions", template)

    @property
    def size(self) -> int:
        """Number of owned atoms."""
        return len(self.atom_ids)


def _validate_body_geometry(body: BodySpec, modes, tolerance: float) -> None:
    """Check the declared chart and its mode storage before FK dispatch."""
    geometry = body.geometry
    if not isinstance(geometry, BodyGeometry):
        raise KinematicModelError(
            f"body {body.body_id!r} geometry must declare affine, size, reference_positions "
            "and implement value, jvp, vjp and validate_positions"
        )
    if not isinstance(geometry.affine, (bool, np.bool_)):
        raise KinematicModelError(
            f"body {body.body_id!r} geometry affine must be boolean"
        )
    for name in ("value", "jvp", "vjp", "validate_positions"):
        if not callable(getattr(geometry, name)):
            raise KinematicModelError(
                f"body {body.body_id!r} geometry {name} is not callable"
            )
    size = geometry.size
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, Integral) or size < 0:
        raise KinematicModelError(
            f"body {body.body_id!r} geometry size must be a non-negative integer"
        )
    try:
        geometry.validate_positions(body.local_positions)
        reference = np.asarray(geometry.reference_positions, dtype=float)
    except KinematicModelError:
        raise
    except (TypeError, ValueError) as exc:
        raise KinematicModelError(
            f"body {body.body_id!r} geometry could not be validated"
        ) from exc
    if reference.shape != body.local_positions.shape or not np.allclose(
        reference,
        body.local_positions,
        atol=tolerance,
        rtol=0,
    ):
        raise KinematicModelError(
            f"body {body.body_id!r} geometry reference differs from its template"
        )
    body_modes = [mode for mode in modes if mode.body_id == body.body_id]
    if geometry.affine:
        actual = (
            np.concatenate([mode.basis for mode in body_modes])
            if body_modes
            else np.zeros((0, body.size, 3))
        )
        declared = np.asarray(getattr(geometry, "basis", None), dtype=float)
        if (
            size != len(actual)
            or actual.shape != declared.shape
            or not np.allclose(actual, declared, atol=tolerance, rtol=0)
        ):
            raise KinematicModelError(
                f"body {body.body_id!r} mode slots do not reproduce its geometry basis"
            )
        return
    if len(body_modes) != 1:
        raise KinematicModelError(
            f"body {body.body_id!r} nonlinear geometry requires exactly one local "
            f"mode, found {len(body_modes)}"
        )
    mode = body_modes[0]
    if int(mode.basis.shape[0]) != size:
        raise KinematicModelError(
            f"body {body.body_id!r} nonlinear geometry has {size} coordinates but "
            f"mode {mode.mode_id!r} has {int(mode.basis.shape[0])}"
        )
    try:
        origin = np.asarray(geometry.value(np.zeros(size, dtype=float)), dtype=float)
    except KinematicModelError:
        raise
    except (TypeError, ValueError) as exc:
        raise KinematicModelError(
            f"body {body.body_id!r} nonlinear geometry value at the origin failed"
        ) from exc
    if origin.shape != body.local_positions.shape or not np.allclose(
        origin,
        body.local_positions,
        atol=tolerance,
        rtol=0,
    ):
        raise KinematicModelError(
            f"body {body.body_id!r} nonlinear geometry value at the origin differs "
            f"from its template"
        )


@dataclass
class KinematicModel:
    """Immutable geometry-only representation of an articulated structure.

    Instances are created through :meth:`from_structure` or
    :meth:`from_structure_pair`; the dataclass fields are treated as read-only
    by every operation.
    """

    view: "StructureView"
    bodies: tuple[BodySpec, ...]
    joints: tuple[JointSpec, ...]
    modes: tuple[LocalModeSpec, ...]
    layout: CoordinateLayout
    endpoint_policy: EndpointPolicy = EndpointPolicy.STRICT_RIGID
    tolerances: KinematicTolerances = DEFAULT_TOLERANCES
    provenance: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    closure_edges: tuple[tuple[str, str], ...] = ()
    pair_targets: Mapping[str, np.ndarray] = field(default_factory=dict)
    pair_mapping: Mapping[str, str] = field(default_factory=dict)
    pair_lattices: Mapping[str, np.ndarray | None] = field(default_factory=dict)
    pair_pbc: Mapping[str, tuple[bool, bool, bool]] = field(default_factory=dict)
    invariants: tuple[Any, ...] = ()
    default_objectives: tuple[Any, ...] = ()
    reactive_topology: "ConservedSkeleton | None" = None
    _paired_endpoint_states: tuple[KinematicState, KinematicState] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.invariants = tuple(self.invariants)
        self.default_objectives = tuple(self.default_objectives)

    # -- construction -------------------------------------------------
    @classmethod
    def from_structure(
        cls,
        structure: Any,
        *,
        decomposition: Any = None,
        flexibility: Any = None,
        cell: Any = None,
        reference_state: KinematicState | None = None,
    ) -> "KinematicModel":
        """Build a model from one structure.

        ``decomposition`` is a
        :class:`~molcrys_kit.kinematics.decomposition.DecompositionPolicy`,
        ``flexibility`` an optional
        :class:`~molcrys_kit.kinematics.decomposition.FlexibilityPolicy` that
        declares bounded local modes, and ``cell`` an optional
        :class:`~molcrys_kit.kinematics.decomposition.CellPolicy`.
        """
        from .decomposition import build_decomposition, structure_view
        from .ring import RingPolicy, build_ring_model

        if isinstance(flexibility, RingPolicy):
            return build_ring_model(
                structure,
                flexibility,
                cell=cell,
                decomposition=decomposition,
                reference_state=reference_state,
            ).model

        view = structure_view(structure)
        result = build_decomposition(
            view,
            policy=decomposition,
            flexibility=flexibility,
            cell=cell,
        )
        policy = (
            EndpointPolicy.BOUNDED_FLEXIBILITY
            if result.modes
            else EndpointPolicy.STRICT_RIGID
        )
        model = cls.from_decomposition(
            view, result, endpoint_policy=policy, reference_state=reference_state
        )
        return model

    @classmethod
    def from_structure_pair(
        cls,
        initial: Any,
        final: Any,
        *,
        mapping: Mapping[str, str] | None = None,
        decomposition: Any = None,
        flexibility: Any = None,
        cell: Any = None,
        topology_mode: Literal["equal", "conserved_skeleton"] = "equal",
        endpoint_graphs: Sequence[Any] | None = None,
        endpoint_gauges: Sequence[Mapping[str, Sequence[int]] | None] | None = None,
        endpoint_basis_changes: Sequence[Sequence[Sequence[int]] | None] | None = None,
        conserved_bond_tolerance_A: float | None = None,
        reactive_stereocenters: Sequence[str] = (),
        reaction_joint_search_budget: int | None = None,
    ) -> "KinematicModel":
        """Build one common model from two mapped endpoints.

        With ``flexibility`` supplied (or defaulted to a bounded shape-mode
        policy) the model is a ``bounded_flexibility`` model; with
        ``flexibility="approximate"`` the pair is represented by the best rigid
        fit and the model is labelled ``bounded_approximation``.

        ``FlexibilityPolicy(mode="bounded_exact", ring_atoms=...)`` declares a
        flexible cyclic backbone and fits attached bodies in its moving frames,
        applying the displacement bound to their local residuals.

        Guarantee: ``pair_targets["initial"]`` and ``pair_targets["final"]`` are
        both in ``model.atom_ids`` order - each endpoint's mapped positions are
        permuted into the model's flat atom order with the resolved pairing, so
        a stored endpoint can be compared with forward kinematics directly. The
        pairing itself is stored in ``pair_mapping`` (the explicit ``mapping=``
        when supplied, otherwise the resolution the decomposition derived), and
        ``fit_state(target, mapping=None)`` reuses it for the paired target;
        fitting the original reference object uses the identity mapping.

        ``topology_mode="conserved_skeleton"`` takes an explicit mapping and
        two covalent periodic quotient graphs. Optional basis changes and
        node gauges relate the two declared endpoint representations to the
        same cell basis. Gauges move the atoms by integer images in the new
        basis. Use the resulting ``reactive_topology`` for edge identities
        and contact rules in the model gauge. This mode uses bounded-exact
        endpoint fitting. A refused local fit can retry a bounded number of
        partitions on retained bridges that change to or from single bonds.
        Set ``reaction_joint_search_budget=0`` to use the original partition.
        """
        from ..constants.config import KINEMATICS_REACTION_JOINT_RETRIES
        from .decomposition import (
            FlexibilityPolicy,
            StructureView,
            _resolve_pair_mapping,
            build_decomposition,
            structure_view,
        )

        if topology_mode not in {"equal", "conserved_skeleton"}:
            raise KinematicModelError(f"unknown topology_mode {topology_mode!r}")
        if topology_mode == "equal" and (
            any(option is not None for option in
                (endpoint_graphs, endpoint_gauges, endpoint_basis_changes,
                 conserved_bond_tolerance_A, reaction_joint_search_budget))
            or reactive_stereocenters
        ):
            raise KinematicModelError("the supplied topology options require conserved_skeleton mode")
        view = initial if isinstance(initial, StructureView) else structure_view(initial)
        target_view = final if isinstance(final, StructureView) else structure_view(final)
        reactive_topology = None
        if topology_mode == "conserved_skeleton":
            from .conserved_skeleton import prepare_conserved_pair

            if flexibility is None:
                flexibility = FlexibilityPolicy(mode="bounded_exact")
            if not isinstance(flexibility, FlexibilityPolicy) or flexibility.mode != "bounded_exact":
                raise KinematicModelError("conserved_skeleton requires bounded_exact flexibility")
            view, target_view, reactive_topology = prepare_conserved_pair(
                view, target_view, mapping, endpoint_graphs, gauges=endpoint_gauges,
                bases=endpoint_basis_changes, reactive_stereocenters=reactive_stereocenters,
            )
            if reaction_joint_search_budget is None:
                reaction_joint_search_budget = KINEMATICS_REACTION_JOINT_RETRIES
            if (isinstance(reaction_joint_search_budget, bool) or not isinstance(reaction_joint_search_budget, Integral)
                    or reaction_joint_search_budget < 0):
                raise KinematicModelError("reaction_joint_search_budget must be a non-negative integer")
        approximate = flexibility == "approximate"
        if flexibility is None and not approximate:
            flexibility = FlexibilityPolicy()
        if getattr(flexibility, "ring_atoms", ()):
            from ._exact_closure import exact_ring_decomposition

            result, ring_invariants = exact_ring_decomposition(
                view, target_view, mapping, flexibility, decomposition, cell
            )
        elif reactive_topology is not None:
            from .conserved_skeleton import build_reactive_decomposition

            ring_invariants = ()
            result = build_reactive_decomposition(
                view, target_view, mapping, reactive_topology, decomposition,
                flexibility, cell, reaction_joint_search_budget,
            )
        else:
            ring_invariants = ()
            result = build_decomposition(
                view,
                policy=decomposition,
                flexibility=None if approximate else flexibility,
                cell=cell,
                pair=target_view,
                pair_mapping=mapping,
            )
        if approximate:
            policy = EndpointPolicy.BOUNDED_APPROXIMATION
        elif result.modes:
            policy = EndpointPolicy.BOUNDED_FLEXIBILITY
        else:
            policy = EndpointPolicy.STRICT_RIGID
        if result.mapping:
            resolved_pair = dict(result.mapping)
        else:
            # The decomposition did not see the second endpoint (the approximate
            # path), so the pairing is resolved here with the same rules - and an
            # explicit caller mapping is validated instead of trusted.
            resolved_pair, _ = _resolve_pair_mapping(
                view, target_view, mapping, warnings=[]
            )
        missing = [atom_id for atom_id in view.atom_ids if atom_id not in resolved_pair]
        if missing:  # pragma: no cover - both resolvers cover every model atom
            raise KinematicModelError(
                f"the pair mapping does not cover atoms {missing[:3]}"
            )
        pair_targets = {
            "initial": view.positions.copy(),
            "final": np.asarray(
                [
                    target_view.positions[target_view.index(resolved_pair[atom_id])]
                    for atom_id in view.atom_ids
                ],
                dtype=float,
            ),
        }
        exact = getattr(flexibility, "mode", None) == "bounded_exact"
        invariants = ()
        if reactive_topology is not None:
            from .conserved_skeleton import conserved_invariants

            invariants = (*conserved_invariants(view, reactive_topology, flexibility,
                                               conserved_bond_tolerance_A), *ring_invariants)
        elif exact:
            from ._exact_closure import closure_invariants

            invariants = (*closure_invariants(view, pair_targets["final"], flexibility), *ring_invariants)
        model = cls.from_decomposition(
            view,
            result,
            endpoint_policy=policy,
            pair_targets=pair_targets,
            pair_mapping=resolved_pair,
            pair_lattices={"initial": view.lattice, "final": target_view.lattice},
            pair_pbc={"initial": view.pbc, "final": target_view.pbc},
            invariants=invariants,
        )
        model.reactive_topology = reactive_topology
        if exact:
            start_fit = model.fit(view)
            finish_fit = model.fit(target_view)
            start_fit.require_representable(other=finish_fit)
            finish_fit.require_representable(other=start_fit)
            if reactive_topology is not None:
                from .errors import EndpointRepresentationError

                for name, fit in zip(("initial", "final"), (start_fit, finish_fit), strict=True):
                    reconstructed = model.forward(fit.state)
                    residual = float(np.max(np.linalg.norm(reconstructed - pair_targets[name], axis=1)))
                    if residual > model.tolerances.fit_position_A:
                        raise EndpointRepresentationError(
                            message=f"{name} conserved skeleton fit changed its declared periodic image branch "
                                    f"(maximum Cartesian residual {residual:.6g} A)",
                        )
            model._paired_endpoint_states = (start_fit.state, finish_fit.state)
        return model

    @property
    def paired_endpoint_states(self) -> tuple[KinematicState, KinematicState] | None:
        """Previously verified start and end states of a bounded-exact pair."""
        return self._paired_endpoint_states

    @classmethod
    def from_decomposition(
        cls,
        view: "StructureView",
        result: "DecompositionResult",
        *,
        endpoint_policy: EndpointPolicy = EndpointPolicy.STRICT_RIGID,
        tolerances: KinematicTolerances | None = None,
        reference_state: KinematicState | None = None,
        pair_targets: Mapping[str, np.ndarray] | None = None,
        pair_mapping: Mapping[str, str] | None = None,
        pair_lattices: Mapping[str, np.ndarray | None] | None = None,
        pair_pbc: Mapping[str, tuple[bool, bool, bool]] | None = None,
        invariants: Sequence[Any] = (),
        default_objectives: Sequence[Any] = (),
    ) -> "KinematicModel":
        """Assemble and validate a model from a decomposition result.

        ``pair_mapping`` records the resolved model-to-target pairing of a pair
        build; it is stored on the model (and summarised in ``provenance``) so a
        later fit can reuse it instead of re-deriving one.
        """
        bodies = tuple(result.bodies)
        joints = tuple(result.joints)
        modes = tuple(result.modes)
        roots: list[RootSlot] = []
        for body in bodies:
            if body.is_root:
                roots.append(
                    RootSlot(body_id=body.body_id, periodic=bool(view.is_periodic))
                )
        joint_slots = [
            JointSlot(
                joint_id=joint.joint_id,
                kind=joint.kind,
                period=joint.period,
                bounds=joint.bounds,
            )
            for joint in joints
        ]
        mode_slots = [
            LocalModeSlot(
                body_id=mode.body_id,
                mode_id=mode.mode_id,
                size=int(mode.basis.shape[0]),
                bounded=mode.bounds is not None,
                bounds=mode.bounds,
            )
            for mode in modes
        ]
        cell_slot = None
        if result.cell_chart is not None:
            from .coordinates import CellSlot

            cell_slot = CellSlot(chart=result.cell_chart)
        layout = CoordinateLayout(
            roots=tuple(roots),
            joints=tuple(joint_slots),
            local_modes=tuple(mode_slots),
            cell=cell_slot,
        )
        provenance: dict[str, Any] = dict(result.provenance)
        stored_pair_mapping = (
            {}
            if not pair_mapping
            else {str(source): str(target) for source, target in pair_mapping.items()}
        )
        if stored_pair_mapping:
            provenance["pair_mapping_size"] = len(stored_pair_mapping)
            provenance["pair_mapping"] = dict(stored_pair_mapping)
        model = cls(
            view=view,
            bodies=bodies,
            joints=joints,
            modes=modes,
            layout=layout,
            endpoint_policy=endpoint_policy,
            tolerances=tolerances or DEFAULT_TOLERANCES,
            provenance=provenance,
            warnings=tuple(result.warnings),
            closure_edges=tuple(result.closure_edges),
            pair_targets={
                key: np.asarray(value, dtype=float)
                for key, value in (pair_targets or {}).items()
            },
            pair_mapping=stored_pair_mapping,
            pair_lattices={
                key: None if value is None else np.array(value, dtype=float, copy=True)
                for key, value in (pair_lattices or {}).items()
            },
            pair_pbc=dict(pair_pbc or {}),
            invariants=tuple(invariants),
            default_objectives=tuple(default_objectives),
        )
        model.validate()
        if reference_state is not None:
            if reference_state.values.shape[0] != layout.size:
                raise KinematicModelError(
                    "reference_state does not match the model layout"
                )
        return model

    # -- structure-level accessors ------------------------------------
    @property
    def atom_ids(self) -> tuple[str, ...]:
        """Stable atom ids in global index order."""
        return self.view.atom_ids

    @property
    def positions(self) -> np.ndarray:
        """Reference Cartesian positions, shaped ``(N, 3)``."""
        return self.view.positions

    @property
    def lattice(self) -> np.ndarray | None:
        """Reference lattice with rows = vectors, or ``None`` for a molecule."""
        return self.view.lattice

    @property
    def pbc(self) -> tuple[bool, bool, bool]:
        """Periodic boundary conditions of the reference structure."""
        return self.view.pbc

    @property
    def structure(self) -> Any:
        """The reference structure object this model was built from."""
        return self.view.structure

    @property
    def cell_chart(self) -> CellChart | None:
        """The strain chart when the model has a cell slot."""
        return self.layout.cell.chart if self.layout.cell is not None else None

    def body(self, body_id: str) -> BodySpec:
        """Return one body by id."""
        for body in self.bodies:
            if body.body_id == body_id:
                return body
        raise KeyError(f"unknown body {body_id!r}")

    def joint(self, joint_id: str) -> JointSpec:
        """Return one joint by id."""
        for joint in self.joints:
            if joint.joint_id == joint_id:
                return joint
        raise KeyError(f"unknown joint {joint_id!r}")

    def mode(self, mode_id: str) -> LocalModeSpec:
        """Return one local mode by id."""
        for mode in self.modes:
            if mode.mode_id == mode_id:
                return mode
        raise KeyError(f"unknown mode {mode_id!r}")

    def bodies_of_atom(self, atom_id: str) -> tuple[str, ...]:
        """Return the bodies owning an atom id (always zero or one entry)."""
        return tuple(body.body_id for body in self.bodies if atom_id in body.atom_ids)

    def model_of_atom(self, atom_id: str) -> str:
        """Return the unique owning body id of an atom."""
        owners = self.bodies_of_atom(atom_id)
        if len(owners) != 1:
            raise KinematicModelError(
                f"atom {atom_id!r} is owned by {len(owners)} bodies; ownership "
                "must be disjoint and total"
            )
        return owners[0]

    def global_index(self, atom_id: str) -> int:
        """Return the flat atom index of a stable atom id."""
        try:
            return self.view.index_of[atom_id]
        except KeyError:
            raise KeyError(f"unknown atom id {atom_id!r}") from None

    # -- validation ---------------------------------------------------
    def validate(self) -> None:
        """Validate ownership, forest structure, joints and mode shapes."""
        ids = self.atom_ids
        if len(set(ids)) != len(ids):
            raise KinematicModelError("duplicate atom ids in the reference view")
        if not ids:
            raise KinematicModelError("the reference view has no atoms")
        owned: dict[str, str] = {}
        for body in self.bodies:
            for atom_id in body.atom_ids:
                if atom_id in owned:
                    raise KinematicModelError(
                        f"atom {atom_id!r} is declared by bodies "
                        f"{owned[atom_id]!r} and {body.body_id!r}"
                    )
                owned[atom_id] = body.body_id
        missing = [atom_id for atom_id in ids if atom_id not in owned]
        if missing:
            raise KinematicModelError(
                f"{len(missing)} atoms are not owned by any body, e.g. {missing[:3]}"
            )
        body_ids = {body.body_id for body in self.bodies}
        for joint in self.joints:
            if joint.parent_body_id not in body_ids:
                raise KinematicModelError(
                    f"joint {joint.joint_id!r} references unknown parent "
                    f"{joint.parent_body_id!r}"
                )
            if joint.child_body_id not in body_ids:
                raise KinematicModelError(
                    f"joint {joint.joint_id!r} references unknown child "
                    f"{joint.child_body_id!r}"
                )
            if joint.parent_body_id == joint.child_body_id:
                raise KinematicModelError(
                    f"joint {joint.joint_id!r} connects a body to itself"
                )
            from .attachments import validate_attachment_pose

            for body_id, frame in (
                (joint.parent_body_id, joint.parent_attachment),
                (joint.child_body_id, joint.child_attachment),
            ):
                if frame is not None:
                    owner = self.body(body_id)
                    validate_attachment_pose(frame, owner, owner.local_positions)
        parent_of: dict[str, str] = {}
        for body in self.bodies:
            if body.is_root:
                continue
            if body.parent_id is None or body.joint_id is None:
                raise KinematicModelError(
                    f"non-root body {body.body_id!r} has no parent joint"
                )
            if body.body_id in parent_of:
                raise KinematicModelError(
                    f"body {body.body_id!r} is a child of more than one joint"
                )
            parent_of[body.body_id] = body.parent_id
        for body in self.bodies:
            seen = {body.body_id}
            cursor = body.body_id
            while cursor in parent_of:
                cursor = parent_of[cursor]
                if cursor in seen:
                    raise KinematicModelError(
                        f"joint graph contains a cycle through {cursor!r}"
                    )
                seen.add(cursor)
                if len(seen) > len(self.bodies) + 1:
                    raise KinematicModelError("joint graph is not a forest")
        if not any(body.is_root for body in self.bodies):
            raise KinematicModelError("the model has no root body")
        for mode in self.modes:
            body = self.body(mode.body_id)
            if mode.basis.shape[1] != body.size:
                raise KinematicModelError(
                    f"mode {mode.mode_id!r} expects {body.size} local atoms, "
                    f"got {mode.basis.shape[1]}"
                )
        from ..constants.config import KINEMATICS_RIGID_POSITION_TOL_A

        for body in self.bodies:
            if body.geometry is not None:
                _validate_body_geometry(
                    body, self.modes, KINEMATICS_RIGID_POSITION_TOL_A
                )
        if self.layout.size == 0:
            raise KinematicModelError("the model has no generalized coordinates")

    # -- state helpers ------------------------------------------------
    def state_from_array(self, values: Sequence[float] | np.ndarray) -> KinematicState:
        """Wrap a flat coordinate vector, validating its length."""
        array = np.asarray(values, dtype=float)
        if array.shape != (self.layout.size,):
            raise KinematicModelError(
                f"expected {self.layout.size} coordinates, got shape {array.shape}"
            )
        return KinematicState(array)

    def reference_state(self) -> KinematicState:
        """Return the state that reproduces the reference structure exactly."""
        values = np.zeros(self.layout.size, dtype=float)
        for body in self.bodies:
            if not body.is_root:
                continue
            block = self.layout.slice_for(f"root:{body.body_id}")
            values[block.start : block.start + 4] = np.array([1.0, 0.0, 0.0, 0.0])
            centroid = self.view.centroid_of(body.global_indices)
            if bool(self.view.is_periodic):
                assert self.view.lattice is not None
                fractional = centroid @ np.linalg.inv(self.view.lattice)
                values[block.start + 4 : block.start + 7] = fractional
            else:
                values[block.start + 4 : block.start + 7] = centroid
        return KinematicState(values)

    def forward(self, state: KinematicState) -> np.ndarray:
        """Evaluate Cartesian positions for a state (see :mod:`forward`)."""
        from .forward import evaluate_positions

        return evaluate_positions(self, state)

    def jvp(self, state: KinematicState, step: np.ndarray) -> np.ndarray:
        """Jacobian-vector product ``J . dq`` for a tangent step."""
        from .forward import jvp

        return jvp(self, state, step)

    def vjp(self, state: KinematicState, cartesian_gradient: np.ndarray) -> np.ndarray:
        """Transpose-Jacobian-vector product ``J^T . g``."""
        from .forward import vjp

        return vjp(self, state, cartesian_gradient)

    def jacobian(self, state: KinematicState) -> np.ndarray:
        """Materialise the Jacobian ``(N * 3, layout.size)``."""
        from .forward import materialize_jacobian

        return materialize_jacobian(self, state)

    def fit(
        self,
        target: Any,
        *,
        mapping: Mapping[str, str] | None = None,
        strict: bool = True,
        tolerance: float | None = None,
        constraints: Sequence[Any] = (),
        max_iterations: int = 200,
    ) -> "FitResult":
        """Fit generalized coordinates to a target structure or positions.

        Conserved-skeleton models are defined in the prepared working frame from
        :meth:`from_structure_pair`. Raw original endpoint structures are refused
        here; pass a working-frame ``StructureView`` or an explicit
        ``(atom_ids, positions)`` pair instead.
        """
        from .decomposition import StructureView
        from .errors import KinematicError
        from .inverse import fit_state

        if self.reactive_topology is not None:
            explicit_pair = (
                isinstance(target, (tuple, list))
                and len(target) == 2
                and not hasattr(target, "get_positions")
            )
            if not explicit_pair and not isinstance(target, StructureView):
                raise KinematicError(
                    "conserved_skeleton models fit only prepared working-frame endpoints; "
                    "use from_structure_pair / paired_endpoint_states or an explicit "
                    "(atom_ids, positions) pair in the working gauge"
                )

        return fit_state(
            self,
            target,
            mapping=mapping,
            strict=strict,
            tolerance=tolerance,
            constraints=constraints,
            max_iterations=max_iterations,
        )

    # -- reporting ----------------------------------------------------
    def describe(self) -> str:
        """Multi-line summary of the model, its bodies, joints and modes."""
        lines = [
            f"KinematicModel(policy={self.endpoint_policy.value}, "
            f"atoms={len(self.atom_ids)}, bodies={len(self.bodies)}, "
            f"joints={len(self.joints)}, modes={len(self.modes)}, "
            f"coordinates={self.layout.size})",
        ]
        for body in self.bodies:
            role = "root" if body.is_root else f"child of {body.parent_id}"
            lines.append(
                f"  body {body.body_id} ({role}) atoms={body.size} "
                f"template_max_radius={np.linalg.norm(body.local_positions, axis=1).max():.3f} A"
            )
        for joint in self.joints:
            anchor = (
                ""
                if joint.chemical_anchor is None
                else f" anchor={joint.chemical_anchor}"
            )
            lines.append(
                f"  joint {joint.joint_id} [{joint.kind}] "
                f"{joint.parent_body_id}->{joint.child_body_id} "
                f"provenance={joint.provenance}{anchor}"
            )
        for mode in self.modes:
            lines.append(
                f"  mode {mode.mode_id} on {mode.body_id} "
                f"kind={mode.kind} d={mode.basis.shape[0]} "
                f"bounds={mode.bounds} provenance={mode.provenance}"
            )
        if self.closure_edges:
            lines.append(f"  closure edges: {list(self.closure_edges)}")
        for warning in self.warnings:
            lines.append(f"  warning: {warning}")
        return "\n".join(lines)


__all__ = [
    "BodySpec",
    "EndpointPolicy",
    "JointKind",
    "JointSpec",
    "KinematicModel",
    "LocalModeSpec",
]
