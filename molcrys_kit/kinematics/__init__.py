"""Geometry-only kinematic intermediate representation for structures.

The package answers *how a structure is allowed to move*: deterministic
decomposition into rigid and flexible bodies, oriented joints, forward
kinematics, tangent derivatives, endpoint fitting under declared policies,
constraints, direct manifold paths and an optional fixed-topology trajectory
optimiser.

Design contracts, conventions, tolerance classes and the supported/unsupported
scope are recorded in ``docs/kinematics.md``; each module docstring documents
its own part of the contract. Three rules are worth repeating here:

* the chemical graph is authoritative, a kinematic edge is a parameterisation;
* a kinematic core never imports ``molcrys_kit.operations``;
* ``import molcrys_kit`` stays lightweight - this package is not imported by
  the top-level package until a kinematic name is requested.

Typical use::

    from molcrys_kit.kinematics import KinematicModel, interpolate_states

    model = KinematicModel.from_structure_pair(initial, final, mapping=mapping)
    a = model.fit(initial, strict=True).require_representable()
    b = model.fit(final, strict=True).require_representable()
"""

from .coordinates import (
    ANGULAR_PERIOD,
    STRAIN_GENERATORS,
    BranchPolicy,
    CellChart,
    CellSlot,
    CoordinateLayout,
    JointSlot,
    KinematicState,
    LocalModeSlot,
    RootSlot,
    build_layout,
    clip_state,
    coerce_branch_policy,
    interpolate_rotation,
    interpolate_scalar,
    interpolate_states,
    lift_angle,
    replace_root_pose,
    root_rotation,
    root_slot,
    root_translation,
    wrap_angle,
)
from .constraints import (
    ConstraintKind,
    ConstraintResidual,
    DistanceConstraint,
    FixedAtomsConstraint,
    KinematicConstraint,
    RingClosureConstraint,
    SymmetryCouplingConstraint,
    constraint_jacobian,
    constraint_residuals,
    constraints_satisfied,
    evaluate_constraint,
    ring_closure_constraints,
)
from .decomposition import (
    CellPolicy,
    ComponentView,
    DecompositionPolicy,
    DecompositionResult,
    FlexibilityPolicy,
    StructureView,
    build_decomposition,
    structure_view,
)
from .errors import (
    ConstraintError,
    DecompositionError,
    EndpointRepresentationError,
    KinematicError,
    KinematicModelError,
    PathValidationError,
    UnsupportedStructureError,
)
from .forward import (
    JointFrame,
    apply_tangent,
    body_transforms,
    current_lattice,
    evaluate_positions,
    finite_difference_positions,
    joint_world_frame,
    jvp,
    local_mode_displacements,
    materialize_jacobian,
    tangent_slices,
    tangent_size,
    validate_state,
    vjp,
)
from .inverse import (
    FitResiduals,
    FitResult,
    FitStatus,
    fit_reference,
    fit_state,
    require_endpoints,
    resolve_atom_mapping,
)
from .model import (
    BodySpec,
    EndpointPolicy,
    JointKind,
    JointSpec,
    KinematicModel,
    LocalModeSpec,
)
from .optimize import (
    OptimizationResult,
    SolverBudget,
    SolverStatus,
    TrajectoryObjective,
    contact_energy,
    deformation_energy,
    interval_increments,
    objective_breakdown,
    optimize_kinematic_states,
)
from .contact_policy import ContactPolicy
from .conserved_skeleton import ConservedBond, ConservedSkeleton
from .tolerances import DEFAULT_TOLERANCES, KinematicTolerances
from .attachments import (
    AttachmentFrame,
    FixedAttachmentFrame,
    ThreeAtomAttachmentFrame,
    TwoAtomAttachmentFrame,
)
from .body_geometry import (
    BodyGeometry,
    CartesianGeometry,
    LinearModeGeometry,
    NonlinearGeometry,
    RigidGeometry,
)
from .composite_observable import CompositeObservable
from .continuation import (
    ContinuationError,
    ContinuationPath,
    ContinuationResult,
    plan_kinematic_continuation,
    resample_continuation,
)
from .observable_constraints import ObservableConstraint
from .observables import (
    AtomDistance,
    AtomPosition,
    BondAngle,
    CremerPopleObservable,
    DegenerateObservableError,
    DihedralAngle,
    GeometryObservable,
    GeometrySnapshot,
    GeometryTangent,
    ObservableError,
    SignedVolume,
)
from .ring import RingModel, RingPolicy, build_ring_model
from .ring_system import RingSystemPolicy, build_ring_system_model
from .cell_contact import image_distance_strain_jvp
from .search import (
    SearchBudget,
    SearchResult,
    bounded_branch_search,
    deterministic_interior_seeds,
)
from .trajectory_gradient import trajectory_objective_gradient
from .schedules import CompositeSchedule, ObservableSchedule
from .solver import IKProblem, IKResult, IKStatus, solve_kinematic_ik
from .tasks import ObservableTarget, TaskReport
from .joint_constraints import FixedJointConstraint
from .cell_constraints import (
    AcceptanceScope,
    CellConstraintSet,
    CellCurve,
    CellDeformationConstraint,
    CellKinematicConstraint,
    CellPathReport,
    CellProjection,
    CellStateReport,
    ChordChart,
    ComponentDiagnostic,
    EvidenceKind,
    PrincipalStrainBound,
    ProjectionStatus,
    ReferenceAxisShear,
    ReferenceCellPath,
    ReferencePathDeviation,
    SamplingSpec,
    ScopeVerdict,
    TotalLogStrainBound,
    VerdictStatus,
    VolumeRatioBound,
)
from .transformed_observable import CosineObservable

def __getattr__(name):
    if name in {"TemplateKinematics", "materialize_molecular_instances"}:
        from . import templates

        value = getattr(templates, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "TemplateKinematics",
    "materialize_molecular_instances",
    "AcceptanceScope",
    "CellConstraintSet",
    "CellCurve",
    "CellDeformationConstraint",
    "CellKinematicConstraint",
    "CellPathReport",
    "CellProjection",
    "CellStateReport",
    "ChordChart",
    "ComponentDiagnostic",
    "EvidenceKind",
    "PrincipalStrainBound",
    "ProjectionStatus",
    "ReferenceAxisShear",
    "ReferenceCellPath",
    "ReferencePathDeviation",
    "SamplingSpec",
    "ScopeVerdict",
    "TotalLogStrainBound",
    "VerdictStatus",
    "VolumeRatioBound",
    "ContactPolicy",
    "ConservedBond",
    "ConservedSkeleton",
    "AttachmentFrame",
    "AtomDistance",
    "AtomPosition",
    "BodyGeometry",
    "BondAngle",
    "CartesianGeometry",
    "CompositeObservable",
    "CompositeSchedule",
    "CosineObservable",
    "ContinuationError",
    "ContinuationPath",
    "ContinuationResult",
    "CremerPopleObservable",
    "DegenerateObservableError",
    "DihedralAngle",
    "FixedAttachmentFrame",
    "FixedJointConstraint",
    "GeometryObservable",
    "GeometrySnapshot",
    "GeometryTangent",
    "IKProblem",
    "IKResult",
    "IKStatus",
    "LinearModeGeometry",
    "NonlinearGeometry",
    "ObservableConstraint",
    "ObservableError",
    "ObservableSchedule",
    "ObservableTarget",
    "RigidGeometry",
    "RingModel",
    "RingPolicy",
    "RingSystemPolicy",
    "SignedVolume",
    "TaskReport",
    "ThreeAtomAttachmentFrame",
    "TwoAtomAttachmentFrame",
    "build_ring_model",
    "build_ring_system_model",
    "bounded_branch_search",
    "deterministic_interior_seeds",
    "image_distance_strain_jvp",
    "plan_kinematic_continuation",
    "resample_continuation",
    "solve_kinematic_ik",
    "ANGULAR_PERIOD",
    "STRAIN_GENERATORS",
    "BodySpec",
    "BranchPolicy",
    "CellChart",
    "CellPolicy",
    "CellSlot",
    "ComponentView",
    "ConstraintError",
    "ConstraintKind",
    "ConstraintResidual",
    "CoordinateLayout",
    "DEFAULT_TOLERANCES",
    "DecompositionError",
    "DecompositionPolicy",
    "DecompositionResult",
    "DistanceConstraint",
    "EndpointPolicy",
    "EndpointRepresentationError",
    "FitResiduals",
    "FitResult",
    "FitStatus",
    "FixedAtomsConstraint",
    "FlexibilityPolicy",
    "JointFrame",
    "JointKind",
    "JointSlot",
    "JointSpec",
    "KinematicConstraint",
    "KinematicError",
    "KinematicModel",
    "KinematicModelError",
    "KinematicState",
    "KinematicTolerances",
    "LocalModeSlot",
    "LocalModeSpec",
    "OptimizationResult",
    "PathValidationError",
    "RingClosureConstraint",
    "RootSlot",
    "SearchBudget",
    "SearchResult",
    "SolverBudget",
    "SolverStatus",
    "StructureView",
    "SymmetryCouplingConstraint",
    "TrajectoryObjective",
    "UnsupportedStructureError",
    "apply_tangent",
    "body_transforms",
    "build_decomposition",
    "build_layout",
    "clip_state",
    "coerce_branch_policy",
    "constraint_jacobian",
    "constraint_residuals",
    "constraints_satisfied",
    "contact_energy",
    "current_lattice",
    "deformation_energy",
    "evaluate_constraint",
    "evaluate_positions",
    "finite_difference_positions",
    "fit_reference",
    "fit_state",
    "interpolate_rotation",
    "interpolate_scalar",
    "interpolate_states",
    "interval_increments",
    "joint_world_frame",
    "jvp",
    "lift_angle",
    "local_mode_displacements",
    "materialize_jacobian",
    "objective_breakdown",
    "optimize_kinematic_states",
    "replace_root_pose",
    "require_endpoints",
    "resolve_atom_mapping",
    "ring_closure_constraints",
    "root_rotation",
    "root_slot",
    "root_translation",
    "structure_view",
    "tangent_slices",
    "tangent_size",
    "trajectory_objective_gradient",
    "validate_state",
    "vjp",
    "wrap_angle",
]
