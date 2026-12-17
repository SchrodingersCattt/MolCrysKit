# Kinematics: conventions and contracts (M0)

This page records the frozen contracts behind `molcrys_kit.kinematics`, the
geometry-only kinematic layer for molecular and molecular-crystal structures.
It is the reference for every later milestone; behaviour that is not stated
here is an implementation detail of a module docstring.

The layer answers one question: *how is this structure allowed to move?* It
does not add forces, energies, reaction discovery or a replacement for the
Cartesian structure model.

Related documents: [Architecture](architecture.md), [API index](api.md),
[Crystal interpolation workflows](tutorials.md).

## Path output sampling

Generate or optimize a path once, then export it at different resolutions.

```python
from molcrys_kit.operations import (
    UniformIndexSampling,
    UniformProgressSampling,
    interpolate_crystal,
    interpolate_kinematic,
    sample_path_frames,
)

path = interpolate_kinematic(model, start, end, n_images=1000)
images = path.to_ase_images(sampling=UniformIndexSampling(10))
progress_images = path.to_ase_images(sampling=UniformProgressSampling(10))
discrete_frames = interpolate_crystal(start_crystal, end_crystal, n_images=1000)
selected = sample_path_frames(discrete_frames, sampling=UniformIndexSampling(10))
```

The same sampling options apply to `to_crystal_frames()`, `path_to_ase_images()`,
and `crystal_frames_from_path()`. Without a strategy, exports keep their usual
node selection. `nodes="output"` keeps requested, waypoint, and resampled nodes.
`nodes="stored"` also includes internal correction nodes.

- `UniformIndexSampling` selects from the eligible list for either node policy.
  For `N` eligible frames and `M` output frames, it rounds `i*(N-1)/(M-1)`
  to the nearest index, with ties rounded up. Counts must satisfy `2 <= M <= N`.
  The indices are unique and ordered and include the first and last eligible
  frames. A discrete sequence generated with endpoint exclusion keeps that
  exclusion. `sample_path_frames()` returns the original frame objects in a
  new list. Pass pairs of frames and per-frame metadata to select both together.
- `UniformProgressSampling` evaluates evenly spaced values over the native
  progress interval, including its bounds. `ArcLengthSampling` spaces samples
  by the chosen geometric metric. Both require a native evaluator and
  `nodes="output"`. The discrete helper supports index sampling only.
  Continuation evaluates off-grid samples with its checked IK correction and
  propagates typed correction failures.

Explicit sampling can omit waypoints. Pass `require_waypoints=True` to a native
export to reject a schedule that omits any stored waypoint. This check keeps the
requested count and spacing rule. Default, unsampled exports retain waypoints.

Sampled native frames carry `path_sampling` in ASE `info` or crystal `metadata`.
It records the strategy, requested generation count, stored and eligible counts,
export count, zero-based export ordinal (`export_index`), native `progress`, and
`source_index` when the progress matches a stored node exactly. Off-grid samples
have `source_index=None`. The role comes from the matched stored node when one
exists. For compatibility, `kinematic_frame_index` retains its source-index
meaning for stored exports and its export-ordinal meaning for arc sampling.
Uniform-progress exports also use the export ordinal in that legacy field.
Arc configs record metric and refinement settings. A resolved schedule records
its available integration and chord diagnostics. Existing certificate fields
refer to the source path.

The generation grid, control or solve nodes, and validation samples serve
different purposes. For direct interpolation, more stored frames can sample the
same control curve. Validate the full path with `validate_kinematic_path()`.
Exporting leaves the control mesh, stored states and full-path diagnostics
intact. The sparse frames carry no new clearance certificate for the curve or
for downstream interpolation.

### Arc-length schedules

`path.arc_length_schedule(ArcLengthSampling(n_images=...))` integrates the
existing continuous curve on a refined mesh containing its control knots.
The result provides original progress values, estimated length, the change
on the last refinement, and the coefficient of variation of exported chord
lengths. `path.to_ase_images(sampling=...)` and
`path.to_crystal_frames(sampling=...)` evaluate those progress values and yield
exactly the requested count. Reuse the resolved `ArcLengthSchedule` when
exporting or inspecting the same curve to avoid repeating the integration.
For a curve with zero metric length the schedule
is uniform in progress. `ArcLengthMetric(cell_weight=...)` adds a weighted
relative lattice term to Cartesian motion. A caller may supply a metric taking
two `(positions, lattice)` tuples, where a missing lattice is `None`.
`chord_tolerance` optionally requests a bounded refinement of the arc schedule
using the same metric on the actual chords. It preserves the curve, interval
order and endpoint samples, and reports the achieved CV.

`chord_contact_budget` optionally tests chord contact distances and refines
the export progress values within the declared `chord_tolerance`. The
search uses exact pair/image distance minima along each Cartesian segment.
For a custom export gauge, `chord_geometry` maps each native state geometry
into that gauge before checking its chords. The callable must preserve atom
ordering and periodic image identity so the path's image-specific contact
policy stays valid: a whole-body orthogonal rotation (for example a
canonical cell orientation) is accepted, while wrapping, atom renumbering
and unimodular basis changes are rejected. The public API stays compact, but
internally the sampler distinguishes the native arc-length metric, the export
chord metric (the same callable measured on export geometry) and the export
contact geometry. The schedule reports how many chords were checked and their
residual contact loss when available via `chord_contact_status()` as one of
`not_checked`, `incomplete`, `violated` or `clear`. Each selected image
remains a state of the original curve with fixed endpoint samples.

Arc-sampled ASE images store the path's `kinematic_contact_policy` once, on
the last frame, and mark all frames with
`kinematic_contact_policy_scope="trajectory"`. ASE reads the last frame by
default. Stored-node exports keep a policy on each frame by default. Both
modes accept the explicit `contact_policy_storage="frame"` or
`contact_policy_storage="trajectory"` argument. Arc sampling also writes
chord-contact diagnostics on every exported frame
(`kinematic_chord_contact_status`, evaluations, chord CV and residual loss
when available). `strict=True` on `to_ase_images` /
`path_to_ase_images` / `to_crystal_frames` keeps refinement best-effort, then
refuses an `incomplete` or `violated` schedule at export. The MolCrysKit
`write_extxyz` batch writer uses the same final-frame storage for ordered
frames carrying the same declared path policy. It also accepts
`contact_policy_storage="frame"`. Append and single-frame writes preserve the
supplied metadata.

`FlexibilityPolicy(mode="bounded_exact")` keeps the same pair-derived local
frames and rejects any residual beyond `max_local_displacement_A`.
The pair undergoes strict fitting at construction. Bond-distance guards use
`max_bond_length_change_A` (default twice the displacement limit), and marked
stereocenters retain the reference handedness. Paths blend exact closure
amplitudes with a cubic smoothstep on each control interval, using the typed
mode interpolation setting. Sampling a direct two-state path or inserting
output samples preserves its control mesh, positions and progress derivatives.
Optimization takes the stored samples as movable control knots of a new curve.
`positions_derivative_at` differentiates both the blend and the moving frames.

For moving, unprotected frames, a candidate that exceeds the local bound
receives a coupled pose fit before refusal. This fits the allowed skeleton
against the unwrapped mapped atoms, including descendants of underdetermined
joint attachments, and recomputes each local residual in the resulting frame.
If necessary, a separate bounded-iteration step adjusts root poses and joint
angles to reduce the largest local residual. The fitted skeleton's positional
error and the selected local residual describe different quantities. A failed
search reports the candidate it achieved. Its result is not a global lower
bound for that endpoint. The endpoint is still independently reconstructed
and checked against the original tolerance and `max_local_displacement_A`.

A pair can declare one cyclic backbone with `ring_atoms` in cyclic order.
Its Cartesian ring chart absorbs the scaffold deformation, and each singly
attached branch fits in the moving frame of three ring atoms. The existing
local displacement bound applies to each branch residual. Ring and branch
bonds retain the declared bond-length change bound. This model supports a
single finite component with no fused, spiro or bridged attachment.
Ordinary pair decomposition does not infer a flexible cyclic scaffold.
Use `ring_atoms` when the endpoint change requires that chart.
`KinematicModel.paired_endpoint_states` exposes the two verified states for
bounded-exact models so path initialisers can reuse the fits.

For bounded-exact pairs without a declared ring, `joint_subset_budget` can
bound an optional search over topology-derived cuts for each component.
It tries the original partition, the explicitly forced cuts alone, then
intermediate subsets. Forced cuts and ring closure edges remain fixed. Each
proposal first receives a direct frame estimate. If none is feasible, the
same budgeted list is revisited with coupled pose fits. The accepted proposal
must satisfy the original local displacement bound and strict endpoint
fitting. The default budget of zero
keeps the original partitioning behavior.

`ContactPolicy.image_pair_thresholds` applies a threshold to one canonical
atom/image pair. A shift moves the first atom, so reversal negates the shift.
`optimize_kinematic_path(..., interval_contacts=IntervalContactOptions(...))`
adds the worst sampled off-node contacts to a penalty active set. Exact shell
enumeration uses the state lattice. The outer search rescans the intervals
incident on changed knots and subdivides near contact. A sampled result states
the resolution used. Static intervals or intervals bounded by a caller-supplied
conservative displacement bound can be certified continuously.
The contact certificate covers only the distance checks indicated in the
report. Node-level bond, stereochemistry and model-bound checks do not certify
these invariants between nodes. If a deadline precludes independent validation,
the result reports budget exhaustion without a clearance certificate.
The optimizer reports the independently rebuilt node objective and frozen
interval objective separately. An interval active-set run reports each
cycle's weights and objective history; the top-level history belongs to the
last solve, while iteration counts and wall time cover the whole call.
The phase timings distinguish pair-list rebuild, objective, constraint
Jacobian and final validation. The inclusive optimizer timing overlaps its
objective and Jacobian callbacks.
With `feasibility_only=True` the scanner drives a sparse, diagonally
preconditioned least-squares hinge step. Several pair gradients at the same
progress share one geometry evaluation. The hinge permits a trial to move
clear of a contact without attracting the pair back to the clearance target.
It checks model constraints at retracted knots and checks declared
`DistanceConstraint` bounds at the interval samples. A trial must preserve the
sampled bounds and decrease the contact loss. The report identifies sampled
distance violations and whether restoration stopped at a work limit or
could not find a feasible decreasing step. If the hinge finds no such step,
the solver can move toward the active distance targets with a bounded
least-squares step. Both proposals share the scan, cycle, and wall-clock
budgets and must pass the same backtracking checks. The report records the
accepted step models and the reasons trials were rejected. Its objective history records contact
loss relative to the requested clearance at samples that movable knots can
affect. Final contact status independently uses the declared physical distance
thresholds, including at frozen endpoints.
For feasibility restoration, `volume_ratio_bounds=(lower, upper)` places a
hard bound on volume relative to the model reference lattice. Fixed knots
must satisfy the bound. The solver separates the trace and traceless
components of the log strain, constrains the trace in both linear step
models, and retracts trials onto the intersection with the strain ball.
Log volume interpolates linearly on each curve interval, so extrema at knots
bound the entire kinematic curve. The report gives that curve's volume range.
Exported Cartesian chord cells also need their own volume check; section 7.2
states which acceptance scope each such verdict covers. The bound and its trace
retraction are the shared `VolumeRatioBound` of that section.
On the volume-constrained route, each previous contact witness is also a
lower bound on the next trial's full sampled contact loss. Restoration can
reject a trial through those witnesses before spending another periodic
shell enumeration. This shortcut applies to the fixed sampling schedule
without a caller-supplied displacement bound.
For feasibility restoration, `trial_probe_stride` optionally subsamples the
caller-specified probes during early corrections. The solver reserves the
budget for a complete full-probe scan. The final phase uses every declared
probe and the same distance rules. The two phases share the total evaluation,
cycle and wall-clock limits and report their losses separately.
`witness_skin_A` lets the feasibility step anticipate near contacts. Pairs
within that distance of the desired clearance enter the linear hinge with
their existing slack. The equality fallback keeps its targets on the
pairs that still need clearance. This option leaves the acceptance
thresholds and reported contact loss unchanged.
For a path whose stored knots will be exported, `chord_gauge="model"` or
`"canonical_lower"` also restores clearance on the chords between those
knots. The solver finds pair/image minima in the selected gauge and transfers
their gradients to the two incident kinematic states. Each fresh chord
enumeration counts towards the same evaluation budget. Final interval and
chord checks remain separate in the contact report.
`probe_progress` adds caller-selected sample points to each affected
interval and charges new samples to the same evaluation budget. Both intervals
that meet at a knot can reuse its screened geometry during a scan.
The interval report records the largest observed sample gap including gaps
to the bounding knots, `max_step`, and each unfinished or certified interval.
Every fresh contact enumeration uses the remaining shared evaluation budget.
The wall-clock budget is cooperative, with checks between interval samples,
pair-screening chunks and restoration steps. A completed bound certifies
the listed contact inequalities over that interval. Bond, stereo and other
geometric constraints require their own continuous bounds. A coincidence in
screened contacts is reported as model inadequacy with a witness because the
hinge cannot supply a separating direction there.

---


## Compiling a finite molecular template

`molcrys_kit.structures.MolecularTemplate` and `MolecularPose` use the same
constructors and orientation convention as `molcrys_kit.operations.forward`.
`TemplateKinematics.compile(template)` snapshots the input and builds a rigid
model from the declared connected bond graph. Pass a `DecompositionPolicy` or a
supported `RingPolicy` to compile internal motion. Template bond image offsets
must be zero and coordinates contiguous. An overlapping initial placement
never participates in bond perception.

`compiled.state_for_pose(pose, lattice)` maps the template anchor and proper
rotation to the model's Cartesian root charts. Reuse one compiled template for
multiple poses. `MolecularInstance` binds an instance ID and a template; its atom
IDs have the form `<instance_id>:a<local_index>`. A collection of
`(instance, compiled, state)` rows can be assembled by
`materialize_molecular_instances`. The lattice and periodic flags belong to the
assembled structure. Each instance retains its own unwrapped coordinates,
atom mapping, declared bond graph and chemical metadata.


Ordinary exclusions retain the severe-overlap floor during contact
optimization and chord screening. A buffered frozen list keeps excluded
pairs as they approach that floor. Final diagnostics report ordinary
contact violations and independent severe overlaps separately.


## Declared topology changes

Use `KinematicModel.from_structure_pair(..., topology_mode="conserved_skeleton")`
with a complete atom mapping and two declared covalent quotient graphs. A
`PeriodicGraphAdaptation` from `adapt_caller_graph` can supply bond orders in
its `edge_attributes`. The graph shift moves the second atom. Optional
`endpoint_basis_changes` and `endpoint_gauges` apply exact integer transforms
to the two input representations before comparison. Apply any needed
supercell replication to the structures and their graphs before calling the
pair builder.

The intersection of the two edge sets forms the rigid bodies and joints.
Unattached atoms, including transferable atoms, keep independent roots. Each
retained edge has a distance constraint at its declared image, including
edges that span periodic images. The allowed interval is the intersection of
the two measured lengths padded by `conserved_bond_tolerance_A` with the
hard `max_bond_length_change_A` window about the initial length. Bounded-exact
fitting verifies the declared Cartesian branch at both endpoints.
If the initial bounded-exact partition exceeds its local displacement bound,
the model can retry on retained nonterminal bridges that change to or from a
single bond. It tries the complete eligible set first, then smaller prefixes
ranked by covalent distance to the reaction and mapped endpoint torsion
change. Explicitly excluded or forbidden joints remain excluded. A custom
rotatable policy or a declared cap on rotatable bonds keeps the caller's
partition rules. The model records refused trials and the selected joints.
`reaction_joint_search_budget=0` selects only the original partition.

`model.reactive_topology` records `E_keep`, `E_break`, `E_form`, `E_order`,
the original orders and the model's integer image gauge. Explicit aromatic
labels are canonicalized. A caller can give equivalent resonance edges the
same `resonance_group` attribute. Unassigned orders are reported separately.
Only named covalent and reaction images are exempted from ordinary nonbond
thresholds by the default path contact policy. Use
`model.reactive_topology.contact_policy(base)` to apply caller thresholds in
the common input representation. This preserves other images of the same atom
pair. The hard-clash / severe-overlap floor is never exempted and remains
active in native interval restoration and exported chord screening as well as
in the independent validator. Marked stereocenters are the union of both
mapped endpoints minus `reactive_stereocenters`; a center whose coordination
neighbors change must be declared reactive. `model.fit` on a conserved
skeleton accepts only prepared working-frame targets (`StructureView` or an
explicit `(atom_ids, positions)` pair), not raw original endpoint structures.
Use `audit_observed_graph` to compare an independently perceived covalent
graph with the declared edges. It verifies the retained images and flags
undeclared edges. The caller controls and records the bond perception used
for that observed graph. Geometry validation also reports sampled distances
of the changing edges. A caller can add a `DistanceConstraint` with
`image_shift=model.reactive_topology.model_image(bond)` when a reaction
edge has a declared distance domain.

ASE trajectory exports carry `kinematic_reaction_topology` with the contact
policy. In trajectory mode both records reside on the last frame. The
`kinematic_fragment_index` array labels the model's conserved fragments.
Endpoint molecule grouping and frame-specific chemistry annotations are
dropped from the export template. Stable atom IDs remain available, and
`image_gauge` gives the integers to subtract from the output representatives
if a consumer needs the original common-cell coordinates.
Export these paths with `KinematicPath.to_ase_images`. MolecularCrystal frame
exports use the reference molecule partition and its chemistry.

## 1. Frame and lattice conventions

MolCrysKit uses **row** lattice vectors everywhere.

| Quantity | Convention |
|---|---|
| Lattice | `L` is `(3, 3)`, rows are the lattice vectors. |
| Fractional to Cartesian | `x_row = u_row @ L` (never `L @ u`). |
| Cartesian to fractional | `u_row = x_row @ inv(L)`. |
| Proper rotation on row vectors | `x' = x @ R.T + t` with `R` in `SO(3)`. |
| Column form (for reading literature) | `H = L.T`; `x_col = H @ u_col`. |
| Body composition | `A_p o A_c = (R_p @ R_c, t_c @ R_p.T + t_p)`. |

Every rotational quantity in the package is a proper rotation in `SO(3)`;
improper operations (mirrors, inversions, rotoinversions) are never silently
replaced by proper rotations. Where a crystallographic operation is improper
the caller receives a typed failure or an explicit coupling declaration.

`kinematics` reuses `molcrys_kit.utils.geometry` for `SO(3)`/`SE(3)`
exponentials, logarithms, quaternions and SLERP; it must not create a
competing geometry module.

### 1.1 Body frames

Every body carries an identity-oriented local frame whose origin is the body
centroid at the reference structure:

```
r_i^local = x_i^ref - c_b^ref          # local template, Cartesian, Angstrom
A_b^ref   = (I, c_b^ref)               # world = local @ R.T + t
```

Consequences that later milestones rely on:

* the reference structure is reproduced exactly at the reference state;
* local templates are Cartesian, so a variable-cell update moves a body
  through its root translation only and never affinely shears a strict rigid
  body;
* joint axes and pivots are stored in the parent body frame, and are therefore
  invariant under root motion.

## 2. State space

A model `K` exposes a product manifold

```
Q = product_m (root_m) x product_j (joint_j) x product_b (flexible_b) x cell
```

realised as a **flat float64 vector plus a `CoordinateLayout`**. Layout slots
are always visited in the same deterministic order: roots (model body order),
joints, local modes, cell. The vector is the only mutable-looking part of a
state; `KinematicState` is immutable and always stores **lifted (unwrapped)**
coordinate values.

| Slot | Chart | Notes |
|---|---|---|
| `RootSlot(periodic=False)` | `R` in `SO(3)`, `t` in `R^3` (Cartesian) | 12 numbers; quaternion tangent updates are internal |
| `RootSlot(periodic=True)` | `R` in `SO(3)`, `u` in `R^3` unwrapped fractional | wrapping is an output convention, never a state change |
| `JointSlot(kind="torsion")` | angle in `R`, period `2*pi` | the stored value is continuous; winding is derived, not stored |
| `JointSlot(kind="revolute")` | angle in `R`, optional bounds, no period | |
| `JointSlot(kind="prismatic")` | length in Angstrom, optional bounds | |
| `LocalModeSlot(bounded=True)` | `eta` in `[lo, hi]` per component | pair-derived shape mode, standard endpoint workflow |
| `LocalModeSlot` for a free mode | free local displacement, caller-declared | unbounded by default; `free_bounds` declares limits for each component |
| `CellSlot` | 6 Cartesian logarithmic strain components | `L(s) = L_ref @ expm(sum_a s_a E_a)` |

Cell generators are the six symmetric matrices
`E_aa = e_a e_a^T`, `E_ab = (e_a e_b^T + e_b e_a^T) / 2`. The chart therefore
spans positive-definite Cartesian deformations with no rotation component: the global
cell-rotation gauge is removed by construction, and basis correspondence is the
declared reference lattice. The dimensionless tensor `S = sum_a s_a E_a`
must satisfy `||S||_F <= max_strain`; fitting, optimization and path validation
check the same bound. In engineering-shear coordinates the squared norm is
`s_xx² + s_yy² + s_zz² + (s_xy² + s_xz² + s_yz²) / 2`.
Forward evaluation and tangent retraction do not clip states; explicit
`clip_state` projects a cell strain onto the declared Frobenius ball.
This chart is used only when the caller asks for a variable cell; a fixed cell
is the default and no cell slot is created.

The strain tensor is Cartesian: a right-handed unimodular lattice re-basing
`L_ref' = U L_ref` gives `L'(s) = U L(s)` with the same `s`. For partial PBC,
the basis change must preserve the periodic translation subgroup. A common
Cartesian rotation transforms `S` by orthogonal conjugation and leaves its
Frobenius bound unchanged. The chart requires a positive-determinant reference
cell; orientation-reversing basis changes fall outside that existing contract.
The inverse rejects a target carrying a global cell rotation beyond the
`1e-10` dimensionless rotation-gauge tolerance rather than rotating the cell
or atomic positions to force a fit.

This changes the previous strain contract: coordinates used to describe a
symmetric left-acting, lattice-basis deformation and `max_strain` bounded the
six-vector's Euclidean norm. They now describe a right-acting Cartesian tensor
and `max_strain` bounds its Frobenius norm. Stored nonzero strain vectors and
shear-bound decisions must therefore be reinterpreted when upgrading.

Torsions are stored lifted. `wrap_angle` and `lift_angle` exist for output
conventions and for reading external trajectories; they are never applied
implicitly inside evaluation, so `f_K` stays single valued on the chart and
`pi` (the ambiguous half-turn) is representable without sign flipping.

## 3. Forward kinematics

For an atom `i` owned by body `b`:

```
X_i(q) = A_root(q) o ( product over the root-to-body joint path of K_j(q_j) )
         * ( r_i^0 + phi_i(eta_b) )
```

with joint transforms expressed in the parent body frame:

```
K_j(theta) = Rot(axis_j, pivot_j, theta) o (I, c_child^ref - c_parent^ref)
K_j(l)     = Trans(axis_j * l)           o (I, c_child^ref - c_parent^ref)
```

`phi_i` is zero for a strict rigid body. Flexible bodies declare an explicit
reconstruction map `phi_i(eta_b)`; a Cartesian residual is never added
implicitly. A custom `BodyGeometry` declares the Boolean `affine` flag, integer
coordinate count `size`, and body-local `reference_positions` in atom order.
It implements `value`, `jvp`, `vjp` and `validate_positions`. An affine
geometry also supplies the corresponding local-mode `basis`.
The Cartesian chart removes the six local rigid translation and rotation
directions at a non-degenerate reference geometry. It is a local gauge, not a
guarantee that every large deformation has a unique parameterisation.
Those affine charts stay the default and still use the linear mode basis.
A body may instead carry a nonlinear chart with `affine = False`. Forward
kinematics then dispatches that chart through `value`, `jvp` and `vjp`.
`NonlinearGeometry` is an example quadratic chart for testing derivatives
and fitting on a fixed direction basis. Its scalar map
`f(eta) = eta + 0.5 eta^2` folds at `eta = -1`, where its derivative is zero.
A fit that needs identifiable coordinates requires independent directions and
a regular branch, such as `eta > -1` for each component. A nonlinear body
uses one local-mode slot.
Its deformation is `||value(eta) - reference||^2`, which is not quadratic in
`eta`. The chart remains a local geometric parameterisation.

Attachment frames are evaluated from the current body geometry. A three-atom
frame transports a child branch with its changing parent; an additional joint
may describe a permitted rotation about the attachment. Degenerate frame anchors
and inconsistent ownership are refused. The forward derivatives include the
motion of the attachments.

`f_K` is single valued: templates never depend on path progress. Evaluating
the same state always returns the same positions, whether that state came from
a fit, an interpolation or an optimizer.

## 4. Derivatives and metric

`jvp` and `vjp` are the derivative interfaces for bodies and observables. The
current SciPy constrained solver assembles the task and constraint Jacobians
for its active degrees of freedom; it is not a sparse large-system solver.

```
d X_i / d theta_j = axis_world x (X_i - pivot_world)      # rotational joints
d X_i / d t_root  = I                                     # Cartesian root
d X_i / d u_root  = L                                     # row-lattice, fixed cell
d L  / d s_a      = L_ref @ frechet_derivative(expm, A, E_a)
```

Derivatives are validated against central finite differences away from
singularities; a solver may not assume differentiability across a minimum-image
switch. The induced metric `G(q) = J^T W_X J` is a geometric metric in
Angstrom-equivalent units; it is not a mass metric, and state-dependent metric
derivatives are out of scope.

IK and observable constraints use the public `GeometrySnapshot` and
`GeometryTangent` types; independent validation uses the same snapshot type.
A tangent has no lattice component when the model has no lattice, a zero
lattice matrix for a fixed lattice, and the chart derivative for a variable
lattice.

## 5. Tolerance classes

Tolerance classes are separate and are never collapsed into one number:

| Class | Default | Meaning |
|---|---|---|
| `rigid_position_A` | `1e-10` | analytic FK / rigid-fixture target error |
| `position_A` | `1e-8` | general FK and state round-trip error |
| `fit_position_A` | `1e-6` | endpoint fit acceptance (user-configurable) |
| `constraint_position_A` | `1e-6` | hard equality/inequality residual in Angstrom |
| `constraint_angle_rad` | `1e-6` | hard angular residual |
| `derivative_rel` | `1e-5` | finite-difference agreement |
| `reconstruction_position_A` | `1e-6` | body/attachment reconstruction in flexible models |

`KinematicTolerances` is the single place these defaults live. Every report
carries the *achieved* residual next to the tolerance it was compared with.
Every tolerance must be a finite, non-negative real number; zero is valid and
boolean values are rejected.
Invalid values are rejected on construction or override and rechecked when a
path validator or path comparison consumes an existing instance.
How tests choose their own tolerances and acceptance criteria, including for
results that are not unique (a feasibility restoration stops at the first
feasible point), is described in [numerical-testing.md](numerical-testing.md).

## 6. Endpoint contracts

Three named policies decide what "the endpoints are representable" means.

1. **`strict_rigid`** - fixed local templates. A target whose mapped fit
   residual exceeds the tolerance is refused. No Cartesian residual correction
   is ever added.
2. **`bounded_flexibility`** - the standard pair-based endpoint workflow.
   `KinematicModel.from_structure_pair` builds one common model from both
   mapped endpoints and adds declared bounded local modes
   `phi_i(eta) = eta * Delta r_i^local` with `eta` in `[0, 1]` (or the caller's
   bounds). Bounds, residuals, gauge and provenance are stored in the model;
   `eta` is an independently evaluable state variable and is *not* tied to the
   path parameter. A local displacement bound is a geometric allowance, not a
   chemical certification.
3. **`bounded_approximation`** - opt-in. A rigid best fit is accepted together
   with explicit per-body and global reconstruction residuals, and the path
   ends at the reconstructed structures. The result is labelled approximate,
   the actual reconstructed endpoints and the residuals against the original
   targets are reported, and endpoints are never snapped.

`strict=True` in `fit` requires accurate reconstruction *under the declared
model* (which may itself be flexible); it does not require every body to be
rigid. `EndpointRepresentationError` is raised only when the caller asks for
representation that the model cannot provide; the underlying `FitResult`
objects carry the residuals and the reason.

For a complete structure target, `fit_state` requires a bijection covering all
atoms in both structures, matching elements, compatible supplied molecular
graphs, identical PBC, and a matching lattice. A fixed-cell model refuses a
different lattice; a variable-cell model fits the target lattice inside its
strain bound. Cell residuals use the dimensionless Cartesian mismatch
`||solve(L_ref, L_achieved - L_target)||_F`, invariant under a common basis
change or Cartesian rotation. This replaces the previous ratio of lattice
matrix norms, so its numerical values and fixed-cell threshold decisions can
change. Endpoint position residuals use the maximum per-atom Euclidean
displacement with minimum images on periodic axes of the **current** lattice.
Periodic root translations are lifted with the exact Cartesian minimum image,
including for skewed cells; non-periodic fractional components are not wrapped.
Stored molecular graphs are compared when available; otherwise the same
covalent-distance rules used by decomposition infer connectivity from each
structure. Such inferred connectivity depends on the endpoint geometry. The explicit
`(atom_ids, positions)` target form requests a positional-only fit and carries
no independent cell, PBC, element or topology claim; its successful status is
`POSITIONALLY_REPRESENTABLE`, distinct from complete `REPRESENTABLE`. Partial-atom
fitting is not provided by this interface.

## 7. Constraint semantics

```
C(q) = 0            equality constraints   (hard inside named tolerance)
g(q) >= 0           inequality constraints (hard inside named tolerance)
diagnostics         reported, never enforced
```

* Hard constraints are verified independently on accepted samples; optimizer
  success or a small penalty value is never accepted as constraint
  satisfaction.
* `DistanceConstraint` uses its declared integer image offset, not a
  minimum-image substitution. The offset must be zero along non-periodic axes.
  Its analytic derivative includes motion of the current lattice, including
  when an atom is compared with its own image. Symmetry coupling applies the
  same image-offset restriction; a general geometric map may still translate
  along a non-periodic direction.
* `RingClosureConstraint` remains available for a cut-bond representation.
  The flexible-ring builder instead uses a gauge-fixed Cartesian body and
  explicitly constrains all ring bonds; it uses the same task solver as other
  geometry problems. `build_ring_model` still refuses fused, spiro and bridged
  rings. `build_ring_system_model` accepts only the classified systems in
  section 7.1.
* Crystallographic coupling accepts a verifiable fractional affine operation
  and checks both the selected atom-pair maps and the state-lattice metric:
  `W.T @ (L @ L.T) @ W = L @ L.T`. Independent metric residuals carry units
  of `A^2` and are enforced alongside positional residuals. This is a necessary
  compatibility check for an individual operation and selected atoms; it does
  not establish full space-group closure or map every atom automatically.
  Improper operations are never replaced by proper rotations. Opaque callables
  require `crystallographic=False` and are reported as general geometric
  coupling, with no space-group claim. Full crystallographic mode requires
  three periodic axes. The local optimizer may fail on redundant positional
  equalities, such as a symmetry-fixed atom; that failure does not establish
  that no feasible path exists.
* Constraints carry `units` and finite non-negative tolerances; residuals must
  be finite. Mixed units are reported per residual rather than in one norm.

## 7.1 Flexible monocyclic rings and general geometry tasks

The existing `interpolate_molecule_with_internal_dofs` entry point retains its
`ring_method="legacy"` default. Opt in to `ring_method="constrained"` for an
isolated cycle of at least three atoms: the kinematic ring
solver constructs and independently checks each sampled internal conformation,
and the selected rigid interpolation transports it to the target pose. The
adapter requires two or more images and complete, compatible endpoints; it
refuses periodic molecules and explicit independent bridge-torsion schedules.
Ring-attached branches are carried by their attachment frames. A `RingPolicy`
can specify the supported ring contract. Unsupported or infeasible targets
raise a typed error rather than silently reverting to legacy interpolation.

`build_ring_system_model` accepts two or three declared cycles when the graph
is one supported fused pair (exactly one shared bond), one spiro pair (exactly
one shared atom with four distinct ring neighbours), or a bridged system (two
rings sharing two non-adjacent atoms, optionally the third cycle formed by the
bridge paths). Each ring contains at least three atoms. `kind="polycycle"` records
the classification and does not relabel a fused system as bridged. A ring
with fewer than three atoms, an extra chord, a branch with two or more links into
the union, or a requested kind that does not match the graph is refused.
`build_ring_model` is unchanged and still refuses those graphs. The system is
one Cartesian body on the union of the ring atoms, and each unique cycle bond
is constrained once. The builder checks the induced bond graph and identifies
external attachment branches before constructing this chart. Issue #269 tracks
coordinate decompositions for more general polycycles. Provenance `ring_bond_edges` is that ordered edge list.
Scheduled-task checks, endpoint fitting, and continuation use it. They do not
recover bonds by walking the atom union as one cycle. A missing, empty, or
inconsistent edge list on a multi-ring model is refused. A monocyclic model
stores the same field as its cycle, including the closing bond. A legacy
monocycle that has no edge field still walks that one cycle. Reference unsaturation and stereochemistry guards are the
same geometric checks as the monocyclic builder. Provenance stores
`ring_system_kind`, `chemical_scope`, and `stereochemistry_verified=False`.
Cremer–Pople coordinates on the result describe the first ring. This is not
an energy surface, a conformation-energy ranking, or a stereochemical
assignment of later frames.

`RingPolicy` builds a model for one ordered cycle of at least three atoms.
The shape dimension is `3N-6`. When every bond length is a fixed equality,
the feasible dimension is `3N-6-N` if those constraints are independent. A
three-membered ring with fixed bond lengths has no internal degree of freedom
and uses a rigid chart. A triangle whose bond lengths are not all fixed, and
every larger cycle, keep the flexible Cartesian chart. Reference angles are
read from the endpoint geometry. They are not a hardcoded tetrahedral angle.
Every ring atom has one owner. Three-atom attachment frames transport
connected branches, with fixed joints for known non-single bonds and, by
default, bonds whose order is unknown. Callers may explicitly permit an
untyped attachment joint. Declared atom and supported bond stereochemistry are
preserved as geometric invariants relative to the reference geometry. The
tetrahedral test uses the chemistry module's scale-independent degeneracy
threshold; with four explicit ligands it conservatively checks each possible
anchor. The double-bond guard checks every available explicit ligand pair.
When a complete typed graph permits a coordinate-derived reference R/S
assignment, a definite conflict with the declared label is refused; unresolved
cases are marked indeterminate. Declared E/Z is checked per stable-ID bond
against a coordinate-derived CIP result only when its graph, bond orders,
ligand identities and periodic image gauge support one. Adjacent directional
bond tokens are removed from the temporary CIP input so they cannot stand in
for a geometric determination. A definite reference E/Z conflict is refused;
unresolved priorities, missing explicit hydrogen information, unsupported
cumulenes and unverified image gauges remain indeterminate. `cis`/`trans`
labels are not equated with CIP E/Z without a ligand mapping. Setting
`preserve_stereochemistry=False` leaves these labels unverified and records
that the check was disabled. Reference results are available in
`reference_bond_cip_checks` and exported as
`kinematic_reference_bond_cip_checks`. These checks do not recompute CIP
assignments for later frames or establish absolute planarity.

Recorded double, aromatic and 1.5-order delocalized ring bonds receive hard
reference-torsion constraints, independently of whether E/Z was specified.
For every explicit neighbor on each side of such a bond, the default requires
the wrapped dihedral to remain at its reference value within the existing
`KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD` tolerance. A caller can set
`unsaturated_torsion_max_deviation_rad` to a positive bound below π, or choose
`unsaturated_torsion_policy="free"` to disable these guards explicitly.
The bound applies to change from the reference, not to absolute planarity;
the reference can itself be strained or chemically incorrect. These are
geometric constraints, not a model of electronic structure or energies.
Known single bonds are recorded as not applicable; absent/unknown bond orders
are recorded as unknown and never inferred from distances. Declared triple and
unsupported bond orders are refused by the reference policy because this
torsion contract does not model their geometry; `free` records the explicit
omission. The model's per-bond provenance and exported frame metadata retain
the declared source, classification, action and neighboring torsions.
`kinematic_ring_unsaturation_verified=False` makes clear that frame export
alone does not certify chemical correctness or independent validation;
`kinematic_ring_unsaturation_reference_assessment="not_evaluated"` records
that the reference geometry itself was not chemically assessed.
Ordinary single bonds are not frozen merely because they neighbor a multiple
bond; no conjugation is inferred from topology. Periodic reference coordinates
must currently form a contiguous, unique nearest-image molecular embedding.
Independently wrapped atoms, ambiguous bonded images and explicitly non-nearest
bond images are refused rather than silently assigned a different torsion;
nonzero periodic winding is also refused. Supporting those reference gauges
without losing declared bond-image meaning is a separate extension.

The bond policy is explicit:

* `fixed`: every ring bond remains at its reference length.
* `scheduled`: every bond has declared bounds and an independently verified
  hard target at each scheduled sample.
* `bounded`: every bond stays within declared bounds and has a soft stretch
  objective. Angles also have a default soft objective unless disabled.

The trajectory optimizer cannot enforce a different bond target at each
sample. `optimize_kinematic_states` therefore returns `SolverStatus.UNSUPPORTED`
for scheduled ring models; `optimize_kinematic_path` raises `KinematicError`.
Use continuation to construct or resample a path with scheduled bond targets.

The [ring operations](api.md) return `RingVerification` reports when called
with `return_result=True`: `verification` for a single structure and one entry
in `verifications` per stored path sample. In angstroms,
`bond_length_rms_deviation_A` is the RMS of `actual_length - target_length`
over all ring edges; `closure_residual_A` is that signed difference for the
edge from the last declared ring atom back to the first. Fixed targets are the
reference lengths; scheduled targets are the hard targets for that sample;
bounded targets are the declared soft lengths, defaulting to the reference
lengths. Bounded deviations from soft targets can be nonzero within the hard
bounds: `max_bond_error_A` instead measures the largest bound excess in that
policy and remains the quantity used for the bond acceptance check. The ring
operations' verified frame exports retain these measurements as
`kinematic_ring_bond_length_rms_deviation_A` and
`kinematic_ring_closure_residual_A`. A failed single-target solve retains its
independent report when its last state remains geometrically evaluable; the
failure remains unaccepted and does not produce a structure.

`GeometryObservable` supplies values, residuals and derivatives for atom
positions, distances, angles, dihedrals, signed volumes and Cremer–Pople (CP)
coordinates. `ObservableTarget` selects hard, soft or diagnostic semantics;
`IKProblem` combines these with model invariants and optional constraints.
`solve_kinematic_ik` reports both solver status and independently checked
residuals. The same solver handles non-ring observables and CP targets. A
`ContactPolicy` on the problem adds the same soft contact hinge used by
trajectory optimization, plus a weak reference-torsion anchor when the model
has rotatable joints. Both terms participate even with only hard targets.
`reference_torsion_weight` can also be set independently. It scales half the
sum of squared changes from the initial lifted torsions, excluding fixed
joints. Set it to zero for a contact-only solve. The contact hinge uses the
current-state lattice and the thresholds of the supplied policy.
Continuation stores the effective contact policy from the IK problem, including
an explicit continuation override, for resampling and independent validation.
`IKResult.objective_values` reports soft targets by name and enabled
regularizers as `regularizer:contact` and `regularizer:reference_torsion`.
Their sum is the objective at the returned state. With regularizers present,
an observable name starting with `regularizer:` or `observable:` gains the
prefix `observable:`, so every contribution stays identifiable.
For a frozen sample the solver checks hard conditions first. It accepts the
sample when each positive-weight soft target satisfies its component tolerances
and the norm of the contact overlaps is within the kinematics position
tolerance. The per-term costs retain their computed values.
It is a local numerical method: failure to converge does not prove infeasibility.

## 7.2 Cell-deformation constraints and acceptance scopes

`molcrys_kit.kinematics.cell_constraints` bounds functions of the cell strain of
a model with a variable cell: the six Cartesian log-strain coordinates `s` of
`CellChart`, `L(s) = L_ref @ expm(S(s))`, with `ln(V / V_ref) = s_0 + s_1 + s_2`.
It reuses `CellChart` (strain tensor, Frobenius norm, derivatives), `clip_state`
(the strain-ball projection), the `KinematicConstraint` protocol and
`BOUND_TOLERANCE`; it adds only the constraint family and the scoped acceptance
below.

| Constraint | Bounded quantity | Projection onto its own set |
| --- | --- | --- |
| `VolumeRatioBound(lower, upper)` | `V / V_ref` | trace shift, exact |
| `TotalLogStrainBound(max_norm=None)` | `‖S‖_F` (default: the chart's `max_strain`) | radial scaling of `clip_state`, exact |
| `PrincipalStrainBound(lower, upper)` | every eigenvalue of `S` | eigenvalue clipping, exact |
| `ReferenceAxisShear(bounds, pairs, axes)` | engineering shear `2 S'_pq` in an orthonormal axis frame | clip in the frame, exact |
| `ReferencePathDeviation(reference, max_norm)` | `‖S - S_ref(progress)‖_F` against a `ReferenceCellPath` | ball around the reference strain, exact |

`VolumeRatioBound` is the implementation behind
`IntervalContactOptions.volume_ratio_bounds`. The deviation is a difference of
log strains in the shared reference chart; it is not the log strain of the
relative deformation `F_ref^-1 F`, and the two agree only when the strains
commute.

A `CellConstraintSet` composes any number of members on one chart and offers
four views of the same definitions:

* **State check** (`check`): per component value, bounds, margin
  (`min(value - lower, upper - value)`, negative when violated), violation and
  a satisfied flag, for a `KinematicState`, a strain vector or a lattice. The
  chart's own strain ball is a member (`chart_max_strain`) unless switched off.
* **Projection** (`project`): the result says whether a feasible point was
  reached. `unchanged`: nothing was violated. `exact`: projecting onto one
  violated member already satisfies all of them, so the result is the
  Frobenius-nearest feasible strain. `converged`: Dykstra alternating
  projection reached feasibility, and the last sweep moved the strain by at
  most the tolerance. That movement is an iteration difference, not a proof
  that the result is within the tolerance of a nearest feasible point.
  `unreached`: no
  feasible point inside the iteration budget; this is not a proof that the
  intersection is empty. Only the cell block of a `KinematicState` changes.
  `VolumeRatioBound.retract` keeps the restoration's single-pass retraction,
  which is feasible but not necessarily the nearest strain.
* **Optimizer constraints** (`kinematic_constraints`): one `CellKinematicConstraint`
  per member, an inequality `KinematicConstraint` with one row per finite bound
  and an analytic Jacobian on the `cell` block, for `solve_kinematic_ik`,
  `optimize_kinematic_states` and `validate_kinematic_path`. The optimizers apply
  one shared constraint to every free frame and refuse a request whose frozen
  frame already violates it (`infeasible_constraints`). A constraint that reads
  the progress of its state (`ReferencePathDeviation`) is therefore bound to a
  single progress, which suits IK and single-state checks; whole-path
  acceptance is `check_path`. The eigenvalue derivative of
  `PrincipalStrainBound` is not unique where the extreme eigenvalue is
  repeated.
* **Diagnostics**: `CellStateReport`, `CellProjection`, `CellPathReport` and
  `ScopeVerdict` all provide `to_dict()` with JSON-serializable content.
* **Numeric arguments**: bounds, tolerances, sampling gaps and progress values
  must be finite real numbers. Booleans and strings raise `ConstraintError`. A
  `SamplingSpec.max_gap` that would need more than
  `KINEMATICS_CELL_SAMPLING_MAX_POINTS` samples is refused.

### Acceptance scopes

A bound can hold in three different senses. `CellConstraintSet.check_path`
verifies each member over each requested scope and names the scope in every
verdict (`ScopeVerdict.scope`), together with what the verdict does *not*
imply (`not_implied`) and a plain-language `claim`.

| Scope | Verified over | Implies nothing about |
| --- | --- | --- |
| `control_nodes` | the stored control nodes only | the curve, any chord |
| `continuous_curve` | every progress value of the curve | chords |
| `derived_chords` | straight segments between consecutive nodes in one `ChordChart` | the curve; chords of the other chart |

The curve of a `KinematicPath` is linear in the log-strain chart between its
control knots, so its chord in the `log_strain` chart is the curve itself. An
exporter that interpolates cells instead draws the `lattice` chord
(`(1 - t) L_0 + t L_1`, fractional coordinates fixed). The two chords differ and
so do their verdicts. A `CellCurve` can also carry an arbitrary continuous
`function` through the same nodes; the nodes and the node-derived chords are
then unaffected. Construction evaluates the function at every control node and
raises `ConstraintError` if it misses one by more than
`KINEMATICS_CELL_CURVE_NODE_TOL`.

Each verdict also names its evidence (`ScopeVerdict.evidence`):

* `nodes`: every node was evaluated (exhaustive for that scope).
* `analytic`: a bound that holds on the whole scope. Every member's margin is a
  concave function of the log strain (affine, norm, or extreme eigenvalue), and a
  curve that is linear in log strain between breakpoints attains its minimum
  margin at a breakpoint. Evaluating the nodes (plus the knots of a
  `ReferenceCellPath.piecewise_linear` reference) therefore decides the whole
  native curve and every log-strain chord. The determinant along a lattice chord
  is a cubic in the chord parameter, so the volume ratio on lattice chords is
  also bounded exactly; the cubic's extrema are located analytically.
* `sampled`: declared points only. The verdict records the declared progress
  gap, the realized gap and the tolerance (`ScopeVerdict.sampling`), is
  `sampled_satisfied` when no sample violates, and claims nothing between the
  samples. A violated sample is a real witness and stays `violated`.

| Member | nodes | native curve | log-strain chords | lattice chords |
| --- | --- | --- | --- | --- |
| `VolumeRatioBound` | nodes | analytic | analytic | analytic |
| total strain, principal strain, shear | nodes | analytic | analytic | sampled |
| `ReferencePathDeviation`, reference with knots | nodes | analytic | analytic | sampled |
| `ReferencePathDeviation`, reference without knots | nodes | sampled | sampled | sampled |
| any member on a `CellCurve` with a custom `function` | nodes | sampled | analytic | per member as above |

The same constraint can therefore pass at the nodes and fail between them. Two
nodes with equal volume `(1.2, 0.85, 1)` and `(0.85, 1.2, 1)` (stretch factors)
satisfy `VolumeRatioBound(0.96, 1.03)` at the nodes, on the native curve and on
log-strain chords, while the lattice chord between them reaches `V / V_ref =
1.0506` at its midpoint and violates the bound. A reference that touches the
curve at both nodes but leaves it in between makes `ReferencePathDeviation` pass
at the nodes and fail on the curve. `validate_kinematic_path(constraints=...)`
evaluates constraints at the stored states, which is the `control_nodes` scope.

This module checks and projects cell strains. It does not generate paths, run an
NEB optimizer, or evaluate energies or forces.

## 8. Continuous paths

`KinematicPath` stores the model, sampled states, parameters and provenance
(direct / resampled / optimized, branch and embedding choices). Complete
structure endpoints and observable-only targets have different acceptance
scopes; a CP target alone does not certify the rest of a structure.

Paths built for a bounded-approximation model are labelled approximate at
construction and retain reconstructed endpoint coordinates and maximum-atom
residuals against available mapped targets. Resampling and optimization retain
that label; ASE and crystal-frame exports include the label and endpoint
metadata so those frames cannot be mistaken for exact-endpoint results.
Validation requires both stored reconstructed endpoints to be finite, in
model atom order and consistent with the corresponding FK samples. Their
reported maximum-atom residuals must be finite, non-negative and match a fresh
comparison with both mapped original targets using the state lattice and PBC.
This verifies the approximation metadata, not that the endpoint residuals
meet the strict-fit tolerance. Missing targets leave residuals declared only;
missing, unverifiable or explicitly skipped metadata yields `incomplete`
rather than an accepted path. Per-endpoint verification status is recorded in
`approximate_endpoint_residual_verification` in report provenance and
`to_dict()`.

The direct planner interpolates each slot on its own chart - `SO(3)` geodesic
for rotations, linear interpolation of lifted torsion values, linear unwrapped
fractional translations, linear strain - and evaluates `f_K`. Resampling is
reproducible and never introduces a branch change.

`plan_kinematic_continuation` follows an observable schedule with a predictor
and constrained correction. Each stored sample is checked against every hard
task and model invariant. Evaluation and resampling between stored nodes solve
again instead of treating an interpolated prediction as constraint preserving.
These are sampled certificates; they do not prove continuity, clearance or
constraint satisfaction at every unsampled point. The existing M4 trajectory
optimizer does not enforce changing per-sample targets and therefore refuses
continuation paths rather than discarding their schedules.

By default, continuation corrects the requested progress values and does not
insert extra nodes. `waypoints` adds those progress values to the output grid;
each must lie strictly between 0 and 1. `adaptive=True` inserts internal
midpoints when a correction fails, up to
`KINEMATICS_CONTINUATION_MAX_SUBDIVISIONS` (or an explicit `max_subdivisions`).
Internal nodes are stored and independently checked, and they are not output
samples. `path_to_ase_images` and `crystal_frames_from_path` default to
`nodes="output"`, which keeps the requested grid, waypoints, and resampled
knots. Waypoints are additional output nodes and are not absorbed into
`n_images`. `nodes="stored"` exports internal nodes as well. Resampling promotes a
requested progress value that lands on a former internal knot to an output
sample. An internal knot that the new request did not ask for stays internal
when preserved. An output export
keeps the sampled certificate and does not upgrade it to continuous clearance. A spent budget returns no accepted path. The message names the budget
and says that the failure is not a proof of infeasibility. Provenance keeps
`certificate="sampled"` and `continuous_certificate=False` for every
continuation, adaptive or not. Stored samples, including internal nodes, are
not a continuous clearance certificate.

`validate_kinematic_path` reports, per check, the worst value, units,
tolerance and the sample where it occurred. Certificates are honest: sampling
the mesh can only produce `sampled` clearance, never a proof of continuous
clearance.

By default validation checks all applicable hard checks. For continuation paths,
it independently checks model invariants, problem constraints, constraints
stored on the path, and any additional caller constraints, deduplicating the
same constraint object. The scheduled task and all other hard tasks are
re-evaluated at every sample. Missing or malformed continuation problem,
schedule or task-selection metadata yields an incomplete, unaccepted report;
it cannot downgrade a continuation to an ordinary path. If one problem
constraint entry is damaged, other evaluable entries are still checked and
reported while the result remains incomplete. Pair-built
models retain endpoint positions, lattices and PBC for independent checking.
Selecting `checks` can narrow a diagnostic run, but omitting an applicable hard
check produces `accepted=False` and `status="incomplete"` rather than claiming
complete validation. Periodic contact screening includes self-images and other
images of bonded atoms; bond-graph exclusions apply to the zero image only.
It re-enumerates images on each sampled state's lattice, independent of the
optimizer's frozen list.
The validator separately screens severe atomic overlaps, including atom pairs
excluded from the ordinary non-bonded contact check by graph distance.

### Sampled interval contacts

```python
from molcrys_kit.analysis import IntervalSampling, validate_kinematic_path

report = validate_kinematic_path(
    path,
    interval_sampling=IntervalSampling(max_step=0.025, max_evaluations=120),
)
sampling = report.to_dict()["interval_sampling"]
```

The optional sampler calls the native `path.evaluate(t)` at interior points of
each stored interval. It checks the intervals' midpoints first, then bisects
the widest gaps until they satisfy `max_step` or the budget is exhausted.
Progress is normalized, and the budget counts extra calls, including failed
calls and calls that invoke a continuation corrector. It makes zero extra
evaluations when the option is omitted. Sampling leaves the path and output
image count intact. The stored nodes still run the usual validation, including
the independent severe-overlap check. The added samples check the effective
contact policy on each state's cell.

The report records the successful sample positions, incomplete intervals,
evaluation errors, and the worst sampled progress, atom IDs, image, distance,
and threshold. A confirmed violation rejects the path even if the budget ran
out elsewhere. Incomplete coverage also precludes acceptance. All results
refer to the sampled mesh. A downstream consumer that constructs a different
curve from the exported frames can validate its own sampling separately.

### Contact policy and trajectory optimization

`ContactPolicy` defines one set of rules for both `TrajectoryObjective` and
`validate_kinematic_path(contact_screen=...)`: a default minimum distance,
unordered atom-pair threshold overrides, a zero-image graph-distance exclusion,
all-image atom-pair exclusions and explicit atom/image exclusions. An image
shift moves the first named atom by `m @ L`; swapping atom order reverses the
shift, and self-image `m` and `-m` are equivalent. Atom IDs and periodic axes
are checked against the model. Thresholds may be zero, but no ordinary rule
suppresses the severe-overlap floor: excluded images still use that hard-clash
limit in screening, and the independent validator remains active. Reversed duplicate thresholds
must agree. Legacy `TrajectoryObjective` fields and validator `contact_screen`
mappings retain their defaults; conflicting explicit legacy fields and a policy
are rejected. A trajectory objective's cutoff must cover every policy threshold.
`image_offsets` limits a frozen search list and is not an exclusion rule: the
validator independently searches each frame's current lattice.
An optimized `KinematicPath` carries its objective's contact policy; a
`ContinuationPath` can also carry one via `plan_kinematic_continuation`.
Continuation uses the policy as a soft IK objective and the independent
validator checks the requested separation. Resampling retains the policy and validation uses it by
default. A caller-supplied `contact_screen`
fully overrides the carried policy and the report records the origin. Likewise,
an explicitly supplied optimization objective overrides a path's carried policy;
an omitted objective inherits it. The output path records the rules actually used.
ASE frames and crystal-frame metadata record a path-declared policy as
`kinematic_contact_policy` using `ContactPolicy.to_dict()`, with origin `path`.
This is the path's declaration, not a claim that a frame has been validated.
`PathValidationReport.to_dict()['contact_screen']` separately records the
effective rules and whether validation used the path, a caller override, or the
default. ExtXYZ preserves these frame fields, but fitting exported structures
back into states does not restore a path or automatically reapply its rules;
the caller must explicitly supply the desired `ContactPolicy` when rebuilding.
For example, after obtaining `model` and independently fitted `states`:

```python
from molcrys_kit.kinematics import ContactPolicy
from molcrys_kit.operations import path_from_states

rules = images[0].info["kinematic_contact_policy"]
policy = ContactPolicy(
    default_min_separation_A=rules["default_min_separation_A"],
    graph_distance_exclusion=rules["graph_distance_exclusion"],
    pair_thresholds={tuple(item["atom_ids"]): item["min_separation_A"]
                     for item in rules["pair_thresholds"]},
    excluded_atom_pairs=rules["excluded_atom_pairs"],
    excluded_atom_image_pairs=[(*item["atom_ids"], item["shift"])
                               for item in rules["excluded_atom_image_pairs"]],
)
rebuilt_path = path_from_states(model, states, contact_policy=policy)
```

For trajectory optimization, the diagonal reference metric is computed once
at the supplied start state from the atomic displacement term
`diag(J(q0).T @ W_X @ J(q0))`. Each cell direction also receives the
unit-weight lattice contribution `a0² ||solve(L(q0), dL(q0))||_F²`, where
`a0 = det(L(q0))**(1/3)` in Angstrom. This cell term is unchanged by a common
right-handed unimodular lattice re-basing or Cartesian rotation. The complete
diagonal approximation omits cross-terms and its full path objective is not
generally invariant when a change of coordinates mixes tangent components.
The diagonal approximation and floor are coordinate-wise regularization, not
a rank test or pseudoinverse of the full pullback: linearly dependent nonzero
columns need not appear among the reported floor-limited directions.

Each resulting scale has a positive numerical lower bound of `1e-8` Angstrom
per unit tangent coordinate. Directions at this floor, including gauge or
otherwise unobserved directions, are reported in the optimization result; the
metric weights them only by that numerical regularizer, not by a physical force.
Nonnegative atom weights, including zero weights for deformation masks, remain
supported. The scale does not change when later images or solver trial states
move. With interval widths `h_k`, the length term is
`sum(||W0**0.5 Δq_k||² / h_k)`; the smoothness term integrates
the squared change in interval velocity over the corresponding dual widths,
extending the nearest interior acceleration across each endpoint half-interval.
Deformation and contact use trapezoidal node weights, including the fixed
endpoints. Thus endpoint terms contribute constants to the optimizer and
breakdown, and there is no hidden mean-width factor tied to image count.

Each actual contact objective evaluation first checks the frozen pair/image
list's skin and active-pair coverage. A trial outside that envelope is not
scored with the stale list: the current inner solve is stopped, the proposed
step is shortened to a covered point that improves the objective or the hard
constraint residuals, or the last accepted point is recentered, and a fresh list
is built there before the solve restarts within the remaining global iteration,
rebuild and wall-clock budgets. The inner
solver conditions its variables using the unweighted reference JVP scales, so a
unit search step has comparable Cartesian effects even for fractional roots in
a large cell. The change of variables leaves the objective and the coverage
guard unchanged. The inner solver uses the analytic gradient of this geometric total. Finite
differences remain a validation probe and are not a fallback. Each analytic
evaluation is checked for coverage before it is returned. A budget-limited or
uncovered result is not reported as converged. Fixed-cell screens are
independently rebuilt for final checks. Variable-cell contact optimization is
supported inside an explicit coverage bound. Each frame has its own frozen
strain and lattice anchor. Integer offsets stay the ones enumerated on that
frame, distances use the frame's current lattice, and the strain must remain
inside `KINEMATICS_CELL_CONTACT_STRAIN_SKIN` of that frame's anchor. Image
drift from the same anchor shares the contact skin with atom motion. A cell
change between endpoints is covered when each endpoint still sits on its own
anchor. The contact gradient includes both the position VJP and `m @ dL`.
Leaving a frame's anchor rebuilds the list; it does not certify every
intermediate cell.
If SLSQP reports success while a movable frame still violates a hard constraint,
the solver may retry once with a tighter numerical stopping tolerance, within
the same iteration and wall-clock budgets. The tightened scalar is only a
solver target: each residual is still verified in its own unit against its own
declared tolerance, including zero tolerance, before reporting convergence.
The whole-trajectory objective gradient is the analytic derivative of the
length, smoothness, deformation and frozen-list contact terms, including the
fixed reference metric. It is checked against independent central differences.
It is not a physical force.

The optional optimizer's contact energy is the squared hinge
`max(0, contact_min_separation_A - d)^2` per atom/image pair. It is monotone
repulsive and continuously differentiable at the minimum separation. The
same minimum separation defines a hard collision in independent checks;
`contact_cutoff_A` and `contact_skin_A` define the neighbor-search envelope,
with the cutoff required to cover the minimum separation.

## 9. Module DAG and import rules

```
operations / analysis (workflow adapters)
        |
        v
   kinematics  --->  structures / chemistry / periodic
        |
        v
utils.geometry, constants
```

* `kinematics` must not import `molcrys_kit.operations` (including private
  submodules) at any time.
* `operations.kinematic_path` and `analyis.path_diagnostics` may import
  `kinematics`; the reverse is a cycle and is forbidden.
* The representation, decomposition and forward evaluation are NumPy-only at
  runtime plus the package's declared dependencies. ASE objects appear only in
  adapters (`to_ase_images`, `crystal_frames_from_path`).
* `import molcrys_kit` must not import `kinematics`: top-level names stay in
  the lazy import map.

A fresh-process import-order test (`tests/unit/kinematics/test_import_contract.py`)
guards these rules.

## 10. Ownership, identity and provenance

* Atom ownership is disjoint and total: every atom ID of the source structure
  is owned by exactly one body; overlapping declarations fail.
* Atom IDs are the stable `mck_atom_id` values; element order, cell/pbc and
  source mapping are preserved by every adapter.
* `KinematicModel` records provenance: decomposition policy, joint rationale,
  forced/forbidden overrides, flexibility bounds, and the reference structure
  identity.
* Coordinate-dependent caches are invalidated by adapters that materialise
  structures. Typed chemistry retained by crystal-frame adapters is associated
  with the current frame's coordinates, and reference stereochemistry is not
  presented as a newly verified assignment. Export metadata records the
  certificate and endpoint scope; revalidation requires the model.
* ASE/ExtXYZ round trips can preserve complete finite and periodic typed
  chemical graphs, including stable atom IDs and declared atom/bond
  stereochemistry. A typed frame used as a model input is independently decoded
  and validated, so its declared bonds and stereochemistry govern the new model.
  The graph-only representation does not retain source evidence, alternatives or
  embeddings. Partial chemistry, and entities without an atom-level graph
  (polymer or multicomponent descriptors), are explicitly marked as unsupported
  for graph reconstruction instead of being silently treated as a complete typed
  graph. Releases that read finite graphs only refuse a payload with a periodic
  one. The payload stores the contact each bond names, and
  `MolecularCrystal.from_ase_atoms` counts every image shift again from the
  atoms being read, which may have been moved by lattice vectors or slightly
  displaced, or given in another basis of the cell; the translation generators
  of a periodic graph follow the basis. A typed frame used as a model input
  keeps its declared shifts, which are checked against its coordinates. A bond
  that was shorter than half the closest periodic plane spacing keeps the one
  image that is still that short, if its length changed by less than 0.5 Å or
  that image is also the one nearest the old contact; any other bond whose
  contact changed by 0.5 Å or more is refused. A payload without that mark is
  recounted from the records or from the sites wrapped into the cell, and
  rejected when the contact it means cannot be told; a long bond is never
  exchanged for its minimum image.
* Kinematic edges are parameterisations, not chemical assertions. The chemical
  graph stays authoritative.

## 11. Explicitly unsupported (typed refusals, never silent approximations)

* infinite covalent / coordination networks without a declared periodic
  constraint representation;
* automatic reaction discovery, bond-breaking or electronic-state inference;
* mechanisms, transition states, barriers, dynamics or free-energy claims;
* universal deformation tolerances for flexible bodies;
* improper-operation symmetries expressed as proper rotations;
* arbitrary non-positive-determinant cell updates.
* fused, spiro and bridged graphs passed to `build_ring_model`, and any
  polycycle that `build_ring_system_model` does not classify as one supported
  fused, spiro or bridged system whose cycles are shorter than three atoms,
  or any polycycle that is not one of those classified topologies.

## 12. Milestone map

The [acceptance evidence map](kinematics-acceptance.md) relates the #247
criteria to tests and records the scope transferred to follow-up work.

| Milestone | Content | Where |
|---|---|---|
| M0 | this document, layout/state contract, module skeleton | `docs/kinematics.md`, `molcrys_kit/kinematics/` |
| M1 | decomposition, model construction, FK, tangent derivatives | `kinematics/decomposition.py`, `model.py`, `forward.py` |
| M2 | constraint protocol, endpoint fitting and policies | `kinematics/constraints.py`, `inverse.py` |
| M3 | direct paths, validation, resampling, periodic composition | `operations/kinematic_path.py`, `analysis/path_diagnostics.py` |
| M4 | optional fixed-topology trajectory optimizer | `kinematics/optimize.py` |
| M5 | adapters, examples and integration with existing workflows | `operations/kinematic_bridge.py`, `examples/`, `docs/tutorials.md` |

## 13. Implementation status

M0 through M5 are implemented. The follow-up in issue #269 adds nonlinear
body-chart dispatch, adaptive continuation nodes, classified fused/spiro/bridged
ring systems, an analytic trajectory gradient, variable-cell contact
optimization inside a coverage bound, bounded multi-start search, and a
legacy-workflow adapter for supported fixed-cell targets. Independent interval
sampling checks contacts along the native path within a caller's budget.
Cycles of three or
more atoms use the same Cartesian chart; a fixed triangle is rigid. Cremer–Pople
is an optional driver. Single-state IK and continuation can apply a
`ContactPolicy` as a soft regularizer. None of these is an
energy surface, a nudged elastic band, a transition-state method, or a
continuous clearance certificate. The benchmark hypotheses remain in issue
#248 (KinePath). Passing these tests is not evidence that a KinePath
hypothesis has passed.
