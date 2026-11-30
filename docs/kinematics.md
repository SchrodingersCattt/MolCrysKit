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

---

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
| `LocalModeSlot(bounded=False)` | free local displacement, caller-declared | explicitly independent geometry-only DOF |
| `CellSlot` | 6 strain components in the reference lattice basis | `L(s) = expm(sum_a s_a E_a) @ L_ref` |

Cell generators are the six symmetric matrices
`E_aa = e_a e_a^T`, `E_ab = (e_a e_b^T + e_b e_a^T) / 2`. The chart therefore
spans positive-determinant deformations with no rotation component: the global
cell-rotation gauge is removed by construction, and basis correspondence is the
declared reference lattice. The six-component strain vector must satisfy
`||s||_2 <= max_strain`; fitting, optimization and path validation check the
same bound. Forward evaluation and tangent retraction do not clip states.
This chart is used only when the caller asks for a variable cell; a fixed cell
is the default and no cell slot is created.

The symmetric strain is defined in this reference basis. Under a general
unimodular change of lattice basis `L' = U L`, the deformation becomes
`U exp(S) U^-1`, which need not have a symmetric logarithm. Consequently the
same physical cell change can be representable in one basis and refused in an
equivalent basis. A Cartesian-strain or metric-based chart is deferred; this
implementation does not establish the basis-independence H5 benchmark in #248.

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
implicitly. Temporary attachment geometry (a joint axis or pivot that would
move when a flexible body deforms) is **frozen** by the model: the model
validates that attachment points stay inside the declared tolerance, and a
model whose attachments cannot stay consistent is refused at construction
time rather than silently interpolated. A per-body coordinate blend with
inconsistent child attachments is not a supported model.

`f_K` is single valued: templates never depend on path progress. Evaluating
the same state always returns the same positions, whether that state came from
a fit, an interpolation or an optimizer.

## 4. Derivatives and metric

`jvp` and `vjp` are the only required derivative surfaces. The Jacobian may be
materialized explicitly for tests and diagnostics, but solvers must not require
a dense global Jacobian.

```
d X_i / d theta_j = axis_world x (X_i - pivot_world)      # rotational joints
d X_i / d t_root  = I                                     # Cartesian root
d X_i / d u_root  = L                                     # row-lattice, fixed cell
d L  / d s_a      = frechet_derivative(expm, A, E_a) @ L_ref
```

Derivatives are validated against central finite differences away from
singularities; a solver may not assume differentiability across a minimum-image
switch. The induced metric `G(q) = J^T W_X J` is a geometric metric in
Angstrom-equivalent units; it is not a mass metric, and state-dependent metric
derivatives are out of scope.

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
strain bound. Endpoint position residuals use the maximum per-atom Euclidean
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
* Ring closure: `RingClosureConstraint` covers the minimal closure set of a
  cut ring bond (one length, two adjacent angles) plus a chirality diagnostic.
  Full ring-specific solvers remain #118's responsibility; fused, spiro and
  bridged systems that this constraint set cannot solve are refused, not
  approximated.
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

## 8. Continuous paths

A path is `q: [0, 1] -> Q` with exact mapped endpoints (or an explicitly
labelled approximate result). A list of independently optimized Cartesian
frames is not a continuous path. `KinematicPath` stores the model, the sampled
states, their parameters and provenance (direct / resampled / optimized,
branch and embedding choices).

Paths built for a bounded-approximation model are labelled approximate at
construction and retain reconstructed endpoint coordinates and maximum-atom
residuals against available mapped targets. Resampling and optimization retain
that label; ASE and crystal-frame exports include the label and endpoint
metadata so those frames cannot be mistaken for exact-endpoint results.

The direct planner interpolates each slot on its own chart - `SO(3)` geodesic
for rotations, linear interpolation of lifted torsion values, linear unwrapped
fractional translations, linear strain - and evaluates `f_K`. Resampling is
reproducible and never introduces a branch change.

`validate_kinematic_path` reports, per check, the worst value, units,
tolerance and the sample where it occurred. Certificates are honest: sampling
the mesh can only produce `sampled` clearance, never a proof of continuous
clearance.

By default validation checks all applicable hard checks, the constraints stored
on the path, and any additional constraints passed by the caller. Pair-built
models retain endpoint positions, lattices and PBC for independent checking.
Selecting `checks` can narrow a diagnostic run, but omitting an applicable hard
check produces `accepted=False` and `status="incomplete"` rather than claiming
complete validation. Periodic contact screening includes self-images and other
images of bonded atoms; bond-graph exclusions apply to the zero image only.
It re-enumerates images on each sampled state's lattice, independent of the
optimizer's frozen list.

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
  structures; stale endpoint chemistry is never attached to an intermediate
  configuration.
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

## 12. Milestone map

| Milestone | Content | Where |
|---|---|---|
| M0 | this document, layout/state contract, module skeleton | `docs/kinematics.md`, `molcrys_kit/kinematics/` |
| M1 | decomposition, model construction, FK, tangent derivatives | `kinematics/decomposition.py`, `model.py`, `forward.py` |
| M2 | constraint protocol, endpoint fitting and policies | `kinematics/constraints.py`, `inverse.py` |
| M3 | direct paths, validation, resampling, periodic composition | `operations/kinematic_path.py`, `analysis/path_diagnostics.py` |
| M4 | optional fixed-topology trajectory optimizer | `kinematics/optimize.py` |
| M5 | adapters, examples and integration with existing workflows | `operations/kinematic_bridge.py`, `examples/`, `docs/tutorials.md` |

## 13. Implementation status

M0 through M5 are implemented on `feat/kinematic-model`. Core readiness
(decomposition, forward kinematics, tangent derivatives, endpoint fitting,
constraints, direct paths, validation, adapters) is covered by
`tests/unit/kinematics`; M4 stays an optional, separately callable solver and is
not a prerequisite for the core. Unfinished scope and deferrals are tracked in
issue #247 rather than in this document.
