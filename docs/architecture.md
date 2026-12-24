# MolCrysKit Architecture

## Capability ownership and dependency direction

One canonical authority per mathematical or chemical capability, not
necessarily one function or one numerical backend. Domain workflows compose the
shared kernels and supply explicit policies. Different scientific meanings,
independent reference checks and proven fast backends may coexist; a
compatibility facade must not silently become a second authority.

The table names the module that owns each capability now, and the contract its
callers keep. Keep it synchronized when ownership changes. The consolidation
tracked in #216 (periodic core), #279 (shared geometry) and #280 (shared
molecular templates) is complete and described here as current; #290 and #261
are still open. Record any temporary production duplication in the pull
request with a linked issue, responsible owner, rationale and exit gate.

| Capability | Owner | Contract and open migration |
|---|---|---|
| Exact periodic quotient topology, shifts, rank and translation subgroups | `periodic/` | Pure algorithms and the immutable quotient graph; no domain imports. `chemistry/topology.py` is a compatibility adapter over its primitives, `analysis/polyhedron_network.py` calls them, and `periodic_adapters.py` copies fragment, chemical and polyhedron graphs into the quotient |
| Net equivalence, linking and duality | `nets/` | Reads the periodic graph; no second quotient topology |
| Chemical identity, typed connectivity and perception | `chemistry/` | No re-perception from trial geometry when explicit identity or topology is supplied |
| Structure records, symmetry algebra and molecular templates | `structures/`, `structures/symmetry.py`, `structures/molecular_template.py` | Domain data, fractional affine algebra, and the shared template, instance identity and pose conventions. `operations/forward.py` keeps its public imports. Callers use these types rather than shadow records |
| Exact general-cell minimum images and lattice shells | `utils/lattice_mic.py` | Reuse the exact primitives; `geometry/neighbors.py` and the kinematic contact objective build on them |
| Pair and image neighbor search | `geometry/neighbors.py` | One candidate-screening contract. Kinematics, forward construction, chemical editing, the chain builder and molecular replacement keep their own radius and boundary policies through adapters |
| Contact rules | `geometry/contacts.py` | Radius, type, atom-pair and image-pair limits with explicit exclusions. `kinematics/contact_policy.py` and `kinematics/_contact_geometry.py` adapt it; independent acceptance rebuilds from current coordinates |
| Spatial region primitives | `geometry/regions.py` | NumPy-only implicit shapes and boundary residuals. `_bfdh_shape.py` builds the BFDH field; `operations/implicit_shape.py` is a compatibility facade |
| Molecular motion, internal coordinates, FK/JVP/VJP and constrained solvers | `kinematics/` | Canonical articulated representation, including the per-template adapter in `kinematics/templates.py`. Operation-level path and packing workflows use its model and solvers |
| Bounds on the strain of a variable cell: check, projection and scoped path acceptance | `kinematics/cell_constraints.py` | Volume, log-strain, principal-strain, reference-axis shear and reference-path-deviation constraints over `CellChart` and `clip_state`, consumed unchanged by the optimizers, IK and the path validator. `operations/kinematic_interval.py` keeps only the step mapping of `volume_ratio_bounds` and delegates the bound to `VolumeRatioBound`. A verdict names its scope (control nodes, continuous curve or derived chords in one chart) and never extends to another |
| Rigid-motion, image and frame primitives for paths | `operations/_path_core.py` | Shared by the ordinary, reactive, symmetry-path and CoFrame adapters |
| Crystal-level molecule, atom and periodic-image correspondence, fixed and variable cell | `operations/symmetry_path.py` (correspondence types, fixed-cell planner) and `operations/crystal_correspondence.py` (variable-cell candidates), both over `operations/_correspondence_core.py` | One molecule fit, one bonded-piece lifting and one assignment cost serve both, so equal cells give the same correspondence (tested). Graph-isomorphism enumeration stays in `operations/interpolation.py`, basis changes in `structures/symmetry.py`, minimum images in `utils/lattice_mic.py`. The enumeration selects no path. `match_molecules` and `match_molecules_vc` keep their greedy interpolation policy and are not migrated onto the shared assignment here |
| Molecule-wise path initialization (CoFrame, VC-CoFrame) | `operations/coframe.py` (`interpolate_coframe`) over `operations/interpolation.py` (`interpolate_crystal`, `interpolate_crystal_vc`, molecule matching) | `coframe.py` owns no matching, quaternion, lattice or minimum-image code. It validates inputs, selects a residual policy and records provenance; the rigid mode delegates to `interpolation.py` without changing its geometry, and the mode is never switched implicitly. A geometric initializer, separate from `kinematics/` and `operations/kinematic_*.py`. Naming, entry-point and baseline consolidation is open work in #290 |
| Structure construction, editing and packing | `operations/` | Forward ASU and space-group construction, chemical editing, periodic chain construction, supercells and constrained packing are sibling workflows over the shared geometry; packing does not carry its own contact engine |
| Disorder resolution and inference | `analysis/disorder/` | Occupancy and model inference stay distinct from coordinate packing |
| Which sites form which alternative, and which contacts are bonds | `analysis/disorder/grouping.py` (experimental) | Distance bonds come from the molecule graph of `io/cif.py`. It chooses no realisation. The solver graph and `policy.py` still hold their own exclusivity rules, unchanged; making the decision model consume this grouping is tracked in #157 and #98, and those rules may be retired only after their regression structures pass through it |
| Coordination-shell and polyhedron analysis | `analysis/packing_shell.py`, `analysis/polyhedron_network.py` | Local scientific policies and provenance; periodic connectivity mathematics comes from `periodic/` |
| Crystallographic model building and refinement | `model_building/`, `refinement/` | Consume existing chemistry, symmetry, disorder and kinematic contracts (#261) |
| User entry points and formats | `cli/`, `io/`, public exports and skills | Adapt domain models; do not implement new scientific kernels |

Arrows in the diagram point from a consumer to the layer it may depend on.

```mermaid
flowchart TD
    API["Public API / CLI / skills"]
    OPS["operations: construct, edit, carve, transform, paths"]
    ANA["analysis / nets"]
    DOM["structures / chemistry / kinematics"]
    GEO["geometry: neighbors, contacts, regions"]
    PER["periodic: quotient topology"]
    API --> OPS
    API --> ANA
    OPS --> DOM
    ANA --> DOM
    OPS --> GEO
    DOM --> GEO
    OPS --> PER
    ANA --> PER
    DOM --> PER
    GEO --> PER
```

This is the intended direction, not a claim that every current import follows
it. The boundaries below are the part that is enforced, by
`tests/unit/contracts/test_architecture_layers.py`:

- `periodic/` imports only `constants/` and itself. Keep topology, embedding
  and domain provenance distinct, and keep domain adapters beside their
  consumers.
- `geometry/` imports only `constants/`, `utils/` and `periodic/`. Do not add a
  mandatory desktop dependency to the lightweight installation: the package is
  NumPy-only, and SciPy-based construction lives in an adapter.
- `kinematics/` must not import `operations/`. Static configuration and
  trajectory optimization have different objectives, so not every algorithm
  needs the same optimizer.
- A package added later under `molcrys_kit/` is refused by `periodic/` and
  `geometry/` until the contract names it.

Two exact exceptions cross those boundaries, each a consumer-side adapter that
loads domain types late:

- `periodic/adapters.py` re-exports `periodic_adapters`. `periodic` loads the
  module on first attribute access, and `periodic_adapters` imports domain types
  only inside adapter entry points and under `TYPE_CHECKING`.
- `geometry/regions.py` calls `_bfdh_shape`, which needs SciPy and `structures`.
  The import sits inside the classmethod, with a second one for annotations
  under `TYPE_CHECKING`.

A third exception must not be added to land new code. The test fails when an
exception stops being needed, so remove it then.

A fixed extended host is not a finite articulated molecule. Preserve its
explicit topology and treat it as obstacle geometry where appropriate.

For each shared extraction, inventory consumers, compare their semantics before
consolidation, migrate them through compatibility adapters, and remove obsolete
production paths. A performance backend needs parity with the reference
contract, not identical source code; independent final verification must remain
independent where needed. Do not mark a refactor complete simply because a new
abstraction exists. A static import check cannot detect mathematical
duplication: backend parity, behavioral contracts and migration or removal
checks belong in the implementation pull request.

## Composable geometry-path architecture

Path construction and physical path optimization are separate concerns. The
geometry layer accepts caller-mapped endpoints or explicit image sequences and
does not infer a reaction mechanism, electronic state, or chemical target.

1. CoFrame (Co-rotating Molecular-Frame Interpolation) is the molecule-wise
   initializer: a molecule and atom correspondence, a rigid pose path per
   molecule, and optionally the mapped endpoint residual in the co-rotating
   frame. `interpolate_coframe` is its entry point. Its rigid mode delegates
   to `interpolate_crystal` and, as VC-CoFrame, to `interpolate_crystal_vc`,
   whose outputs are unchanged. It is a geometric initializer and stays
   separate from the articulated kinematics framework. See [CoFrame](coframe.md).
2. The shared `_path_core` provides rigid-motion, image and frame primitives.
   `interpolate_reactive_path` applies them to general atom groups and optional
   free-atom arcs; group unwrapping choices and contact diagnostics are explicit.
3. `interpolate_molecule_with_internal_dofs` can generate an independent
   fragment path. `PathLayer` and `compose_path_images` map arbitrary disjoint
   atom subsets onto a base path while retaining frame and endpoint identity.
   The layer does not guess atom correspondence or recompute bond metadata; it
   removes the known coordinate-derived bond-record cache on changed images.
4. `interpolate_periodic_paths` supplies bounded periodic-graph candidates;
   `refine_idpp_path` refines explicitly initialized images independently.
   Both accept the same `PathRestraint` objects. `PathCoordinate` is a general
   scalar-and-gradient protocol, and `LinearCombinationCoordinate` can couple
   coordinates without a reaction-specific builder.
5. Callers own coordinate targets, weights, periodic image choices, and
   electronic assumptions. Soft-residual diagnostics do not certify physical
   correctness or even exact restraint satisfaction. An external physical
   potential and path optimizer remain necessary for energy-based conclusions.
6. `lift_path` and `search_path_detours` are the molecule-level lifting and
   segment-geometry layer for frame sequences that already exist, in any
   cell. A `LiftingPlan` takes its units and image gauge from the periodic
   quotient graph (`analyze_periodic_graph` and its spanning potentials), not
   from a second graph. Image choices a caller makes are kept verbatim; only
   the continuation of an unpinned unit uses an injectable metric, which
   defaults to `ArcLengthMetric`. The detour search lists a bounded, ranked
   family of end images and selects none. Neither function interpolates,
   optimizes, or computes an energy. See [periodic paths](periodic-path.md#molecular-path-lifting-and-segment-geometry).

6. The boundary to an energy-based path optimizer is a data contract, not a
   solver. `operations.reactive_endpoints` turns one frame and a declared
   reaction (bond changes plus electron bookkeeping) into two mapped
   endpoints. `operations.reactive_handoff` exports a reactive path as
   versioned ASE images that carry the mapping, the bond changes and the
   declared charge and multiplicity. Engine-specific text writers sit behind
   `io.neb_input` and consume those images; adding one does not change the
   contract. No module in the package runs a calculator or implements NEB. The
   reference driver in `examples/reactive_neb_driver.py` uses ASE's NEB.

See [CoFrame](coframe.md), [path coordinates](path-coordinates.md),
[periodic paths](periodic-path.md), [IDPP refinement](idpp-refinement.md),
and [reactive handoff](reactive-handoff.md)
for contracts and limitations.

## Symmetry-path architecture

Crystallographic path construction is split into four layers:

1. `io.cif.read_cif_symmetry` parses explicit or declared space-group
	operations without expanding atoms. An explicit loop that already
	contains more than the identity is the symmetry that later expansion
	uses, including when those operations disagree with the Hermann–Mauguin
	name. See [Disorder export and ordered-structure integrity](disorder-integrity.md).
2. `structures.symmetry` owns fractional affine algebra, lattice-basis changes,
	subgroup validation, and coset/domain enumeration.
3. `operations.symmetry_path.build_symmetry_path_plan` performs global molecule
	assignment, atom graph mapping, periodic-image selection, and strict proper
	rigid-reachability checks.
4. `operations._path_core` supplies the same λ, PBC-image, frame-copy, and
	SE(3)/SO(3)/SLERP primitives used by the ordinary and reactive adapters.
5. `interpolate_symmetry_path` generates only proper rigid interior motions and
	copies exact endpoints.

This separation is deliberate.  A determinant-minus-one crystal operation is a
valid endpoint generator, but it is not itself a continuous molecular rotation.
It is accepted only when an allowed equivalent-atom permutation makes every
selected molecule superposable by an element of SO(3).  Otherwise the strict
planner fails and a separate internal-coordinate path model is required.

All numerical defaults are centralized in
`molcrys_kit.constants.symmetry_path`; no operation or structure module should
embed path tolerances.
The planner also applies a centralized minimum-displacement threshold and rejects
operations that reduce to a pure permutation of the full-cell molecule list.
When an explicit target is supplied, the planner first verifies that its mapped
coordinates match the endpoint generated by the affine operation within
`correspondence_tolerance_angstrom`.

### Variable-cell correspondence

`operations.crystal_correspondence.enumerate_crystal_correspondences` relates
two crystals whose cells differ, as a bounded and auditable family rather than
one chosen answer. It adds only what the fixed-cell planner does not have: the
integer cell-basis candidates, the k best global molecule assignments, the
equally good atom mappings, the nearby periodic images, and the report of every
bound that truncated them. Everything else has one owner:

- `operations._correspondence_core` holds the molecule fit, the lifting of
  pieces bonded across cell faces, the assignment cost and `solve_assignment`
  that `symmetry_path` used to define privately; the planner now imports them,
  so the two cannot drift. Its public behavior is pinned by the unchanged
  `tests/unit/operations/test_symmetry_path.py`.
- The correspondence types (`AtomCorrespondence`, `SymmetryMoleculeMatch`,
  `CrystalCorrespondence`) and `RigidReachabilityTolerance` stay in
  `symmetry_path`; the candidates carry them.
- `structures.symmetry.LatticeBasisChange` is the basis change and
  `MolecularCrystal.transform_cell` renumbers bonds, sites and chemistry for it
  (`apply_cell_basis`). The graph-isomorphism enumeration is the one in
  `operations.interpolation`; minimum images and lattice-translation shells come
  from `operations._path_core` and `utils.lattice_mic`.
- Defaults live in `molcrys_kit.constants.cell_correspondence`.

With equal cells and the identity basis, the first candidate is the planner's
correspondence. The module never builds a path and, unlike the planner, reports
a failed rigid-reachability tolerance (`rigid_reachable`) instead of raising.
See [Variable-cell correspondence](variable-cell-correspondence.md).

## Install profiles

The core package depends on NumPy, NetworkX, and Click. `pip install
molcrys-kit[desktop]` adds SciPy, ASE, pymatgen, spglib, and defusedxml. Mercury
`.mryx` import needs that extra because the reader builds ASE atoms and parses
XML with defusedxml. Importing `molcrys_kit.io` does not import either package;
the first call to `read_mryx` or `read_mryx_atoms` does. A single index
validates every structure and materializes only the selected one. Finished
non-structure markup and other graphics items are discarded during the walk.
`index=":"` builds the full
list before returning. Those packages are not repeated in the required
dependencies, so the lightweight profile is a normal install rather
than `pip install --no-deps`.

CIF reading, special-position clustering, and CIF/POSCAR/XYZ export run on
the core install. `molcrys_kit.compat` is a private fallback for that
profile. It parses symmetry operations as bounded affine `x,y,z` expressions,
including grouping parentheses such as `(x+1/2)`, and carries Cartesian
structures for the calls the CIF path makes. Pair distances and neighbor
images enumerate every periodic lattice translation inside a ball that is
proven to contain them, including atoms that already sit several cells from
the origin and cells that are not orthogonal. The carrier is not
a second ASE or pymatgen API. When ASE is installed, `CrystalMolecule` still
subclasses `ase.Atoms`.

## Core Philosophy

MolCrysKit is built around the concept of extending the Atomic Simulation Environment (ASE) with graph-based molecular representations. The central class, [CrystalMolecule](../molcrys_kit/structures/molecule.py), inherits from ASE [Atoms](https://wiki.fysik.dtu.dk/ase/ase/atoms.html#ase.Atoms) but adds a NetworkX graph for connectivity. This dual representation allows for both standard ASE operations and sophisticated graph-based molecular analysis.

The architecture enables:
- Full compatibility with ASE tools and workflows
- NetworkX graph algorithms for molecular analysis
- Efficient identification of molecular components within crystal structures
- Flexible representation of chemical connectivity with customizable bonding thresholds

## Disorder Solver (The "Referee" Logic)

The disorder handling pipeline in MolCrysKit is structured as a three-phase process that transforms raw disorder information into physically realistic ordered structures:

### Phase 1: Raw Data Extraction
The process begins with [scan_cif_disorder](../molcrys_kit/io/cif.py) which parses CIF files to extract disorder information. This phase identifies atoms belonging to different disorder groups (PART numbers), their occupancies, and assembly information. The extracted data is stored in a [DisorderInfo](../molcrys_kit/analysis/disorder/info.py) object (defined in [io/cif.py](../molcrys_kit/io/cif.py), re-exported from disorder/info.py) containing:
- Atomic symbols and labels
- Fractional coordinates
- Occupancy values
- Disorder group assignments
- Assembly identifiers

### Phase 2: Building the Exclusion Graph
The [DisorderGraphBuilder](../molcrys_kit/analysis/disorder/graph.py) constructs a conflict graph where atoms that cannot coexist in the same physical structure are connected by edges. This phase implements sophisticated conflict detection mechanisms:

- **Conformer conflicts**: Detects logical alternatives that cannot occupy the same space
- **Explicit conflicts**: Identifies atoms with identical assembly IDs or close proximity
- **Geometric conflicts**: Flags atoms that are too close to physically coexist
- **Valence conflicts**: Resolves chemically unrealistic coordination environments

The graph construction process uses precomputed distance matrices with Periodic Boundary Conditions (PBC) to efficiently evaluate all interatomic relationships.

### Phase 3: Solving for the Maximum Weight Independent Set (MWIS)
The [DisorderSolver](../molcrys_kit/analysis/disorder/solver.py) implements the final phase by solving the Maximum Weight Independent Set problem on the exclusion graph. The solver:

- Groups atoms into rigid bodies based on disorder group and assembly information
- Implements a greedy algorithm to select groups with high occupancy weights and low conflict degrees
- Draws distinct PART/SP combinations by occupancy with `method="random"` and records the seed in `DisorderProvenance` ([random replicas and seeds](disorder-integrity.md#random-replicas-and-seeds))
- Enumerates Cartesian products of independent PART/SP alternatives with `method="enumerate"`
- Reconstructs complete molecular crystals from the selected atom sets

### Ice-rule networks

Proton-disordered hydrogen-bond networks are constraints on H counts per donor
and per bond, which an independent-set model does not state.
[ice_rules.py](../molcrys_kit/analysis/disorder/ice_rules.py) detects and solves
them before Phase 2; only the remaining sites enter the exclusion graph. Without
such a network the pipeline is unchanged. See
[ice rules](disorder-integrity.md#proton-disordered-hydrogen-bond-networks-ice-rules).

### Symmetry-Copy Decoupling
`generate_ordered_replicas_from_disordered_sites(..., coupled=False)` is the
default enumeration contract.  Explicit PART/assembly conflicts are scoped to
the same symmetry operation when symmetry provenance is available, so expanded
copies of one asymmetric-unit disorder model make independent decisions.  For
example, a two-copy PART 1/2 site enumerates `AA`, `AB`, `BA`, and `BB` rather
than only `AA` and `BB`.

The same flag applies to implicit special-position motifs.  In decoupled mode,
isolated X(H)n centres such as NH4+ expose multiple locally valid H
orientations as competing rigid groups, bounded by
`_MAX_MOTIF_ORIENTATIONS_PER_CENTER`.  Passing `coupled=True` restores the
legacy behaviour where symmetry copies of **one labelled assembly** are locked
together and motif merge keeps only the greedy best orientation.

`coupled=True` keeps the legacy group lock. A pair of distinct assemblies
avoids that lock only when both labels are multi-group or
`independent_assemblies=True`. Approximate parent-symmetry images are not
forced into one component. Parent-group closure is reported separately by the
per-replica parent-symmetry audit on `DisorderProvenance.symmetry_audit`
(and by CLI `--report`). `symmetry_consistent=True` /
`--symmetry-consistent` keeps generated candidates whose completed audit
closes. Missing parent symmetry, a degenerate metric, and an exhausted
image-search budget are unassessed (`respects_parent_group is None`), not
proved failures. An unassessed cell is dropped and, when nothing remains, the
error separates that case from a completed audit that does not close. The
filter reuses its audit when provenance also requests one. A positive
enumerate count limits that beam first.

The components and alternatives that `method="enumerate"` multiplies out can be
read, and restricted before the product is formed, through the experimental
decision model (`build_disorder_model`); see
[Disorder decision model](disorder-decisions.md).  It runs through
`DisorderSolver.solve` and does not change the three solver modes.

`method="optimal"` returns one occupancy-favoured packing.  When exclusive
components are related by a parent mirror or other operation, that packing can
lower the detected space group to a subgroup (for example `P2_1` from
`P2_1/m`).  Provenance notes and the respects_parent_group field flag that
outcome.

The MWIS solution represents a compromise between maximizing total occupancy (thermodynamic stability) and minimizing steric clashes (geometric feasibility), resulting in physically realistic ordered structures from disordered crystal data.

### Molecule identity and ligand shells

Resolving a full ordered replica is optional. Molecule identification and
site-centred ligand-shell construction share a smaller policy for the common
case in which one molecular site is disordered over alternative orientations:

- `major` keeps the highest-occupancy orientation (and any ordered atoms that
  belong to every orientation). This is the default for `find_polyhedra`
  centres. It is not the default for molecule identification.
- `exclusive` treats the orientations as mutually exclusive and returns one
  shell per central orientation. Other families stay on their major component.
- `as_refined` keeps every refined coordinate. `identify_molecules`,
  `identify_molecule_indices`, `read_mol_crystal`, and
  `MolecularCrystal.from_cif` / `from_ase` use this default, so a general
  caller does not lose refined atoms. A later shell search still applies
  `major` to the centre unless the caller overrides it.

Labelled CIF disorder assemblies are exclusive by the CIF definition.
Unlabelled PART numbers are not a global switch: atoms that share a label are
split into local clusters, and only clusters that approach one another compete.
A second disordered site that reuses the same labels keeps its own majority
orientation. Occupancy-only sites compete when the values sum to at most 1.10 and they
cannot be one covalent shell on a shared ordered atom. Metal–ligand contacts
are not covalent valence, so an ordered oxygen that bridges partial metal
sites keeps every metal. At or below that occupancy sum an acute angle makes
the pair exclusive, including two positions of one split substituent. Above
1.10 the atoms must coexist, so a bonded ring stays intact. Equal occupancies
are gathered into whole orientations that share one element composition.
Radii are compared as distance divided by that pair's bond cutoff (standard
deviation at most 0.08), so hydrogen and chlorine can occupy one shell; the
filter is skipped when the pool composition is not divisible by the number of
shells, and a failed split warns. A copy shifted by 0.2 Å stays when its angle
spread is within 10° of the best shell. A wider shift keeps the one regular
orientation and warns, instead of returning a fused moiety. The tie prefers
that tighter shell, then the smaller radius, then the placement, so it does
not follow atom order. A class with no ordered anchor is split only into whole
connected copies: every atom of one orientation, not a centre plus the atoms
nearest to it. A short translation or a mirror is paired atom-to-image. A
rotation or a cube of two tetrahedra is kept when each piece is one full copy.
If that cannot be done, the class stays whole and
``UnresolvedDisorderWarning`` is emitted. Dropping the rest of a chain or ring
is not allowed. ``exclusive`` flips one family at a time, not the Cartesian
product of independent sites. The warning is one per ``disorder_realizations``
call; a shell search or a structure read groups those into one warning for the
public call. It is not raised for a fully ordered structure. The element maximum coordination is only an
upper bound on shell size. Equal occupancy ``1/k`` uses ``|pool| / k`` when
that is smaller, which keeps three bridges on a cage centre. Directions within
35° are one vertex, so symmetry copies piled on a tetrahedron collapse.
Full-occupancy atoms that still leave a kept atom over its covalent maximum
are named in the warning and are not deleted. The warning is one per call,
with a count and a short site summary. Negative PART labels, including a
single labelled assembly group, are split into orientations around the ordered
centre. An ordered metal uses the same rule for partial ligands. Several
groups in one labelled assembly stay exact. Shell vertices use the major
component under every policy. Molecule-level grouping on a long chain is
near-linear; atom-level shell scoring is one array pass per centre. The
numeric defaults are ``OCCUPANCY_SUM_TOLERANCE`` 0.10,
``OCCUPANCY_MIN_SIMULTANEOUS_ANGLE_DEG`` 80,
``OCCUPANCY_ORIENTATION_STD_SLACK_DEG`` 10,
``OCCUPANCY_ORIENTATION_STD_GAP_DEG`` 6,
``OCCUPANCY_ORIENTATION_RADIUS_STD_FRACTION`` 0.08,
``OCCUPANCY_SAME_VERTEX_ANGLE_DEG`` 35, and
``OCCUPANCY_MAX_ORIENTATION_COMBINATIONS`` 20000.

Fusing both orientations into one component produces a moiety that matches
neither orientation. A ligand-shell query for the physical formula then
returns no centre. Selecting the major component restores a drawable shell
around that orientation. Ordered crystals take the same path and are
unchanged, because they contain no exclusive family.

### Site grouping (experimental)

`group_disorder` in `analysis/disorder/grouping.py` answers, once per
structure, which sites are ordered, which belong to the alternatives of which
assembly, and which contacts are bonds. It serves viewers and is meant as the
future input of the decision model. The resolver reads it to keep the atoms of
one alternative together (see [Disorder integrity](disorder-integrity.md#whole-alternatives-and-counts)).

- CIF disorder groups are used as written. Partial sites without one are
  grouped from geometry by a bounded, deterministic search.
- Within an assembly, two alternatives never bond. Different assemblies may
  bond, and every alternative bonds to ordered atoms. A negative group does not
  bond to its symmetry images.
- Alternatives of different assemblies that hold atoms too close to coexist
  exclude each other entirely. Their assemblies are merged (`A+B`), so the
  identifiers still decide every bond, and the assembly's `reason` records it.
  Alternatives of different assemblies without such a clash may bond.
- A compromise or a near tie marks the assembly `ambiguous`. The flag is a
  heuristic in both directions.
- Known limits: sites of different occupancy that belong to one alternative
  (nested disorder) are separated; two groups of different assemblies that are
  near but not within the clash distance still bond (for example F to F at
  0.8 to 1.1 A); a metal site disordered inside one ligand orientation, and
  some negative-group symmetry copies, cannot be written as merged
  identifiers and lose bonds; without a periodic axis nothing is inferred.

## Periodic quotient graph

Fragment chains, chemical entities, and coordination-shell networks keep their
own records. `molcrys_kit.periodic` copies their exact integer connectivity
into one immutable quotient multigraph and leaves ports, bond evidence, and
shell contacts beside that graph. Periodic rank is the dimension of the
cycle-translation subgroup. The cyclomatic number of the finite quotient is a
separate count. Exact cycle, component and Hermite algorithms live in
`molcrys_kit.periodic`. The fragment-chain signed-winding traversal also lives
there. Domain adapters in `molcrys_kit.periodic_adapters` depend on the core
and are exposed lazily through the existing public imports. The conventions
are in [Periodic quotient graphs](periodic-graph.md).
Material-agnostic subnet decomposition, isomorphism witnesses, linking, and
tiling duality live in `molcrys_kit.nets` and are specified in
[Periodic net topology](net-topology.md). That layer reads this graph. It does
not replace it, and a periodic rank remains a dimension rather than a net name.


## Shared spatial geometry and molecular identity

`geometry.neighbors` owns pair/image candidate screening. A shift translates
the second atom, and reverse self-images use one canonical sign. The
cutoff is open. Rebuild the streamed search at each new configuration, or
insert points into the incremental index when previously inserted positions
stay fixed. A cached atom-pair list with a skin must rebuild upon a cell or
periodic-axis change or a displacement above half the skin. A fixed
pair/image list also needs rebuilding after an image-gauge change. NumPy's reciprocal bounds feed the exact lattice-image primitives
in `utils.lattice_mic`. The optional ASE backend uses the same pair/image
contract. Kinematics translates offsets into its established first-atom
convention. Forward construction and chemical editing keep their distinct
radius and boundary policies through adapters. The chain builder uses the
incremental index, and molecular replacement keeps its finite cross-distance
policy.

`geometry.contacts` evaluates radius, type, atom-pair and image-pair limits
and their explicit exclusions. An internal zero-image exclusion does not
suppress periodic images. Independent acceptance rebuilds from current
coordinates. `geometry.regions` owns NumPy-only implicit shapes and boundary
residuals used by carving and packing. BFDH constructs its field in its
desktop adapter. A scaled custom field reports its derivative only when
supplied, and the scale does not make it a signed distance.

`structures.molecular_template` owns the shared template, instance identity,
and pose conventions. Forward construction retains its public imports and
chemical editing uses the shared records directly. The per-template adapter
in `kinematics.templates` compiles declared finite connectivity before placing
copies, so overlapping trial configurations do not influence decomposition.

`kinematics.cell_constraints` owns the bounds on the strain of a variable cell:
volume, total and principal log strain, reference-axis shear and deviation
from a reference cell path. It reuses `CellChart` and `clip_state` from
`kinematics.coordinates`, the constraint protocol of `kinematics.constraints`
and the bound tolerance of `kinematics._feasibility`, so the optimizers, the IK
solver and the path validator take its constraints unchanged. The private
volume guard of `operations.kinematic_interval` delegates to its shared
`VolumeRatioBound` and keeps only the mapping onto restoration steps;
`operations` imports `kinematics`, never the reverse. A verdict on a cell curve
always names the scope it covers (control nodes, continuous curve, or chords in
one chart) and never extends to another.

## Pull request expectations

In-scope changes must update the stable documentation entry points in the same
pull request. Those entry points are `docs/api.md`, `docs/cli.md`,
`docs/architecture.md`, `docs/bonds.md`, `docs/tutorials.md`, and a focused
design note when that note is the stable home for the change. Missing
documentation on an in-scope pull request is review **P1**.

In scope:

- Public Python API surface (exports, signatures, defaults)
- CLI flags or subcommands
- CIF, forward, disorder, or companion contracts
- Bond, chemistry, or symmetry semantics
- Architecture or how-to-use flows

Out of scope, declared in the pull request body as `Docs: N/A` plus a one-line
reason. A bare `Docs: N/A` does not count:

- Pure refactors with identical public behavior
- Test-only or CI-only changes
- Private helper renames
- Docs-only pull requests

Ephemeral change logs are not a substitute for these stable pages. Prefer API
docs, golden files, and contract tests as the source of truth; prose covers
what those checks cannot.

The canonical write-up for contributors and agents is [CONTRIBUTING.md](../CONTRIBUTING.md).
Update [AGENTS.md](../AGENTS.md) when a standing rule changes. The **Documentation**
section of the pull request template records the docs paths touched, whether
public API / CLI / CIF-I/O contracts / crystallographic invariants changed, and
whether the agent guide was updated.
