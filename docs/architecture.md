# MolCrysKit Architecture

## Capability ownership and dependency direction

One canonical authority per mathematical/chemical capability, not necessarily
one function or one numerical backend. Domain workflows compose the shared
kernels and supply explicit policies. Different scientific meanings, independent
reference checks and proven fast backends may coexist; a compatibility facade
must not silently become a second authority.

The following is the ownership map for design and implementation. **Current**
identifies the existing owner or entry point; **Target** identifies approved
migration work, not functionality already present. Keep the map synchronized
when ownership changes, and document any temporary production duplication with
a linked issue, responsible owner, rationale and exit gate.

| Capability | Current / canonical owner | Target or migration contract |
|---|---|---|
| Exact periodic quotient topology, shifts, rank and translation subgroups | `periodic/`; legacy mathematics in `chemistry/topology.py` and domain graphs | Consolidate pure algorithms in `periodic/`; consumer-side adapters and thin compatibility facades (#216) |
| Net equivalence, linking and duality | `nets/` | Consume the periodic graph; no second quotient topology |
| Chemical identity, typed connectivity and perception | `chemistry/` | No re-perception from trial geometry when explicit identity/topology is supplied |
| Structure records and symmetry algebra | `structures/`, `structures/symmetry.py` | Domain data and affine symmetry; callers use these contracts rather than shadow types |
| Exact general-cell minimum images and lattice shells | `utils/lattice_mic.py` | Reuse exact primitives; extract only with callers and compatibility preserved (#279) |
| Periodic contacts and neighbor search | `kinematics/contact_policy.py`, `kinematics/_contact_objective.py`, forward/edit/chain-specific paths | Shared geometry policy, index and evaluation; preserve each consumer's explicit thresholds, independent verification and measured backends (#279) |
| Spatial region primitives | `operations/implicit_shape.py` | Shared geometry region primitives and explicit residual/derivative semantics; separate desktop/BFDH adapters (#279) |
| Molecular templates, instances and pose semantics | `operations/forward.py` | Shared domain records under structures, reuse kinematic root charts and retain compatibility imports (#280) |
| Molecular motion, internal coordinates, FK/JVP/VJP and constrained solvers | `kinematics/` | Canonical kinematic representation; operations are adapters/consumers (#247) |
| Disorder resolution / inference | `analysis/disorder/` | Keep occupancy/model inference distinct from coordinate packing |
| Coordination-shell and polyhedron analysis | `analysis/packing_shell.py`, `analysis/polyhedron_network.py` | Keep local scientific policies and provenance; delegate periodic connectivity mathematics to `periodic/` (#216) |
| Structure construction and editing | `operations/` | Forward ASU/space-group construction, packing, periodic chain construction and supercell building are sibling workflows; packing is planned in #281/#282 |
| Crystallographic model building / refinement | `model_building/`, `refinement/` | Consume existing chemistry, symmetry, disorder and kinematic contracts (#261) |
| User entry points and formats | `cli/`, `io/`, public exports and skills | Adapt domain models; do not implement new scientific kernels |

The intended dependency directions are from applications/operations/analysis
to domain models and mathematical foundations. In particular:

- Pure periodic mathematics must not import analysis, chemistry, structures,
  operations, kinematics, nets, I/O or other domain/application modules.
  Existing adapter/algorithm exceptions are tracked by #216; migrate their
  callers before removing compatibility routes. Keep topology, embedding and
  domain provenance distinct.
- A shared `geometry/` package, when introduced, must be below domain
  operations and models; domain-specific adapters stay with their consumers.
  Do not add a mandatory desktop dependency to the lightweight installation.
- `kinematics/` must not import `operations/`; operation-level path and
  packing workflows use its canonical model and solvers. Not all algorithms
  need the same optimizer; static configuration and trajectory optimization
  have different objectives.
- A fixed extended host is not a finite articulated molecule. Preserve its
  explicit topology and treat it as obstacle geometry where appropriate.

```mermaid
flowchart TD
    API["Public API / CLI / skills"]
    OPS["operations: construct, edit, carve, transform, paths"]
    ANA["analysis / nets"]
    DOM["structures / chemistry / kinematics"]
    PER["periodic: quotient topology"]
    GEO["shared geometry: image, contact, regions (target)"]
    API --> OPS
    API --> ANA
    OPS --> DOM
    ANA --> DOM
    OPS --> PER
    ANA --> PER
    OPS --> GEO
    ANA --> GEO
    DOM --> PER
    DOM --> GEO
```

This is a target ownership graph, not a claim that all current imports already
follow it. The selected static boundaries are enforced by
`tests/unit/contracts/test_architecture_layers.py`. For each shared extraction,
inventory consumers, compare their semantics before consolidation, migrate
them via compatibility adapters, and remove obsolete production paths. A
performance backend needs parity with the reference contract, not identical
source code; independent final verification must remain independent where
needed. Do not mark a refactor complete simply because a new abstraction exists.


## Composable geometry-path architecture

Path construction and physical path optimization are separate concerns. The
geometry layer accepts caller-mapped endpoints or explicit image sequences and
does not infer a reaction mechanism, electronic state, or chemical target.

1. The shared `_path_core` provides rigid-motion, image and frame primitives.
   `interpolate_reactive_path` applies them to general atom groups and optional
   free-atom arcs; group unwrapping choices and contact diagnostics are explicit.
2. `interpolate_molecule_with_internal_dofs` can generate an independent
   fragment path. `PathLayer` and `compose_path_images` map arbitrary disjoint
   atom subsets onto a base path while retaining frame and endpoint identity.
   The layer does not guess atom correspondence or recompute bond metadata; it
   removes the known coordinate-derived bond-record cache on changed images.
3. `interpolate_periodic_paths` supplies bounded periodic-graph candidates;
   `refine_idpp_path` refines explicitly initialized images independently.
   Both accept the same `PathRestraint` objects. `PathCoordinate` is a general
   scalar-and-gradient protocol, and `LinearCombinationCoordinate` can couple
   coordinates without a reaction-specific builder.
4. Callers own coordinate targets, weights, periodic image choices, and
   electronic assumptions. Soft-residual diagnostics do not certify physical
   correctness or even exact restraint satisfaction. An external physical
   potential and path optimizer remain necessary for energy-based conclusions.

See [path coordinates](path-coordinates.md), [periodic paths](periodic-path.md),
and [IDPP refinement](idpp-refinement.md) for contracts and limitations.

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
- Samples PART/SP alternatives by occupancy with `method="random"` to generate reproducible ensembles when a seed is provided
- Enumerates Cartesian products of independent PART/SP alternatives with `method="enumerate"`
- Reconstructs complete molecular crystals from the selected atom sets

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

## Periodic quotient graph

Fragment chains, chemical entities, and coordination-shell networks keep their
own records. `molcrys_kit.periodic` copies their exact integer connectivity
into one immutable quotient multigraph and leaves ports, bond evidence, and
shell contacts beside that graph. Periodic rank is the dimension of the
cycle-translation subgroup. The cyclomatic number of the finite quotient is a
separate count. `PeriodicGraph.winding_cycles` remains the chain builder's
optimized path pending #216's consolidation. Preserve its measured performance,
not a permanently independent mathematical authority. This layer does not name nets or describe interpenetration.
The conventions and adapters are in [Periodic quotient graphs](periodic-graph.md).
Material-agnostic subnet decomposition, isomorphism witnesses, linking, and
tiling duality live in `molcrys_kit.nets` and are specified in
[Periodic net topology](net-topology.md). That layer reads this graph. It does
not replace it, and a periodic rank remains a dimension rather than a net name.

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
