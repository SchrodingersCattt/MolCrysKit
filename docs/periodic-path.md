# Periodic geometric paths

`interpolate_periodic_paths` constructs geometric candidates from two
`MolecularCrystal` objects and an explicit one-to-one atom mapping. It reads
the existing endpoint bond records, aligns equivalent periodic cell bases,
and retains the endpoint quotient graphs. The construction is experimental:
its geometric scores do not establish a mechanism or a physical energy.
The original endpoint bond-record snapshots, including their roles, are also
returned. Geometry-dependent endpoint bond records are not copied onto the
intermediate images as though they described those images.

```python
from molcrys_kit.operations import PeriodicPathConfig, interpolate_periodic_paths

result = interpolate_periodic_paths(
    initial,
    final,
    product_index_by_reactant=atom_mapping,
    config=PeriodicPathConfig(n_images=9, max_candidates=3),
)
candidate = result.candidates[0]
```

The example assumes the two structure objects and their atom mapping already
exist. Candidate images follow the reactant atom order. The endpoint graph
snapshots use each endpoint's original cell basis; the product graph's node
identities follow the reactant mapping. The endpoint bond-record snapshots keep
their respective original indexing. `end_basis_transform` records the integer
matrix used to align the product cell with the reactant representation, and
candidate image shifts are expressed in the aligned product basis.

`PeriodicPathConfig` controls image count, candidate count, numerical weights,
and screening tolerances. Candidates include a lowest-displacement assignment
and bounded single-component one-cell winding alternatives. The returned
`image_shift_enumeration` block records the **finite family** size
(`family_unique_count`), whether `max_candidates` **truncated** that family,
and whether search was **complete within that family** (`search_complete_within_family`).
Truncation does **not** imply an exhaustive search over arbitrary multi-cell
windings or coupled component moves.

Per-candidate diagnostics distinguish **optimizer success** (`optimizer_success`,
L-BFGS-B `gtol=gradient_tolerance`) from **geometric screening**
(`passes_geometric_screening`, alias `accepted`). Screening compares the reported
`maximum_gradient_component` to
`gradient_screening_threshold = gradient_tolerance × gradient_acceptance_factor`
(`gradient_acceptance_factor` defaults to `2.0` in `molcrys_kit.constants.periodic_path`).
Passing screening is not a claim of physical convergence or a NEB solution.

The returned diagnostics also describe evaluated and rejected candidates,
ambiguous common edges, collisions, bond deviations, and path spacing. When no
candidate passes screening, `PeriodicPathError` exposes the diagnostics.

The method preserves explicit image shifts on periodic edges. It does not
assume that an infinite periodic network can be unfolded into a finite
molecule. Finite components use a rotation-aware geometric initial guess;
non-rigid endpoint differences remain free to change. Atom pairs that overlap
exactly are separated deterministically before optimization and are checked
again afterward. Non-periodic cell vectors may be zero, provided the active
periodic vectors are linearly independent.

When an optimizer-successful candidate misses the short-contact tolerance, the optimizer
can increase the contact penalty and retry a bounded number of times. Every
stage and its iteration count is included in the diagnostics; persistent
failures are rejected rather than silently accepted.

Candidate enumeration is finite and does not cover arbitrary multiple
windings or coupled component translations. Equivalent-basis normalization
uses a bounded search after lattice reduction, and degenerate symmetric cases
can have more than one equally valid geometric representation. Endpoints must
describe the same atoms and periodic directions; preparing an atom mapping or
making incompatible supercells commensurate is outside this operation.

The geometric objective combines endpoint-derived edge distances, a short
contact penalty, and optional path regularity. These are adjustable numerical criteria,
not universal chemical constraints. Unchanged edge identities are screened
against interpolated lengths; changed edge identities are not required to
remain intact. Always inspect the diagnostics and compare independent methods
for the target application.


When specified, `fixed_atom_indices` holds the listed reactant-order atoms
fixed in Cartesian coordinates during initial construction and optimization.
Their product positions must match the initial positions modulo the product
lattice. The output frames carry the same fixed-atom constraint. Structure
conversion does not infer these indices; callers must provide them explicitly.

For independent-image pair-distance refinement of an explicit warm path, see [IDPP refinement](idpp-refinement.md).


Cartesian second-difference smoothing is disabled by default because it
penalizes an exact rigid rotational arc and can distort a rotating component.
Set `smoothness_weight` explicitly to a positive value only when this tradeoff
is intended. Zero smoothing does not guarantee shape preservation, adequate
image spacing, or physical plausibility: collision and bond penalties can
still move atoms, and screening diagnostics must be inspected.

`interpolate_periodic_paths(..., restraints=...)` accepts caller-specified
soft geometric coordinates and per-image schedules. The same restraints can
be used by `refine_idpp_path`; see [path coordinates](path-coordinates.md).
Targets are not inferred from topology, bonding changes, or electronic state.
The objective never changes its endpoints or configured fixed atoms; the
reported restraint values do not imply that a soft target was reached.


## Molecular path lifting and segment geometry

`lift_path` and `search_path_detours` work on frames that already exist, for
example the images of a candidate above, an explicit warm path, or frames read
from a trajectory. They interpolate nothing, run no optimizer, and compute no
energy or force. They answer three geometric questions: which lattice image of
each molecule makes the sequence continuous (**lifting**), what the vector and
length of each segment are when the end cells differ (**segment geometry**),
and which other end images exist within a stated bound (**detour search**).

```python
from molcrys_kit.operations import (
    DetourConfig,
    LiftingConfig,
    LiftingPlan,
    lift_path,
    search_path_detours,
)

plan = LiftingPlan.from_crystal(reference_crystal)     # molecules from its bond records
lifted = lift_path(frames, plan)                       # frames: sequence of ase.Atoms
lengths = lifted.segment_lengths()                     # one value per segment
found = search_path_detours(frames[0], frames[-1], plan, detour=DetourConfig(max_candidates=6))
detour = lift_path([frames[0], frames[-1]], plan, pinned=found.candidates[1].pinned_images())
```

The example assumes `reference_crystal` and `frames` already exist and that the
frames hold the atoms of that crystal in the same order.

### Units, gauge and explicit branches

A `LiftingPlan` fixes the **units** that are lifted as a whole. A unit is a
finite molecule: a connected component of the signed bond graph whose
translation rank is zero, found by `analyze_periodic_graph`. The plan stores the
**gauge**, an integer image per atom taken from a spanning tree of the unit
(`spanning_potentials`, the walk that `cycle_translations` also uses) so that
`x_a + gauge_a @ L` is one contiguous embedding of the molecule. The gauge
follows the declared image of every bond. No minimum image is taken inside a
molecule, so an intramolecular bond longer than half a cell stays on the branch
the bond records declare.

`LiftingPlan.from_crystal` reads the bond records of a `MolecularCrystal`
(coordination edges included, as in `MolecularCrystal.molecules`).
`LiftingPlan.from_edges` takes `(i, j, image_shift)` triples directly, where
`image_shift` places atom `j` at `x_j + image_shift @ L` relative to atom `i`.
A component with a nonzero translation rank, such as a chain or a framework,
is not a finite molecule. The default `periodic_components="reject"` refuses it;
`"per_atom"` lifts each of its atoms separately and marks those units
`periodic_atom`, which is not molecule-aware.

For frame `k` and unit `u` the lifted position of atom `a` is
`x_a + (gauge_a + unit_images[k, u]) @ L_k`. The unit image is the only thing
lifting chooses:

- **Pinned images are explicit.** `pinned={(frame, unit): (nx, ny, nz)}` is used
  verbatim, however long the resulting step, and is listed in
  `LiftedPath.pinned`. A pin on a non-periodic direction is refused.
- **Unpinned units continue the previous frame.** Frame 0 is the anchor (all
  images zero unless pinned). For each later frame the unit takes the integer
  image that minimizes the metric of the segment from the previous lifted frame,
  among the images within half a shortest supplied periodic basis row of the
  nearest one, the image with the shortest centroid segment of the chosen
  convention. That length is the shortest row of the cell that was passed in,
  not the shortest nonzero vector of the lattice, so the default margin changes
  when the same cell is written on a different basis. With
  the default metric this is the minimum-image step in any cell, skewed ones
  included. A tie within `tie_tolerance` resolves to the lexicographically
  smallest shift and is listed in `LiftedPath.ambiguous_steps`; it is never
  hidden.
- **Frames must be consistent.** Each frame must give every unit in the plan's
  embedding up to one integer translation of the whole unit, as when molecules
  are wrapped as wholes. A molecule split by wrapping its atoms one by one is
  not repaired; `diagnostics["max_edge_length_change_A"]` reports the change of
  any intramolecular bond from frame 0, and `LiftingConfig(max_edge_length_change_A=...)`
  turns it into an error.

### Segment vectors between different cells

Let `f_k` be the lifted fractional coordinates and `L_k` the cell of frame `k`
(non-periodic rows completed to an invertible matrix, as in the periodic path
constructor; with one periodic direction a later frame takes the two open rows of
the previous one, turned with the periodic axis, so tilting a whole frame adds
no motion). `LiftingConfig(convention=...)` selects one explicit definition
of the segment vector `v` from frame `k` to `k + 1`:

| `SegmentConvention` | vector | properties |
| --- | --- | --- |
| `MEAN_CELL` (default) | `(f_{k+1} - f_k) @ (L_k + L_{k+1}) / 2` | the displacement relative to the co-deforming lattice; unchanged if a unit sits on a different image in both frames; reverses sign exactly under path reversal |
| `CARTESIAN` | `f_{k+1} @ L_{k+1} - f_k @ L_k` | difference of the lifted Cartesian positions; equals the mean-cell vector plus the strain drift `((f_k + f_{k+1}) / 2) @ (L_{k+1} - L_k)` |

With equal cells the two conventions coincide with the plain Cartesian
difference. The cell part of a segment is `LiftedPath.cell_steps()`, the cell
term of `ArcLengthMetric`: `solve(mean cell, L_{k+1} - L_k)`. Two cells whose
mean cell is singular, or whose relative change exceeds
`PATH_LIFTING_MAX_RELATIVE_CELL_STEP`, are written in different lattice bases
and are refused; align them first (for example with `canonical_periodic_basis`)
or add frames.

### Replaceable metric

`LiftingConfig(metric=...)` takes any callable that maps two
`(positions, cell)` points to a finite non-negative number, the call protocol of
`ArcLengthSampling.metric`. Lifting continuation, detour ranking, and
`LiftedPath.segment_lengths` all use it. The default is
`ArcLengthMetric()` without cell weight, the Euclidean length of the whole
structure's segment, so a call without a metric behaves as the minimum-image
step and changes no existing result.

### Bounded detour search

`search_path_detours(start, end, plan)` lists end images other than the one
`lift_path` chooses for each unit. For the default metric that image is the
nearest. The search is independent of `interpolate_periodic_paths`: no path is
built, and the single-component winding family of that function is not used.

- **Family.** The base image of each unit is the image `lift_path` chooses
  (`_choose_image` under `LiftingConfig`, including `step_margin_cell_fraction`).
  Other images lie within the shortest image plus `extra_length_cell_fraction`
  times the shortest supplied periodic basis row (or `max_extra_length_A`). They are alternatives only:
  a cheaper image outside the lifting margin does not replace the base. The
  list is cut to `max_images_per_unit` and always keeps the base. The searched
  family is every assignment with at most `max_changed_units` (at most 3) units
  off that base image. Its exact size is reported as `family_unique_count`.
- **Bounds.** At most `max_candidates` assignments are returned and at most
  `max_evaluations` are scored. `max_shell_evaluations` is the budget of each
  lattice-shell walk, not a sum over the search; the scoring budget does not
  cover those walks. In a unit report, `best_image` and `best_cost` are the
  lifting base, which need not minimize the cost of the wider shell.
  `truncated` says the family is larger than `max_candidates`;
  `evaluation_truncated` says scoring stopped early;
  `search_complete_within_family` is true only when every member was scored.
  Nothing outside the family is searched.
- **No choice is made.** Candidates are sorted by whole-structure metric cost
  and carry a rank that is a list position, not a recommendation. Costs within
  `tie_tolerance` of the lowest remaining cost are tied and are listed in image
  order, not in round-off order, so a perturbation of the inputs far below the
  tolerance does not reorder them. The base candidate is the lifting image, not
  the first row of the extended shell. `ambiguous_units` flags units whose
  lifting choice is tied, the same ties `lift_path` reports.
  `DetourCandidate.pinned_images()` produces the `pinned` mapping that
  `lift_path` takes, so a chosen candidate becomes an explicit branch.

### Limits

Rank-positive components are not molecule-aware. Frames in which a molecule was
wrapped atom by atom are reported, not repaired. Interior frames along a detour
are not interpolated here; use the interpolation operations above with the
chosen end images. Atom correspondence between endpoints, and a common lattice
basis, are the caller's input.

The layer owns no second graph, lattice or metric code. Units, ranks and the
gauge come from the periodic quotient graph (`analyze_periodic_graph` and
`spanning_potentials`); declared bond images from the bond records
(`records_to_edges`); the completed cell from `complete_periodic_cell`; exact
minimum images and bounded image shells from `utils/lattice_mic.py`; and the
default metric and its call protocol from `ArcLengthMetric`.
