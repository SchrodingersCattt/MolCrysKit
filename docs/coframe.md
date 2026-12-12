# CoFrame: co-rotating molecular-frame interpolation

CoFrame (Co-rotating Molecular-Frame Interpolation) is the name of the
molecule-wise geometric path initializer in `molcrys_kit.operations`.
VC-CoFrame is its variable-cell specialization. The name identifies an
implementation family in this package. It is not a claim of priority or of
better performance than other methods; see [Prior art](#prior-art).

CoFrame builds an initial path from three pieces:

1. a correspondence between the molecules, and between the atoms, of two
   crystal endpoints;
2. a rigid pose path for each matched molecule: a centre-of-mass path and a
   rotation path;
3. optionally, an internal shape path written in the molecular frame that
   rotates with that pose.

It evaluates no energy and does not optimize anything. The frames are a
starting guess for an external path method such as NEB. CoFrame is separate
from the articulated kinematics framework (`molcrys_kit.kinematics` and
`operations/kinematic_*.py`, see [Kinematics](kinematics.md)) and from the
KinePath benchmark, which keep their names.

## Entry point

```python
from molcrys_kit.operations import interpolate_coframe

frames = interpolate_coframe(
    start,
    end,
    mode="rigid",            # or "conformational"
    variable_cell=False,     # True selects VC-CoFrame
    method=None,             # rigid-motion metric, see below
    n_images=11,
    include_endpoints=True,
    molecule_indices=None,   # molecules that move; default: all
    matches=None,            # correspondence from match_molecules(_vc)
    atom_mappings=None,      # explicit atom order per start molecule
    max_isomorphisms=256,
    residual_policy=None,    # conformational mode: "linear" or a callable
    stereo_policy=None,      # conformational mode: "refuse" or "report"
)
```

The result is a list of `MolecularCrystal` frames in the molecule and atom
order of `start`, the same kind of result that `interpolate_crystal` and
`interpolate_crystal_vc` return. Frame count and endpoint exclusion follow
those functions: `n_images` frames, endpoints included by default, interior
frames only with `include_endpoints=False`, and a single frame at the start
for `n_images=1`.

### Modes

| `mode` | `variable_cell=False` (CoFrame) | `variable_cell=True` (VC-CoFrame) |
|---|---|---|
| `"rigid"` (default) | Calls `interpolate_crystal`. Each selected molecule keeps its start geometry and follows the pose path. | Calls `interpolate_crystal_vc`. The lattice follows the deformation-gradient log/exp path, centres are linear in fractional coordinates, orientations use quaternion SLERP. |
| `"conformational"` | Same pose path. The internal shape goes from the start shape to the mapped end shape in the co-rotating frame. | Same lattice, centre, and orientation path. The internal shape goes from the start shape to the mapped end shape in the co-rotating frame. |

The mode and the cell treatment are never changed for the caller. The rigid
mode does not become conformational when the end molecule is deformed, and
different lattices are refused unless `variable_cell=True` is passed.

`method` selects the rigid-motion metric. A fixed cell accepts `"se3_screw"`
(default), `"com_so3"`, and `"slerp"`, as `interpolate_crystal` does. The
variable-cell path interpolates orientations by quaternion SLERP only, so
`method` must be `None` or `"slerp"` there.

### Rigid mode

The rigid mode adds no geometry code. It resolves the correspondence, calls
the existing function with it, and attaches metadata. Positions, lattices,
and element order are identical, byte for byte, to the output of
`interpolate_crystal` or `interpolate_crystal_vc` for the same arguments;
`tests/unit/operations/test_coframe.py` compares the raw arrays. Cached bond
geometry is the one difference besides metadata: see "Cached bond data"
below.

The documented rigid endpoint contract of `interpolate_crystal_vc` is
unchanged: the last frame has the end lattice, and each molecule keeps its
start internal geometry. When the end molecule is deformed, the last frame
does not reproduce it.

Two inputs that the older functions accept are refused here: cells that are
not finite or are singular, and endpoints with different periodic
directions.

### Conformational mode

For each selected molecule with fitted rotation `R` (row-vector convention,
`x @ R.T` rotates `x`):

- `reference` is the start geometry relative to its centre of mass;
- `target` is the mapped end geometry relative to its centre of mass, rotated
  back into the start frame (`centered_end @ R`) and listed in start atom
  order;
- the internal shape `s(λ)` runs from `reference` at `λ = 0` to `target` at
  `λ = 1`. The default `"linear"` policy uses
  `s(λ) = reference + λ (target − reference)`;
- the frame is the rigid pose at `λ` applied to `s(λ)`.

At `λ = 1` the pose is the fitted pose and the shape is the mapped end
shape, so the frame reproduces the end molecule up to one lattice translation
per molecule (the periodic image chosen by the matcher) and up to the atom
permutation of the correspondence. At `λ = 0` it reproduces the start
molecule. With `include_endpoints=True` the function measures both
deviations and raises `CoFrameEndpointError` above
`COFRAME_ENDPOINT_TOLERANCE_A`; the measured value is stored in metadata.
With `include_endpoints=False` no endpoint frame exists and the value is
`None`.

Both shapes are centred on the centre of mass, so a linear residual leaves
the centre-of-mass path of the rigid mode unchanged.

The residual is a Cartesian blend in a molecular frame. It is not an
internal-coordinate constraint. Bond lengths and angles of intermediate
frames are blends of the endpoint values only for small deformations; a large
torsional change shortens bonds near the middle of the path. The function
checks the endpoints and nothing in between. It does not claim that the bond
graph, the stereochemistry, or intermolecular clearances are preserved along
the path.

### Residual policies

`residual_policy` is the extension point for the internal shape. A policy is
a callable that receives a `CoFrameResidualContext` (the start molecule with
its bond graph, `reference`, `target`, the atom mapping, and the fitted
rotation) and returns a function of the path parameter that gives the
centre-of-mass-relative shape in the start molecular frame. `CoFrameResidualPolicy.LINEAR` is the only built-in policy.

The contract of a policy is checked at run time. Each violation raises
`CoFrameResidualPolicyError` with the molecule index and the path parameter:

- every returned array is finite and has the shape of `reference`. This is
  checked at each path parameter that is sampled, and at 0 and 1 whether or
  not endpoint frames are requested;
- the shape at 0 equals `reference` and the shape at 1 equals `target` within
  `COFRAME_RESIDUAL_SHAPE_TOLERANCE_A`;
- the mass-weighted centre of every returned shape stays at the origin within
  the same tolerance. The weights are the atomic masses, the ones that define
  the centre of the pose path, so a policy cannot move the centre-of-mass
  path.

## Behaviour for unsupported inputs

All refusals derive from `CoFrameError`, a `ValueError`.

| Situation | Rigid mode | Conformational mode |
|---|---|---|
| Cell not finite, or singular | `CoFrameCellError` | `CoFrameCellError` |
| Different periodic directions | `CoFrameCellError` | `CoFrameCellError` |
| Different lattices with `variable_cell=False` | `CoFrameCellError` | `CoFrameCellError` |
| Lattices of opposite handedness with `variable_cell=True` | `CoFrameCellError` | `CoFrameCellError` |
| No molecule assignment (different counts or formulas) | `CoFrameCorrespondenceError` | `CoFrameCorrespondenceError` |
| Empty `matches`; duplicate or out-of-range molecule; atom order that is not an element-preserving permutation, in `matches` or `atom_mappings` | `CoFrameCorrespondenceError` | `CoFrameCorrespondenceError` |
| Without `molecule_indices`: `matches` that leave a start molecule or an end molecule unpaired | `CoFrameCorrespondenceError` | `CoFrameCorrespondenceError` |
| An end molecule paired twice, with or without `molecule_indices` | `CoFrameCorrespondenceError` | `CoFrameCorrespondenceError` |
| Different molecule counts with automatic matching, with or without `molecule_indices` | `CoFrameCorrespondenceError` (raised by the matcher) | `CoFrameCorrespondenceError` |
| A selected molecule that is unknown or not covered by `matches` | `CoFrameCorrespondenceError` | `CoFrameCorrespondenceError` |
| Residual policy breaks its contract | not applicable | `CoFrameResidualPolicyError` |
| Several atom mappings fit equally well | existing matcher behaviour: the first best candidate is used | `CoFrameAmbiguousMappingError` |
| Atom-mapping search stopped at `max_isomorphisms` | existing matcher behaviour | `CoFrameAmbiguousMappingError` |
| Mapped endpoints have different bond graphs | not checked | `CoFrameConnectivityError` |
| A four-coordinate centre has opposite signed volume | not checked | `CoFrameStereoError`, or recorded with `stereo_policy="report"` |
| Rotation near 0° or 180° | existing behaviour | path generated; near-180° is flagged in metadata |
| Non-selected molecules | keep their start geometry | keep their start geometry |

Details:

- **Correspondence.** Without `matches`, the molecule assignment and atom
  mapping come from `match_molecules` or `match_molecules_vc`. A supplied
  `matches` sequence skips that search and the ambiguity screen, nothing
  else. In both modes it must be non-empty, pair each molecule at most once,
  and give every pair an atom order that is a permutation and pairs atoms of
  the same element; this holds for pairs that are not selected too. A full
  path (no `molecule_indices`) needs a bijection: every start molecule and
  every end molecule is paired exactly once, so an end crystal with an extra
  molecule is refused and the message names the unpaired end molecules. With
  an explicit `molecule_indices` a partial correspondence is allowed: only
  the listed molecules must be covered, unlisted start molecules are
  spectators, and unpaired end molecules are ignored. An end molecule is
  never paired twice in either case. The automatic matchers themselves
  require equal molecule counts, so without `matches` a different count is
  refused even when `molecule_indices` is given. `atom_mappings` overrides the atom
  order of single molecules and refits their pose. The periodic image of each
  end molecule is the one the matcher selects: the minimum-image
  centre-of-mass displacement in a fixed cell, and the componentwise nearest
  fractional image in a variable cell.
- **Ambiguous atom mapping.** In the conformational mode a matcher-derived
  mapping is accepted only when it is the unique best fit: no other
  graph isomorphism has a centred Kabsch RMSD within
  `COFRAME_MAPPING_DEGENERACY_RMSD_A` of it, and the search was not cut off by
  `max_isomorphisms`. A molecule with a symmetry that permutes equivalent
  atoms and a near-rigid end shape is therefore refused until the caller
  passes `atom_mappings` or `matches`. Mappings from the caller are not
  screened for ambiguity; they are still checked for legality. The molecule assignment (which end molecule pairs with which
  start molecule) is the nearest-centre assignment of the matchers and is not
  screened for ambiguity; pass `matches` to fix it.
- **Connectivity.** The bond graphs of the two molecules must be equal under
  the atom mapping. This catches the matcher fallback to index order when no
  graph isomorphism exists, and caller mappings that do not respect bonds.
- **Signed-volume check.** This is a local geometric check, not a guarantee
  that stereochemistry is preserved. It covers atoms with exactly four bonded
  neighbours. For each, the signed volume spanned by the three lowest-index
  neighbours is compared between the mapped endpoints, using the existing
  `SignedVolumeCoordinate`. Opposite signs mean that the labelled centre is
  inverted, so a co-rotating residual would pass through a planar
  arrangement. A centre whose normalized volume is below
  `COFRAME_STEREO_MIN_NORMALIZED_VOLUME` at either endpoint is counted as
  indeterminate and not compared. Not checked: CIP descriptors, double-bond
  E/Z geometry, three-coordinate centres, axial and planar chirality,
  atropisomers, helicity, and the handedness of intermediate frames.
- **Rotations near 0° and 180°.** A zero rotation gives a pose path that is a
  pure translation, and the conformational mode reduces to the residual
  blend. At 180° the two senses of rotation are equally short. The existing
  primitives pick one deterministically; the path is continuous and the
  endpoints are still reproduced. A fitted angle within
  `COFRAME_ROTATION_NEAR_PI_TOLERANCE_RAD` of π sets `rotation_near_pi` in
  the correspondence record so that a caller can inspect the choice.
- **Non-selected molecules.** With `molecule_indices`, the other molecules
  are spectators. In a fixed cell they keep their start Cartesian positions.
  In a variable cell they keep their fractional centre and Cartesian shape
  and are carried with the lattice. They are not moved to the end structure
  in either mode, so the last frame equals the end structure only for the
  selected molecules.
- **Cached bond data.** Frame molecules are copies of the start molecules
  with new positions. `interpolate_coframe` then refreshes their cached bond
  geometry with the helper that molecule edits already use, in both modes.
  Bonds are not perceived again: the edge set, record endpoints, and signed
  record image shifts are those of the start molecule. Edge `distance` and
  `vector` values and `bond_records` vectors are recomputed from the frame
  coordinates. Per-atom lattice images are taken from the start molecule, so
  a molecule that crosses a cell face keeps the images its records refer to.
  Stale fractional-coordinate arrays and calculator results are dropped. In
  a variable cell a molecule that carries a cell receives the frame lattice.
  Nothing is added that the start molecule does not store: edges gain no new
  attributes and `bond_records` is not created. The refresh covers the
  selected molecules in a fixed cell and all molecules in a variable cell.
- **Known issue in the older functions.** `interpolate_crystal` and
  `interpolate_crystal_vc` do not perform this refresh. Their frames keep
  the start bond vectors (and, in a variable cell, the start molecular cell
  and fractional arrays) after the coordinates change. Their output is left
  unchanged here; call `interpolate_coframe` for consistent bond data.

## Metadata

Every frame carries `frame.metadata["coframe"]`, a JSON-compatible record
that `MolecularCrystal.to_ase()` copies into `atoms.info`:

| Key | Content |
|---|---|
| `schema_version` | `1` |
| `algorithm` | `"CoFrame"` or `"VC-CoFrame"` |
| `mode` | `"rigid"` or `"conformational"` |
| `variable_cell` | cell treatment |
| `rigid_method` | `"se3_screw"`, `"com_so3"`, or `"slerp"` |
| `residual_policy` | `None` (rigid), `"linear"`, or `"callable:<name>"` |
| `n_images`, `include_endpoints` | the requested frame convention |
| `frame_index`, `path_parameter` | position of this frame on the path |
| `selected_molecules` | start-molecule indices that move |
| `correspondence` | one entry per matched molecule: `molecule_start`, `molecule_end`, `atom_mapping`, `source` (`"matcher"` or `"caller"`), `selected`, `rotation_angle_deg`, `rotation_near_pi`, `fit_rmsd` |
| `stereo` | conformational mode: `policy`, `checked_centers`, `indeterminate_centers`, `flipped_centers` as `[molecule, atom]` pairs |
| `endpoint_max_error_A` | conformational mode: measured endpoint deviation, or `None` without endpoint frames |

The record is additive. Fixed-cell frames keep the metadata of `start`, as
`interpolate_crystal` does. Variable-cell frames start from empty metadata,
as `interpolate_crystal_vc` does. `interpolate_crystal`,
`interpolate_crystal_vc`, and `mck operate interpolate` do not write the
record; their output is unchanged.

## Inventory

What exists in the package, and which parts belong to the CoFrame family.

| Area | Symbols | Module | Family |
|---|---|---|---|
| Canonical entry point | `interpolate_coframe`, `CoFrameMode`, `CoFrameResidualPolicy`, `CoFrameStereoPolicy`, `CoFrameResidualContext`, `CoFrameError` and subclasses | `operations/coframe.py` | CoFrame, VC-CoFrame |
| Fixed-cell rigid path | `interpolate_crystal`, `interpolate_molecule`, `interpolate_pose`, `find_flipping_molecules`, `InterpolationConfig` | `operations/interpolation.py` | CoFrame, rigid mode |
| Variable-cell rigid path | `interpolate_crystal_vc` | `operations/interpolation.py` | VC-CoFrame, rigid mode |
| Correspondence | `match_molecules`, `match_molecules_vc`, `best_atom_mapping`, `MoleculeMatch`, `VCMoleculeMatch` | `operations/interpolation.py` | shared by both modes |
| Rigid-motion and frame primitives | `InterpolationMethod`, `interpolate_rigid_positions`, `path_lambda_values`, `minimum_image_displacement`, `copy_crystal_with_molecule_positions` | `operations/_path_core.py` (private) | shared primitives |
| Rotation and lattice math | `kabsch_align`, `rotation_to_axis_angle`, `se3_log`, `se3_exp`, `quaternion_slerp`, `rotation_matrix_to_quaternion`, `quaternion_to_rotation_matrix`, `lattice_deformation_logm`, `lattice_at_lambda`, `minimum_image_vector` | `utils/geometry.py` | shared primitives |
| Internal-coordinate conformer path | `interpolate_molecule_with_internal_dofs` | `operations/conformational_interpolation.py` | own name |
| Symmetry path | `build_symmetry_path_plan`, `interpolate_symmetry_path`, `generate_collective_symmetry_path` | `operations/symmetry_path.py` | own name |
| Variable-cell crystal correspondence | `enumerate_crystal_correspondences`, `CellCorrespondenceConfig`, `apply_cell_basis` | `operations/crystal_correspondence.py`, shared fit in `operations/_correspondence_core.py` (private) | own name; audit of candidates, no path |
| Reactive path | `interpolate_reactive_path`, `write_reactive_path` | `operations/reactive_path.py` | own name |
| Periodic geometric candidates | `interpolate_periodic_paths` | `operations/periodic_path.py` | own name |
| Path composition and restraints | `PathLayer`, `compose_path_images`, `PathRestraint`, coordinate classes | `operations/path_composition.py`, `operations/path_constraints.py` | own names |
| IDPP refinement | `refine_idpp_path` | `operations/idpp.py` | own name |
| Kinematic paths | `interpolate_kinematic`, `optimize_kinematic_path`, `KinematicPath`, bridge functions | `operations/kinematic_*.py`, `molcrys_kit/kinematics` | own names |
| Output sampling | `sample_path_frames`, `UniformIndexSampling`, `UniformProgressSampling` | `operations/path_sampling.py` | shared export utility |
| CLI | `mck operate interpolate` | `cli/operate_cmd.py` | CoFrame, rigid mode, fixed cell |

Shared primitives, as used today:

- `_path_core` supplies the path-parameter convention, the three rigid-motion
  metrics, the minimum-image displacement, and frame copying to the rigid
  interpolators, the conformer path, the symmetry path, and the reactive
  path. Its frame validation and cache invalidation are also used by IDPP,
  path composition, and the periodic and kinematic bridges.
- The two matchers and their per-pair pose fit are used by the rigid
  interpolators and by `interpolate_coframe`. The graph-isomorphism
  enumeration is one generator that serves `best_atom_mapping`, both
  matchers, and the CoFrame ambiguity check. `best_atom_mapping` is also
  used by the symmetry planner and the conformer path.
- The frame assembly of `interpolate_crystal` and `interpolate_crystal_vc`
  now lives in two private builders that accept an optional internal shape
  per molecule. The public functions call them without one. The
  conformational mode calls them with one, so the periodic-image conventions
  and frame construction exist once.

Tests, documentation, and examples:

- Tests: `tests/unit/operations/test_interpolation.py`,
  `test_interpolation_contracts.py`, and `test_vc_interpolation.py` pin the
  rigid interpolators and matchers and are unchanged.
  `tests/unit/operations/test_coframe.py` covers the entry point.
- Documentation: this note, the Capability Map and Module Index in
  [API](api.md), the CoFrame section in [Tutorials](tutorials.md), the
  geometry-path section in [Architecture](architecture.md), the
  `mck operate interpolate` row in [CLI](cli.md), the comparison snippet in
  [Kinematics](kinematics.md), and the interpolation reference of the
  `operate-molecular-crystal` skill.
- The `examples/`, `notebook/`, `scripts/`, and `benchmarks/` directories do
  not call the crystal interpolators or matchers.

Algorithms that keep their own names, with the reason:

- **`interpolate_molecule_with_internal_dofs`** interpolates two conformers
  of one molecule through bridge torsions and Cremer–Pople ring coordinates
  and adds a residual for what those coordinates do not explain. It works on
  `CrystalMolecule` objects, has no crystal-level matching, cell, or
  periodic-image handling, and uses a different internal model. It is related
  to the conformational mode but is not the same algorithm, so it is neither
  renamed nor called from `interpolate_coframe`.
- **Symmetry paths** plan a crystallographic operation, assign molecules
  globally, and enforce strict proper rigid reachability. They share
  `_path_core` but have their own planner and provenance.
- **Reactive paths**, **periodic geometric candidates**, **path
  composition**, and **IDPP refinement** work on flat atom-mapped images and
  caller-defined groups or restraints.
- **Kinematic paths** and the KinePath benchmark use generalized coordinates,
  constraints, and an optional optimizer.

## Migration table

Nothing is deprecated or renamed. Existing entry points keep their
signatures, defaults, and outputs.

| Existing symbol | CoFrame name and mode | Status |
|---|---|---|
| `interpolate_crystal(a, b, method=m, ...)` | CoFrame, rigid: `interpolate_coframe(a, b, mode="rigid", method=m, ...)` | stable, unchanged |
| `interpolate_crystal_vc(a, b, ...)` | VC-CoFrame, rigid: `interpolate_coframe(a, b, mode="rigid", variable_cell=True, ...)` | stable, unchanged |
| `interpolate_molecule(a, b, i, ...)` | CoFrame, rigid, one molecule: `interpolate_coframe(a, b, molecule_indices=[i], ...)` | stable, unchanged |
| `interpolate_pose(mol, match, lam, method)` | rigid pose of one molecule at one path parameter | stable, unchanged |
| `match_molecules`, `MoleculeMatch` | CoFrame correspondence; pass as `matches=` | stable, unchanged |
| `match_molecules_vc`, `VCMoleculeMatch` | VC-CoFrame correspondence; pass as `matches=` | stable, unchanged |
| `best_atom_mapping` | atom mapping of one molecule pair; an explicit order goes in `atom_mappings=` | stable, unchanged |
| `InterpolationMethod` | rigid-motion metric (`method=`) | stable, unchanged |
| `find_flipping_molecules` | selection helper for `molecule_indices=` | stable, unchanged |
| `mck operate interpolate` | CoFrame, rigid, fixed cell | stable, unchanged |
| no existing symbol | CoFrame or VC-CoFrame, conformational: `interpolate_coframe(..., mode="conformational")` | new |
| `interpolate_molecule_with_internal_dofs` | not part of CoFrame | stable, unchanged |

A later change could turn `interpolate_crystal` and `interpolate_crystal_vc`
into documented aliases of the rigid mode or expose the conformational mode
on the command line. Either step would need its own staged proposal.

## Evaluation of candidate policies

Two extensions were considered for the family. Neither is implemented, and
the current public rigid interpolators do not contain them.

**X–H direction interpolation.** Today hydrogen positions move like every
other atom: rigidly in the rigid mode and by the linear residual in the
conformational mode. Spherical interpolation of each X–H direction with a
linear blend of the bond length fits the residual-policy contract, because a
policy receives the bond graph and both endpoint shapes in the molecular
frame and returns a shape per path parameter. A built-in version would need a
rule that assigns each hydrogen one parent atom from the bond graph, a
refusal for hydrogens with zero or several bonded neighbours, a defined
behaviour when the two directions are antiparallel, and a statement of how
the centre of mass is kept on the pose path. It would keep X–H lengths
between the endpoint values; it would not constrain angles or torsions.
Recommendation: add it as an additional `CoFrameResidualPolicy` member in a
separate change with its own tests. No signature change is needed.

**Contact-aware pose adjustment.** The package has contact evaluation
(`geometry.contacts`, `periodic_clash_diagnostics`) and, in the kinematics
framework, contact rules shared by a path objective and an independent
validator. CoFrame uses none of them. Moving a pose away from a contact
couples molecules, needs contact rules and an objective, and turns the
initializer into an optimizer. That is the role of the kinematic path
optimizer. Recommendation: keep pose adjustment out of CoFrame. A sampled
contact report on CoFrame frames, built on the existing contact functions,
would be a reasonable separate addition; it would report sampled clearance
and would not certify the path between frames.

## Baselines

A quantitative comparison of Cartesian interpolation, rigid CoFrame,
conformational CoFrame, IDPP, geodesic interpolation, and molecular or
fragment SLERP on shared endpoints belongs to the baseline protocol of the
KinePath benchmark and is not part of this note. This package contains
`refine_idpp_path` for IDPP. It contains no internal-coordinate geodesic
interpolation and no implementation of the published hybrid cell and
fragment-SLERP method; a comparison would have to use the public code of
those methods. No comparative result is stated here.

## Prior art

- Goncharova and Hoja, *J. Chem. Phys.* **163**, 164127 (2025),
  <https://doi.org/10.1063/5.0285417>: hybrid cell interpolation with
  molecular and fragment SLERP for molecular-crystal NEB.
- Smidstrup et al., *J. Chem. Phys.*
  **140**, 214106 (2014), <https://doi.org/10.1063/1.4878664>: image
  dependent pair potential (IDPP).
- Zhu, Thompson, and Martínez, *J. Chem. Phys.* **150**,
  164103 (2019), <https://doi.org/10.1063/1.5090303>: geodesic interpolation.

## Constants

`molcrys_kit/constants/coframe.py` holds the thresholds named above:
`COFRAME_ENDPOINT_TOLERANCE_A`, `COFRAME_RESIDUAL_SHAPE_TOLERANCE_A`,
`COFRAME_MAPPING_DEGENERACY_RMSD_A`,
`COFRAME_ROTATION_NEAR_PI_TOLERANCE_RAD`,
`COFRAME_STEREO_MIN_NORMALIZED_VOLUME`, `COFRAME_STEREO_CENTER_DEGREE`,
`COFRAME_MIN_CELL_VOLUME_A3`, `COFRAME_FIXED_CELL_LATTICE_TOLERANCE_A`,
`COFRAME_DEFAULT_MAX_ISOMORPHISMS`, and the metadata key and algorithm names.
