# Variable-cell crystal correspondence

`enumerate_crystal_correspondences` relates two `MolecularCrystal` endpoints
whose cells differ in setting or in shape. It answers four questions, one per
level, and keeps the alternatives at every level instead of choosing one:

| Level | Question | Candidate |
|---|---|---|
| Cell | Which integer change of basis `B` (`det B = +1`) makes `B @ L_target` close to `L_source` up to a rigid rotation? | `CellBasisCandidate` |
| Molecule | For that cell, which one-to-one assignment of source to target molecules is best, second best, and so on? | `CrystalCorrespondenceCandidate` |
| Atom | For one molecule pair, which element-graph isomorphisms fit as well as the chosen one? | `MoleculeAlternatives` |
| Periodic image | For one molecule pair, which lattice translations of the target molecule are about as close as the nearest? | `MoleculeAlternatives` |

The result is a bounded, ordered `CrystalCorrespondenceSet`. It is an audit of
what relates the two endpoints, not a path: nothing is generated, no unique
physical path is selected, and no energy or force is evaluated.

```python
from molcrys_kit.operations import (
    CellCorrespondenceConfig,
    apply_cell_basis,
    enumerate_crystal_correspondences,
)

result = enumerate_crystal_correspondences(
    source,
    target,
    config=CellCorrespondenceConfig(max_cell_strain=0.15, max_candidates=8),
)
if result.report.truncated:
    print("more candidates exist than were returned")
for candidate in result.candidates:
    basis = candidate.cell.matrix              # L_candidate = B @ L_target
    matches = candidate.correspondence.molecule_matches
    ambiguous = candidate.ambiguous_molecules  # equal atom mappings or images
    print(candidate.cell.strain_norm, candidate.assignment_cost, ambiguous)
target_in_basis = apply_cell_basis(target, result.candidates[0].cell)
payload = result.to_dict()                     # JSON-serializable audit record
```

The example assumes `source` and `target` already exist.

## What a candidate carries

- **Cell.** `matrix` is the integer basis change. The search runs between the
  Minkowski-reduced settings of the two cells and composes the result back, so
  writing either crystal in another basis does not change which lattices are
  found. `strain_norm` is the Hencky
  strain, the Euclidean norm of the logarithms of the singular values of the
  deformation gradient (`principal_strains`); it does not depend on how either
  cell is oriented. `lattice_rotation` is the proper rotation `Q` for which
  `aligned_lattice = (B @ L_target) @ Q.T` is the candidate cell in the source
  Cartesian frame, and `volume_ratio` compares the two cells.
  `within_strain_tolerance` is false only for a basis the caller supplied.
- **Molecules.** `correspondence` is the `CrystalCorrespondence` that
  `build_symmetry_path_plan` produces: for each source molecule, its target
  molecule, atom mapping, image shift, proper rotation, centre-of-mass
  translation, mass-weighted RMSD and largest bond relative error. The cell's
  own alignment `Q` is applied to `proper_rotation`, the image shift counts
  translations in the candidate basis, and the translation is measured in the
  mean of the source lattice and the aligned candidate lattice. For equal cells
  that is the fixed-cell rule. `assignment_cost` and `assignment_cost_gap` rank
  the assignments of one cell with the planner's own cost.
- **Atoms and images.** `alternatives` has one `MoleculeAlternatives` per
  matched pair: the atom mappings whose centred RMSD is within
  `mapping_degeneracy_rmsd_angstrom` of the chosen one (the chosen one first),
  their number, and the lattice translations whose displacement exceeds the
  shortest by at most `image_window_angstrom`. `atom_mapping_count` is the
  number discovered; it is the total only when `atom_mapping_count_complete`
  is true. `atom_mappings_truncated` is true when the returned mappings are
  not that discovered set, including a cut at `max_atom_mappings`.
  `uniqueness` is `unique` only after a finished search with one mapping and
  one image, `ambiguous` when more than one was found, and `unknown` when the
  search did not finish. `is_unique` is true only for `unique`.
  `ambiguity_evidence` is `complete_search` when that ambiguity was established
  by a finished mapping search, and `discovered_prefix` when `max_isomorphisms`
  stopped the search: the extra mappings are near the best RMSD in the prefix
  already seen, which does not certify that the global optimum is degenerate.
  A cap never certifies the optimum.
  Which of several equally good mappings is listed first follows the planner's
  strict minimum, so round-off can change it; compare the set of mappings, not
  the first entry.
  `ambiguous_molecules` lists the ambiguous pairs;
  `unresolved_molecules` lists the unknown ones.
- **Rigid reachability.** The planner raises `RigidReachabilityError` for a pair
  that needs non-rigid deformation. The enumeration reports instead:
  `rigid_reachable` and the largest RMSD and bond error say whether every pair
  meets `RigidReachabilityTolerance`, and the candidate stays in the list.

The order of `candidates` is deterministic (cell strain, then distance of the
basis from the identity, then assignment cost); cells given in
`basis_matrices` keep the order the caller gave. It is not a recommendation;
every candidate carries what is needed to rank the family differently.

## Bounds and truncation

Every bound is a field of `CellCorrespondenceConfig`, and the defaults live in
`molcrys_kit.constants.cell_correspondence`. A search that reaches a bound says
so in `CorrespondenceSearchReport` instead of dropping candidates silently:

| Bound | Reported by |
|---|---|
| `max_basis_entry` (entries of the change between the reduced cells) | not detected: it defines which bases are searched, so an empty result does not prove that none exists beyond it |
| `max_cell_candidates` (cells kept after the strain filter) | `cells_truncated`, `cells_within_strain_tolerance` (an explicit basis outside the strain bound is evaluated and not counted) |
| `max_assignments_per_cell` | `assignments_truncated_cells` (the cell ranks) |
| `max_candidates` | `candidates_truncated`, `candidates_found` |
| `max_atom_mappings`, `max_isomorphisms` | `MoleculeAlternatives.atom_mapping_count` (a total only when `atom_mapping_count_complete`), `atom_mappings_truncated`, `atom_mapping_search_truncated`, `uniqueness` |
| `max_image_alternatives` | `MoleculeAlternatives.image_count`, `images_truncated` |

`report.truncated` is true when the cell, assignment or candidate bound ended
the search; the two per-pair bounds are on each `MoleculeAlternatives`. Cells
that produced no assignment are listed in `cell_rejections` with the reason. An
enumeration that would examine more than a fixed number of basis combinations
raises `ValueError` rather than cutting the list; lower `max_basis_entry` or
`max_cell_strain`, or pass `basis_matrices` to name the cells to test.

## Relation to the fixed-cell planner

`build_symmetry_path_plan` and this module share the molecule fit, the lifting
of bonded pieces across cell faces, and the assignment cost
(`operations/_correspondence_core.py`, private). With equal cells and the
identity basis the first candidate equals the planner's correspondence; a test
pins that for finite molecules and for a periodic chain. `apply_cell_basis` is
`MolecularCrystal.transform_cell(matrix=..., wrap_mode="none")`. The basis
that `interpolate_periodic_paths` aligns the product cell to is one of the
candidate cells whenever it lies within the strain bound; a test pins this.

| Capability | Owner |
|---|---|
| Affine algebra, `LatticeBasisChange`, subgroup and coset enumeration | `structures/symmetry.py` |
| Renumbering of bonds, sites and chemistry for a new basis | `MolecularCrystal.transform_cell`, `periodic/transforms.py` |
| Molecule fit, bonded-piece lifting, assignment cost, correspondence types | `operations/symmetry_path.py`, with the functions in `operations/_correspondence_core.py` |
| Graph-isomorphism enumeration and per-pair RMSD | `operations/interpolation.py` |
| Minimum-image displacement, lattice-translation shells | `operations/_path_core.py`, `utils/lattice_mic.py` |
| Cell candidates, k-best assignments, atom and image alternatives, truncation report | `operations/crystal_correspondence.py`, `_correspondence_core.k_best_assignments` |

## Limits

- Both crystals must be periodic along all three axes and contain the same
  number of molecules. Open axes and supercell relations raise or are not
  searched; use `build_symmetry_path_plan` for open axes.
- A molecule joined to its own images by periodic contacts (a chain, layer or
  framework) is fitted only in a candidate cell equal to the source cell up to
  a rigid rotation, because its contacts fix the period. Other cells are listed in
  `cell_rejections`.
- Molecules are compared by element and bond graph. Stereochemistry is not
  checked beyond the proper-rotation fit. A search that did not finish does
  not establish that a correspondence is unique. Origin-shift search, strict
  stereochemical matching, and a kinematic-path adapter are outside this
  module.
- The module does not build a flat atom index map between the endpoints; an
  atom mapping is reported per molecule pair.
