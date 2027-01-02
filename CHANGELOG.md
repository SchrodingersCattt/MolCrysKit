# Changelog

## Unreleased

### Changed

- `Embedding` on a molecule's chemical entity now holds the current coordinates,
  not those at annotation time. Translations, rotations, perturbations and rigid
  interpolations move it with the atoms. **Compatibility:** a moved molecule gets
  a new entity object, so comparisons with `is` see a change. Stereochemical
  descriptors are carried unchanged and are not re-verified.

## 0.11.2 - 2026-12-27

### Changed

- An ordered replica writes a chosen site with occupancy 1 wherever the
  occupancies show that its place is always filled, not only where a PART or a
  special position does. Sites that stay partly occupied (a vacancy, a solvent
  of 0.75) are listed with the reason in `disorder_provenance.partial_sites`, in
  `--report` and on stderr, and no longer count as atoms too many.
  **Compatibility:** scripts relying on a chosen site's old partial occupancy
  must account for the new full-occupancy value.
- Ice rules no longer depend on PART numbers of the H. They take fully occupied
  H into account and also apply to long hydrogen bonds. A hydrogen bond left
  with two H is reported.
- `--check` lists every check it made. For `disorder` it also compares element
  counts, molecules, bonds and angles with the input and looks for two H on one
  hydrogen bond. A failure names the atoms, the numbers and the reason, and says
  that the same command will not change the result. A structure without hydrogen
  in the input no longer fails for it.

### Fixed

- Molecules and ions on sites of high symmetry (each orientation down to 1/48)
  are assembled from one orientation and turned so that neighbours do not
  collide. Before, they could lack atoms or be put together from several
  orientations. Molecules across a symmetry element whose listed atoms carry
  PART numbers only in part are covered as well.

## 0.11.1 - 2026-12-25

### Fixed

- Disorder resolution of high-symmetry cells with thousands of partly occupied sites is 2 to 5 times faster than in 0.11.0, with the same result. `mck io info` and `mck io molecules` are faster on such cells too.
- Ice rules also apply to H sites with PART numbers, where these only restate the two positions of one proton. Otherwise a warning gives the reason.
- Returned replicas are checked for overlapping atoms, including periodic images and fully occupied sites, and a warning names the closest pair.
- Long disorder calculations report their stage on stderr.

## 0.11.0 - 2026-12-25

### Changed

- **Occupancies of merged sites change, for every reader of a CIF** (the viewer
  included). Where symmetry expansion merges more images of a partial atom than
  its declared `_atom_site_site_symmetry_order` (a coordinate printed on a
  mirror it is just off), the merged atom takes `occupancy * images / order`.
  Rows of one orbit that each list a share of a site are added up where
  `_chemical_formula_sum` times Z confirms it.
- **Default results of the disorder resolver change.** All methods choose an
  alternative of a disordered place as a whole, so anions, CF3 groups and
  solvents are no longer assembled from two orientations.
- Among equally occupied alternatives the resolver takes those that give each
  element the count the occupancies state, and completes partly occupied H
  shells. NH4+ on an inversion centre keeps four H, and a half NO, half CN
  ligand pair gives one of each with `coupled=False`.
- `random` and `enumerate` rank candidates by the same check that reports
  `composition_findings` and return only the best rank found, each structure
  once. Every `random` draw is repaired to the counts the occupancies fix.
  `enumerate` drops candidates of another composition instead of repeating its
  first replica, and warns when fewer than requested remain.
- Where SciPy is available, the resolver also chooses all partly occupied
  sites in one integer program, and takes that structure where the
  step-by-step one has a resolver fault or a row or element count off that the
  program gets right without doing worse in any check. It has no
  time limit, so results do not depend on machine speed. The `desktop` extra now
  asks for SciPy 1.10; without SciPy the skipped step is warned about.
- `scan_cif_disorder` now assigns a site that is both a listed atom and a
  symmetry image of another row to the row that lists it. This changes PART,
  occupancy and label of such sites for every read, not only in the resolver.
- An isolated disordered molecule with a part on a special position (a
  thiocyanate with its carbon on a mirror) keeps one orientation as listed. A
  replica whose partly occupied atoms are not at the listed distances raises
  `ReplicaGeometryWarning` and records `geometry_findings` in its provenance.
- With `coupled=False`, positive PARTs of two symmetry copies no longer exclude
  each other where they share no contact and no bonded atom (half N, half CH at
  both ends of a centrosymmetric molecule).

### Added

- `ReplicaInputWarning`: differences that come from a CIF contradicting itself
  or missing atoms no longer raise `ReplicaCompositionWarning`.
- Replicas are also checked against the CIF's `_geom_bond` table, the
  occupancies along each bond, the H of each moiety molecule and element totals
  that are not whole numbers.
- `ReplicaCompositionWarning` and
  `DisorderProvenance.composition_findings`: a replica that differs from the
  neighbour counts, element sums, formula or molecules of its CIF is reported
  once per call, also by `mck operate disorder` and its `--report`.
- The `operate-molecular-crystal` skill gives the common edits on its first
  page, and a new page lists the Python calls for custom edits. `mck -h` shows the
  common commands ready to run, and the `molcrys_kit` docstring points to it.
- `--check` on `mck operate disorder`, `add-h`, `desolvate` and `slab`, and
  `mck analyze edit BEFORE AFTER`, compare a written structure with its source
  and exit 1 when a check fails. The same report is available in Python as
  `molcrys_kit.analysis.check_edit`. Without `--check` the commands
  behave as before.
- `DisorderProvenance` records `random_seed`, `replica_index`,
  `requested_count` and `molcrys_kit_version` (in `to_dict()`, the
  `--report` JSON and extxyz). `random` with no seed draws one and records
  it, and `mck operate disorder --method random` prints it.

### Fixed

- CIF type symbols written all in lower case (`co`) are read as the element.
- Special-position completion of negative-PART molecules no longer moves atoms
  to the mean of a site and its image, which flattened groups tilted out of a
  mirror. Atoms keep a listed position or symmetry image, and a hydrogen off
  the mirror is not added when its parent is represented by another image.
  Only an atom bonded to two images of one site, with no listed position that
  fits both, is still set midway; the warning then blames the CIF
  (`phenethylammonium_sp_p21m.cif`, whose ring stays distorted).
- **Results for a given `random` seed change.** `method="random"` returned the
  `optimal` structure as its first replica, so a call for one structure (the
  default) always returned `optimal`, whatever the seed. Every replica is now
  an occupancy-weighted draw.
- Sites flagged `_atom_site_calc_flag dum` (ring centroids) are not read as
  atoms; such files failed with `KeyError: '.'`.
- `random` no longer returns the same structure twice (formula filtering
  sampled with replacement, and unsound draws were replaced by the first
  replica). It can now return fewer than `generate_count`, with a warning.
  Unsound NH4 draws are counted as NH4 molecules.
- `write_cif` keeps the handedness of a crystal whose cell is left-handed. It
  was read back as the mirror image, with chiral molecules turned into their
  enantiomers. 0.10.1 fixed this for slabs only. A symmetry (`asu`) or
  statistical CIF of a left-handed cell now raises an error instead.
- Two symmetry images of one PART that are both fully occupied and do not overlap (a ring across a mirror) are both kept; a replica that loses a full site with nothing in its place now warns.

## 0.10.1 - 2026-12-23

### Added

- `identify_molecules` accepts `bond_filter(i, j)`, which vetoes individual
  bonds, for callers that stored the grouping identifiers per atom. The default
  is unchanged.
- `group_disorder` (experimental, `molcrys_kit.analysis.disorder`) returns
  which partially occupied sites form which alternative of which assembly, the
  bonds that remain with their periodic images, and the conflicts found. CIF
  disorder groups are used as written; groups of different assemblies that
  hold atoms too close to coexist exclude each other and are merged; only
  partial sites without a group are inferred from geometry, with uncertain
  assemblies marked `ambiguous`.
  `DisorderGrouping.identify_molecules` builds molecules from those bonds. No
  existing function or default changes: the solver, replicas, policies and
  `identify_molecules` behave as before.

### Changed

- The `vacuum` of the slab builders is the minimum gap between the outermost
  atoms of the slab and of its periodic image. It was added to the number of
  layers times the interplanar spacing, so tall molecules on closely spaced
  planes left less vacuum than requested, or overlapped their own image. Cells
  that already had the requested gap are unchanged.

### Fixed

- Disorder resolution orders proton-disordered hydrogen-bond networks (ice,
  hydrates, hydroxyl rings: half-occupied H near both ends of O-H...O contacts,
  no disorder groups) under the ice rules. Before, the replicas could hold HO
  instead of H2O or drop O atoms. `random` and `enumerate` return distinct
  orderings, `IceRuleError` reports an infeasible network or an exhausted
  search, and the cell dipole is not constrained. Structures without such a
  network are processed as before.
- `add_hydrogens` places the two H on a terminal sp2 atom (`=CH2`, amide or
  aniline `NH2`) in the plane of the atom it is bonded to. The plane was taken
  from the Cartesian z axis, so the H could be twisted out of the double-bond
  plane by an angle that depended on the orientation of the molecule.
- Slab builders return a right-handed cell. For some planes the cell was
  left-handed, and because a CIF stores no handedness the written slab was read
  back as its mirror image, with chiral molecules turned into their enantiomers.

## 0.10.0 - 2026-12-17

### Added

- `enumerate_crystal_correspondences` relates two fully periodic molecular
  crystals whose cells differ in setting or shape, and returns a bounded,
  ordered set of candidates at four levels: integer cell basis changes (with
  Hencky strain and the aligning rotation), global molecule assignments (the k
  best), equally good atom mappings, and nearby periodic images. Each candidate
  carries its errors and whether it meets the rigid tolerance, and
  `CorrespondenceSearchReport` states every bound that truncated the list. It
  selects no path. With equal cells and the identity basis the first candidate
  equals the correspondence `build_symmetry_path_plan` builds. The cell search
  runs between Minkowski-reduced settings, so writing either crystal in another
  basis does not hide a match.
  `apply_cell_basis` renumbers a crystal into a candidate basis. See
  `docs/variable-cell-correspondence.md`.

### Changed

- The molecule fit, the lifting of molecules bonded across cell faces and the
  assignment cost that `build_symmetry_path_plan` defined privately moved to
  the private module `operations/_correspondence_core.py`, which the new
  enumeration also uses. Behavior and public signatures are unchanged.

### Fixed

- `check_intramolecular_overlap` builds its neighbour list with the caller's
  `vdw_scale`, so a scale above the default can see contacts the default
  cutoff used to drop. A one-atom periodic repeat is checked for a covalent
  contact with its own image. An isolated atom whose degree is zero is still
  not an exact-degree failure. The scale must be finite and at least zero;
  zero turns the overlap floor off.
- `CellConstraintSet.check`, `project`, `check_path` and
  `VolumeRatioBound.accepts_trace` reject a tolerance that is not finite and
  non-negative, including when `check_path` is given a valid `SamplingSpec`.
  A NaN tolerance used to compare false and report a violated state as
  unchanged or satisfied. `project(max_iterations=...)` requires a positive
  integer. A converged Dykstra projection is feasible within the tolerance;
  the last sweep's movement is not a bound on the distance to a nearest
  feasible point.
- `MoleculeAlternatives.is_unique` is true only when `uniqueness` is
  `unique`: the atom-mapping search finished and one mapping and one image
  were found. Several discovered solutions are `ambiguous`. An unfinished
  search, including a molecule fitted only through periodic contacts, is
  `unknown`. `atom_mappings_truncated` is set when `max_atom_mappings` omits
  discovered mappings. `atom_mapping_count` is the number discovered, and is
  the total only when `atom_mapping_count_complete` is true. An explicit
  basis outside the strain bound is not included in
  `cells_within_strain_tolerance`.
- `get_surface_basis` finds a basis for every plane. Planes with a negative `l`
  and an `h` or `k` of magnitude 3 or more, such as (-3, 0, -1) or (0, -4, -1),
  raised `ValueError` ("Could not find a suitable stacking vector"); eight of
  the 728 planes with indices from -4 to 4. Results for the other planes are
  unchanged.
- `optimize_kinematic_states` and `optimize_kinematic_path` report an exhausted
  `max_wall_seconds` when the clock reading equals the deadline, as the solver
  and the interval scanner already did. A zero budget used to run on when the
  clock had not ticked since the call started (Windows `time.monotonic`
  advances in 15.6 ms steps; 145 of 300 zero-budget calls ran on).
- `rotation_to_axis_angle` resolves small angles. A rotation of 1e-8 rad used
  to read as zero, and the round-off of an identity matrix as an angle of up to
  5e-8 rad about an arbitrary axis, which made `interpolate_coframe` of a
  molecule onto itself fail its endpoint check for some positions in the cell.
  Angles just short of π keep the sense of the turn, down to about 1e-14 rad
  from a half turn.
- `se3_exp`, `se3_log` and the SO(3) Jacobians behind the `se3_screw` path keep
  a translation exact for small rotations. `(1 - cos t) / t²` is zero for
  `t < 1.5e-8`, so a rotation of 1e-8 rad moved a 10 Å translation by up to
  4e-8 Å, and `interpolate_coframe(mode="rigid")` missed its end structure by
  twice `COFRAME_ENDPOINT_TOLERANCE_A`. The inverse Jacobian also lost digits
  just short of a half turn (an error of 7e-9 at 1e-8 rad from it).
- The base image reported by `search_path_detours` is the image `lift_path`
  chooses for that segment, including the lifting search margin. Images from
  the wider detour shell are alternatives and do not replace that base.
  `max_shell_evaluations` bounds the lattice-shell walk; `max_evaluations`
  still bounds only whole-structure scores.
- Molecule and atom edits keep the graph offsets of bonds recovered
  after ASE wrapping. Rotations use the intact finite molecule's centroid
  or centre of mass. Bond roles survive coordinate changes and replication.
- `generate_vacancy` and `carve_void` keep the periodic contacts of the
  molecules they leave. Removing a guest used to drop the bonds of a chain
  across the cell.
- Slabs keep the contacts of periodic components that stay inside them, and the
  layers those join form one molecule. Bonds ending at a surface are left out
  with a warning; `metadata["slab_dangling_bonds"]` counts the bond ends this
  leaves open on atoms kept in the slab, one for each contact a surface cuts.
  Slab generation and crystal reorientation warn when they omit chemistry.
  Both keep finite contacts recovered with custom ASE bonding thresholds.
- `transform_crystal_fractional` turns the contacts, graphs and chemical
  entities with the molecules. A rotated chain used to keep the old lattice
  translation, which stretched its bonds across the cell. For an inversion or
  mirror it also swaps the stored tetrahedral parity tokens (`@` and `@@`), which
  used to describe the mirror image's opposite hand. An operation that carries a
  periodic axis onto a non-periodic one now raises `ValueError`; it used to
  leave bond images on an axis the crystal is not periodic along.
  Open coordinates remain unfolded. Alternative chemical assignments follow
  the same symmetry operation as their molecules.
  `build_symmetry_path_plan` now refuses a rotation that would turn the period
  of a periodic component: a chain may still turn about the direction it
  repeats along, a layer or framework may not turn. Finite molecules can
  rotate across a cell face after the planner unwraps them for the fit.
- `assemble_replica_supercell` replicates chemical entities as `get_supercell`
  does, under the atom IDs of the copies, and reports those it leaves out. The
  entities used to keep the IDs of the source, so the result could not be read
  back from `to_ase`. `create_supercell` keeps the chemistry report alongside
  the input metadata and build history.
- `SiteRecord.image_shift` agrees with `BondRecord.right_image_shift`. With
  atoms outside the home cell, as from `from_ase` input, or after atoms were
  moved across a cell face, the two could not rebuild the bond vector.
  Contradictory image constraints now raise an error, and stale vectors
  produce a warning. Serialized contacts follow ASE lattice basis changes.
  Standalone fragments and asymmetric-unit copies keep independent bond
  endpoints after insertion, extraction and edits in a larger crystal.
- `annotate_chemistry` no longer counts a lattice vector twice for a bond that
  crosses a cell face. `ChemicalBond.atom2_image_shift` is now counted from the
  unwrapped `Embedding` instead of copied from `BondRecord.right_image_shift`,
  which also corrects the bond lengths seen by `infer_chemistry`. A bond record
  that does not match the coordinates now raises `ValueError`.
- Stored bond vectors follow the atoms through perturbation, rotation,
  translation, bond rotation, path interpolation, hydrogen conformer rotation,
  replacement clash rotation, `reorient_crystal` and `transform_cell`, including
  molecules whose coordinates lie outside the home cell.
- Stored bond records are re-pointed when atoms are added or molecules dropped.
  After `add_hydrogens` they could attach a contact vector to the wrong pair of
  atoms.
- Hydrogens added by `add_hydrogens` are bonded to the atom they were placed on,
  in the molecule graph and in the bond records. Before, they had no bonds. The
  result also keeps the input's bonds instead of perceiving them again from
  geometry, which gave periodic components spurious contacts.
- `add_hydrogens` no longer over-hydrogenates periodic components. H counts and
  directions now include the contacts across cell boundaries, taken from the
  bond records. In these components, cycles longer than 8 atoms are not treated
  as rings, and `optimize_torsion` leaves the placed H alone.
- `get_supercell` keeps the contacts of periodic components. Their replicas that
  a contact joins now form one molecule, instead of one molecule per cell with
  the bonds between cells missing.
- `assemble_replica_supercell` keeps the contacts of periodic components in the
  same way. A contact between two cells that the selected replicas do not
  determine is left out with a warning. Replicas which unwrap a periodic
  component differently no longer place two atoms on one site.
- `to_ase` and `from_ase_atoms` keep the contacts that cross a cell boundary.
  They were kept only for molecules that also had a self or parallel contact.
- `from_ase_atoms` keeps the bonds of molecules wrapped into the cell, for
  example by `atoms.wrap()`, when they have no stored bond records or their
  atoms have left them. A bond across a cell face was lost without a warning.
  The molecule graph now stores the lattice image shift and leaves coordinates
  unchanged. Distance inference applies `bond_scale` both inside and across
  the cell and warns when it omits contacts that would close a period.
- `write_cif` names the bonded periodic image in the `_geom_bond` rows of
  periodic components. It used to point at the image nearest in the stored
  molecule, so reading the file back added bonds many angstroms long.
- `transform_cell` no longer moves a cached bond vector onto another periodic
  contact of the same atom pair, as an identity transform could. A graph-only
  bond across a cell boundary also keeps its vector and gets a re-counted
  `image_shift` when the basis vectors are exchanged or sheared. Cached vectors
  stay oriented from the lower atom index to the higher; some were reversed.
- ASE/ExtXYZ chemistry metadata records how image shifts are counted. Graphs
  saved by earlier releases are recounted from the coordinates, or rejected
  when a bond could mean more than one periodic contact. Supercell replication
  refuses the same ambiguity. A long bond is no longer replaced by its shorter
  minimum image in that recount.
- `get_bond_records` applies the `image_shift` of a bond held only by the
  molecule graph. It used to report the separation of the stored atoms.
- `write_cif` also writes contacts that only the bond records hold, such as an
  atom bonded to its own image, and `read_mol_crystal` keeps every published
  contact of an atom pair instead of the first.
- `from_ase_atoms` no longer keeps records that miss the coordinates. Periodic
  contacts follow slightly moved atoms; self or parallel contacts that cannot
  follow raise `ValueError`. Reordered or deleted atoms are found by their IDs.
- The ASE round trip keeps the bonds of disordered molecules. Perceiving them
  again from geometry bonded the alternatives of one site to each other.
- The ASE round trip of a structure annotated with periodic chemistry no longer
  raises; the periodic graphs are carried like the finite ones.
- `assemble_replica_supercell` no longer overlaps two molecules when replicas
  store one molecule in different cells.
- `transform_cell` refuses a change of basis that would move periodicity onto a
  non-periodic lattice vector.
- `transform_cell` renumbers the bond image shifts and translation generators
  of attached chemistry after a change of basis, and moves embeddings into the
  new cell. Only `rigid_fractional_com` used to update chemistry.
- After a change of basis, `transform_cell` also renumbers
  `BondRecord.right_image_shift` and `SiteRecord.image_shift`. Both kept the
  old basis, so a record could name another contact than its vector.
- `write_cif_asu` no longer drops bonds of a crystal read from a CIF. It took
  crystal-wide atom numbers for molecule-local ones.
- `get_supercell`, `assemble_replica_supercell`, `write_cif` and `to_ase` take
  contacts from `get_bond_records`. A bond held only by a graph edge's
  `image_shift`, or by a finite molecule stored on both sides of a cell face,
  was stretched, misplaced or dropped.
- `from_ase_atoms` counts the image of every chemical bond again from the atoms
  it is given. After `atoms.wrap()` or any move by lattice vectors the attached
  chemistry kept the old shifts. Bonds of atoms with their own images, and the
  translation generators of periodic graphs, follow a change of cell basis. A
  bond without one clear image now raises `ValueError`. `to_ase` stores the
  bond records of annotated structures.

### Added

- Molecular-aware lifting and segment geometry for periodic paths:
  `LiftingPlan.from_crystal` / `from_edges`, `lift_path`, and
  `search_path_detours` (with `LiftingConfig`, `DetourConfig`, `LiftedPath`,
  `DetourSearchResult`). Each finite molecule is lifted whole along a frame
  sequence, with its intramolecular bond images on their declared branches;
  an image the caller pins is used verbatim and never replaced by a minimum
  image. Segment vectors between unequal cells follow an explicit convention
  (`SegmentConvention.MEAN_CELL`, default, or `CARTESIAN`), and the metric is
  injectable (default `ArcLengthMetric`, so no existing behaviour changes).
  The detour search is separate from `interpolate_periodic_paths`: it lists a
  bounded, ranked family of end images, reports its size and truncation, and
  chooses none. No optimizer or energy is involved. See
  `docs/periodic-path.md`. Internally, the spanning-forest walk of
  `cycle_translations` is exposed as `spanning_potentials` in
  `periodic._connectivity`, and the lifting gauge reuses it; the cycle
  translations are unchanged.
- First-class sanity checks `check_intramolecular_overlap` and
  `check_covalent_degree`, with discoverable exports
  `CovalentDegreePolicy`, `DEFAULT_COVALENT_DEGREE_POLICY`, and
  `expected_covalent_degree_bounds`. The default degree policy keeps the
  strict hydrogen exact-degree rule, allows oxonium and other common
  hypervalent/main-group maxima (including perchlorate, periodate, a bridging
  fluorine and closo-borate boron), and skips metals. Both checks count contacts,
  each an atom pair with the lattice offset of its image, taken from the bond
  records. Parallel contacts to one atom count separately, a bond to an atom's
  own image counts toward both images, and coordination contacts are not
  covalent. A recorded bond exempts only its own contact from the overlap check;
  an overlap entry reports the offset as `image_shift`. The degree of an atom is
  the same in the repeat unit and in a supercell.
- Composable cell-deformation constraints in `molcrys_kit.kinematics`
  (`VolumeRatioBound`, `TotalLogStrainBound`, `PrincipalStrainBound`,
  `ReferenceAxisShear`, `ReferencePathDeviation`, `CellConstraintSet`). One
  definition gives a state check, a projection that reports whether a feasible
  point was reached, `KinematicConstraint` rows with analytic derivatives for
  the existing optimizers, and serializable diagnostics. `check_path` verifies a
  cell curve separately over the control nodes, the continuous curve and the
  derived chords of one chart (log strain or lattice), and every verdict states
  its evidence (nodes, analytic, or sampled with the declared gap and tolerance)
  and what it does not imply. `IntervalContactOptions.volume_ratio_bounds` keeps
  its behaviour and options and now uses the shared `VolumeRatioBound`. See
  `docs/kinematics.md` section 7.2.
- `MolecularCrystal.transform_cell` and `mck operate transform-cell` accept
  `position_mode="rigid_fractional_com"`: each finite molecule or ion keeps its
  intramolecular Cartesian vectors and its mass-weighted fractional centre of
  mass. Periodic components, unresolved disorder, and malformed or
  contradictory bond records are refused.
  `check_cell_integrity` reports centre-of-mass drift, intramolecular change,
  and short contacts for this mode. A CIF written from such a result is read
  back with its bond table as the complete connectivity, so new contacts do not
  merge molecules; if that table does not reproduce the declared molecules,
  reading fails unless bond perception is requested. The two existing modes are
  unchanged.
- Experimental disorder decision model. `build_disorder_model` lists the
  decisions, alternatives, and symmetry orbits that `method="enumerate"`
  multiplies out. `DisorderModel.enumerate` applies `AllowedAlternatives`,
  `ExcludedAlternatives`, `HomogeneousOrbit`, and `CoupleDecisions` before the
  product is formed. Each replica records the requested assignment, the
  assignment its kept sites realize, and whether the constraints still hold
  (`DisorderProvenance.requested_assignment`, `realized_assignment`,
  `constraint_status`). `optimal`, `random`, and `enumerate` are unchanged. See
  `docs/disorder-decisions.md`.
- Disorder policy for site-centred ligand shells and, when requested, for
  molecule identification. `disorder_realizations` exposes the same rules.
  `find_polyhedra` records `disorder_policy` and `disorder_component_ids`.
  `center_molecule_index` and `shell_molecule_indices` are indices into the
  parent molecule list (a realization does not invent a new molecule index).
- `mck analyze sanity-check` takes `--resolve-disorder` (with `--strict-formula`
  and `--independent-assemblies`) and warns when partial-occupancy sites were
  checked. Each frame of its JSON report gains `partial_occupancy_sites` and
  `disorder_resolved`.

### Changed

- **Compatibility.** `check_bond_distances` no longer fails because of an
  intramolecular overlap or a covalent-degree violation, and it no longer
  returns `intramolecular_nonbonded_contacts` or `hydrogen_degree_violations`.
  `passed` is true when every perceived bond length lies inside
  `[min_factor, max_factor]` times the sum of covalent radii. Those two
  diagnostics are now `check_intramolecular_overlap` and `check_covalent_degree`.
- Default covalent-degree maxima for phosphorus and arsenic are 6, and
  antimony is listed at 6, so octahedral hexafluoride anions of the
  pnictogens are admitted the same way as sulfur hexafluoride.

- `find_polyhedra` defaults to `major` for the central site. Alternative
  orientations are not fused into the moiety or the centre, so a disordered
  cation can match a real ligand shell. Ordered structures are unchanged.
  Callers who want the previous unfiltered centre pass
  `disorder_policy="as_refined"`.
- Shell vertices use the major ligand component under every policy, including
  `exclusive` and `as_refined`. A minor ligand position is not an extra vertex.
- `identify_molecules` and `identify_molecule_indices` accept `disorder_policy`
  but still default to `as_refined`. They do not drop refined atoms unless the
  caller passes `major` or `exclusive`. `read_mol_crystal`,
  `MolecularCrystal.from_cif`, and `MolecularCrystal.from_ase` keep that same
  default.
- Substitutive names that were previously treated as canonical and are not
  the standard spelling now fail closed. In particular `hex-2-one` is
  rejected; the canonical ketone name is `hexan-2-one`.
- Retained parents replace earlier non-retained spellings: `pyridine`,
  `naphthalene`, `furan`, `thiophene`, and `pyrrole`. Benzene polyols use
  the hydroxy suffix (`benzene-1,2-diol`). Monosubstituted ethane omits the
  locant (`chloroethane`). Nuclide labels use `(13C)methane` and
  `(2H4)methane`.
- Older spellings that still denote the same graph are accepted only as
  documented aliases, including `1,2-dihydroxybenzene`, `1-chloroethane`,
  `1-azabenzene`, and `(13C1)methane` for `(13C)methane`.
- Repeated identical nuclides use one grouped label, `(1,2-13C2)ethane`.
  Unbranched polyene configuration uses locants, `(2E,4E)-hexa-2,4-diene`.
  Quinoline is the retained name of that fused system. A compound prefix
  such as `(2,4-dimethylphenoxy)` is alphabetized with its multiplier, ahead
  of `trihydroxy`.
- The same compound-prefix order applies to acyclic parents:
  `3-chloro-2-(2,4-dimethylphenoxy)propanoic acid` and
  `3-bromo-2-(2,4-dichlorophenoxy)propanoic acid`.
- Isoquinoline, quinoxaline, quinazoline, and quinolinium are retained
  parents, and a substituent does not replace quinoline with a von Baeyer
  name (`2-methylquinoline`). Other mancude benzo-azines are not named as
  azabicyclo pentaenes.
- Nuclide locants on an unsubstituted alkane follow the chain.
  `(1,3-13C2)propane`, `(2-13C)propane`, and `(1,4-13C2)butane` are not
  rewritten as a different isotopologue.
- OpenSMILES `@`/`@@` keeps a bracket hydrogen in notation-neighbour order,
  and directional bonds are compared after both slashes point outward.
  Equivalent traversals therefore keep one `R`/`S` or `E`/`Z` name.
- N-alkyl formamides, alkyl isocyanates, alkyl hydroperoxides and peroxyls,
  and dialkyl sulfur links use the alkane stem table in both directions
  (`N-propylformamide`, `(butylsulfanyl)pentane`, `hexyl hydroperoxide`).
- Substitutive fragment naming reuses one CIP assignment per entity. Peptide-sized
  graphs no longer repeat that assignment once per substituent.
- `E`/`Z` from OpenSMILES directional bonds is read on the CIP-senior ligand of
  each alkene end. `C/C(F)=C/C` and `F/C(C)=C\C` are one stereoisomer and now
  share `(2Z)-2-fluorobut-2-ene`; the first was previously labelled `E`. A name
  with `E`/`Z` is parsed back with the same rule.
- A chain with only prefix substituents keeps its double bonds in the parent.
  `CC(F)=CC` is `2-fluorobut-2-ene`; the non-strict result was previously the
  alkane name `2-fluorobutane`. A chain with a triple bond is refused instead
  of being named as saturated.
- N-substituted amides are named by one rule for any unbranched alkanamide
  parent and any combination of unbranched alkyl, `alkan-n-yl`,
  `hydroxymethyl`, and `phenyl` on nitrogen (`N-ethyl-N-methylformamide`,
  `N,N-dimethylacetamide`, `N-phenylacetamide`). Two hydroxymethyl groups are
  `N,N-bis(hydroxymethyl)`; `N-(propan-2-yl)formamide` replaces the earlier
  aldehyde-style name `1-[[propan-2-yl]amino]methanal`.

### Notes

- Labelled disorder assemblies are exclusive as a whole. Unlabelled PART labels
  are split into local clusters first, so a distant site that reuses a label
  keeps its own majority orientation.
- Occupancy-only atoms are alternatives when their values sum to at most 1.10
  and they cannot share one covalent shell. Metal–ligand contacts do not count
  toward that shell. At or below that sum a tight angle splits the pair, even
  when the atoms are within a bond; above it they coexist. Bridging metals and
  a bonded ring whose occupancies sum to more than 1.10 stay intact. An
  ordinary split substituent (sum at most 1.10) keeps one position.
- Equal occupancies are split into whole orientations with one element
  composition. Radii are distance/bond-cutoff (standard deviation at most
  0.08), so a mixed hydrogen/chlorine shell is one orientation and an all-hydrogen
  subset of that shell is not. A 0.2 Å shifted copy stays within the 10° angle
  slack. A wider shift keeps the one regular orientation and warns. A class
  with no ordered anchor is split only into whole connected copies. A centre
  plus its nearest atoms is never returned. If the copies cannot be separated
  cleanly, the class stays whole and warns. `exclusive` flips one family at a
  time rather than the Cartesian product of independent sites.
  `UnresolvedDisorderWarning` is one per `disorder_realizations` call; shell
  searches and structure reads group those into one warning. Fully ordered
  structures do not warn. Shell size uses the element maximum only as an upper
  bound; equal occupancy `1/k` uses `|pool| / k` when that is smaller.
  Directions within 35° are one vertex.
- Negative PART labels, including one group inside a labelled assembly, are
  split into orientations around the ordered centre. Partial ligands of an
  ordered metal are split the same way. Several groups in one labelled
  assembly stay exact.
- Atom-level distances use the periodic minimum image, and shell vertices
  follow the major-ligand rule for unlabelled as well as labelled disorder.
- Bond cutoffs are cached per element pair and neighbour searches use one
  spatial query. Molecule-level grouping on a long chain stays near-linear.
  Atom-level searches on a large crystal score each shell in one array pass
  rather than once per substituent pair.
- Defaults in `DISORDER_CONFIG`: `OCCUPANCY_SUM_TOLERANCE` 0.10,
  `OCCUPANCY_MIN_SIMULTANEOUS_ANGLE_DEG` 80,
  `OCCUPANCY_ORIENTATION_STD_SLACK_DEG` 10,
  `OCCUPANCY_ORIENTATION_STD_GAP_DEG` 6,
  `OCCUPANCY_ORIENTATION_RADIUS_STD_FRACTION` 0.08,
  `OCCUPANCY_SAME_VERTEX_ANGLE_DEG` 35,
  `OCCUPANCY_MAX_ORIENTATION_COMBINATIONS` 20000.
