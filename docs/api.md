# MolCrysKit API & Capabilities

> Compact index for users and AI agents. This is not a full API reference.
> For exact parameters, read source docstrings. For worked examples, see
> [Tutorials](tutorials.md).

## Core Concepts

- `MolecularCrystal` is the central object for most workflows.
- The core install is NumPy, NetworkX, and Click (`pip install molcrys-kit`). `pip install "molcrys-kit[desktop]"` adds SciPy, ASE, pymatgen, spglib, and defusedxml. CIF reading, special-position clustering, and CIF and plain molecular XYZ export run on the core install. POSCAR and ExtXYZ export and Mercury `.mryx` import need the desktop extra. `molcrys_kit.compat` is a private fallback for the core install, not a public ASE or pymatgen API. Its periodic distances and neighbor images are minimum images on a general cell, including coordinates that already lie several cells from the origin.
- Typical flow: CIF/ASE → `MolecularCrystal` → operation or analysis → writer.
- Operations return new objects; treat inputs as immutable unless a docstring says otherwise.
- Use `import molcrys_kit as mck`; common entry point: `mck.read_mol_crystal(path)`.
- Public symbols are grouped below by task. Details live in source docstrings.

## Capability Map

| Task | Entry point | Input | Output | More detail |
|---|---|---|---|---|
| Parse CIF | `mck.read_mol_crystal` | CIF path | `MolecularCrystal` | source docstring |
| Round-trip ASE atoms | `MolecularCrystal.to_ase`, `MolecularCrystal.from_ase_atoms` | Crystal or ASE atoms with molecule indices | ASE atoms or crystal | Keeps input coordinates and restores wrapped finite bonds. Keep bond records for periodic networks. |
| Convert pymatgen Structure | `to_pymatgen_structure`, `from_pymatgen_structure`, `MolecularCrystal.to_pymatgen`, `MolecularCrystal.from_pymatgen` | `MolecularCrystal` / `Structure` | `Structure` / `MolecularCrystal` | preserves occupancy; source docstring |
| Read Mercury stored sites | `read_mryx_atoms`, `read_mryx` | MRYX path, optional index | ASE Atoms or MolecularCrystal (or list) | [Mercury import](mryx.md) |
| Read CIF symmetry | `read_cif_symmetry` | CIF path/text | `CrystalSymmetry` | source docstring |
| Read crystallographic observations | `molcrys_kit.model_building.read_cif_observations`, `molcrys_kit.refinement.shelx.read_shelx` | structural CIF or SHELX `.ins`/`.res` | source ASU, raw occupancy/ADP evidence, and SHELX diagnostics | [Model building](model-building.md) |
| Review ASU coordinate and occupancy hypotheses | `molcrys_kit.model_building.propose_coordinate_edits`, `molcrys_kit.model_building.infer_site_hypotheses` | observed sites with explicit image targets or allowed site choices | fixed-symmetry coordinate proposals or feasible occupancy ranges | [Model building](model-building.md) |
| Compare fixed diffraction predictions | `benchmarks.model_building.reflections.compare_predictions` | ordinary HKLF 4 observations and supplied calculated intensities | baseline-relative scores and tied ranks | [Reflection benchmark](../benchmarks/model_building/README.md) |
| Parse CIF (class) | `MolecularCrystal.from_cif` | CIF path, `use_asu_first=` | `MolecularCrystal` | source docstring |
| Identify molecules | `identify_molecule_indices`, `identify_molecules` | ASE/CIF-derived structure | molecule indices or molecules | `disorder_policy` defaults to `as_refined` (no atoms dropped). `major` and `exclusive` are explicit. `explicit_bonds_only=True` skips distance perception, which the CIF reader uses for [rigid-transform output](tutorials.md#writing-the-result) |
| Export renderer-ready structure | `MolecularCrystal.get_site_records`, `MolecularCrystal.get_bond_records` | `MolecularCrystal` | immutable records with consistent relative site images | [Renderer contracts](#mckstructures) |
| Bond role and connectivity regime | `MolecularCrystal.get_bond_records`, `MolecularCrystal.get_connectivity_report`, `classify_bond_role` | ASE/CIF `MolecularCrystal` | `BondRecord.role` (`covalent` or `coordination`) and molecular/extended regime | source docstring |
| Attach chemistry-domain records | `annotate_chemistry` | `MolecularCrystal` | `CrystalChemistry` | source docstring |
| Infer bond orders and formal charges | `infer_chemistry` | `MolecularCrystal` | `CrystalChemistry` with alternatives/warnings | source docstring |
| Infer bond orders for one entity | `infer_bond_orders` | `FiniteChemicalEntity` / `PeriodicChemicalEntity` | `BondOrderResult` with Hückel aromaticity, source locks, diagnostics, and alternatives | source docstring |
| Infer bond orders from arrays | `infer_bond_orders_array`, `infer_bond_orders_batch` | coordinates, elements, optional bond pairs | `BondOrderResult` / tuple of results | source docstring |
| Calibrate aromaticity geometry | `calibrate_aromaticity_geometry` | CSD-exported ring and bond observations | reviewable calibration snapshot with pair coverage and uncertainty bands | [Chemistry perception design](chemistry_perception_design.md) |
| Classify 0D--3D chemical topology | `analyze_periodic_topology` | atom ids + periodic bonds | `PeriodicTopology` | source docstring |
| Adapt a periodic graph and measure its rank | `to_periodic_quotient_graph`, `periodic_rank`, `adapt_periodic_graph` | fragment graph, chemical entity, polyhedron network, or caller edges | immutable quotient graph and integer periodic rank | [Periodic quotient graphs](periodic-graph.md) |
| Analyze periodic nets, linking, and duality | `build_periodic_site_graph`, `decompose_periodic_nets`, `analyze_periodic_net_system`; symbols via `molcrys_kit.nets.periodic_net_symbols` | crystal plus node/edge/disorder policies, an existing quotient graph, or a caller-supplied tiling | typed report `mck.net_topology/v1` with proof status, point and vertex symbols, and space-filling duality | [Periodic net topology](net-topology.md) |
| Assign coordinate stereochemistry | `assign_stereochemistry` | chemical entity + embedding | `StereoReport` | source docstring |
| Aggregate crystal stereochemistry | `analyze_crystal_stereochemistry` | crystal + chemistry + entity stereo reports | `CrystalStereoReport` | source docstring |
| Convert chemical line notation | `to_line_notation`, `from_line_notation` | chemical entity / OpenSMILES or MCK-LN | `LineNotation` / chemical entity | source docstring |
| Compare notation equivalence | `notations_equivalent` | two line-notation strings | `True` / `False` / `None` | source docstring |
| Name an entity or crystal | `name_entity`, `name_crystal` | chemical entity / crystal | `NamingResult` | source docstring |
| Convert IUPAC and SMILES (bounded subset) | `smiles_to_iupac`, `iupac_to_smiles`, `from_iupac_name` | OpenSMILES / supported IUPAC name | `NamingResult` / `LineNotation` / `FiniteChemicalEntity` | source docstring |
| Select one compact formula unit | `StoichiometryAnalyzer.select_formula_unit` | `MolecularCrystal` | `FormulaUnitSelection` | source docstring |
| List molecule inventory | `mck io molecules --json` | crystal file | JSON molecule records | `mck io molecules --help` |
| Extract molecule file | `mck io extract-molecule` | crystal file + selector | `.xyz` / `.cif` / `.extxyz` molecule file | `mck io extract-molecule --help` |
| Summarize structure | `mck analyze summary --json` | structure file | JSON composition, cell, symmetry, and disorder report | `mck analyze summary --help` |
| Report net topology | `mck analyze net-topology --json` | crystal file or JSON quotient graph | JSON rank, topology proof, linking, and duality status | [Periodic net topology](net-topology.md) |
| Transform periodic cell | `MolecularCrystal.transform_cell` | target lattice or row-basis matrix; `position_mode` `rigid_molecule`, `affine`, or `rigid_fractional_com` | molecule-safe `MolecularCrystal` copy | [Tutorials](tutorials.md#cell-deformation-with-rigid-molecules) |
| Audit periodic cell | `check_cell_integrity` | `MolecularCrystal` (+ optional reference) | integrity report with hashes and seam contacts; for `rigid_fractional_com`, short contacts and (with a reference) centre-of-mass and intramolecular drift | source docstring |
| Write structures | `write_cif`, `write_poscar`, `write_xyz`, `write_extxyz` | `MolecularCrystal` / frames | file | [ExtXYZ contact provenance](kinematics.md) |
| Typed chemical edits / packing transfer | `apply_chemical_edit`, `transfer_packing`, `write_cf0`, `RelaxationProtocol`, `StoichiometryPolicy` | ordered full cell + arbitrary roles/charges + explicit mapping/placement; cross-stoichiometry needs `StoichiometryPolicy` | atomic CF0 result or typed refusal, normalized inventory provenance, external relaxation constraints | [Chemical editing](chemical_edit.md) |
| Forward crystal construction | `prepare_construction_context`, `analyze_molecular_pose`, `construct_molecular_crystal`, `construct_statistical_disorder`, `read_statistical_disorder_companion` | cell + complete symmetry + rigid pose(s), optional typed bonds, joint constraints, formula/Z/charge contracts | ordered crystal, true-ASU or P1 CIF, versioned disorder companion | Issue #172/#198 forward contract |
| Resolve disorder | `generate_ordered_replicas_from_disordered_sites` | `MolecularCrystal` | `list[MolecularCrystal]` with `DisorderProvenance` / parent-symmetry audit | [Architecture](architecture.md), [Disorder integrity](disorder-integrity.md) |
| Inspect and constrain disorder decisions (experimental) | `build_disorder_model`, `DisorderModel.describe`, `DisorderModel.count`, `DisorderModel.enumerate` with `AllowedAlternatives`, `ExcludedAlternatives`, `HomogeneousOrbit`, `CoupleDecisions` | CIF path or `MolecularCrystal` with disorder metadata | `DisorderModel` (decisions, orbits, alternatives); `DisorderEnumeration` of ordered replicas with `DisorderProvenance.requested_assignment`, `DisorderProvenance.realized_assignment`, and `DisorderProvenance.constraint_status` | [Disorder decision model](disorder-decisions.md) |
| Assemble disorder replicas | `assemble_replica_supercell` | ordered replicas + per-cell indices | `MolecularCrystal` supercell | source docstring |
| Add hydrogens | `add_hydrogens` | `MolecularCrystal` | `MolecularCrystal` | [Tutorials](tutorials.md) |
| Generate slabs | `generate_topological_slab`, `generate_slabs_with_terminations` | crystal + Miller plane | slab(s) | [Tutorials](tutorials.md) |
| Reorient crystal | `reorient_crystal`, `get_surface_basis` | crystal + Miller direction | reoriented crystal + info | source docstring |
| Rank facets | `enumerate_bfdh_facets` | crystal/lattice | `list[BFDHFacetInfo]` | [Tutorials](tutorials.md) |
| Carve QM clusters | `ClusterCarver`, `carve_cluster` | crystal + seeds | `CrystalCluster` | [Tutorials](tutorials.md) |
| Carve topology-preserving nanoclusters | `ImplicitShape`/`NanoShape`, `ImplicitShape.bfdh`, `NanoClusterCarver`, `carve_nanocluster` | crystal + implicit shape | non-periodic `MolecularCrystal` | [Tutorials](tutorials.md) |
| Carve topology-preserving voids | `ImplicitShape`, `VoidCarver`, `carve_void` | crystal + implicit shape | periodic remainder, optionally removed cluster | [Tutorials](tutorials.md) |
| Rotate bond fragments | `partition_at_bond`, `rotate_fragment_about_bond`, `rotate_fragment_in_crystal` | molecule/crystal + bond selection | new molecule/crystal | Explicit periodic bond records keep crystal-global endpoints and image shifts when the fragment crosses a cell face. [Tutorials](tutorials.md) |
| Translate one atom | `translate_atom` | crystal + molecule-local atom + displacement | new crystal | Retains the input graph and explicit bond records (crystal-global endpoints and signed image shifts) and refreshes their vectors. No bond inference or relaxation. |
| Edit molecules | `translate_molecule`, `rotate_molecule`, `replace_molecule` | crystal + molecule index | `MolecularCrystal` | Rigid translation and rotation preserve frame metadata, non-coordinate arrays, and explicit bond-record endpoints while refreshing bond vectors and invalidating coordinate-derived data; replacement may change composition. [Tutorials](tutorials.md) |
| Analyze ring puckering | `puckering_coordinates`, `reconstruct_z_from_modes`, `find_ring_systems` | molecule + ordered ring / modes / molecule | coordinates / normal displacements / `list[RingSystem]` | source docstring |
| Defects/desolvation | `generate_vacancy`, `remove_solvents`, `resolve_desolvation_targets`, `DesolvationPlan` | crystal; a plan is valid only for the structure and selectors it was resolved from | `MolecularCrystal` or plan | source docstring |
| Interaction analysis | `find_hydrogen_bonds`, `find_pi_stacking`, `interaction_profile` | crystal | interaction records/profile | source docstring |
| Screen nonbonded contacts | `check_nonbonded_contacts` | `MolecularCrystal` or ASE atoms | pairs below an element-pair floor, independent of the molecule partition | source docstring |
| Packing/polyhedra | `find_polyhedra`, `detect_coordination_number` | crystal/ASE atoms | records/CN | `disorder_policy="major"` keeps the highest-occupancy orientation before a molecule-level shell is built |
| Polyhedron network | `molecular_polyhedron_network`, `polyhedron_network_from_shells` | crystal + central/ligand moieties, or explicit shells | one network per ordered replica | integer image shifts, Hermite translation basis, and an independent shell-boundary diff; `exclusive` stays a set of local networks |
| Collective symmetry path | `build_symmetry_path_plan`, `generate_collective_symmetry_path` | crystal + affine operation | validated rigid path | [Tutorials](tutorials.md) |
| CoFrame path initialization | `interpolate_coframe`, `CoFrameMode`, `CoFrameResidualPolicy`, `CoFrameStereoPolicy` | two `MolecularCrystal` endpoints, fixed or variable cell, optional explicit correspondence | rigid frames identical to the existing interpolators, or conformational frames that reproduce the mapped end structure; each frame records algorithm, mode, and correspondence | geometric initializer, not a path optimizer; unsupported inputs raise `CoFrameError` subclasses. [CoFrame](coframe.md) |
| Interpolation | `interpolate_crystal`, `interpolate_crystal_vc`, `interpolate_molecule`, `interpolate_pose` | two states | path/frames | rigid CoFrame and VC-CoFrame; unchanged. [CoFrame](coframe.md) |
| Sample path output | `sample_path_frames`, `UniformIndexSampling`, `UniformProgressSampling`, `PathSampling` | existing frames or a native path plus an export count | selected frames or evaluated native samples | [Path output sampling](kinematics.md#path-output-sampling) |
| Composite conformational interpolation | `interpolate_molecule_with_internal_dofs` | two `CrystalMolecule` conformers | legacy rigid + bridge-torsion/Cremer–Pople frames, or opt-in constrained isolated ring frames | [Kinematics](kinematics.md#71-flexible-monocyclic-rings-and-general-geometry-tasks) |
| Reactive initial path | `interpolate_reactive_path` | atom-mapped endpoints + rigid groups | flat ASE frames + result metadata | [Tutorials](tutorials.md) |
| Build reactive endpoints from a declared reaction | `DeclaredReaction`, `ReactiveElectronicState`, `build_reactive_endpoints`, `interpolate_reactive_endpoints` | periodic frame + explicit bond changes + charge, multiplicity, formal charges and radical sites; optional product frame with a mapping | two mapped endpoints in one cell, bookkeeping record, or a named refusal | [Reactive handoff](reactive-handoff.md) |
| Export a reactive path to an external engine | `reactive_path_to_ase_images`, `write_reactive_path_trajectory`, `read_reactive_path_trajectory`, `reactive_path_from_ase_images`, `check_reactive_bond_invariant` | `ReactivePathResult` + declared charge and multiplicity | versioned ASE images (extxyz or `.traj`) that round-trip mapping, bond changes, lambda, provenance and state | MolCrysKit does not implement NEB. [Reactive handoff](reactive-handoff.md) |
| Write a path-optimization input deck | `write_neb_input`, `register_neb_input_writer`, `check_reactive_neb_band` | handoff images + a registered engine writer | text input files; NEB consumers can check the minimum band size, endpoints, and bond invariant | [Reactive handoff](reactive-handoff.md) |
| Periodic geometric paths | `interpolate_periodic_paths` | mapped `MolecularCrystal` endpoints | screened candidates and periodic topology snapshots | purely geometric; bounded winding search |
| Molecular path lifting and segment geometry | `LiftingPlan`, `lift_path`, `LiftingConfig`, `SegmentConvention`, `search_path_detours`, `DetourConfig` | existing frames (fixed or variable cell) + a bond-graph unit plan, optional explicit images | molecule-wise continuous lifted frames, segment vectors and lengths, bounded detour candidates with a search report | geometry only: no interpolation, optimizer, energy, or implicit path choice. [Periodic paths](periodic-path.md#molecular-path-lifting-and-segment-geometry) |
| Compose mapped path layers | `PathLayer`, `compose_path_images` | base images + explicit mapped subsets | composed images + mapping diagnostics | [Path coordinates](path-coordinates.md) |
| Composable path restraints | `PathRestraint`, `DistanceCoordinate`, `AngleCoordinate`, `SignedVolumeCoordinate`, `SignedPlaneDistanceCoordinate`, `LinearCombinationCoordinate`, `PathCoordinateObservable`, `path_restraint_target`, `legacy_workflow_targets` | user-defined coordinate targets and weights | generic soft objectives for path refiners and fixed-cell kinematic IK; unsupported cell, contact, and ring mixes are refused | [Path coordinates](path-coordinates.md) |
| Build periodic fragment chains | `build_periodic_chains` | templates, connection rules, cell, and closure | `PeriodicBundle` | [Periodic chains](periodic-chains.md) |
| Validate periodic bundle | `validate_periodic_bundle` | bundle structure and sidecar metadata | integrity, graph, and periodic-distance report | [Periodic chains](periodic-chains.md) |
| Build a kinematic model | `KinematicModel.from_structure`, `KinematicModel.from_structure_pair` | structure or mapped endpoint pair | rigid or bounded-flexibility model | [Kinematics](kinematics.md) |
| Build a reaction model | `KinematicModel.from_structure_pair` with `topology_mode="conserved_skeleton"`, `ConservedSkeleton`, `ConservedBond` | explicitly mapped endpoint structures and declared periodic covalent graphs | bounded-exact conserved skeleton and image-specific contact rules | [Kinematics](kinematics.md) |
| Vary a kinematic crystal cell | `CellChart`, `CellPolicy` | reference row lattice + bounded Cartesian strain | deformed lattice and tangent derivatives | [Kinematics](kinematics.md) |
| Constrain a kinematic cell deformation | `CellConstraintSet`, `VolumeRatioBound`, `TotalLogStrainBound`, `PrincipalStrainBound`, `ReferenceAxisShear`, `ReferencePathDeviation`, `CellCurve`, `AcceptanceScope` | model or chart + bounds on volume, log strain, principal strain, reference-axis shear or deviation from a reference cell path | state check, projection with a reached/unreached status, optimizer `KinematicConstraint` rows, and per-scope path verdicts (control nodes, continuous curve, derived chords) with serializable diagnostics | [Kinematics](kinematics.md) |
| Fit generalized coordinates | `fit_state`, `KinematicModel.fit` | model + target structure or explicit coordinates | `FitResult` with residuals and distinct structure/positional status | [Kinematics](kinematics.md) |
| Constrain a periodic distance | `DistanceConstraint` | model + atom IDs + optional declared image offset | distance residual and state-lattice derivative | [Kinematics](kinematics.md) |
| Constrain kinematic symmetry | `SymmetryCouplingConstraint` | model + affine operation + mapped atom pairs | position and state-lattice metric residuals | [Kinematics](kinematics.md) |
| Build a flexible ring model | `RingPolicy`, `build_ring_model` | ordered cycle of at least three atoms + explicit bond policy | rigid chart for a fixed triangle, otherwise a Cartesian chart; full-cycle bonds and transported branches | [Kinematics](kinematics.md) |
| Build a classified ring system | `RingSystemPolicy`, `build_ring_system_model` | two or three declared cycles of at least three atoms in one fused, spiro, or bridged graph | one Cartesian body, unique bond constraints, and reference stereo guards; other topologies are refused | [Kinematics](kinematics.md) |
| Solve geometric tasks | `IKProblem`, `ObservableTarget`, `solve_kinematic_ik` | model, active DOFs, optional observables, contact and torsion regularizers | independently verified `IKResult` with per-term objective values | [Kinematics](kinematics.md) |
| Follow an observable schedule | `ObservableSchedule`, `plan_kinematic_continuation` | IK problem + target schedule, optional waypoints and adaptive subdivision | corrected samples, internal solve nodes, and typed failure reports; the certificate stays sampled | [Kinematics](kinematics.md) |
| Set or interpolate ring puckering | `set_ring_conformation`, `interpolate_ring_conformation` | ring atoms + CP target or complete endpoint | independently checked structure or sampled path | [Kinematics](kinematics.md) |
| Generate kinematic path | `interpolate_kinematic` | model + two states | `KinematicPath` | [Kinematics](kinematics.md) |
| Pack explicit molecular inventories | `PackingProblem`, `PackingOptions`, `pack_molecules` | fixed cell, finite templates, regions and contact rules | validated packing or a typed search outcome | [Packing](packing.md) |
| Compile explicit molecular instances | `MolecularTemplate`, `MolecularInstance`, `TemplateKinematics` | declared finite topology, reference geometry and poses | independent instance state, stable atom IDs and pose mapping | [Kinematics](kinematics.md) |
| Export at equal geometric arc intervals | `KinematicPath.arc_length_schedule`, `ArcLengthSampling`, `ArcLengthMetric`, `ArcLengthSchedule` | continuous path + image count and metric | original progress, total length, an integration refinement difference and chord-length CV | [Kinematics](kinematics.md) |
| Validate a kinematic path | `validate_kinematic_path`, `IntervalSampling` | path, tolerances, optional interval resolution and budget | `PathValidationReport` with effective contact rules and sampled interval evidence | [Kinematics](kinematics.md) |
| Share kinematic contact rules | `ContactPolicy` | atom-ID pair and image-specific thresholds, graph and image exclusions | same rules for trajectory objectives and independent validation | [Kinematics](kinematics.md) |
| Optimize a kinematic path (optional) | `optimize_kinematic_path`, `IntervalContactOptions`, `trajectory_objective_gradient`, `bounded_branch_search` | path + objective + budget, optional interval search, or explicit seeds | analytic geometric gradient, variable-cell contact inside a coverage bound, and a budgeted local multi-start or direct planner | [Kinematics](kinematics.md) |
| Describe an existing trajectory | `describe_trajectory` | model + frames | joint/mode/cell coordinates and fit residuals | [Kinematics](kinematics.md) |

### CoFrame names for existing interpolation symbols

CoFrame (Co-rotating Molecular-Frame Interpolation) names the molecule-wise
path initializer; VC-CoFrame is its variable-cell form. Existing symbols are
neither renamed nor deprecated. The full table, the inventory, and the
behaviour for unsupported inputs are in [CoFrame](coframe.md).

| Existing symbol | CoFrame name and mode | Status |
|---|---|---|
| `interpolate_crystal` | CoFrame, rigid: `interpolate_coframe(..., mode="rigid")` | stable, unchanged |
| `interpolate_crystal_vc` | VC-CoFrame, rigid: `interpolate_coframe(..., mode="rigid", variable_cell=True)` | stable, unchanged |
| `interpolate_molecule` | CoFrame, rigid, one molecule: `molecule_indices=[i]` | stable, unchanged |
| `match_molecules`, `match_molecules_vc` | CoFrame and VC-CoFrame correspondence: `matches=` | stable, unchanged |
| `best_atom_mapping` | atom mapping of one pair; an explicit order goes in `atom_mappings=` | stable, unchanged |
| none | conformational mode: `interpolate_coframe(..., mode="conformational")` | new |
| `interpolate_molecule_with_internal_dofs`, symmetry, reactive, periodic, IDPP, and kinematic paths | not part of CoFrame; names unchanged | stable, unchanged |

## Module Index

### `mck.structures`
Core crystal data model.
- Template geometry and identity: `MolecularTemplate`, `MolecularPose`, `MolecularInstance`, `PeriodicBondRecord`.

- Core: `MolAtom`, `CrystalMolecule`, `MolecularCrystal`, `CrystalTrajectory`, `Molecule`
- Cell transforms: `MolecularCrystal.transform_cell`. A change of basis that would build a periodic lattice vector from a non-periodic one raises ValueError.
- Supercells: `MolecularCrystal.get_supercell` keeps every contact of `MolecularCrystal.get_bond_records`, whether a record or a graph edge's image shift holds it. In a periodic chain, layer or framework, and in a finite molecule stored in pieces on both sides of a cell face, a contact reaches another replica. Replicas joined by a contact become one molecule, so the molecule count can be less than the number of cells times the original count. Other molecules are copied one per cell. Finite chemical graphs are not transferred to joined molecules; `metadata['molcrys_supercell_chemistry']` says so.
- ASE round trip: `MolecularCrystal.to_ase` stores the bond records when geometry cannot express them (a self, parallel or cross-boundary contact, a bond role that differs from the current distance classification, or a disordered molecule) and with every chemistry annotation, and `MolecularCrystal.from_ase_atoms` restores them, finding atoms by their stable IDs after a reorder or deletion. Moving atoms by lattice vectors, as `atoms.wrap()` does, changes no contact.
  - For molecules without usable records, `MolecularCrystal.from_ase_atoms` applies the same element-pair distance thresholds and `bond_scale=1.0` default inside and across the cell. The scale does not override valid records. With molecule indices present, a wrapped finite molecule keeps its coordinates. Its graph stores the image shift for each crossing bond, which `MolecularCrystal.get_bond_records` reports and the next `MolecularCrystal.to_ase` stores.
  - Distance inference omits contacts that would close a period and issues a UserWarning with the number omitted. Keep the bond records from `MolecularCrystal.to_ase` to retain periodic chains, layers and frameworks.
  - After edits that change no contact vector by 0.5 Å (or half the closest periodic plane spacing), periodic contacts, those of disordered molecules and those of annotated molecules follow the atoms. In an annotated molecule a contact that was shorter than half that spacing follows further, to the one image of its atoms that is still that short, if its length changed by less than 0.5 Å or that is also the image nearest the old contact. Otherwise records between distinct atom pairs are dropped with a warning and those bonds are perceived from geometry; self and parallel contacts, which geometry cannot find, raise ValueError.
- Bonds: `BondPairs`, `BondCandidates`, `VerletBondTracker`, `build_bond_candidates`, `candidate_list_needs_rebuild`, `evaluate_bond_candidates`, `infer_bond_pairs`; see [Bond inference](bonds.md)
- Renderer contracts: `SiteRecord`, `BondRecord`, `ComponentConnectivity`, `ConnectivityReport`; use `MolecularCrystal.get_site_records()`, `MolecularCrystal.get_bond_records()`, and `MolecularCrystal.get_connectivity_report()` instead of private ASE metadata or element whitelists.
  - `SiteRecord` identifies one atom by global, molecule-local, and ASU-source indices and carries label/symmetry provenance, Cartesian and fractional coordinates, occupancy/disorder metadata, lattice image shift, uiso_A2, and Cartesian u_cart_A2.
  - `BondRecord` carries molecule-local and global endpoints, ASU-source endpoints when known, the right-end lattice image shift, Cartesian bond vector, distance, and role.
  - role is the plain string `BOND_ROLE_COVALENT` (`"covalent"`) or `BOND_ROLE_COORDINATION` (`"coordination"`). Every neighbor-list edge is labelled when it is accepted. Non-metal pairs are covalent. A metal–non-metal pair is covalent at or below the minimum of METAL_NONMETAL_COVALENT_MAX and (r_i + r_j) * NON_METAL_THRESHOLD_FACTOR, and coordination beyond that ceiling. Metal–metal pairs are coordination. `BOND_ROLES` is the allowed set. `classify_bond_role` applies the same rule. Renderers draw sticks for covalent edges and keep coordination edges for topology or polyhedra. Bond order is not on this record.
  - `get_bond_records()` returns all perceived periodic-image bonds, including
    multiple records for one atom pair and self-image bonds in one-site cells.
    A bond held only by the molecule graph takes the edge's image shift,
    counted from the stored coordinates.
    Edge identity is (left_global_index, right_global_index, right_image_shift) with role on that same record.
    With stored positions *r*, site images *s*, bond image *n* and lattice *A*,
    the vector is `r[j] - r[i] + (n - s[j] + s[i]) @ A`. Bond records fix
    relative images only. Each connected component keeps its first atom's
    stored or inferred image as a reference. A common translation of all
    images in that component leaves the vectors unchanged.
    Both getters raise ValueError for malformed records, images on open
    axes, or incompatible site-image constraints, including parallel and
    self-image contacts. Real lattice winding remains legal. A stale vector
    that no periodic translation can reconstruct triggers a UserWarning
    and contributes no image constraint. Rebuild the records from current
    coordinates before using those vectors. When ASE carries bond records,
    `MolecularCrystal.to_ase` saves the cell and periodic axes alongside them.
    `MolecularCrystal.from_ase_atoms` then renumbers site and bond images
    after a unimodular change of periodic basis, including an axis permutation.
  - `get_connectivity_report()` returns a `ConnectivityReport`. regime is `CONNECTIVITY_REGIME_MOLECULAR` when every component has translational rank 0, and `CONNECTIVITY_REGIME_EXTENDED` when any component has rank 1–3 (chain, layer, or framework). max_rank is the largest component rank. components is one `ComponentConnectivity` per molecule component (molecule_index, rank, regime, translation_generators). Rank is the lattice-winding dimension of the signed bond graph, including coordination contacts, and does not inspect element symbols. `CONNECTIVITY_REGIMES` is the allowed set. A cell-face crossing that only unwraps a finite molecule stays molecular.
- Symmetry: `FractionalAffineOperation`, `LatticeBasisChange`, `CrystalSymmetry`, `identity_operation`, `validate_subgroup`, `left_cosets`, `domain_representatives`
- Constructors: `MolecularCrystal.from_cif(path, use_asu_first=False)`, `MolecularCrystal.from_ase(atoms)`, `MolecularCrystal.from_pymatgen(structure)`
  - Conversions: `MolecularCrystal.to_pymatgen()` (and io helpers) preserve per-site occupancy, oxidation state, and H/D isotope identity; prefer them over ASE atoms adaptors that reject disordered structures.
  - `use_asu_first=True`: identify molecules on the asymmetric unit, then replicate via symmetry operations.  More efficient for high-symmetry crystals; falls back to the standard path on failure.
- Clusters: `CrystalCluster`, `ClusterProvenance`
- Polyhedra reference data: `all_ideal_polyhedra`, `ideal_polyhedra_for_cn`, `convex_hull_payload`
- Periodic geometry: `BoundaryPort`, `ChainSpec`, `ConnectionRule`, `FragmentInstance`, `FragmentTemplate`, `PeriodicBundle`, `PeriodicEdge`, `PeriodicGraph`, `ScrewSpec`

### `mck.chemistry`
Independent immutable chemistry records and crystal-to-chemistry mapping.
Implemented rule families, the bidirectional naming acceptance totals, and
strict refusal boundaries are tracked in
[Chemistry coverage and release gates](chemistry_coverage.md).

- Models: `ChemicalAtom`, `ChemicalBond`, `ChemicalEntity`, `FiniteChemicalEntity`, `PeriodicChemicalEntity`, `PolymerChemicalEntity`, `MulticomponentEntity`, `Embedding`, `CrystalChemistry`, `PeriodicTopology`, `StereoDescriptor`, `StereoKind`, `StereoReport`, `CrystalStereoClass`, `CrystalStereoReport`, `EntityRelationship`, `EntityStereoSummary`, `EnantiomerCount`, `AbsoluteStructureParameter`, `LineNotation`, `NamingKind`, `NamingResult`, `BondOrderOptions`, `BondOrderResult`
- Calibration: `CalibrationError`, `calibrate_aromaticity_geometry`, `CalibrationPolicy`, `RING_CLASSES`, `runtime_overrides`, `read_records`, `write_snapshot`
- Provenance: `BondKind`, `Evidence`, `EvidenceSource`, `InferenceStatus`
- Analysis and conversion: `annotate_chemistry`, `infer_chemistry`, `infer_bond_orders`, `infer_bond_orders_array`, `infer_bond_orders_arrays`, `infer_bond_orders_from_arrays`, `infer_bond_orders_batch`, `analyze_periodic_topology`, `integer_translation_basis`, `assign_stereochemistry`, `analyze_crystal_stereochemistry`, `classify_entity_relationship`, `to_line_notation`, `from_line_notation`, `notations_equivalent`, `name_entity`, `name_crystal`, `from_iupac_name`, `iupac_to_smiles`, `smiles_to_iupac`, `ChemistryIndeterminateError`, `CrystalStereoIndeterminateError`, `LineNotationError`, `NamingIndeterminateError`, `NamingParseError`
  - `annotate_chemistry` counts each `ChemicalBond.atom2_image_shift` from the entity's unwrapped `Embedding`, so `embedding.vector(atom1_id, atom2_id, atom2_image_shift)` equals `BondRecord.vector_A`. The shift can differ from `BondRecord.right_image_shift`, which is counted from the source sites: a bond that only crosses a cell face inside an unwrapped finite molecule has shift `(0, 0, 0)`. A bond record that no lattice translation on the periodic axes reconciles with the coordinates raises ValueError, and nothing is attached.
  - The library's coordinate edits and cell transforms move each stored contact vector with its two atoms; endpoints and roles are unchanged, and image shifts change only with the lattice basis. A change of basis made by `MolecularCrystal.transform_cell` renumbers every stored image shift (site records, bond records and attached chemistry) and translation generator, so each record still rebuilds its bond in the new cell. Embeddings take the new cell. Direct writes to molecule positions do not update records: build a new crystal from the edited coordinates.
  - ASE/ExtXYZ chemistry metadata carries finite and periodic graphs with the contact each bond names. `MolecularCrystal.from_ase_atoms` counts every `ChemicalBond.atom2_image_shift` again from the atoms and cell it is given, with the translation generators of periodic graphs following a change of cell basis, by the rule that moves the bond records, and raises ValueError for a bond that no longer has one clear image; nothing is attached then. Metadata written without that mark is recounted from the bond records, or from the sites wrapped into the cell, and rejected when the contact it means cannot be told.
  - `integer_translation_basis` is the column-style Hermite basis of an integer translation lattice. `(2, 0, 0)` stays `(2, 0, 0)`; `(2, 0, 0)` and `(3, 0, 0)` become `(1, 0, 0)`. It does not change the generators returned by `analyze_periodic_topology`. The domain-neutral quotient graph calls both functions; see [Periodic quotient graphs](periodic-graph.md).

### `mck.io`
Read/write interfaces.

- Read: `read_mol_crystal`, `read_cif_symmetry`, `parse_cif_advanced`, `identify_molecule_indices`, `read_xyz`, `read_poscar`, `read_extxyz`, `read_mryx_atoms`, `read_mryx`
  - `read_mryx_atoms` and `read_mryx` need the desktop extra (ASE and defusedxml). Importing `molcrys_kit.io` does not import them. A single index validates every structure and materializes only that one. Finished non-structure markup and other graphics items are discarded during the walk. `index=":"` eagerly builds the full list before returning. See [Mercury import](mryx.md).
- pymatgen Structure bridge: `to_pymatgen_structure`, `from_pymatgen_structure` (occupancy-preserving; mixed sites expand to one atom per composition component; the reverse conversion does not re-collapse co-located atoms into a multi-species site)
- Periodic bundles: `read_periodic_bundle`, `write_periodic_bundle`
- Path-optimization input decks: `write_neb_input`, `register_neb_input_writer`, `available_neb_input_writers`
  - `write_neb_input` validates reactive handoff images and calls an engine writer with the signature writer(handoff, directory, **options). The package contains no writer for a particular code; register one with `register_neb_input_writer` (`examples/neb_input_cp2k.py` is a worked example outside the package). Text only; no calculation is started. See [reactive handoff](reactive-handoff.md).
  - `read_mol_crystal` uses `scan_cif_disorder` as the sole authority for coordinates and disorder metadata.
  - `read_mol_crystal(..., resolve_disorder=True, strict_formula=False, independent_assemblies=False)` forwards those keyword-only flags to the disorder resolver. Both default to false, so callers that omit them keep legacy geometry heuristics and soft formula filtering. Passing either flag without resolving disorder does not change the read. The same opt-in is on `mck operate disorder-supercell` and on CLI loads that pass `--resolve-disorder`.
  - It preserves CIF chemical names, published bond rows, isotopes/site charges, and absolute-structure values with standard uncertainties in `MolecularCrystal.metadata["cif_chemistry"]`, then attaches a provisional chemistry snapshot automatically. Geometry-only callers can pass `attach_chemistry=False` to skip the perception pass.
- Write: `write_cif`, `write_cif_p1`, `write_cif_asu`, `write_disorder_cif`, `write_disorder_cif_asu`, `write_forward_cif`, `write_cif_sequence`, `write_poscar`, `write_poscar_sequence`, `write_xyz`, `write_xyz_with_freeze`, `write_trajectory`, `write_extxyz`, `describe_structure_export`
  - Ordered P1 and true-ASU CIF keep known bond order/type, isotope (`2H` for deuterium), explicit formal charge, and atomic mass. Unknown bond type is `.`, and unknown charge is distinct from explicit zero.
  - Where two atoms are bonded across a cell boundary, `write_cif` takes the image and the distance of each bond row from the bond records, one row per contact, including an atom's contacts with its own images. `read_mol_crystal` keeps every published contact of a pair.
  - `write_forward_cif(..., representation="asu")` on a statistical model writes one source-group ASU of the marginal sites. `representation="p1"` remains the materialized average and is not expanded a second time.
  - `describe_structure_export` states which of XYZ, POSCAR, ASE, ExtXYZ, CIF, and the JSON companion keep symmetry, occupancy, and whole-molecule alternatives. XYZ and POSCAR warn; they do not convert an average into a microstate.
- Disorder: `scan_cif_disorder`, `DisorderInfo`, `DisorderInfo.from_crystal`

### `mck.model_building`

- Source observations: `AsymmetricUnit`, `DisplacementObservation`, `ImageReference`, `ObservedScalar`, `SiteObservation`, `SiteOrbit`, `SourceProvenance`, `read_cif_observations`
- Fixed-cell coordinate proposals: `CoordinateEdit`, `CoordinateProposal`, `SiteCoordinateChange`, `propose_coordinate_edits`
- ASU occupancy inference: `SiteAlternatives`, `SiteConfiguration`, `SiteMarginal`, `ConfigurationWeight`, `OccupancyHypothesisReport`, `infer_site_hypotheses`

### `mck.refinement.shelx`

- Read-only source inspection: `parse_shelx`, `read_shelx`, `ShelxDocument`, `ShelxRecord`, `ShelxToken`, `ShelxAtom`, `ShelxOccupancy`, `ShelxResidue`, `ShelxPeak`, `ShelxDiagnostic`, `ShelxImportError`

### `mck.operations`
Structure-changing workflows. Prefer functional helpers for simple tasks and classes for repeated/custom workflows.
- Geometry-only packing: `PackingDomain`, `PackingComponent`, `PackingProblem`, `PackingOptions`, `PackingRegion`, `PackingResult`, `PackingStatus`, `RigidPolicy`, `EnsemblePolicy`, `ArticulatedPolicy`, `pack_molecules`; see [Packing](packing.md).

- Bond fragments: `BondPartition`, `BondRotationError`, `BondNotFoundError`, `BondRotationSelectionError`, `RingBondRotationError`, `partition_at_bond`, `rotate_fragment_about_bond`, `rotate_fragment_in_crystal`
- Perturb/rotate: `apply_gaussian_displacement_molecule`, `apply_gaussian_displacement_crystal`, `apply_directional_displacement`, `apply_random_rotation`, `rotate_molecule_at_center`, `rotate_molecule_at_com`
- Chemical editing: `ChemicalAtomMapping`, `ChemicalEdit`, `CrystalEditSpec`, `CrystalInventory`, `PlacementPolicy`, `MoleculeInsertion`, `StoichiometryPolicy`, `PackingTransferPlan`, `CounterfactualStatus`, `CounterfactualResult`, `RelaxationProtocol`, `apply_chemical_edit`, `transfer_packing`, `periodic_clash_diagnostics`, `write_cf0`; see [placement, inventories, refusals and protocols](chemical_edit.md). These symbols are also lazy attributes of the top-level package.
- Build/edit: `assemble_replica_supercell`, `create_supercell`, `translate_atom`, `translate_molecule`, `rotate_molecule`, `replace_molecule`, `MoleculeManipulator`, `MoleculeClashError`
  - `translate_atom`, `translate_molecule` and `rotate_molecule` keep graph-only
    contacts and their lattice translations. The crystal assigns global endpoints
    when reading the updated graph of a replica without an atom index map.
    To rotate a finite molecule split
    across a cell face, the rotation helpers first place its atoms together,
    rotate around the requested centre, then restore the stored images.
  - `create_supercell` preserves the chemistry report from `MolecularCrystal.get_supercell`
    alongside the source metadata and build history. Both it and
    `assemble_replica_supercell` identify unavailable copies in
    `metadata["molcrys_supercell_chemistry"]` for annotated inputs.
  - `assemble_replica_supercell` keeps the contacts of periodic components. Where replicas unwrap a component differently, its atoms take one lattice image per site. A contact that leaves a cell is kept when the atom it reaches records it too, or when the replica there lacks the atom it came from. Contacts the replicas do not determine are left out with a warning and counted in `metadata['replica_supercell']['contacts_left_out']`. A finite molecule that one replica stores a lattice vector away from where the first selected replica has it is moved onto the same site.
- Surface: `generate_topological_slab`, `TopologicalSlabGenerator`, `TerminationInfo`, `enumerate_terminations`, `generate_slabs_with_terminations`, `get_surface_basis`
  - Slab construction keeps periodic bonds inside the cut, reports dangling
    bond ends in `metadata["slab_dangling_bonds"]` when present, and warns
    when it omits attached chemistry. Re-annotate the slab as needed.
- Reorientation: `reorient_crystal`, `ReorientationInfo`. Site and bond images
  use the reoriented lattice basis. The operation warns when it omits attached
  chemistry. Re-annotate the result before using chemical entities.
- H/solvent/defects: `HydrogenCompleter`, `add_hydrogens`, `Desolvator`, `DesolvationPlan`, `remove_solvents`, `resolve_desolvation_targets`, `VacancyGenerator`, `generate_vacancy`, `VoidCarver`, `carve_void`
  - Each hydrogen placed by `add_hydrogens` is bonded to the atom it was placed on, in the molecule graph and in the bond records. The input's bonds are kept as they are; atom positions do not depend on this bonding.
  - In a periodic chain, layer or framework, H counts and directions follow the crystal's bond records, including contacts across a cell boundary. Cycles longer than 8 atoms are treated as pores of the net rather than rings, and torsion optimisation leaves these components as placed. The size limit is a heuristic of hydrogen completion: a true ring larger than that inside such a component, such as a macrocyclic linker, is not recognised either, so check the H placed on it.
  - A `DesolvationPlan` is valid only for the structure and selectors it was resolved from. `remove_solvents(..., plan=plan)` rejects a plan from a different or mutated crystal, and rejects provided targets that do not match the plan. Binding stores each molecule's element-labeled graph in molecule order and validates a reused plan with the same two-stage check as the stoichiometry analyzer: a graph-invariant prefilter, then element-labeled VF2 isomorphism at each index. The prefilter alone does not distinguish every same-formula isomer pair. Local species-ID strings and object identity are not used, so a precomputed plan can still be applied to the same structure or a content-equivalent copy.
- Clusters: `ClusterCarver`, `LigandTopologyOverflowError`, `carve_cluster`
- Implicit shapes/nanoclusters: `ImplicitShape` (including `ImplicitShape.bfdh`), `NanoShape` (compatibility alias), `NanoClusterCarver`, `carve_nanocluster`, `DEFAULT_SHAPE_BATCH_SIZE`, `DEFAULT_NANOCLUSTER_BATCH_SIZE`
- Periodic chains: `build_periodic_chains`
- Symmetry paths: `RigidReachabilityTolerance`, `SymmetryPathConfig`, `AtomCorrespondence`, `SymmetryMoleculeMatch`, `CrystalCorrespondence`, `SymmetryPathProvenance`, `SymmetryPathPlan`, `RigidReachabilityError`, `transform_crystal_fractional`, `build_symmetry_path_plan`, `interpolate_symmetry_path`, `generate_collective_symmetry_path`
- Interpolation: `InterpolationConfig`, `InterpolationMethod`, `MoleculeMatch`, `VCMoleculeMatch`, `best_atom_mapping`, `find_flipping_molecules`, `interpolate_crystal`, `interpolate_crystal_vc`, `interpolate_molecule`, `interpolate_pose`, `match_molecules`, `match_molecules_vc`
- Internal DOF interpolation: `interpolate_molecule_with_internal_dofs`
- CoFrame path initialization: `interpolate_coframe`, `CoFrameMode`, `CoFrameResidualPolicy`, `CoFrameStereoPolicy`, `CoFrameResidualContext`, `CoFrameError`, `CoFrameCellError`, `CoFrameCorrespondenceError`, `CoFrameAmbiguousMappingError`, `CoFrameConnectivityError`, `CoFrameStereoError`, `CoFrameEndpointError`, `CoFrameResidualPolicyError`; see [CoFrame](coframe.md).
- Reactive paths: `RigidGroup`, `BondChange`, `FreeAtomArc`, `ReactivePathConfig`, `ReactivePathResult`, `interpolate_reactive_path`, `write_reactive_path`
- Reactive endpoints: `DeclaredReaction`, `AtomPlacement`, `ReactiveElectronicState`, `ReactiveBookkeeping`, `ReactiveEndpoints`, `build_reactive_endpoints`, `interpolate_reactive_endpoints`, `ReactiveEndpointError`, `UnbalancedChargeError`, `FormulaMismatchError`, `UndeclaredTopologyChangeError`, `DeclaredBondChangeError`, `CellMismatchError`, `MissingAtomMappingError`, `ChargeMultiplicityError`, `UnsupportedReactionError`; see [reactive handoff](reactive-handoff.md).
  - A declared reaction is a list of explicit bond changes plus formal-charge and radical-site changes. `DeclaredReaction.atom_transfer`, `DeclaredReaction.proton_transfer` and `DeclaredReaction.bond_cleavage` are constructors over that one record. Each refusal carries a stable name in its state attribute.
- Reactive handoff contract: `reactive_path_to_ase_images`, `reactive_path_from_ase_images`, `write_reactive_path_trajectory`, `read_reactive_path_trajectory`, `check_reactive_bond_invariant`, `check_reactive_neb_band`, `ReactiveHandoff`, `ReactiveHandoffError`, `ReactiveHandoffVersionError`, `ReactiveHandoffFormatError`; see [reactive handoff](reactive-handoff.md).
  - Contract version 1.0 names the info and arrays keys an external path optimizer may rely on. The export requires a declared total charge and multiplicity. The reader refuses another major version and malformed payloads. MolCrysKit does not implement NEB; `examples/reactive_neb_driver.py` drives ASE's.
- Path composition: `PathLayer`, `ComposedPathResult`, `compose_path_images`; see [path coordinates](path-coordinates.md).
- Composable path coordinates: `PathCoordinate`, `DistanceCoordinate`, `AngleCoordinate`, `SignedVolumeCoordinate`, `SignedPlaneDistanceCoordinate`, `LinearCombinationCoordinate`, `PathRestraint`, `PathCoordinateObservable`, `path_restraint_target`, `legacy_workflow_targets`; see [path coordinates](path-coordinates.md). legacy_workflow_targets keeps soft fixed-cell restraints as the default and refuses variable-cell, contact, and unsupported ring combinations.
- Kinematic paths: `KinematicPath`, `KinematicOptimizationResult`, `ArcLengthMetric`, `ArcLengthSampling`, `ArcLengthSchedule`, `IntervalContactOptions`, `interpolate_kinematic`, `resample_kinematic_path`, `optimize_kinematic_path`, `path_from_states`, `path_to_ase_images`, `crystal_frames_from_path`, `states_from_crystal_frames`, `positions_for_state`; see [kinematics contracts](kinematics.md).
- Path output sampling: `UniformIndexSampling`, `UniformProgressSampling`, `PathSampling`, `sample_path_frames`. See [sampling semantics](kinematics.md#path-output-sampling).
- Constrained ring operations: `RingConformationResult`, `RingConformationSolveError`, `RingEndpointMismatchError`, `RingInterpolationResult`, `RingVerification`, `set_ring_conformation`, `interpolate_ring_conformation`
- Geometry-only IDPP refinement: `IDPPRefinementResult`, `refine_idpp_path`; see [IDPP refinement](idpp-refinement.md).
- Periodic geometric paths: `PeriodicPathCandidate`, `PeriodicPathConfig`, `PeriodicPathError`, `PeriodicPathResult`, `interpolate_periodic_paths`
- Molecular path lifting and segment geometry: `LiftingPlan`, `LiftingUnit`, `LiftingConfig`, `LiftedPath`, `SegmentConvention`, `PathLiftingError`, `lift_path`; bounded detour search: `DetourConfig`, `DetourCandidate`, `DetourSearchResult`, `search_path_detours`; see [periodic paths](periodic-path.md#molecular-path-lifting-and-segment-geometry).
- Forward construction: `MolecularTemplate`, `MolecularPose`, `ForwardConstructionContext`, `CrystalConstructionContext`, `prepare_construction_context`, `prepare_context_from_cif`, `SiteSymmetryAnalysis`, `analyze_molecular_pose`, `analyze_site_symmetry`, `construct_molecular_crystal`, `build_molecular_crystal`, `build_symmetry_complete_crystal`, `MolecularAlternative`, `AverageAtomSite`, `StatisticalDisorderModel`, `construct_statistical_disorder`, `build_orientational_disorder`, `select_ordered_realization`, `read_statistical_disorder_companion`, `intermolecular_contacts`, `PeriodicBondRecord`, `DISORDER_COMPANION_SCHEMA`, `DISORDER_CONSTRAINT_SCHEMA`, `ConstructionValidationError`, `InvalidOrientationError`, `InvalidSymmetryError`, `IncompatibleSiteError`, `IncompatibleChemistryError`, `DisorderCompanionLossError`
  - Declared space-group number, Hermann–Mauguin symbol, Hall symbol, setting, origin, and basis must match the complete operation set. An unlabelled closed group stays valid.
  - `chemistry_policy="enantiopure"` is checked against the full group. Allowed improper mates reassign known stereo from the typed graph and transformed coordinates; indeterminate mates stay unknown.
  - `construct_molecular_crystal` and `construct_statistical_disorder` accept full-cell expected_formula, formula_unit with Z, and expected_charge parameters. Charge checks fail as indeterminate if any contributing formal charge is unknown.
  - Ordered construction and `select_ordered_realization(..., reject_contacts=True)` report contacts including periodic self images and reject them on request. Independent spglib detection is reported separately from verification of the requested whole-molecule operation set; accidental geometric supergroups never replace source symmetry. spglib 2.5 or newer is a direct dependency.
  - See [forward construction contracts and acceptance evidence](forward-construction.md) for schema compatibility, marginal CIF semantics, and test oracles.
  - Stabilizer matching uses one coherent molecular image. The fractional near-special residual and its angstrom counterpart are reported on the site analysis and nothing is snapped.
  - Statistical companions use schema `molcrys.statistical_disorder.v2` (unwrapped atoms, masses, all supported ASE arrays and mappings, typed bonds, cell, operations, vacancies, and validated constraints). Legacy id-only/v1 payloads raise `DisorderCompanionLossError`; recreate them from complete source templates. `read_statistical_disorder_companion(payload, cif_text=text)` verifies the emitted CIF hash binding and recomputes composition accounting from the complete alternatives. Joint constraints use `molcrys.disorder_constraints.v1`; partial forbidden assignments and duplicate joint weights are supported. Selection parses forbidden assignments with the construction-time checks, so an empty assignment or an unknown orbit is rejected. Zero-weight states, unknown orbit names, and implicit partial-occupation selections are rejected.

Compatibility note: the former **create_defect_structure()** placeholder has been
removed because it returned its input unchanged. Use `generate_vacancy` for a
spatial molecular vacancy or `carve_void` for a shaped, stoichiometric void.

### `mck.analysis`
Analysis workflows and selected re-exports. Interaction-specific exports are listed under `mck.analysis.interactions`.

- Facets/shape: `BFDHFacetInfo`, `enumerate_bfdh_facets` (accepts explicit parent symmetry), `enumerate_low_index_millers`, `classify_shell`, `cshm`, `topology_signature`
  - Four-coordinate shape prototypes include tetrahedral, square-planar, and seesaw geometry. The seesaw preserves two axial and two equatorial directions from a trigonal bipyramid about the coordination centre. Its ligand vertices must be noncoplanar before projection onto the sphere.
- Chemistry/formula/charge: `ChemicalEnvironment`, `StoichiometryAnalyzer`, `FormulaUnitMember`, `FormulaUnitSelection`, `Fragment`, `parse_moiety_string`, `match_molecule_to_fragment`, `heavy_signature`, `MolChargeResult`, `assign_mol_formal_charges`, `compute_topo_signature`
- Packing/polyhedra: `find_polyhedra`, `detect_coordination_number`, `detect_prism_vs_antiprism`, `angular_rmsd_vs_ideals`, `compute_angular_signature`, `hull_encloses_center`, `planarity_analysis`, `DEFAULT_POLYHEDRON_SEARCH_CUTOFF`, `DEFAULT_MOLECULAR_SEARCH_CUTOFF`, `DEFAULT_CENTROID_OFFSET_FRAC`
  - Molecule-level shells default to the major disorder policy for the centre: alternative orientations of one site are not merged into the moiety. Shell vertices use the major ligand component under every policy. Pass `disorder_policy="exclusive"` for one shell per central orientation. `disorder_policy="as_refined"` keeps every refined central site. Ordered structures are unchanged. Ties prefer the greater component label, then the smaller atom index. The policy names live in `mck.analysis.disorder`. center_kind is centroid, com, or heavy_centroid on one unwrapped image. Atoms stored across a cell face are joined along bonds before the average, and the first active atom stays fixed, so an already contiguous molecule matches the mean of its stored coordinates. CrystalMolecule.get_centroid still averages stored positions and does not unwrap. A wrapped molecule that cannot be unwrapped raises ValueError.
  - Molecule-level records include shell_image_shifts, integer (na, nb, nc) images in the same order as shell_molecule_indices. The integers are kept when the lattice images are enumerated. Atom-level records are unchanged. The diagnostics return still carries the key on each shell record.
- Coordination-polyhedron networks: `molecular_polyhedron_network`, `polyhedron_network_from_shells`, `PolyhedronNetworkReport`, `PolyhedronNetwork`, `CoordinationShell`, `ShellVertex`, `ShellCandidate`, `SharedContact`, `SharedVertex`, `CentreId`, `PolyhedronComponent`, `ShellBoundary`, `BoundaryShift`, `ContactChange`, `CoordinationSnapshot`, `UnperturbedCentre`
  - `molecular_polyhedron_network` returns one network per ordered replica. major is one network: resolved when the kept realization is unique and fully occupied, and tie-broken when equal occupancies use the existing tie-break. It is unresolved when a centre or ligand that enters the network still has partial occupancy and no exclusive alternative; the warning states that contacts and dimensionality are conditional on that undetermined occupancy. exclusive returns one conditional network per local alternative and does not merge mutually exclusive centres into one physical graph. as_refined returns one network and is unresolved while a selected centre or ligand molecule still has exclusive components or the same undetermined partial occupancy. Ligand vertices always use the major component. centre_role labels shells that `polyhedron_network_from_shells` can combine after separate calls. Species ids are replica-local formula_k labels from the masked molecular graph, using a graph invariant plus element-matched isomorphism. Moiety strings compare heavy-atom composition only; hydrogen counts and formal charge are ignored. Ligand index and ligand species filters remove candidates before the shell is chosen. An explicit species id that is not present raises ValueError. Each shell and ligand vertex keeps occupancy_sum, whether the site competes, the enclosure flag, the rejection reason, and the selected disorder component ids. Centres use the same unwrapped center_kind image as molecule-level `find_polyhedra`. A fractional origin shift that wraps molecules into the cell keeps component rank, contact relations, and the Cartesian image-shift geometry.
  - A contact identity is the centre molecule index, disorder realization, and relative image shift. The same edge may be written in either direction. Each component's translation basis is the Hermite basis of its cycle translations, including self-image edges and parallel shifts. Rank is the number of nonzero columns. The basis is expressed in the input cell.
  - `ShellBoundary` holds two independent steps, drop_farthest_tier and add_next_tier. Distances within one tier tolerance belong to the same tier. A single distance tier cannot be dropped. The next tier is refused when no outside candidate is known, and when that tier lies closer to the search radius than one tolerance. If the selected shell cuts through one distance tier, add_next_tier is indeterminate instead of reporting those neighbours as a new tier. If any centre cannot take the step, the difference is insufficient or indeterminate and its added, removed, changed, and coordination fields are null. `ContactChange` records the relation and the shared vertices before and after the step. Facet grouping uses vertex-to-plane distance, so a rigid translation does not change a contact. A pair inside the face-angle window but not on one plane is tolerance-sensitive and ambiguous. `classify_boundary=False` leaves `PolyhedronNetwork.boundary` unset. Only full three-dimensional periodicity is accepted.
- Molecule identification re-exports: `identify_molecules`, `assign_atoms_to_molecules` (from `mck.analysis.species`; same behaviour as before, now also importable from `mck.analysis`)
- Ring conformation: `PuckeringCoordinates`, `RingSystem`, `RingConformationError`, `RingCycleLimitError`, `InvalidRingOrderError`, `DegenerateRingGeometryError`, `puckering_coordinates`, `reconstruct_z_from_modes`, `find_ring_systems`
- Volume/boundary: `calculate_atomic_volumes`, `calculate_total_volume`, `calculate_accessible_boundary`, `min_distance_to_boundary`
- Sanity checks: `sanity_check`, `SanityReport`, `CheckResult`, `check_hard_clash`, `check_intermolecular_clash`, `check_nonbonded_contacts`, `check_isolated_atoms`, `check_hydrogen_presence`, `check_formula_consistency`, `check_bond_distances`, `check_topology_preservation`; `sanity_check` accepts `profile="complete-crystal"` or `profile="fragment"`, and skipped checks are reported with `CheckResult.status == "skipped"`.
- `check_nonbonded_contacts` screens every periodic pair, including one site and its own image, that is not on a covalent or coordination path of length 1 or 2. The 0.50 and 0.70 van der Waals scales are a heuristic from the ordered examples that already pass `sanity_check`, not a universal chemical limit. `sanity_check` accepts overrides for the heavy scale, the light scale, and the trusted bond factor; `skip_checks=["nonbonded_contacts"]` omits the check. A geometry-inferred covalent edge longer than 1.15 times the covalent-radius sum is not a path. A geometry-inferred edge between H, D, T, or F is a path only when the two atoms are one finite diatomic. A bond from an atom to its own periodic image is not that diatomic, so a one-site hydrogen repeat and the same repeat written with two sites are screened the same way. A perceived H–H link between two waters is still reported. Coordination records and a bridging hydride's bonds to its heavy neighbours stay paths. So do both halves of a centred hydrogen bond (H5O2+, FHF-): a hydrogen with no covalent contact inside the trusted length, perceived between exactly two of N, O, and F at the hydrogen-bond angle minimum, with those two at least the donor–acceptor floor apart. Setting the private graph flag _molcrys_geometry_inferred to False is an opt-in that keeps that molecule's covalent records as paths; construction removes the flag, and this check does not treat a CIF or ASE round trip as explicit provenance. Pairs that include hydrogen or a metal use half the van der Waals sum (H···H floor 1.20 Å). Other pairs use 0.70 times that sum (O···O floor 2.13 Å). A donor–hydrogen–acceptor triple on N, O, or F, with the hydrogen-bond angle minimum, can use an H···A floor of 1.20 Å or a donor–acceptor floor of 2.20 Å. Each contact reports symbols, labels, image shift, component ids, distance, and the floor. `details["missing_vdw_symbols"]` lists every element in the structure with no van der Waals radius. When no radius is available, or a neighbour inside the search has none, or bond images cannot be recovered, the check returns `status="skipped"` unless another contact already fails. `check_formula_consistency` returns `status="skipped"` when it has no reference formula, no molecules, or a formula it cannot parse.
- The bond-distance result also lists intramolecular nonbonded overlaps below half the sum of the two van der Waals radii and covalent-degree violations for hydrogen in multiatom molecules. Distances use periodic images. H–H contacts below 1.20 Å remain eligible when a perceived H–H bond shares a hydrogen with another covalent bond. An isolated singly bonded H₂ pair passes. The single-valence diagnostic calls for chemical review of bridging hydrogens or unusual hydrides. Atom indices follow `MolecularCrystal.to_ase()`.
- Cell integrity: `CellIntegrityReport`, `check_cell_integrity`
- Periodic bundle validation: `validate_periodic_bundle`
- Site symmetry: `SiteSymmetryAnalysis`, `analyze_molecular_pose`, `analyze_site_symmetry`
- Structure summary: `summarize_structure`
- Kinematic path diagnostics: `PathValidationReport`, `PathCheck`, `PathComparison`, `TrajectoryDescription`, `FrameDescription`, `IntervalSampling`, `CHECK_KIND_HARD`, `CHECK_KIND_DIAGNOSTIC`, `validate_kinematic_path`, `describe_trajectory`, `compare_kinematic_paths`, `nearest_image_report`; see [kinematics contracts](kinematics.md).
  `PathValidationReport.to_dict()["contact_screen"]` records the effective
  contact policy and whether it came from the path, caller or default.

### `mck.analysis.volume`
Van der Waals volume estimation and solvent-accessible boundary computation.

- `calculate_atomic_volumes(atoms, radii_type="vdw")` — per-atom spherical volumes (4/3 π r³) using VdW or covalent radii.
- `calculate_total_volume(atoms, radii_type="vdw", overlap_correction=False)` — total volume as simple sum or overlap-corrected (3-D occupancy grid, voxel_size=0.2 Å).
- `calculate_accessible_boundary(atoms, probe_radius=1.4, radii_type="vdw", n_sphere_points=50)` — Shrake-Rupley style surface point generation; returns (M, 3) Cartesian array of solvent-accessible boundary points.
- `min_distance_to_boundary(new_positions, boundary_points, lattice=None, pbc=None)` — minimum distance from query positions to boundary; supports periodic boundary conditions via minimum image convention.

### `mck.analysis.disorder`
Disorder metadata, solving, and ordered-replica generation.

- `DisorderInfo`, `DisorderSolver`, `generate_ordered_replicas_from_disordered_sites`, `is_minor_site`, `DisorderProvenance`, `ParentSymmetryAudit`, `ParentSymmetryOperationAudit`, `OccupancyClosureAudit`, `audit_parent_symmetry`, `replica_parent_symmetry_closure`, `replica_respects_parent_symmetry`
  - `generate_ordered_replicas_from_disordered_sites(..., strict_formula=True)` requires a parseable, verified formula moiety and Z and rejects generated candidates that do not match. The default warns on mismatch and retains legacy best-effort output. Formula validation cannot establish graph identity, charge or protonation; verify these separately. Missing or inaccurate CIF formulas require independent review.
  - `independent_assemblies=True` (CLI `--independent-assemblies`) treats distinct multi-group assemblies as independent despite differing local group IDs. Enable only when source metadata establish that interpretation; the default preserves legacy geometry heuristics for CIFs using assembly labels as alternative fragments.
  - `coupled=True` is the legacy lock: symmetry copies that share a disorder group use one PART choice, including across assemblies unless both labels are multi-group or `independent_assemblies=True`. It does not treat approximate parent-symmetry images as one component. Default `coupled=False` lets each copy choose independently. `symmetry_consistent=True` keeps only candidates whose completed audit closes. `replica_respects_parent_symmetry` stays a bool and is true only for that case; a false return also covers an unassessed cell, so the tri-state is `replica_parent_symmetry_closure`. An empty beam says whether every candidate was unassessed, every candidate was assessed and open, or the beam mixed those two. A positive enumerate count is a top-N beam.
  - `method="optimal"` returns one occupancy-favoured packing and may lower the detected space group below the parent group; provenance notes and the respects_parent_group field record that.
  - `symmetry_audit=True` (default) attaches `DisorderProvenance.symmetry_audit` with per-operation residuals, component maps, and occupancy closure. Residuals use every lattice image that can fall inside the tolerance; the box comes from the metric's least eigenvalue. Missing parent symmetry, a degenerate cell, or a box past the exact pair budget in the disorder config sets the parent-closure flag to null instead of a proved failure. When symmetry-consistent filtering is also requested, that filter's audit is reused for the provenance object. CLI: `mck operate disorder --report PATH`. `symmetry_consistent=True` / `--symmetry-consistent` keeps only candidates whose completed audit is parent-closed.
- `DEFAULT_DISORDER_POLICY`, `DISORDER_POLICIES`, `DisorderRealization`, `disorder_realizations`, `normalize_disorder_policy`
  - major keeps the highest-occupancy component of each mutually exclusive family and is the default for shell centres. exclusive returns one realization per alternative orientation (other families stay on their major component). as_refined keeps every refined site and is the default for identify_molecules, identify_molecule_indices, and structure readers, so identification does not drop atoms. Labelled assemblies are exclusive even when groups are far apart. Unlabelled PART labels are split into local clusters first; only clusters that approach each other compete. Occupancy-only classes compete when their values sum to at most 1.10 and they cannot share one covalent shell. Metal–ligand contacts do not count toward that shell. At or below an occupancy sum of 1.10 an acute angle splits the pair even when the atoms are bonded; above that sum they coexist. Equal occupancies are split into whole orientations that share one element composition. Radii are distance divided by the pair bond cutoff (standard deviation at most 0.08), so mixed elements stay together and an all-hydrogen subset of that shell does not. A shifted shell stays when its angle spread is within 10° of the best. A wider shift keeps the one regular orientation and warns. The tie prefers the tighter shell, then the smaller radius, then geometry. A class with no ordered anchor is split only into whole connected copies, never a centre plus its nearest atoms. A short mirror keeps one full copy. If the copies cannot be separated, the class stays whole. exclusive flips one family at a time, not the Cartesian product of independent sites. UnresolvedDisorderWarning is one per disorder_realizations call; shell searches and structure reads group those into one warning, and fully ordered structures do not warn. Shell size uses the element maximum only as an upper bound; equal occupancy 1/k uses the pool divided by k when that is smaller. Directions within 35 degrees are one vertex. Negative PART shells, including one labelled assembly group, are split around the ordered centre. The same major component is used for shell vertices at atom and molecule level. Defaults live in DISORDER_CONFIG: OCCUPANCY_SUM_TOLERANCE 0.10, OCCUPANCY_MIN_SIMULTANEOUS_ANGLE_DEG 80, OCCUPANCY_ORIENTATION_STD_SLACK_DEG 10, OCCUPANCY_ORIENTATION_STD_GAP_DEG 6, OCCUPANCY_ORIENTATION_RADIUS_STD_FRACTION 0.08, OCCUPANCY_SAME_VERTEX_ANGLE_DEG 35, OCCUPANCY_MAX_ORIENTATION_COMBINATIONS 20000.
- Warning category: `UnresolvedDisorderWarning`
- Experimental decision model: `build_disorder_model`, `DisorderModel`, `DisorderDecision`, `DisorderAlternative`, `DisorderOrbit`, `DisorderCount`, `DisorderEnumeration`, `DisorderReplicaRecord`, `RejectedAssignment`; constraints `AllowedAlternatives`, `ExcludedAlternatives`, `HomogeneousOrbit`, `CoupleDecisions`; errors `DisorderConstraintError`, `UnknownDisorderIdError`, `EmptyAllowedSetError`, `OrbitEquivalenceError`, `NoFeasibleAssignmentError`, `InconsistentConstraintsError`
  - `build_disorder_model(filepath=None, *, crystal=None, coupled=False, independent_assemblies=False)` reads the decisions that `method="enumerate"` multiplies out from one solver run and builds no replica. Records carry source-site labels, disorder groups and assemblies, occupancies, element counts, and symmetry-operation indices; `DisorderAlternative.occupancy_weight` is the solver's ranking score (sum of site occupancies), not a Boltzmann factor or a statistical probability. `DisorderModel.id_basis` states what identifiers are built from: with per-site symmetry-operation provenance and unique label/operation pairs they use site labels and operation indices and do not change when the atom-site loop is reordered; otherwise they contain a digest of source-site indices and hold for one row order only. Source-site indices are valid for one build only. Orbit membership and equivalent alternatives are declared only for decisions that lie inside one symmetry-operation copy; `DisorderOrbit.equivalence_note` gives the reason otherwise. `DisorderDecision.alternatives_complete`, `DisorderDecision.alternatives_truncation`, and `DisorderDecision.reference_inserted` are reported by the solver's alternative search.
  - `DisorderModel.enumerate(constraints=None, limit=None)` restricts the per-decision choices before the product is formed and returns a `DisorderEnumeration`, a sequence of ordered replicas. Coupling classes are compiled into joint decisions before ranking, so a top-N limit returns the N highest-weight admitted assignments. Each replica's `DisorderProvenance.requested_assignment` is what enumeration selected, `DisorderProvenance.realized_assignment` is read back from the kept sites after solver post-processing (a decision maps to no alternative when none matches exactly), and `DisorderProvenance.constraint_status` says whether the constraints hold on the realized assignment (satisfied, violated with `DisorderProvenance.violated_constraints`, or not assessed). `DisorderModel.assess_constraints` applies the same test to any assignment. Without constraints the replicas and their order are those of `generate_ordered_replicas_from_disordered_sites(method="enumerate")`, except that an entry the solver fills with a copy of its first replica is reported as rejected instead of returned. `DisorderEnumeration.truncated`, `DisorderEnumeration.truncation_reason`, and `DisorderEnumeration.rejected` report a top-N limit, the solver enumeration cap, and assignments removed by solver post-processing. `DisorderModel.count(constraints)` returns the number of admitted assignments without building a replica; as a number of replicas it is an upper bound.
  - These provenance fields are unset on replicas from the optimal, random, and enumerate methods of the replica generator, and `DisorderProvenance.to_dict()` omits their keys in that case. Names, identifier format, and schema `molcrys.disorder_decision_model.v1` may change. See [Disorder decision model](disorder-decisions.md).
- `DisorderInfo` carries CIF-derived metadata including the chemical formula moiety and Z value for stoichiometry validation during disorder resolution. These come from the first parsed data block with case-insensitive CIF tags on both the pymatgen and lightweight readers; missing, `?`/`.`, or invalid (non-positive, non-integral, non-numeric) values leave the field unset, which skips the formula filter. See [disorder integrity](disorder-integrity.md).

### `mck.analysis.interactions`
Weak-interaction detection plus continuous scoring. Raw detectors return records; `interaction_profile` summarizes counts and scores.

- `interaction_profile` aggregates three interaction families: hydrogen bonds, halogen bonds, and pi-stacking (parallel + T-shape). C-H···π is subsumed by T-shape pi-stacking; H···H close contacts are excluded as packing artifacts. The standalone detectors `find_ch_pi` and `find_h_h_contacts` remain importable.
- Pi-stacking uses subtype-specific geometry: parallel stacking filters by interplane distance h; T-shape uses centroid distance d with a wider cutoff and scoring center.  T-shape records include an approach distance field — the minimum distance from either ring's edge to the other ring's plane (negative = stem penetration, absent for parallel subtypes).
- Base/local identity: `AtomRef`, `RingRef`, `BaseInteraction`, `build_crystal_atom_offsets`, `AtomLocalGeometry`, `LocalGeometry`, `LocalGeometryCache`, `RingGeometry`, `ChemicalIdentity`, `ChemicalIdentityCache`. `RingGeometry.cycle_atom_indices` preserves a deterministic edge-connected traversal for rendering.
- Detectors: `HydrogenBond`, `HydrogenBondCriteria`, `find_hydrogen_bonds`, `HalogenBond`, `HalogenBondCriteria`, `find_halogen_bonds`, `PiStacking`, `PiStackingCriteria`, `PiStackingSubtype`, `find_pi_stacking`, `find_pi_stacks`, `CHPiInteraction`, `CHPiInteractionCriteria`, `find_ch_pi`, `find_ch_pi_interactions`, `HHContact`, `HHContactCriteria`, `find_h_h_contacts`, `get_bonding_threshold`
- Scoring/profile: `InteractionProfile`, `InteractionScoreSummary`, `interaction_profile`, `ScoringParams`, `DEFAULT_SCORING_PARAMS`, `composite_score`, `gaussian_kernel`, `lorentzian_kernel`, `normalized_vdw_distance`, `scaled_cutoff`, `vdw_radius_sum`

### `mck.kinematics`
Geometry-only kinematic intermediate representation: how a structure is allowed to move. Conventions, tolerance classes, endpoint policies, constraint semantics and the supported scope are recorded in [kinematics contracts](kinematics.md).
- Independent instance states from shared templates: `TemplateKinematics`, `materialize_molecular_instances`.

- Body geometry and attachments: `BodyGeometry` (explicit chart kind, size, reference positions and derivatives), `RigidGeometry`, `LinearModeGeometry`, `CartesianGeometry`, `NonlinearGeometry`, `AttachmentFrame`, `FixedAttachmentFrame`, `TwoAtomAttachmentFrame`, `ThreeAtomAttachmentFrame`, `FixedJointConstraint`
- Geometry observables: `GeometryObservable`, `GeometrySnapshot`, `GeometryTangent`, `ObservableError`, `DegenerateObservableError`, `AtomPosition`, `AtomDistance`, `BondAngle`, `DihedralAngle`, `SignedVolume`, `CremerPopleObservable`, `CompositeObservable`, `CosineObservable`, `ObservableConstraint`
- Task-space IK and continuation: `ObservableTarget`, `TaskReport`, `IKProblem`, `IKResult` (final observable and regularizer costs), `IKStatus`, `solve_kinematic_ik`, `ObservableSchedule`, `CompositeSchedule`, `ContinuationError`, `ContinuationPath`, `ContinuationResult`, `plan_kinematic_continuation`, `resample_continuation`
- Monocyclic models: `RingPolicy`, `RingModel`, `build_ring_model`
- Classified ring systems: `RingSystemPolicy`, `build_ring_system_model`
- Model: `KinematicModel`, `BodySpec`, `JointSpec`, `JointKind`, `LocalModeSpec`, `EndpointPolicy`, `ConservedSkeleton`, `ConservedBond`, `KinematicTolerances`, `DEFAULT_TOLERANCES`
- Decomposition and structure views: `DecompositionPolicy`, `DecompositionResult`, `FlexibilityPolicy`, `CellPolicy`, `StructureView`, `ComponentView`, `structure_view`, `build_decomposition`
- Charts and state: `CoordinateLayout`, `KinematicState`, `RootSlot`, `JointSlot`, `LocalModeSlot`, `CellSlot`, `CellChart`, `BranchPolicy`, `ANGULAR_PERIOD`, `STRAIN_GENERATORS`, `build_layout`, `clip_state`, `coerce_branch_policy`, `interpolate_states`, `interpolate_rotation`, `interpolate_scalar`, `lift_angle`, `wrap_angle`, `replace_root_pose`, `root_rotation`, `root_slot`, `root_translation`
  `CellChart` uses right-acting Cartesian logarithmic strain, with its strain bound
  measured by the tensor Frobenius norm; cell mismatch uses the Cartesian
  deformation residual described in the kinematics contracts.
- Cell-deformation constraints (section 7.2 of the kinematics contracts): `CellDeformationConstraint`, `VolumeRatioBound`, `TotalLogStrainBound`, `PrincipalStrainBound`, `ReferenceAxisShear`, `ReferencePathDeviation`, `ReferenceCellPath`, `CellConstraintSet`, `CellKinematicConstraint`, `CellCurve`, `SamplingSpec`, `AcceptanceScope`, `ChordChart`, `EvidenceKind`, `VerdictStatus`, `ProjectionStatus`, `ComponentDiagnostic`, `CellStateReport`, `CellProjection`, `ScopeVerdict`, `CellPathReport`
  A set checks a cell state, projects it into the feasible set and reports
  whether it got there, hands the members to the optimizers as
  `KinematicConstraint` rows, and verifies a cell curve over three separate
  acceptance scopes. `VolumeRatioBound` is the implementation behind
  `IntervalContactOptions.volume_ratio_bounds`.
- Forward kinematics and tangent derivatives: `evaluate_positions`, `body_transforms`, `current_lattice`, `JointFrame`, `joint_world_frame`, `jvp`, `vjp`, `materialize_jacobian`, `apply_tangent`, `tangent_size`, `tangent_slices`, `finite_difference_positions`, `local_mode_displacements`, `validate_state`
- Constraints: `KinematicConstraint`, `ConstraintKind`, `ConstraintResidual`, `FixedAtomsConstraint`, `DistanceConstraint`, `RingClosureConstraint`, `SymmetryCouplingConstraint`, `evaluate_constraint`, `constraint_residuals`, `constraint_jacobian`, `constraints_satisfied`, `ring_closure_constraints`
  Image offsets are integer triples restricted to periodic axes; distance
  derivatives include the motion of the current lattice.
  Crystallographic coupling checks the state-lattice metric; opaque callables
  require explicit general-geometric coupling mode.
- Endpoint fitting: `FitResult`, `FitResiduals`, `FitStatus`, `fit_state`, `fit_reference`, `resolve_atom_mapping`, `require_endpoints`
  Complete structure fits validate mapping, topology, PBC and lattice; explicit
  coordinate-only fits use a separate success status.
- Optional trajectory optimisation (M4, separately callable): `ContactPolicy`, `TrajectoryObjective`, `SolverBudget`, `SolverStatus`, `OptimizationResult`, `optimize_kinematic_states`, `interval_increments`, `deformation_energy`, `contact_energy`, `objective_breakdown`, `trajectory_objective_gradient`, `image_distance_strain_jvp`, `SearchBudget`, `SearchResult`, `bounded_branch_search`, `deterministic_interior_seeds`
  Its fixed diagonal reference metric includes an explicit cell term and reports
  coordinates stabilized by a positive numerical floor. The solver uses the
  analytic gradient of that geometric total. Variable-cell contact is limited
  to the frozen-screen strain ball and shared skin.
  Scheduled ring bonds require per-sample targets, so `optimize_kinematic_states`
  returns `SolverStatus.UNSUPPORTED` for those models.
  bounded_branch_search reports selected_local, budget_exhausted,
  all_failed, not_optimized, or unsupported. A selected local result is
  not a global optimum.
- Errors: `KinematicError`, `KinematicModelError`, `DecompositionError`, `UnsupportedStructureError`, `EndpointRepresentationError`, `ConstraintError`, `PathValidationError`

### `mck.constants`
Element data and bond-detection thresholds.

- Data: `ATOMIC_MASSES`, `ATOMIC_RADII`, `VDW_RADII`, `METAL_ELEMENTS`
- Thresholds: `METAL_THRESHOLD_FACTOR`, `NON_METAL_THRESHOLD_FACTOR`, `METAL_NON_METAL_THRESHOLD_FACTOR`, `DEFAULT_NEIGHBOR_CUTOFF`
- Config: `BOND_ROTATION_AXIS_TOLERANCE`, `BFDH_GEOMETRY_TOLERANCE`, `PERIODIC_NEIGHBOR_TOLERANCE_A`, `SHELL_TIER_DISTANCE_TOLERANCE_A`, `PARTIAL_OCCUPANCY_TOLERANCE`, `MIN_PERIODIC_CELL_VOLUME_A3`

### `mck.utils`
Geometry, rigid-body math helpers, and graph utilities.

- Graph: `graph_invariant`
- Coordinates/PBC: `frac_to_cart`, `cart_to_frac`, `minimum_image_distance`, `minimum_image_fractional`, `minimum_image_vector` (exact minimum image on general cells, including partial periodicity; not fractional rounding), `unwrap_positions_along_bonds`, `volume_of_cell`
- Fractional affine: `apply_fractional_affine`, `fractional_linear_to_cartesian`
- Vector/angles: `normalize_vector`, `distance_between_points`, `angle_between_vectors`, `dihedral_angle`
- Rotations/alignment: `skew_matrix`, `unskew_matrix`, `kabsch_align`, `rotation_to_axis_angle`, `rotation_log_vector`, `rotation_exp_vector`, `rotation_matrix_to_quaternion`, `quaternion_to_rotation_matrix`, `quaternion_slerp`
- Lattice orientation: `orient_lattice`
- Lattice interpolation: `lattice_deformation_logm`, `lattice_at_lambda`
- SE(3): `se3_log`, `se3_exp`

### `mck.periodic`
Domain-neutral periodic quotient multigraph. Orientation, gauge, basis, adapters, and migration notes are in [Periodic quotient graphs](periodic-graph.md). Chain winding, chemistry records, coordination-shell JSON, and the CLI stay on their existing types.

- Graph: `PeriodicEmbedding`, `PeriodicQuotientEdge`, `PeriodicQuotientGraph`, `PeriodicQuotientNode`, `PeriodicQuotientView`, `reversed_edge`
- Analysis: `ClosedWalkTranslation`, `CoverComponentFamily`, `PeriodicGraphAnalysis`, `QuotientComponent`, `TranslationSubgroup`, `analyze_periodic_graph`, `closed_walk_translations`, `cover_component_families`, `cover_multiplicity`, `periodic_rank`, `quotient_components`, `quotient_cycle_rank`, `translation_subgroups`
- Transforms: `EmbeddedQuotientGraph`, `SupercellQuotientGraph`, `SupercellReplication`, `apply_node_gauge`, `apply_unimodular_basis`, `equivalent_supercell`, `relabel_nodes`, `replace_lattice`, `shift_embedding_origin`
- Adapters: `CallerGraphProvenance`, `ChemicalGraphProvenance`, `FragmentEdgeProvenance`, `FragmentGraphProvenance`, `GraphAttribute`, `PeriodicGraphAdaptation`, `PeriodicGraphProvenance`, `PolyhedronGraphProvenance`, `QuotientGraphProvenance`, `adapt_caller_graph`, `adapt_chemical_entity`, `adapt_fragment_graph`, `adapt_periodic_graph`, `adapt_polyhedron_network`, `fragment_graph_from_provenance`, `to_periodic_quotient_graph`

### `mck.nets`
Material-agnostic net topology, linking, and duality on the shared quotient graph. The algorithm and its limits are in [Periodic net topology](net-topology.md).

- Policies: `DISORDER_MODES`, `EDGE_KINDS`, `NODE_KINDS`, `PARTITION_MODES`, `DisorderPolicy`, `EdgePolicy`, `NodePolicy`, `PartitionPolicy`, `policies_from_mapping`
- Site graph: `EdgeProvenance`, `NodeProvenance`, `PeriodicSiteGraph`, `build_periodic_site_graph`, `site_graph_from_quotient`
- Decomposition: `NetCandidate`, `NetDecomposition`, `NetProposal`, `decompose_periodic_nets`
- Equivalence: `ComponentTopology`, `NetEquivalence`, `TopologyCharacterization`, `characterize_periodic_net`, `compare_periodic_nets`, `verify_topology_witness`
- Symbols: `NetSymbols`, `NodeSymbols`, `periodic_net_symbols`
- Embedding and duality: `LinkingAssessment`, `assess_linking`, `DualityAssessment`, `PeriodicTiling`, `TilingAdjacency`, `TilingFace`, `assess_duality`
- Report: `SCHEMA`, `NetAnalysisLimits`, `NetTopologyReport`, `analyze_periodic_net_system`, `limits_from_mapping`

## See Also

- Detailed workflows: [Tutorials](tutorials.md)
- Command-line interface: [CLI Reference](cli.md)
- Disorder architecture: [Architecture](architecture.md)
- Docker/cloud usage: [Docker Guide](docker.md)
- Exact function signatures: source docstrings
- Periodic quotient graphs: [Periodic quotient graphs](periodic-graph.md)
- Periodic net topology: [Periodic net topology](net-topology.md)
- CoFrame path initialization: [CoFrame](coframe.md)
