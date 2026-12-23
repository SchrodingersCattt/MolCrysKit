# MolCrysKit Tutorials

## Composable Geometry for Initial Paths

Construct mapped endpoints or explicit warm images using the general
interpolation APIs, then apply caller-defined geometric coordinates and soft
schedules when appropriate. Moving groups can be prescribed per image during
IDPP refinement, while coordinates can combine distances, angles, signed
volumes, or custom differentiable functions. See [Path coordinates and
restraints](path-coordinates.md) for a complete example, units, periodic image
choices, diagnostics, and limitations. These are geometry operations, not
reaction-specific endpoint constructors or electronic-state predictions.

## CoFrame Paths Between Two Crystal Structures

CoFrame (Co-rotating Molecular-Frame Interpolation) builds an initial path
between two crystals that contain the same molecules. It matches molecules
and atoms, moves each molecule along a rigid pose path, and can add the
change of molecular shape in the frame that rotates with the molecule. The
frames are a starting guess for an external path method; no energy is
evaluated.

```python
from molcrys_kit.io import read_mol_crystal
from molcrys_kit.operations import interpolate_coframe

start = read_mol_crystal("start.cif")
end = read_mol_crystal("end.cif")

# Rigid mode: the same frames as interpolate_crystal.
rigid = interpolate_coframe(start, end, n_images=11)

# Conformational mode: the last frame reproduces the mapped end structure.
flexible = interpolate_coframe(start, end, mode="conformational", n_images=11)

# VC-CoFrame: different lattices need an explicit request.
variable = interpolate_coframe(
    start, end, mode="conformational", variable_cell=True, n_images=11
)

record = flexible[0].metadata["coframe"]
print(record["algorithm"], record["mode"], record["endpoint_max_error_A"])
```

The rigid mode is the default and is never replaced by the conformational
mode automatically. The conformational mode refuses inputs it cannot treat
without guessing, each with its own exception: an atom mapping that is not
the unique best fit (`CoFrameAmbiguousMappingError`; pass `atom_mappings` or
`matches`), endpoints with different bond graphs
(`CoFrameConnectivityError`), and a four-coordinate centre with opposite
signed volume (`CoFrameStereoError`). Intermediate frames are not checked:
inspect bond lengths, contacts, and continuity of the sampled frames before
use. Modes, metadata, limits, and the relation to the other path
constructors are described in [CoFrame](coframe.md).

## Atom-Mapped Reactive Initial Paths

`interpolate_reactive_path` moves one or more independently rigid atom groups
with a shared path parameter. `FreeAtomArc` optionally places a free atom on
a polar arc about a pivot; periodic group coordinates are unwrapped along
bonds, and per-image diagnostics describe distances and group rotations.
Atoms outside the groups interpolate between
explicit endpoint coordinates. The result is an initial guess for an external
NEB calculation, not a minimum-energy path.

```python
from pathlib import Path

import molcrys_kit as mck
from ase.io import write
from molcrys_kit.operations import (
  BondChange,
  ReactivePathConfig,
  RigidGroup,
  interpolate_reactive_path,
)

reactant = mck.read_mol_crystal("reactant.cif")
product = mck.read_mol_crystal("product.cif")

result = interpolate_reactive_path(
  reactant,
  product,
  rigid_groups=[
    RigidGroup((0, 1, 2, 3), name="donor framework"),
    RigidGroup((5, 6, 7, 8, 9), name="acceptor"),
  ],
  # Atom 4 is outside both groups and follows its endpoint-defined path.
  bond_changes=[
    BondChange(0, 4, reactant_bonded=True, product_bonded=False),
    BondChange(4, 5, reactant_bonded=False, product_bonded=True),
  ],
  config=ReactivePathConfig(n_images=11),
)

for image_index, atoms in enumerate(result.images):
  image_dir = Path("neb") / f"{image_index:02d}"
  image_dir.mkdir(parents=True, exist_ok=True)
  write(image_dir / "POSCAR", atoms, format="vasp", direct=True, sort=False)
```

Indices refer to the global atom order returned by `reactant.to_ase()`. If the
product atom order differs, pass `product_index_by_reactant` explicitly. Under
periodic boundary conditions the final coordinates may differ from the input
product by recorded integer lattice translations so that the path remains
continuous.

The returned images are flat ASE `Atoms` frames. A reactive path can merge or
split molecular components, so it does not claim that the reactant's
`molecule_index` partition remains chemically valid. That input partition is
retained only as the `reactant_molecule_index` provenance array.

### Declared endpoints and the handoff to an external engine

When only one frame exists, `build_reactive_endpoints` applies a declared
reaction to it: explicit bond changes plus the total charge, the multiplicity,
formal charges and radical sites. It returns two mapped endpoints or refuses
with a named state. `write_reactive_path_trajectory` then writes images that
follow a versioned contract, so an external NEB engine receives the atom
mapping, the bond changes and the declared electronic state with the
coordinates.

```python
from molcrys_kit.io import write_neb_input
from molcrys_kit.operations import (
  DeclaredReaction,
  ReactiveElectronicState,
  build_reactive_endpoints,
  interpolate_reactive_endpoints,
  read_reactive_path_trajectory,
  write_reactive_path_trajectory,
)

endpoints = build_reactive_endpoints(
  reactant,
  DeclaredReaction.proton_transfer(donor=0, hydrogen=4, acceptor=5),
  electronic_state=ReactiveElectronicState(
    total_charge=0, multiplicity=1, formal_charges={0: 1, 5: -1}
  ),
)
result = interpolate_reactive_endpoints(endpoints)
write_reactive_path_trajectory(result, "band.extxyz")

handoff = read_reactive_path_trajectory("band.extxyz")
# Input decks: register a writer for your code first; the package ships none.
# write_neb_input(handoff, "run", engine="my-code")  # text only
```

`examples/reactive_neb_driver.py` runs ASE's NEB over the same file with a
pluggable calculator and reports named outcomes. MolCrysKit itself does not
optimize paths, and the energy of an initial path says nothing about the
minimum-energy path. The contract keys, the refusal states and the driver are
described in [Reactive handoff](reactive-handoff.md).

## Kinematic Paths for Rigid and Articulated Structures

A kinematic model records *how* a structure may move: which atoms form rigid
bodies, which joints connect them, which bounded local modes are declared and
whether the cell is allowed to strain. Build one model from two mapped
endpoints, fit both endpoints into that same model, interpolate on the
coordinate charts and validate the result. The conventions, coordinate layout
and tolerance classes are documented in [Kinematics: conventions and
contracts](kinematics.md).

```python
from molcrys_kit.analysis import describe_trajectory, validate_kinematic_path
from molcrys_kit.kinematics import (
  KinematicModel,
  PathValidationError,
)
from molcrys_kit.operations import interpolate_kinematic

model = KinematicModel.from_structure_pair(
  initial,
  final,
  mapping=mapping,  # model atom id -> final atom id
)
start = model.fit(initial, strict=True)   # FitResult, never snapped
stop = model.fit(final, strict=True)
path = interpolate_kinematic(model, start.state, stop.state, n_images=21)

report = validate_kinematic_path(path)
if not report.accepted:
  raise PathValidationError(report)
print(report.summary())

images = path.to_ase_images()             # list[ase.Atoms]
frames = path.to_crystal_frames()         # list[MolecularCrystal]
description = describe_trajectory(model, frames)
print(description.summary())
```

`strict=True` accepts a fit only when the declared model reconstructs the
target inside the tolerance; it does not require every body to be rigid.
Three endpoint contracts are available. `strict_rigid` keeps fixed local
templates and refuses a target it cannot reconstruct. `bounded_flexibility`
adds one pair-derived bounded shape mode per body whose local template changes
between the endpoints, with `eta` in the declared bounds.
`bounded_approximation` is opt-in: it accepts a rigid best fit, labels the
result approximate and reports the actual reconstructed endpoints and the
residuals against the original targets. Call `FitResult.require_representable`
when a refusal must raise `EndpointRepresentationError` instead of returning a
reported residual.

Tolerances stay in named classes and are never collapsed into one number:
`rigid_position_A` for analytic rigid targets, `position_A` for general
forward-kinematics agreement, `fit_position_A` for endpoint acceptance,
`constraint_position_A` and `constraint_angle_rad` for hard constraints, and
`reconstruction_position_A` for flexible-body reconstruction. Every report
prints the achieved value next to the tolerance it was compared with.

The adapters are the only place where ASE objects appear. `path.to_ase_images`
works for molecule and crystal models; `path.to_crystal_frames` requires a
crystal model and a `MolecularCrystal` template. Both preserve atom ids,
element order, the molecule partition, cell and pbc; they drop stale fractional
arrays, cached calculator results and coordinate-derived bond records, and they
record the path source, progress value and frame index in `Atoms.info` or
crystal metadata. Pass `template=` to control the payload and cell of the
frames; a template whose atom count differs from the model raises
`KinematicError`. When the model declares a variable cell, every frame carries
the **state** lattice (`current_lattice(model, state)`) and its pbc, not the
reference cell of the template. `states_from_crystal_frames` fits an existing
trajectory into one existing model, so every frame is described with the same
ownership and charts and carries its own residual.

Describe a trajectory with `describe_trajectory`, which accepts model states or
external structures. It reports lifted joint values, bounded mode values, cell
strain, root poses with their lattice image shifts, the achieved fit residual
and the largest change of every slot between consecutive frames.
`compare_kinematic_paths` compares two paths over compatible models: it reports
model compatibility, the maximum per-sample Cartesian deviation and the sample
where it occurs, endpoint agreement, and the declared objective terms when an
objective is supplied. A different branch is reported as a positional
divergence and is not labelled invalid.

Read the validation report literally. Clearance and contact checks certify the
sampled frames only; they never prove continuous clearance. A rejected or
missing path never proves that no path exists. These are geometric paths: they
make no claim about mechanisms, transition states, barriers, dynamics or free
energies. A local shape mode is a geometric allowance, not a chemical
certification.

A variable-cell model also fits the cell. `fit` reads the target lattice and
pbc, fits the strain chart (rotations and strains beyond `max_strain` are typed
refusals) and reports `cell_strain_residual` next to the positional residual;
an endpoint is accepted only when both are inside tolerance.

For an isolated five-, six- or seven-membered ring, `RingPolicy` builds a
flexible body and a constraint for every ring bond. The general observable IK
solver can follow Cremer–Pople (CP) targets or other geometric targets while
transporting attached branches. Fixed bonds, explicitly scheduled bond lengths
and bounded bond lengths are separate policies. Unsupported fused, spiro and
bridged systems produce typed refusals. Contact screening and periodic
constraints use the **state** lattice.

`set_ring_conformation` returns a new structure for a CP target;
`interpolate_ring_conformation` follows a schedule and validates each stored
sample. Pass a second complete structure when exact mapped endpoints are
required. With a CP target alone, the result records the narrower
`observable_targets` endpoint scope. The solver is local and may fail to find a
feasible solution; the path certificate covers the sampled frames only. See
`examples/constrained_ring_example.py` for an executable example and
[Kinematics: conventions and contracts](kinematics.md) for the bond, attachment
and stereochemistry contracts.

The direct interpolation above is sufficient for the core workflow. An
optional fixed-topology trajectory optimizer is separately callable through
`optimize_kinematic_path`; it is not required to build, validate or export a
kinematic path. It enforces declared joint and mode bounds as a solver box,
weights a non-uniform mesh by its interval widths and keeps the iteration and
wall-clock budgets cumulative across its frozen-list rebuilds.

Two deterministic offline scripts document the workflows:
`examples/kinematic_path_example.py` builds a pair-based model, fits both
endpoints, interpolates, validates and prints the report, and
`examples/kinematic_ring_example.py` adds a hinged pair and a cut-ring closure
workflow, printing the measured closure sensitivity, the honest refusal of a
closure-violating path, a closure-preserving path and the infeasible-target
report.
## Cell Deformation with Rigid Molecules

`MolecularCrystal.transform_cell` changes the cell metric. `position_mode` says
what happens to the atoms:

| `position_mode` | Molecular geometry | Molecular centres |
| --- | --- | --- |
| `rigid_molecule` (default) | unchanged | stay at their Cartesian positions (whole-molecule wrapping only) |
| `affine` | strained with the cell | follow the cell |
| `rigid_fractional_com` | unchanged, including orientation | mass-weighted fractional coordinates unchanged |

Use `rigid_fractional_com` for packing-distance, rigid-unit strain, or density
scans. Build every target from the original structure, not from the previous
target.

```python
import numpy as np
from molcrys_kit.analysis import check_cell_integrity
from molcrys_kit.io import read_mol_crystal

source = read_mol_crystal("input.cif")
for scale in (0.98, 1.00, 1.02, 1.05):
    target = source.transform_cell(
        matrix=scale * np.eye(3),  # or new_lattice=...
        position_mode="rigid_fractional_com",
        wrap_mode="centroid",
    )
    report = check_cell_integrity(target, reference=source)
    print(scale, report.passed, report.details["contacts"].get("count"))
```

For each finite molecule or ion `m` with atomic masses `m_i`, the centre
`c_m = sum(m_i r_i) / sum(m_i)` keeps its fractional coordinate
`f_m = c_m A^-1`, and every atom moves by the same translation
`f_m A' - c_m`. Masses come from `get_masses()`, so isotope masses stored on the
atoms are used. Molecules that cross a cell face are made contiguous from their
stored bond records first.

- The mode needs an ordered structure of finite molecules and ions. Periodic
  covalent or coordination components, unresolved disorder, and molecules whose
  bonds cannot be reconciled with their coordinates are refused. "Ordered" means
  a resolved replica, or no partial occupancy and no disorder group or assembly
  label.
- Bond records are checked before anything moves: a malformed or non-finite
  record, an endpoint outside the molecule, image shifts that disagree with the
  vectors around a ring or between two contacts of one atom pair, or a vector
  longer than a bond while a closer periodic image of the pair exists are
  refused. A bond that is in no ring may carry any integer shift, because
  geometry edits such as `translate_molecule` keep the producer's image.
- `wrap_mode="centroid"` may add one lattice translation per molecule along
  periodic axes. `wrap_mode="none"` keeps the centres of mass exact without
  that translation. `wrap_mode="atom"` is refused.
- A uniform scale `s` multiplies the volume by `s**3`. An anisotropic strain or
  shear need not keep the parent space group.
- This is a geometric construction. It does not relax the structure, resolve
  overlaps, or imply mechanical stability. `report.details["contacts"]` lists
  atom pairs closer than their summed covalent radii, including periodic
  self-images; they do not fail the audit. `available: false` means the contacts
  are unknown, not that there are none.

### Writing the result

`check_cell_integrity(target, reference=source)` states exact invariants of the
in-memory result (tolerance 1e-8 Å). What survives a file depends on its format:

| | Extended XYZ | CIF |
| --- | --- | --- |
| Coordinate precision | 8 decimals, Cartesian | 6 decimals, fractional |
| Cartesian frame | kept | rebuilt from lengths and angles, so a sheared cell comes back rotated |
| Unwrapped centres (`wrap_mode="none"`) | kept | lost: every atom is written inside the cell |
| Molecule partition | kept | kept (see below) |

Use Extended XYZ when absolute coordinates matter. After a CIF round trip, a
strict comparison with the source can fail for the reasons above even though
nothing physical changed.

A CIF written from a `rigid_fractional_com` result is read back with its own
bond table as the complete connectivity, so contacts created by compression do
not become bonds. If the table does not reproduce the molecules the file
declares, reading fails. The check covers which atoms form each molecule, not
every bond inside it: a ring that lost one bond still passes.

To perceive bonds from distances instead, as for any other CIF, pass
`bond_thresholds={}` (the default thresholds) or your own `bond_thresholds` or
`bond_scale`. In a compressed cell this can join molecules that only touch.

The same operation from the command line:

```bash
mck operate transform-cell input.cif -o expanded.cif \
  --matrix 1.05 0 0 0 1.05 0 0 0 1.05 \
  --position-mode rigid_fractional_com --wrap-mode centroid --json
```

## Extended XYZ Dataset Bundles

MolCrysKit can write molecular-crystal datasets as multi-frame ASE Extended XYZ
files.  Each frame is flattened from a `MolecularCrystal` while preserving the
unit cell, PBC flags, and molecule membership through the `molecule_index`
array.  Use per-frame `info` for provenance such as refcodes or motif labels.

```python
from molcrys_kit.io.cif import read_mol_crystal
from molcrys_kit.io.extxyz import read_extxyz, write_extxyz

refcodes = ["ABAZIN", "ABAZOT"]
crystals = [read_mol_crystal(f"cache/{refcode}.cif") for refcode in refcodes]

frame_info = [
  {
    "dataset_id": "DeepMolCryst-26",
    "refcode": refcode,
    "source_family": "weak_interactions",
    "motif": "hydrogen_bond",
    "query_id": "Q26-WI-HYDROGEN-BOND-001",
    "frame_index": i,
  }
  for i, refcode in enumerate(refcodes)
]

write_extxyz(
  crystals,
  "hydrogen_bond.extxyz",
  info=frame_info,
)

# Use index=":" for dataset bundles; the default index=None returns only the
# last frame, following ASE convention.
bundle = read_extxyz("hydrogen_bond.extxyz", index=":")
print(len(bundle), bundle[0].metadata["refcode"])
```

The same file can be consumed directly by ASE-based MLIP tooling:

```python
import ase.io

frames = ase.io.read("hydrogen_bond.extxyz", index=":", format="extxyz")
print(frames[0].info["refcode"])
```

## Crystallographic symmetry paths

MolCrysKit represents a crystallographic operation in conventional fractional
column form, but applies it to the package's row coordinates as
`f_prime = f @ W.T + w`.  Operations are not restricted to a particular space
group or axis.

```python
from molcrys_kit.io import read_cif_symmetry, read_mol_crystal
from molcrys_kit.operations import (
  SymmetryPathConfig,
  build_symmetry_path_plan,
  interpolate_symmetry_path,
)

crystal = read_mol_crystal("input.cif")
symmetry = read_cif_symmetry("input.cif")
operation = symmetry.operations[1]
plan = build_symmetry_path_plan(
  crystal,
  operation,
  config=SymmetryPathConfig(n_images=7, method="slerp"),
)
frames = interpolate_symmetry_path(plan)
```

The operation defines the exact transformed endpoint. Every accepted molecule
must be reachable by a proper rigid rotation and translation. The default limits
are a mass-weighted fit RMSD of 0.05 Å and a maximum covalent-bond length error
of 2%. Both are configurable through `RigidReachabilityTolerance`. An endpoint
that requires deformation beyond these limits raises `RigidReachabilityError`.

The planner uses the recorded contacts to unwrap bonded pieces for the rigid
fit. It keeps the original coordinates in the first frame and applies the same
per-atom image convention throughout. The final coordinates can therefore
differ from `plan.target` by lattice translations on periodic axes. A finite
molecule split across a cell face can rotate freely. A periodic chain can turn
about its repeat direction. A layer or framework can only slide. The fitted
rotation must preserve each independent translation around a bond cycle, and
the mapped periodic contacts must agree with the target. For example, the two
equivalent sites of a zigzag chain can sometimes exchange places to realize
an inversion by a slide.

`transform_crystal_fractional` gives the endpoint directly, including the
transformed bond images. Inversion and reflection swap the stored tetrahedral
parity tokens (`@` and `@@`) and keep the cis/trans double-bond tokens. An
operation that mixes periodic axes with open ones raises `ValueError`. The
molecular center is shifted back only along periodic axes. For a slab open
along z, reflecting a site at z = 8 Å gives z = −8 Å.

If an operation merely permutes symmetry-equivalent molecules already present
in the full cell, the default planner rejects it as a zero-displacement relabeling
rather than writing many identical trajectory frames.
An explicitly supplied target must represent the same operation-generated
endpoint within `correspondence_tolerance_angstrom`; an unrelated rigid target
is rejected before any frames are created.

Use `validate_subgroup`, `left_cosets`, and `domain_representatives` to enumerate
domain states from arbitrary finite parent/subgroup operation sets.  These
functions compare affine operations modulo integer lattice translations and do
not rely on the order of operations in a CIF.

Generated paths are geometric initial guesses, not kinetic barriers.  Validate
contacts and electronic-structure convergence before using them to initialize a
separate NEB or string calculation.

## Hydrogen Completion

MolCrysKit provides functionality to add hydrogen atoms to molecular crystals based on geometric rules, chemical constraints, and CIF formula metadata when available. This is particularly useful for generating complete structures from X-ray diffraction data, which often does not resolve hydrogen positions.

**Note:** `target_elements` is optional. When it is `None` (the default), all heavy atoms are processed. When provided, it acts as a whitelist (for example, `["O", "N", "C"]`).

### Key Features:
- Automatic determination of hydrogen atom positions based on coordination geometry
- Support for common coordination geometries (tetrahedral, trigonal pyramidal, bent, etc.)
- The two H on a terminal sp2 atom (`=CH2`, amide or aniline `NH2`) are placed in the plane of the atom it is bonded to, whatever the orientation of the molecule in the cell. If that atom fixes no plane, for example because it is pyramidal, the plane is arbitrary
- Customizable rules for specific atom types
- Configurable bond lengths for different atom pairs
- Preservation of molecular topology during hydrogen completion
- CIF `_chemical_formula_moiety` support: when a parseable moiety formula matches a molecular fragment, its H count is used to correct the heuristic plan before H atoms are placed
- Periodic chains, layers and frameworks: neighbours across a cell boundary count towards each atom's coordination (`optimize_torsion` leaves these components as placed)

### Best Practices:
- Verify that the crystal structure is of sufficient quality for hydrogen addition
- Consider using custom rules for specific chemical environments
- Use `use_formula_moiety=False` only when you explicitly want the older heuristic-only behavior
- Validate the hydrogen-bonding network after hydrogen completion
- Use appropriate bond lengths for your specific system

### Basic Usage:
```python
import molcrys_kit as mck
from molcrys_kit.operations import add_hydrogens
from molcrys_kit.io.output import write_cif

# Load a molecular crystal from a CIF file
crystal = mck.read_mol_crystal('bulk.cif')

# Add hydrogens with default rules.
# If the CIF contains _chemical_formula_moiety, it is used to correct
# per-fragment H counts; geometry/placement still comes from heuristics.
hydrogenated_crystal = add_hydrogens(crystal)

print(f"Original crystal has {crystal.get_total_nodes()} atoms")
print(f"Hydrogenated crystal has {hydrogenated_crystal.get_total_nodes()} atoms")

# Add hydrogens with custom rules and an element whitelist
custom_rules = [
    {
        "symbol": "N",              # Nitrogen atoms
        "geometry": "trigonal_pyramidal",  # Geometry to use
        "target_coordination": 3,   # Target coordination number
    },
    {
        "symbol": "O",              # Oxygen atoms
        "geometry": "bent",         # Geometry to use
        "target_coordination": 2,   # Target coordination number
    }
]

# Custom bond lengths for specific atom pairs
custom_bond_lengths = {
    "O-H": 0.96,  # Bond length in Angstroms
    "N-H": 1.01,
    "C-H": 1.09,
}

hydrogenated_crystal = add_hydrogens(
    crystal,
    target_elements=["O", "N", "C"],
    rules=custom_rules,
    bond_lengths=custom_bond_lengths,
    use_formula_moiety=True,  # default; set False for heuristic-only mode
)

# Save the hydrogenated crystal to a CIF file
write_cif(hydrogenated_crystal, 'hydrogenated_bulk.cif')
```

## Surface Generation (Slab Creation)

MolCrysKit provides functionality for generating surface slabs from molecular crystals while preserving molecular topology. The surface generation ensures that intramolecular bonds are not broken during the cutting process, treating molecules as rigid units.

### Key Features:
- Miller index specification for surface orientation (h, k, l)
- Preservation of molecular topology during cutting
- Adjustable number of layers and vacuum spacing. The vacuum is the minimum gap between the outermost atoms of the slab and of its periodic image, also when molecules reach beyond the layers their centroids sit in
- Automatic molecular centroid-based layer assignment

### Best Practices:
- Choose Miller indices that align with crystal symmetry for optimal results
- Use sufficient vacuum spacing (typically 10-20 脜) to avoid inter-slab interactions
- Consider the number of layers needed for your specific application
- Validate that molecules remain intact after slab generation

### Basic Usage:
```python
import molcrys_kit as mck
from molcrys_kit.operations import generate_topological_slab
from molcrys_kit.io.output import write_cif

# Load a molecular crystal from a CIF file
crystal = mck.read_mol_crystal('bulk.cif')

# Generate a surface slab with specific Miller indices (layers or min_thickness required)
slab = generate_topological_slab(
    crystal=crystal,
    miller_indices=(1, 1, 0),  # Miller indices of the surface
    layers=3,                  # Number of layers in the slab
    vacuum=10.0                # Vacuum thickness in Angstroms
)

print(f"Generated slab with {len(slab.molecules)} molecules")

# Chains, layers and frameworks cannot be kept whole: the slab keeps their
# bonds inside it, warns about the ones that end at a surface and counts them
# in slab.metadata["slab_dangling_bonds"]. The count is of bond ends left open
# on atoms kept in the slab, one for each contact a surface cuts; it is not a
# count of atoms. A kept bond has two ends, so twice the kept bonds plus this
# count equals the bond ends those atoms had in the crystal.

# Save the slab as a MolecularCrystal to a CIF file
write_cif(slab, 'slab.cif')

# To obtain an ASE Atoms object (e.g. for other workflows), use slab.to_ase()
slab_atoms_obj = slab.to_ase()
```

## BFDH Facet Candidate Enumeration

MolCrysKit can propose model-agnostic surface candidates using the
Bravais-Friedel-Donnay-Harker (BFDH) morphology rule.  Pure BFDH ranks facets
by interplanar spacing: planes with larger `d_hkl` are assigned lower relative
growth rates and therefore higher morphological importance.  This is a fast
empirical candidate generator, not a surface-energy calculation.

### Basic Usage

```python
import molcrys_kit as mck
from molcrys_kit.analysis import enumerate_bfdh_facets
from molcrys_kit.io import read_cif_symmetry
from molcrys_kit.operations import generate_slabs_with_terminations

crystal = mck.read_mol_crystal("bulk.cif")
parent_symmetry = read_cif_symmetry("bulk.cif")

# Default: low-index Miller indices up to max_index=2, with
# Donnay-Harker-style systematic-absence filtering when structure symmetry is
# available.
facets = enumerate_bfdh_facets(
  crystal,
  top_n=5,
  include_equivalents=True,
  symmetry=parent_symmetry,
)
for facet in facets:
  print(
    facet.rank,
    facet.miller_index,
    f"d={facet.d_hkl:.3f} 脜",
    f"importance={facet.relative_morphological_importance:.3f}",
  )

# Downstream slab generation remains explicit and topology-aware.
best = facets[0]
slabs = generate_slabs_with_terminations(
  crystal,
  miller_index=best.miller_index,
  term_selection="tasker_preferred",
)
```

Use `miller_indices=[...]` to rank a manually curated list instead of the
default low-index search.  Pass `extinction_filter=False` for pure Friedel
`d_hkl` ranking without systematic-absence filtering.  If desired, pass the
returned candidates to external surface-energy or adsorption workflows for post
hoc re-ranking.

Passing the source `CrystalSymmetry` explicitly is important after disorder
resolution: the selected ordered replica may have lower symmetry than the
experimental average structure. The coordinates then define the nanocluster
contents while the source CIF operations define BFDH facet equivalence and
systematic absences.

## Defect Engineering

Placeholder section for defect engineering functionality covering vacancy generation logic found in [molcrys_kit/operations/defects.py](../molcrys_kit/operations/defects.py). This includes the [VacancyGenerator](../molcrys_kit/operations/defects.py) class and the public API function [generate_vacancy](../molcrys_kit/operations/defects.py) which enable the systematic removal of specific molecular clusters based on spatial relationships. The implementation considers stoichiometric constraints and preserves the overall molecular crystal structure while introducing controlled defects.

## Surface Termination Enumeration and Tasker Analysis

MolCrysKit supports enumerating topologically distinct surface terminations for
any Miller plane, classifying each termination according to Tasker's theory
(adapted for molecular/organic-inorganic hybrid crystals), and building
topology-preserving slabs for the selected terminations.

### Key Concepts

- **Termination** 鈥?a specific way to cut the crystal perpendicular to a Miller
  plane, defined by a fractional *shift* along the stacking direction.  Different
  shifts expose different molecular layers at the surface.
- **Tasker Classification (molecular adaptation)**
  - `TypeI_like`: all surface layers are charge-neutral (e.g. pure organic
    molecular crystals).
  - `TypeII_like`: layers carry charge but the repeat unit has zero net dipole.
  - `TypeIII_like`: polar surface with a non-zero dipole moment per unit area.
- **Tasker-preferred**: `TypeI_like` and `TypeII_like` non-polar terminations are
  preferred (electrostatically stable).

### Charge Assignment Strategy (Hybrid)

Molecular formal charges are determined by a three-level fallback:

1. **user_map** 鈥?explicit `mol_charge_map={"formula": charge}` argument.
2. **auto_guess** 鈥?pymatgen `BVAnalyzer` bond-valence oxidation-state sum.
3. **none** 鈥?zero with a `UserWarning`; Tasker analysis degrades to
   topology-only ordering.

### Example 1: Neutral Organic Crystal (Fast Path)

```python
import molcrys_kit as mck
from molcrys_kit.operations import enumerate_terminations, generate_slabs_with_terminations
from molcrys_kit.io.output import write_cif

crystal = mck.read_mol_crystal("examples/Acetaminophen_HXACAN.cif")

# Enumerate unique terminations for (1, 0, 0)
term_infos = enumerate_terminations(crystal, miller_index=(1, 0, 0))
for ti in term_infos:
    print(
        f"[{ti.termination_index}] shift={ti.shift:.4f}  "
        f"type={ti.tasker_type}  preferred={ti.is_tasker_preferred}"
    )
# For a neutral organic crystal all terminations are TypeI_like (fast path).

# Build slabs 鈥?default returns Tasker-preferred terminations
results = generate_slabs_with_terminations(
    crystal,
    miller_index=(1, 0, 0),
    min_slab_size=12.0,
    min_vacuum_size=15.0,
)
for slab, info in results:
    write_cif(slab, f"slab_term{info.termination_index}.cif",
              metadata={"termination_info": info})
```

### Example 2: Salt-Type Crystal with mol_charge_map

```python
import molcrys_kit as mck
from molcrys_kit.operations import generate_slabs_with_terminations
from molcrys_kit.io.output import write_cif

crystal = mck.read_mol_crystal("examples/salt_crystal.cif")

# Provide explicit charges for cation and anion building blocks
results = generate_slabs_with_terminations(
    crystal,
    miller_index=(0, 0, 1),
    min_slab_size=15.0,
    min_vacuum_size=15.0,
    mol_charge_map={"C6H8N": +1, "Cl": -1},   # protonated amine + chloride
    term_selection="all",                        # inspect all terminations
)
for slab, info in results:
    print(
        f"Termination {info.termination_index}: {info.tasker_type}, "
        f"dipole/area={info.dipole_per_area:.4f} e路脜/脜虏, "
        f"preferred={info.is_tasker_preferred}"
    )
    write_cif(slab, f"slab_term{info.termination_index}.cif",
              metadata={"termination_info": info})
```

### CIF Metadata Fields

When `metadata={"termination_info": info}` is passed to `write_cif`, the
following custom fields are written to the CIF header:

| CIF field | Description |
|---|---|
| `_molcrys_termination_shift` | Fractional shift along the stacking direction |
| `_molcrys_termination_index` | Zero-based termination index |
| `_molcrys_tasker_type` | Tasker classification string |
| `_molcrys_tasker_polar` | Boolean polarity flag |
| `_molcrys_tasker_dipole_per_area` | Dipole per surface area (e路脜/脜虏) |
| `_molcrys_charge_source` | Origin of charge data |

---

## Molecule Manipulation

MolCrysKit provides targeted operations on specific molecules within a molecular crystal, including **translation**, **rotation**, **single-atom translation**, and **replacement** (with automatic clash detection and resolution).

All manipulation operations return a **new** `MolecularCrystal` 鈥?the original crystal is never mutated.

Rigid translation, rigid rotation, and single-atom translation keep explicit bond records addressable by their original crystal-global endpoints, including distinct signed periodic images of the same atom pair. Those operations recompute each record's Cartesian vector from the edited coordinates, including when the molecule graph has not been built yet. They keep the input bond graph instead of inferring a new one. Replacement may change composition, so it drops the source formula context.

### Key Features:
- Select molecules by index or by species ID (via stoichiometry analysis)
- Translate molecules by Cartesian or fractional vectors
- Translate one molecule-local atom without inferring bonds
- Rotate molecules around their centre of mass or geometric centroid
- Replace molecules with new ones loaded from XYZ files
- Automatic clash detection: checks minimum atom鈥揳tom distance to host framework
- Automatic clash resolution: random rotations to find a clash-free orientation
- Raises `MoleculeClashError` when clashes cannot be resolved

### Basic Usage 鈥?Functional API:

```python
import molcrys_kit as mck
from molcrys_kit.operations.molecule_manipulation import (
    translate_atom,
    translate_molecule,
    rotate_molecule,
    replace_molecule,
    MoleculeClashError,
)

# Load a molecular crystal
crystal = mck.read_mol_crystal("structure.cif")

# Translate molecule #0 by [1.0, 0.0, 0.0] Angstrom
new_crystal = translate_molecule(crystal, molecule_index=0, vector=[1.0, 0.0, 0.0])

# Translate one atom. atom_index is local to that molecule.
new_crystal = translate_atom(crystal, molecule_index=0, atom_index=1, vector=[0.1, 0.0, 0.0])

# Translate using fractional coordinates
new_crystal = translate_molecule(crystal, molecule_index=0, vector=[0.1, 0.0, 0.0], fractional=True)

# Rotate molecule #0 by 45掳 around z-axis (pivoting at centre of mass)
new_crystal = rotate_molecule(crystal, molecule_index=0, axis=[0, 0, 1], angle=45.0)

# Rotate around centroid instead of COM
new_crystal = rotate_molecule(crystal, molecule_index=0, axis=[0, 0, 1], angle=45.0, center="centroid")

# Replace molecule #0 with a molecule from an XYZ file
try:
    new_crystal = replace_molecule(
        crystal,
        molecule_index=0,
        new_molecule="guest.xyz",     # path to XYZ file
        clash_threshold=1.0,           # minimum acceptable distance (脜)
        max_rotation_attempts=100,     # max random rotations to resolve clashes
    )
except MoleculeClashError as e:
    print(f"Could not place molecule: {e}")
```

### Class-based API with Species Selection:

```python
from molcrys_kit.operations.molecule_manipulation import MoleculeManipulator

crystal = mck.read_mol_crystal("structure.cif")
manip = MoleculeManipulator(crystal)

# Select molecules by species ID (from stoichiometry analysis)
water_indices = manip.select_molecules(species_id="H2O_1")
print(f"Found {len(water_indices)} water molecules: {water_indices}")

# Operate on a specific molecule
new_crystal = manip.translate_molecule(water_indices[0], vector=[0.5, 0.0, 0.0])

# Chain operations (create a new manipulator for each step)
manip2 = MoleculeManipulator(new_crystal)
final_crystal = manip2.rotate_molecule(water_indices[0], axis=[0, 0, 1], angle=30.0)
```

### Rotate a Fragment About a Bond

For an acyclic bond, MolCrysKit can cut the molecular graph at that bond and
rotate either connected component as a rigid fragment. The operation returns a
new object and does not mutate its input:

```python
from molcrys_kit.operations import (
  partition_at_bond,
  rotate_fragment_about_bond,
  rotate_fragment_in_crystal,
)

# Inspect the graph partition first. By default, the side containing atom_j
# is the moving fragment.
partition = partition_at_bond(molecule, atom_i=3, atom_j=4)
print(partition.moving_atoms)

rotated_molecule = rotate_fragment_about_bond(
  molecule,
  atom_i=3,
  atom_j=4,
  angle=60.0,       # degrees; right-hand rule from atom_i to atom_j
  moving_side="j",
)

rotated_crystal = rotate_fragment_in_crystal(
  crystal,
  molecule_index=0,
  atom_i=3,
  atom_j=4,
  angle=60.0,
)
```

The input molecule must have contiguous (unwrapped) coordinates. The operation
does not wrap the rotated fragment back into the primary cell. `atom_i`,
`atom_j`, and `moving_atoms` are local indices in the selected molecule. For a
molecule extracted from a crystal, map them to original crystal/CIF indices via
`molecule.info["atom_indices"]` (that list is indexed by the local index).
ASU-first symmetry replicas instead expose source-site identity through the
per-atom `asym_id` array and `sym_op_index` metadata. After rotation, cached
graph edges use a zero lattice-image shift because the molecule coordinates
stay contiguous. Explicit `bond_records` keep their original crystal-global
endpoints and signed image shifts; each vector is the edited coordinate
difference rebased onto that original image, including when an atom crosses a
cell face.
The operation preserves the molecule's existing chemical graph instead of
re-inferring bonds from the rotated geometry. A disconnected graph raises
`BondRotationSelectionError`. A bond belonging to a ring raises
`RingBondRotationError`: rotating one side independently would break ring
closure, so cyclic puckering requires a constrained ring-conformation operation
rather than a bond cut.

### Reading XYZ Files:

```python
from molcrys_kit.io.xyz import read_xyz

# Load a molecule from an XYZ file
molecule = read_xyz("guest_molecule.xyz")
print(molecule.get_chemical_formula())

# Use it for replacement
new_crystal = replace_molecule(crystal, molecule_index=0, new_molecule=molecule)
```

### Replacement Clash Detection:

When replacing a molecule, the system automatically checks whether the replacement molecule's atoms are too close to the host framework (all other molecules in the crystal):

1. The replacement molecule's COM is aligned to the original molecule's COM
2. Minimum pairwise distance to all host atoms is computed
3. If any distance < `clash_threshold` (default 1.0 脜):
   - Random rotations around COM are attempted (up to `max_rotation_attempts`)
   - Each rotation preserves the COM position
   - If a clash-free orientation is found, it is used
4. If all attempts fail, `MoleculeClashError` is raised with diagnostic info

### Parameters Reference:

| Function | Parameter | Default | Description |
|---|---|---|---|
| `translate_atom` | `atom_index` | required | Molecule-local atom index |
| | `vector` | required | Displacement vector (3D) |
| | `fractional` | `False` | Interpret vector as fractional coords |
| `translate_molecule` | `vector` | required | Displacement vector (3D) |
| | `fractional` | `False` | Interpret vector as fractional coords |
| `rotate_molecule` | `axis` | required | Rotation axis (3D vector) |
| | `angle` | required | Rotation angle in degrees |
| | `center` | `"com"` | Pivot: `"com"` or `"centroid"` |
| `replace_molecule` | `new_molecule` | required | XYZ file path or `CrystalMolecule` |
| | `clash_threshold` | `1.0` | Min distance (脜) to host atoms |
| | `max_rotation_attempts` | `100` | Max rotation tries for clash resolution |
| | `align_method` | `"com"` | Alignment: `"com"` or `"centroid"` |

## Shared Implicit Shapes and Topology-Preserving Nanoclusters

`NanoClusterCarver` creates finite nanoparticle models without re-identifying
molecules, cutting atoms, rebuilding bonds, or adding caps. The output is a
non-periodic `MolecularCrystal` in a tight orthorhombic box. Molecular graphs,
atom order, per-atom arrays, and molecule metadata are copied from the source.

Shapes are vectorized implicit fields: `f(x, y, z) <= 0` is inside. Every shape
also supplies a finite Cartesian search box relative to its center. Geometric
and crystallographic presets are included:

```python
from molcrys_kit.operations import ImplicitShape

sphere = ImplicitShape.sphere(radius=30.0)
box = ImplicitShape.box((20.0, 80.0, 120.0))       # full side lengths
ellipsoid = ImplicitShape.ellipsoid((20.0, 35.0, 60.0))  # semi-axes
cylinder = ImplicitShape.cylinder(radius=20.0, height=100.0, axis=(1, 1, 0.5))
```

A pure-BFDH morphology is the intersection of planes whose center distances
are proportional to `1 / d_hkl`. `max_dimension` scales the largest Cartesian
span of the resulting polyhedron. For a disordered CIF, read the parent
symmetry before generating the ordered coordinates:

```python
from molcrys_kit.io import read_cif_symmetry, read_mol_crystal
from molcrys_kit.operations import ImplicitShape, carve_nanocluster

parent_symmetry = read_cif_symmetry("disordered.cif")
ordered = read_mol_crystal("disordered.cif", resolve_disorder=True)
shape = ImplicitShape.bfdh(
    ordered,
    max_dimension=60.0,
    max_index=2,
    symmetry=parent_symmetry,
)
particle = carve_nanocluster(ordered, shape, vacuum=10.0)
```

`strict_formula` and `independent_assemblies` are optional keyword arguments
on that read. Both default to false. Pass them only when the CIF metadata
support strict composition checks or independent multi-group assemblies.
Omitting them keeps the legacy resolver.

Without explicit symmetry, `MolecularCrystal` and lattice inputs use
lattice-metric facet families and cannot apply space-group translational
absences. Use `miller_indices=[...]` to replace automatic facet enumeration.
Explicit families remain subject to systematic-absence filtering when parent
symmetry is supplied. Set `extinction_filter=False` only when intentionally
retaining an extinct family.
The factory rejects facet sets that do not enclose a finite three-dimensional
shape. This construction is the kinetic BFDH approximation, not a Wulff shape
from surface energies.

Arbitrary 3-D shapes use the same interface. The function must accept NumPy
arrays and return one finite real value per point:

```python
import numpy as np

from molcrys_kit.operations import ImplicitShape, carve_nanocluster


def superellipsoid(x, y, z):
    return (np.abs(x) / 40) ** 4 + (np.abs(y) / 25) ** 4 + (np.abs(z) / 15) ** 4 - 1


shape = ImplicitShape(
    superellipsoid,
    bounds=((-40, 40), (-25, 25), (-15, 15)),
    name="superellipsoid",
)
particle = carve_nanocluster(crystal, shape, vacuum=10.0)
```

`NanoShape` remains an exact compatibility alias of `ImplicitShape`. The
default topology unit is a complete molecule or ion, represented by its
geometric centroid. Set `center_kind="com"` to use center of mass. For mixed
salts, molecule mode preserves each component's graph but does not guarantee
charge neutrality or the source stoichiometric ratio. Use complete source-cell
packets when exact composition is required. The shape center defaults to the
source cell center and can be overridden with Cartesian `center=(x, y, z)` or
fractional `center_frac=(u, v, w)`:

```python
needle = ImplicitShape.box((30.0, 30.0, 600.0))
particle = carve_nanocluster(
    crystal,
    needle,
    topology_unit="unit_cell",
    target_units=537,
    vacuum=8.0,
    batch_size=100_000,
)
assert particle.metadata["nanocluster"]["selected_unit_count"] == 537
```

Without `target_units`, the carver strictly selects representatives satisfying
the field inequality. With `target_units=N`, it selects the smallest stable
`(field value, candidate id)` pairs inside the search bounds. Thus differently
shaped models can contain exactly the same number of complete topology units.
Candidates are evaluated in bounded vectorized batches and only selected units
are copied, so large search regions do not instantiate a rejected supercell.

## Topology-Preserving Void Carving

`VoidCarver` uses the same vectorized shape contract but applies it to the
finite molecule/ion partition already present in a periodic crystal. It keeps
the original lattice and PBC and removes selected units whole:

```python
from molcrys_kit.operations import ImplicitShape, carve_void

shape = ImplicitShape.sphere(18.0)
remaining, removed = carve_void(
    ordered_supercell,
    shape,
    center_frac=(0.5, 0.5, 0.5),
    hit_mode="centroid",
    target_units=48,
    target_spec={"C6H14N2_1": 1, "ClO4_1": 3, "H4N_1": 1},
    species_charge_map={"C6H14N2_1": 2, "ClO4_1": -1, "H4N_1": 1},
    return_removed_cluster=True,
)
assert remaining.metadata["void"]["removed_atom_count"] == 2016
assert remaining.metadata["void"]["removed_net_charge_e"] == 0.0
```

For fixed geometry, `boundary_policy="inside"` rounds every raw species count
down to the largest common stoichiometric-unit count. `"cover"` rounds up and
supplements deficient species with outside candidates having the smallest
positive implicit-field values. For a periodically continuous pore, define one
primitive lattice period and let periodic shape images connect it:

```python
channel = ImplicitShape.through_cylinder(
    radius=10.0,
    lattice=ordered_supercell.lattice,
    direction_hkl=(1, 1, 0),
)
porous = carve_void(ordered_supercell, channel, periodic_images=True)
```

Large-model operations warn when non-unit occupancies or active disorder
metadata remain, but do not silently resolve the structure. Their output
statistics record the input counts under `input_disorder`. Nanocluster, void,
and vacancy operations reject a molecule with `unwrap_completed=False` because
its topology unit is incomplete; ordinary supercell replication remains valid.
Neither nanocluster nor void carving is a 3-D framework/MOF cutting tool, and
neither automatically caps severed network bonds.

## Carving Finite Clusters for QM

MolCrysKit can carve finite, hydrogen-capped cluster models out of any
periodic `MolecularCrystal` so the cluster is ready to feed into
Gaussian / ORCA / Psi4. The carver lives in
`mck.operations.cluster` and emits a `CrystalCluster` (a
non-periodic `CrystalMolecule` subclass) plus a JSON sidecar that
records exactly how the cluster was constructed. The algorithm is
framework-agnostic; the system-specific parameter choices (which seed,
which explicit truncation bonds, which freeze layer, what literature
convention) live in a project-side recipe.

### Two modes

* **`bond_shells`** (default, production): topology-preserving BFS from
  one or more seed atoms. By default the carver keeps the full ligand
  topology and cuts only at metal-ligand boundaries introduced by
  `stop_at_non_seed_metals=True`. Single non-ring C-C bonds are
  truncated only when the caller explicitly provides
  `cut_cc_bonds=[(i, j), ...]` using parent global atom indices; each
  requested bond is validated before carving. Every cut is capped by an
  H atom placed along the original bond vector at the element-specific
  X-H length looked up from `mck.constants.config.BOND_LENGTHS`
  -- the same table that powers `operations.add_hydrogens` (C-H 1.09,
  N-H 1.01, O-H 0.96, S-H 1.34, P-H 1.42). Pass `cap_distance=` to
  force a uniform value for every cap instead, or
  `cap_bond_lengths={"C-H": 1.10, ...}` to tweak individual entries.
* **`rcut`** (diagnostic): radial cutoff -- keep every atom whose
  minimum-image Cartesian distance to any seed is within `rcut`
  Angstrom. Any cut that is *not* a C-C bond raises a warning, since
  this is the classical red flag for accidentally severing C-O / C-N.

### Topology safety and manual C-C cuts

The default `bond_shells` policy is ligand-complete: it does not cut
single C-C bonds automatically. This is the intended production recipe
for compact bridging linkers where breaking the ligand topology would
change the local electronic structure.

`max_atoms` is a hard safety cap, not a soft size optimizer. If the BFS
exceeds this cap -- for example because the selected ligand is
periodically extended -- the carver raises `LigandTopologyOverflowError`
and lists cuttable C-C frontier candidates. Inspect those candidates,
choose chemically sensible cut points, and rerun with
`cut_cc_bonds=[(i, j), ...]`. The carver never auto-picks C-C truncation
sites.

### Freeze convention (`freeze_shell`)

The frozen-atom set written into the sidecar tells the downstream QM
input writer which atoms to hold fixed during geometry optimisation:

* `freeze_shell=0` -- nothing frozen.
* `freeze_shell=1` -- all cap H atoms plus the kept-side atom of every
  cut.  (Wu, Gagliardi, Truhlar, *PCCP* 2018,
  [10.1039/c7cp06751h](https://doi.org/10.1039/c7cp06751h); Vitillo,
  Bhan, Gagliardi, *JPCC* 2023,
  [10.1021/acs.jpcc.3c06423](https://doi.org/10.1021/acs.jpcc.3c06423).)
* `freeze_shell=2` -- as `freeze_shell=1` plus one additional layer of
  heavy atoms inward.  (Gaggioli, Bernales, Gagliardi, *Chem. Sci.*
  2020, [10.1039/d0sc02136a](https://doi.org/10.1039/d0sc02136a).)

The same citations are baked into the default
`ClusterProvenance.convention_reference` so every sidecar carries
provenance for the freeze rule; override the field with your own
system-specific citation when appropriate.

### Seed auto-grouping (`seed_merge_radius`)

By default (`seed_merge_radius=0.0`) each resolved seed produces its
own cluster. Set it to the diameter of a multi-atom node (paddle-wheel
~3.0 脜, M3 trimer ~3.5-3.8 脜, ...) when you want one cluster per node
group.

### Metal-boundary rule

Periodic frameworks are topologically closed: two metal nodes can be
linked through a non-C-C path (e.g. M-X-X-M through a heterocyclic
linker), so a naive BFS can walk past every other node and the
"cluster" can silently become the whole framework. By default,
`bond_shells` therefore treats any bond reaching a metal atom
**outside the current seed group** as an implicit boundary: the bond is
cut and capped on the kept (ligand) side. The parent-side atom is
recorded in both `cut_bonds` and `metal_boundary_cuts`, so downstream
tools can distinguish L-M cuts from user-requested C-C truncations.
Pass `stop_at_non_seed_metals=False` (or
`--no-stop-at-non-seed-metals` on the CLI) for diagnostic carves that
should sweep through every metal.

### Topologically nontrivial periodic loops

Multi-metal nodes (M3 trimers, paddle-wheels, ...) often sit on a
periodic framework whose cycles wind through the unit cell.  The carver
builds the bond graph with `pbc=True` and then constructs a
**maximum-weight spanning tree** of the kept connected component in
which ligand-internal bonds (non-metal/non-metal edges) are weighted
two orders of magnitude heavier than metal-ligand bonds.  BFS propagates
per-atom integer image offsets along the tree, so chemically connected
ligand rings remain in a single Cartesian frame.  Every non-tree (back)
edge is checked against the tree-induced offsets:

* if the image is consistent, it is a chemical ring closure and the
  bond is kept silently;
* if not, the back edge closes a topologically nontrivial periodic
  loop and is recorded as a `loop_cut`.

By construction the back edges are overwhelmingly metal-ligand bonds,
so loop cuts land at the metal boundary -- never inside a triazolate or
benzenedicarboxylate ring.  When a `loop_cut` does sever a metal-X
bond, only the non-metal (ligand) endpoint is capped with H: the metal
becomes an "open coordination site" representing the binding pocket
that, in the real material, would be saturated by a coordinated
solvent.  Adding a Zn-H / Cu-H hydride at the metal endpoint would be
chemically wrong and is forbidden.

Cap H placement on non-carbon keepers is also **chemistry-aware**: a
single bridging atom (e.g. a 渭-N that loses two Zn contacts at once) is
protonated only ONCE, not once per cut.  This rule is what prevents
the over-capping NH2 pathology in azolate-based frameworks where a
ring N coordinates several metals through periodic images.

### Built-in invariant checker

`mck.analysis.cluster_invariants.check_cluster_invariants_from_files`
runs the C1-C10 carve invariants on a `(parent CIF, cluster XYZ, sidecar
JSON)` triple and returns the list of violations.  These are the
conditions that hold by construction for every cluster the
`ClusterCarver` is supposed to emit; the checker certifies the produced
artefact independently of the carver internals:

* **C1** every seed atom retains all of its first-shell non-metal
  donors (no dropped Zn-N / Zn-O coordination);
* **C2** every parent-bonded pair of kept atoms is within the bond
  threshold in the cluster, except for the pairs listed in
  `loop_cuts`;
* **C3** the cluster (heavy atoms + cap H) is one connected component;
* **C4** every cut keeper appears in `cap_keeper_global_indices`;
  caps are paired against keepers, not against individual cuts, so the
  dedup of multiple-cuts-per-N is handled cleanly;
* **C5** each cap H sits at the recorded `cap_distances_used_A` from
  its keeper atom;
* **C6** every entry in `cut_bonds` is either a metal-boundary cut, a
  requested-and-applied C-C cut, or a loop cut;
* **C7** bonds between seed atoms (e.g. the metal-metal contacts inside
  an M3 SBU) survive the carve;
* **C8** chemistry-aware cap count: at most one cap H per **anion
  group** (carboxylate, sulfonate, phosphonate, hypercoordinate oxo
  anion, deprotonated aromatic N-heterocycle ring) and at most one
  cap H per non-carbon keeper atom; the total cap count equals
  (unique non-C anion groups) + (C-C cuts).  This is what prevents
  the two well-known pathologies on MOF carve outputs:
  *geminal-diol* `-C(OH)2` ends on bridging carboxylates and
  *dihydro-N-heterocycle* tautomers (e.g. 1,4-dihydrotriazole) on
  bridging triazolate/imidazolate rings.  The grouping is computed
  by
  [`ChemicalEnvironment.compute_anion_protonation_groups`](../molcrys_kit/analysis/chemical_env.py)
  so the carver and the checker share a single source of truth with
  `operations.add_hydrogens`;
* **C9** element conservation: the cluster's non-H element counts
  exactly equal the parent counts on `kept_global_indices`, and the
  cluster's H count equals (kept parent H) + `len(cap_local_indices)`;
* **C10** linker inventory: every connected non-metal fragment in the
  cluster has an identically-named (formula) counterpart in the
  parent's non-metal-fragment inventory -- the carver may not invent or
  destroy a ligand species.

Use it programmatically:

```python
import molcrys_kit as mck
from molcrys_kit.analysis.cluster_invariants import check_cluster_invariants_from_files

result = check_cluster_invariants_from_files("structure.cif", "cluster_0.xyz")
print(result.report())
```

or on the command line for a batch check:

```bash
python -m molcrys_kit.analysis.cluster_invariants \
    --parent-cif structure.cif \
    outputs/cluster__group*.xyz
```

### Handling periodically extended linkers

If topology-preserving BFS exceeds `max_atoms`, the error message lists
legal C-C frontier candidates:

```text
Topology-preserving cluster carving exceeded max_atoms=500 ...
Candidate cuttable C-C frontier bonds: (45, 87), (90, 92).
Suggested CLI retry: --cut-cc-bonds "45,87;90,92"
```

Do not blindly paste every candidate into a production calculation.
Inspect the parent structure, choose the chemically sensible truncation
site(s), then rerun with `cut_cc_bonds` / `--cut-cc-bonds`.

### Programmatic example

```python
import molcrys_kit as mck
from molcrys_kit.io.output import write_xyz_with_freeze
from molcrys_kit.operations import carve_cluster

crystal = mck.read_mol_crystal("structure.cif")
clusters = carve_cluster(
    crystal,
    seed=17,              # global atom index, or e.g. "Zn" / "Si" / "Cu"
    mode="bond_shells",
    max_atoms=500,
    cut_cc_bonds=None,    # default: keep ligand topology intact
    freeze_shell=1,
    seed_merge_radius=3.8,
    convention_reference="DOI: 10.xxxx/yyyy (your QM-cluster recipe)",
)
for k, cluster in enumerate(clusters):
    write_xyz_with_freeze(cluster, f"cluster_{k}.xyz")
    print(cluster.provenance.kept_global_indices)
```

### CLI

```bash
python scripts/carve_cluster.py \
    --cif structure.cif \
    --seed-index 17 \
    --mode bond_shells \
    --max-atoms 500 \
    --freeze-shell 1 \
    --seed-merge-radius 3.8 \
    --convention-reference "DOI: 10.xxxx/yyyy" \
    --out outputs/cluster
```

The script emits `outputs/cluster__group<k>.xyz` (with an extra
per-atom flag column F/C/-) and `outputs/cluster__group<k>.xyz.cluster.json`
(the full `ClusterProvenance` payload) for each seed group.

### Sidecar JSON schema

The `.cluster.json` sidecar contains the full
`mck.structures.cluster.ClusterProvenance` payload, which is
the canonical record for any downstream QM input writer:

| Key | Type | Meaning |
|---|---|---|
| `mode` | str | `"bond_shells"` or `"rcut"` |
| `seed_global_indices` | list[int] | Parent-atom indices used as seeds |
| `rcut_A` | float or null | Radial cutoff in Angstrom (rcut) |
| `max_atoms` | int or null | Hard topology-preserving BFS safety cap |
| `kept_global_indices` | list[int] | Parent-atom indices retained |
| `cut_bonds` | list[[int, int]] | (kept, dropped) parent index per cut |
| `cut_cc_bonds_requested` | list[[int, int]] | User-requested C-C truncation bonds |
| `cut_cc_bonds_applied` | list[[int, int]] | Requested C-C cuts that became boundaries |
| `metal_boundary_cuts` | list[[int, int]] | L-M cuts from `stop_at_non_seed_metals` |
| `loop_cuts` | list[[int, int]] | Edges broken because they close a topologically nontrivial periodic loop.  By design these are metal-ligand edges; only the non-metal endpoint receives a cap H, the metal endpoint becomes an open coordination site. |
| `cap_keeper_global_indices` | list[int] | For each entry in `cap_local_indices`, the parent-atom global index of the keeper atom the cap H is bonded to.  After chemistry-aware dedup, several cuts may share a single cap; use this list (not `cut_bonds`) to associate caps with their parent atoms. |
| `cap_local_indices` | list[int] | Local indices of cap H in the XYZ |
| `frozen_local_indices` | list[int] | Local indices to hold fixed |
| `freeze_shell` | int | 0, 1, or 2 |
| `cap_distance_A` | float or null | Uniform override; null = per-element |
| `cap_bond_lengths_A` | dict[str, float] | Element-keyed X-H table consulted |
| `cap_distances_used_A` | list[float] | Per-cap distance actually applied |
| `seed_merge_radius_A` | float | Auto-grouping threshold |
| `parent_label` | str or null | Free-text label of the parent structure |
| `kind` | str | Carve-strategy tag.  `ClusterCarver` always emits `"coordination"` (metal-seed + ligand-complete BFS + anion-group capping at the metal boundary); future packing- / pi-stack-style carvers would emit `"packing"`.  Sidecars produced before this field was introduced default to `"coordination"` on read. |
| `convention_reference` | str | Caller-supplied citation of the QM-cluster recipe |

### Scope: coordination clusters

`ClusterCarver` is a **coordination-cluster carver**: it seeds on
metal atoms, follows ligand-complete BFS, and caps at the metal
boundary using `ChemicalEnvironment.compute_anion_protonation_groups`
chemistry.  The clusters it emits are tagged
`provenance.kind == "coordination"` to mark this scope explicitly.
This is the "coordination cluster / SBU environment" of the MOF /
coordination-polymer literature, not the supramolecular
"weak-interaction packing cluster" of crystal engineering.  A future
packing- / pi-stack- / H-bond-driven carver would emit
`kind="packing"` and live next to this one.

### Out of scope

* No domain typing (SBU / linker / paddle-wheel / pore / channel) --
  the carver works at the atom + bond level.  Use the `kind` tag and
  layer your own ontology on top.
* No charge / spin inference -- supply these when writing the QM input.
* No Gaussian / ORCA / Psi4 writer; the sidecar JSON is the integration
  point.

### Convention references

These references ground the default freeze / cap / mode choices used
by the carver and the default `ClusterProvenance.convention_reference`
string.  Override the field with your own system-specific citation
when appropriate; the defaults are not project-specific endorsements.

* Beyzavi *et al.*, *J. Am. Chem. Soc.* **2014**, 136, 15861.
  DOI: [10.1021/ja508626n](https://doi.org/10.1021/ja508626n).
  Cap-vs-periodic energetic benchmark; foundational test of the
  cap-and-freeze convention.
* Wu, Gagliardi, Truhlar, *Phys. Chem. Chem. Phys.* **2018**, 20, 1953.
  DOI: [10.1039/c7cp06751h](https://doi.org/10.1039/c7cp06751h).
  Cap distance and freeze rule; methyl-vs-formate cap benchmark.
  Source of the shell-1 freeze convention.
* Vitillo, Bhan, Gagliardi, *J. Phys. Chem. C* **2023**.
  DOI: [10.1021/acs.jpcc.3c06423](https://doi.org/10.1021/acs.jpcc.3c06423).
  def2-SVP cluster opt + def2-TZVP single point, shell-1 freeze, for
  transition-metal cluster QM.
* Gaggioli, Bernales, Gagliardi, *Chem. Sci.* **2020**, 11.
  DOI: [10.1039/d0sc02136a](https://doi.org/10.1039/d0sc02136a).
  Shell-2 freeze convention.
* Migues, Auerbach, *J. Phys. Chem. C* **2018**, 122, 23230.
  DOI: [10.1021/acs.jpcc.8b08684](https://doi.org/10.1021/acs.jpcc.8b08684).
  Delta-cluster convergence test in zeolites; basis for the
  diagnostic `rcut` mode.

## Disorder policy for molecule identity and ligand shells

Alternative orientations of one molecular site are mutually exclusive. If they
share an ordered atom, or if the file only records partial occupancies, bond
perception can still place both orientations in one component. That component
is not a chemical molecule, and a moiety search for the real formula finds no
ligand shell.

`find_polyhedra(..., level="molecule")` defaults to `disorder_policy="major"`:
the highest-occupancy orientation is the centre, and a shell is built around
that orientation. Ordered crystals are unchanged.

```python
from molcrys_kit.analysis.packing_shell import find_polyhedra
from molcrys_kit.io import read_mol_crystal

# A default read keeps every refined site.
crystal = read_mol_crystal("disordered.cif", attach_chemistry=False)

# The shell uses the major orientation even when the read kept both.
shells = find_polyhedra(
    crystal,
    "N C4",
    "Cl",
    level="molecule",
    cutoff=8.0,
    score_shape=True,
)
# shells[i]["coordination_number"] is the ligand count around that centre.
# shells[i]["disorder_component_ids"] names the orientation that was kept.

# One shell per orientation:
each = find_polyhedra(
    crystal, "N C4", "Cl", level="molecule",
    cutoff=8.0, disorder_policy="exclusive",
)

# Chemical molecules at read time, instead of a fused component:
major = read_mol_crystal(
    "disordered.cif",
    attach_chemistry=False,
    disorder_policy="major",
)
```

`identify_molecules` and `identify_molecule_indices` default to
`disorder_policy="as_refined"` and keep every refined atom. Pass
`disorder_policy="major"` or `"exclusive"` only when the returned molecules
should already be occupied states. `disorder_policy="exclusive"` returns one
molecule per orientation, copying ordered atoms into each.

Unlabelled PART labels are resolved per site. Occupancy-only alternatives are
whole orientations with one element composition. Values may sum to 1.10.
Metal鈥搇igand contacts are not counted as covalent valence. At or below that
sum a tight angle splits two partial atoms even if they are bonded; above it
they coexist. Radii are compared as distance divided by the pair bond cutoff,
so different elements can share a shell. A 50:50 shell shifted by 0.2 脜 is
still one orientation when its angle spread is within 10掳 of the best. A wider
shift keeps that one orientation and warns. The choice prefers the tighter
shell, then the smaller radius, then geometry, and does not follow atom order.
A copy with no ordered anchor is a whole connected molecule, not a centre
plus the atoms nearest to it. A short mirror keeps one full copy. If the
copies cannot be separated, every atom stays and ``UnresolvedDisorderWarning``
is raised. The warning is one per call. A shell search or a structure read
groups per-molecule warnings into that one. ``exclusive`` flips one disorder
family at a time, so two independent split sites give three states, not four. A negative
PART shell around an ordered centre, including a single labelled assembly
group, is split the same way. A cage whose bridges are fewer than the
centre's maximum coordination uses the occupancy count instead. Shell records
store parent molecule indices, and a minor ligand atom is not an extra
vertex. Defaults: occupancy-sum tolerance 0.10, minimum simultaneous angle
80掳, orientation spread slack 10掳, spread-cluster gap 6掳, normalized radius
standard deviation 0.08, same-vertex angle 35掳, and a cap of 20000 substituent
combinations. Molecule-level grouping on a long chain is near-linear.
Atom-level scoring is an array pass per centre.

## Periodic net topology

`mck analyze net-topology structure.cif --json` writes schema
`mck.net_topology/v1`. The same report is `analyze_periodic_net_system` in
Python. Pass a crystal, or pass a quotient graph that was already built with
`molcrys_kit.periodic`.

```python
import molcrys_kit as mck
from molcrys_kit.nets import EdgePolicy, NodePolicy

site_graph = mck.build_periodic_site_graph(
    crystal,
    NodePolicy("molecular_units"),
    EdgePolicy("contacts", cutoff_A=3.5),
)
report = mck.analyze_periodic_net_system(site_graph)
```

A candidate's `periodic_rank` is not its `quotient_cycle_rank`. Matching
coordination sequences, point symbols, or vertex symbols do not prove
isomorphism. A link needs a linking-number witness. A dual needs a
caller-supplied tiling that fills space, or a closed quotient surface, and
the report keeps the primal-to-dual incidence. With no tiling the duality
status is `not_assessed`. The algorithm, the statuses, and the search limits
are in [Periodic net topology](net-topology.md).
