# Geometry-only molecular packing

`mck operate pack examples/packing/skew_slab.json -o packed.extxyz --json`
packs the explicit inventory in a fixed cell. The JSON report identifies the
accepted molecules and their atom IDs. A failed search exits nonzero and writes
no structure. With `--json`, the failure report goes to stdout and the command
error to stderr. A failed bounded search does not prove infeasibility.

```python
from ase import Atoms
from molcrys_kit.operations import (
    MolecularTemplate, PackingComponent, PackingDomain, PackingOptions,
    PackingProblem, pack_molecules,
)

water = MolecularTemplate(
    Atoms("OH2", positions=[(0, 0, 0), (.9572, 0, 0), (-.23999, .92663, 0)]),
    identifier="water",
    bonds=((0, 1, 1), (0, 2, 1)),
)
domain = PackingDomain(((18, 0, 0), (3, 16, 0), (0.5, 0, 14)), (True, True, False))
result = pack_molecules(PackingProblem(domain, (PackingComponent(water, 6),)),
                        PackingOptions(seed=42))
if result.accepted:
    images = result.to_ase()
```

## Geometry and initialization

Cell vectors are rows. Every movable atom must stay between the two cell
faces on each nonperiodic axis. Coordinates and local region centres are
in Cartesian angstroms. Periodic contact queries include nonzero images of
the same atom and use the supplied periodic flags. The returned molecules are
contiguous in their unwrapped images. Region rules choose all atoms or
template-local indices, and use either the unwrapped coordinates or the
primary cell on periodic axes. A fixed host is read as obstacle geometry
in the same Cartesian frame. The host stays separate from the finite packed
inventory. `result.to_ase(include_host=True)` appends obstacle geometry and
marks those atoms with the `packing_host` array.

Search draws seeded positions and uniform proper rotations, inserts candidates
against a spatial index, then reduces violations collectively using the
kinematic tangent charts and a bounded backtracking search. When
`initial_poses` are supplied, the first attempt starts at those poses. A
restart draws new positions, rotations and discrete conformers. The same
seed, backend and numerical options make the search reproducible, except when
the optional wall-clock budget interrupts it. The cell and host do not move.

`RigidPolicy` uses the reference coordinates. `EnsemblePolicy` chooses an
explicit same-order, same-topology conformer for each copy. Optional
probabilities control initialization only. `ArticulatedPolicy` enables typed
torsional joints or a supported `RingPolicy` using the same search. Torsion
bounds are in radians by joint ID. Ring correction uses the single-state
kinematics solver and checks the original closure and protected geometry.
Continuous packing excludes graph-near pairs and pairs fixed inside a rigid
body only at zero image. Its periodic self-images remain eligible. Optional
reference weights guide numerical search and do not represent a calibrated
strain energy or a thermodynamic distribution.

Final acceptance re-evaluates contacts and regions from the final positions
and checks the exact inventory, declared topology, protected geometry,
stereochemistry and joint ranges. Contact and region tolerances are explicit
angstrom values. Multiple flexible copies share their compiled reference but
have independent poses and joint states.

## JSON specification

| Field | Contract |
|---|---|
| `cell`, `pbc`, `components` | Required row-vector cell, three Boolean flags, and component objects. |
| `host` | Optional ASE-readable geometry path relative to the specification. |
| `contact_policy` | Optional `default_A`, `radii_A`, `tolerance_A`, `type_limits_A`, `pair_limits_A`, `image_limits_A`, `excluded_zero_pairs`, and `excluded_images`. Limit rows end with the requested distance. Image rows include the shift immediately before that distance. |
| `region_tolerance_A`, `options` | Optional acceptance tolerance and `PackingOptions` settings. |
| Component | Required `template` and `count`. Optional `name`, `regions`, `initial_poses`, and `conformation`. |
| Template | `symbols`, `positions`, optional `identifier`, `bonds`, anchor, and declared chemistry arrays. Multi-atom templates require a connected declared bond graph. |
| Region | `shape` with `kind` and its dimensions. Optional `center`, `inside`, `image`, and `atom_indices`. |
| Conformation | `{"kind":"rigid"}`, an ensemble with `positions` and optional `probabilities`, or an articulated policy with optional `joint_bounds_rad`, `reference_weight`, and a torsion `decomposition` or `ring`. |

An instance ID is `<component-name>:<copy-index>`, and atom IDs append
`:a<local-index>`. Without a name, component names are `component-0`,
`component-1`, and so on. Fixed host atom IDs available to contact rules are
`host:<index>`. Image shifts translate the second atom. Contact rules are
documented in [Architecture](architecture.md#shared-spatial-geometry-and-molecular-identity).

## Benchmarks

Run `python benchmarks/molecular_packing.py --packmol /path/to/packmol` for the
matched finite-box water cases and
`python benchmarks/molecular_packing.py --conformations` for a controlled
four-atom fixture requiring a torsion. The scripts record accepted inventory,
constraint violation, elapsed time and peak RSS per fresh process. The
comparison uses an independent ASE contact screen for both tools.

Three runs at each size used seeds 17, 23 and 47, with a 1.4 Å target
separation and a 0.002 Å acceptance tolerance. Peak RSS includes each
engine's process startup and runtime. The Packmol release was 100.4.0.

| Atoms | Engine | Accepted | Median seconds | Peak RSS MiB (max) | Worst violation Å |
|---:|---|---:|---:|---:|---:|
| 90 | MolCrysKit | 3/3 | 0.064 | 114.5 | 0.00000 |
| 90 | Packmol | 2/3 | 0.138 | 112.2 | 0.06004 |
| 999 | MolCrysKit | 3/3 | 0.592 | 117.7 | 0.00000 |
| 999 | Packmol | 0/3 | 0.129 | 112.0 | 0.06421 |
| 9,999 | MolCrysKit | 3/3 | 4.841 | 153.2 | 0.00198 |
| 9,999 | Packmol | 0/3 | 0.221 | 111.5 | 0.06774 |

Both engines returned the requested count in every water case. The
acceptance column applies the same independent tolerance to both outputs.

The four-atom comparison used the same seeds, initial anchor, constrained
regions and search budgets for each policy. Its region tolerance was
0.00001 Å.

| Policy | Accepted | Median seconds | Peak RSS MiB (max) | Worst region violation Å | Accepted RMSD after rigid alignment Å |
|---|---:|---:|---:|---:|---:|
| rigid | 0/3 | 0.936 | 114.2 | 0.299183 | — |
| ensemble | 3/3 | 0.004 | 115.0 | 0.000000 | 0.424 |
| articulated | 3/3 | 0.596 | 115.1 | 0.000009 | 0.300 |
