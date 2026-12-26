# CLI Reference

MolCrysKit's command-line interface (`mck`) provides tools for reading, analyzing, and generating molecular crystal structures.

## Installation & Usage

Installing MolCrysKit via `pip install molcrys-kit` installs the `mck` command with the core profile. Structure subcommands that need ASE, pymatgen, SciPy, or spglib require `pip install "molcrys-kit[desktop]"`. All commands are self-documenting; use `--help` at any level to see details:

```bash
mck --help
mck io --help
mck operate cluster --help
mck skills list --json
mck skills show analyze-molecular-crystal --file references/readiness.md
```

### `mck build`

| Command | Description | Key Options |
|---------|-------------|-------------|
| `mck build chain CONFIG` | Build a periodic chain bundle from a geometry configuration | `-o/--output OUTPUT`, `--format {cif,poscar,xyz,extxyz}`, `--overwrite` |

### `mck validate-periodic-bundle`

`mck build chain` and `mck validate-periodic-bundle` require the `desktop` extra to run. Their help remains available in a core-only install.

Validate a periodic structure bundle and its JSON sidecar before downstream use.

```bash
mck validate-periodic-bundle structure.cif --json
```

`mck build chain` and `mck validate-periodic-bundle` are unchanged, including the structure-sidecar JSON. The periodic quotient graph is a Python library and adds no subcommand of its own. Net topology is `mck analyze net-topology`. See [Periodic quotient graphs](periodic-graph.md) and [Periodic net topology](net-topology.md).

## Global Options

- `--verbose` — Enable debug logging
- `--quiet` — Only show warnings and errors
- `--version` — Print version and exit
- `-h`, `--help` — Show help message

## `mck skills` — bundled Agent Skills

The read-only `skills` viewer exposes the installed Agent Skills without
requiring a repository checkout. Start with `mck skills list` to choose a
domain skill; then `show NAME` prints only the raw `SKILL.md`, and
`show NAME --file PATH` reads one resource relative to that skill. `tree NAME`
reports one skill's local links and assets without outputting bodies; omitting
the name prints a usage error listing bundled skill names. Use `tree --all` only
when every bundled skill's link map is needed explicitly. Use
`show NAME --all` only when the reachable Markdown pages should be expanded in
deterministic link order. Scripts, binaries, and external URLs are never
executed or expanded. Add `--json` to any subcommand for machine-readable
metadata and text. The bundled skills are the progressive entry for agents
using the library; `docs/api.md` remains the deep API fallback.

```bash
mck skills list --json
mck skills show operate-molecular-crystal
mck skills show operate-molecular-crystal --file references/python.md
mck skills tree query-csd-structures
mck skills tree --all
mck skills show analyze-molecular-crystal --all
```

## Command Groups

### `mck io` — Read, summarize, and convert structures

| Command | Description | Key Options |
|---------|-------------|-------------|
| `mck io info INPUT` | Print molecular-crystal summary | `--resolve-disorder`, `--strict-formula`, `--independent-assemblies`, `--bond-scale FLOAT` |
| `mck io molecules INPUT` | List molecule inventory | `--json`, `--resolve-disorder`, `--strict-formula`, `--independent-assemblies`, `--bond-scale FLOAT` |
| `mck io extract-molecule INPUT` | Extract molecule(s) to separate file(s) | `-o/--output OUTPUT` (required), `--index INT`, `--formula STR`, `--species-id STR`, `--largest`, `--all`, `--center-vacuum FLOAT`, `--pbc BOOL`, `--json-sidecar PATH`, `--resolve-disorder`, `--strict-formula`, `--independent-assemblies`, `--bond-scale FLOAT`, `--allow-lossy-occupancy` |
| `mck io convert INPUT` | Convert crystal structure format | `-o/--output OUTPUT` (required), `--structure-index INT` (MRYX only), `--resolve-disorder`, `--strict-formula`, `--independent-assemblies`, `--bond-scale FLOAT`, `--allow-lossy-occupancy` |

Mercury `.mryx` is accepted by the shared IO loader (first stored structure by default).
`mck io convert document.mryx -o stored.extxyz --structure-index 1` selects a
zero-based structure; negative indices count from the end. This flag applies only
to MRYX. CIF/POSCAR/XYZ/ExtXYZ output uses existing writers. Imported sites are
**not symmetry-expanded**, and occupancy/bond/disorder semantics are not decoded;
see [Mercury import limitations](mryx.md). `--resolve-disorder` is rejected for MRYX, ExtXYZ, and POSCAR/CONTCAR.

### `mck operate` — Generate modified structures

| Command | Description | Key Options |
|---------|-------------|-------------|
| `mck operate disorder INPUT` | Resolve CIF disorder into ordered replicas | `-o/--output OUTPUT`, `--method {optimal,random,enumerate}`, `--count INT`, `--seed INT`, `--coupled`, `--report PATH`, `--symmetry-consistent`, `--no-symmetry-audit`, `--strict-formula`, `--independent-assemblies`, `--allow-lossy-occupancy`, `--check` |
| `mck operate add-h INPUT` | Add missing hydrogen atoms | `-o/--output OUTPUT`, `--bond-scale FLOAT`, `--target-elements STR` (repeatable), `--rule STR` (repeatable), `--optimize-torsion`, `--no-formula-moiety`, `--check` |
| `mck operate slab INPUT` | Generate surface slab models | `-o/--output OUTPUT`, `--miller H K L`, `--layers INT`, `--min-thickness FLOAT`, `--vacuum FLOAT`, `--terminations {single,tasker_preferred,all,INDEX}`, `--check` |
| `mck operate cluster INPUT` | Carve molecular clusters | `-o/--output OUTPUT`, `--mode {bond_shells,rcut}`, `--seed-element STR`, `--seed-index INT` (repeatable), `--max-atoms INT`, `--cut-cc-bonds I,J;K,L`, `--rcut FLOAT`, `--freeze-shell {0,1,2}`, `--cap-distance FLOAT`, `--cap-bond-length ELEM=DIST` (repeatable), `--seed-merge-radius FLOAT`, `--convention-reference STR`, `--no-stop-at-non-seed-metals` |
| `mck operate nanocluster INPUT` | Carve a finite nanocluster without cutting molecules | `-o/--output OUTPUT`, `--shape {sphere,box,ellipsoid,cylinder,bfdh}`, `--size X Y Z`, `--radius FLOAT`, `--semi-axes A B C`, `--height FLOAT`, `--axis {x,y,z}`, `--axis-vector X Y Z`, `--max-dimension FLOAT`, `--max-index INT`, `--miller H K L` (repeatable), `--extinction-filter/--no-extinction-filter`, `--topology-unit {molecule,unit_cell}`, `--target-units INT`, `--center X Y Z`, `--center-frac U V W`, `--center-kind {centroid,com}`, `--vacuum FLOAT`, `--batch-size INT`, `--resolve-disorder`, `--strict-formula`, `--independent-assemblies`, `--json-sidecar PATH` |
| `mck operate void INPUT` | Remove complete molecular/ionic units to form a shaped void | `-o/--output OUTPUT`, `--shape {sphere,box,ellipsoid,cylinder,through-cylinder}`, `--size X Y Z`, `--radius FLOAT`, `--semi-axes A B C`, `--height FLOAT`, `--axis {x,y,z}`, `--axis-vector X Y Z`, `--direction-hkl H K L`, `--center X Y Z`, `--center-frac U V W`, `--hit-mode {centroid,any_atom,all_atoms}`, `--boundary-policy {inside,cover}`, `--target-units INT`, `--species SPECIES_ID COUNT`, `--species-charge SPECIES_ID CHARGE`, `--periodic-images/--no-periodic-images`, `--batch-size INT`, `--resolve-disorder`, `--strict-formula`, `--independent-assemblies`, `--json-sidecar PATH` |
| `mck operate supercell INPUT` | Create supercells | `-o/--output OUTPUT`, `--scale A B C`, `--resolve-disorder`, `--strict-formula`, `--independent-assemblies` |
| `mck operate disorder-supercell INPUT` | Assemble selected disorder replicas into translated cells | `-o/--output OUTPUT`, `--scale A B C`, `--replica-index INT` (repeat once per cell), `--method {optimal,random,enumerate}`, `--seed INT`, `--coupled`, `--symmetry-consistent`, `--strict-formula`, `--independent-assemblies`, `--allow-lossy-occupancy` |
| `mck operate vacancy INPUT` | Generate vacancy defects | `-o/--output OUTPUT`, `--species SPECIES_ID COUNT` (repeatable), `--seed-index INT`, `--method STR`, `--random-seed INT` |
| `mck operate desolvate INPUT` | Remove solvent molecules | `-o/--output OUTPUT`, `--targets STR` (repeatable, required), `--allow-unmatched`, `--allow-lossy-occupancy`, `--check` |
| `mck operate interpolate START END` | Interpolate between structures (rigid [CoFrame](coframe.md), fixed cell) | `-o/--output OUTPUT`, `--method {se3_screw,com_so3,slerp}`, `--n-images INT`, `--n-output-images INT`, `--sampling uniform-index`, `--include-endpoints/--exclude-endpoints` |
| `mck operate pack SPEC` | Build a geometry-only molecular packing from a validated JSON spec | `-o/--output OUTPUT`, `--json` |
| `mck operate transform-cell INPUT` | Change the periodic cell while keeping molecules intact | `-o/--output OUTPUT`, `--lattice` (9 values) or `--matrix` (9 values), `--position-mode {rigid_molecule,affine,rigid_fractional_com}`, `--wrap-mode {centroid,atom,none}`, `--json` ([position modes](tutorials.md#cell-deformation-with-rigid-molecules)) |
| `mck operate reorient INPUT` | Reorient crystal for axis-aligned simulations | `-o/--output OUTPUT`, `--direction H K L`, `--target-axis {x,y,z}` (default: z), `--no-reduce` |

```bash
mck operate interpolate start.cif end.cif --n-images 1000 --n-output-images 10 -o path.extxyz
```

`--n-images` sets the number of generated frames (default 11). With
`--exclude-endpoints`, all of those frames are interior. With no export count,
the command writes every generated frame. `--n-output-images` selects between
2 and `--n-images` existing frames, including the first and last generated
frames. `--sampling` requires an export count and defaults to `uniform-index`.
Ordinary crystal interpolation returns a discrete sequence and supports only
this strategy. Use the [native kinematic API](kinematics.md#path-output-sampling)
for uniform-progress or arc-length sampling.

ExtXYZ keeps the `path_sampling` metadata on each sampled frame, including the
generation and export counts, original zero-based index, progress, and
interpolation method. Numbered output files use the export order in their names.

`--check` (`disorder`, `add-h`, `desolvate`, `slab`) reads the written file back
and compares it with the input: full occupancy, atoms that must not move, for
`disorder` also the element counts of the cell, incomplete molecules, bonds and
angles against the CIF and hydrogen bonds with two H, whole
components, the default sanity checks and, for a slab, the plane, the minimum
thickness and the vacuum. It lists every check with its result, also when all
pass. It exits 1 when a check fails and keeps the file; the report then names the
atoms concerned with label and position, the reason, and what another run would
do (the same command does not change the result). A sanity complaint that an
ordered input already had, and missing hydrogen that the input does not list
either, are warnings. The report also names what it does not decide. `mck analyze edit` gives the same report
for a file made another way.

### `mck analyze` — Analyze crystals and print reports

| Command | Description | Key Options |
|---------|-------------|-------------|
| `mck analyze summary INPUT` | Summarize composition, cell, symmetry, Wyckoff sites, and disorder | `--symprec FLOAT`, `--json` |
| `mck analyze bfdh INPUT` | Rank low-index facets by BFDH morphology | `--max-index INT`, `--top-n INT`, `--json` |
| `mck analyze interactions INPUT` | Summarize weak interactions | `--json` |
| `mck analyze bond-orders INPUT` | Infer covalent bond orders and formal charges | `--json`, `--strict`, `--charge INT` |
| `mck analyze cell-integrity INPUT` | Audit lattice, molecule images, and transform provenance | `--json` |
| `mck analyze polyhedra INPUT` | Enumerate coordination polyhedra | `--central STR` (required), `--ligand STR` (required), `--level {atom,molecule}`, `--cutoff FLOAT`, `--json` |
| `mck analyze polyhedron-network INPUT` | Periodic coordination-polyhedron network for one centre type | `--central STR` (required), `--ligand STR` (required), `--center-kind {centroid,com,heavy_centroid}`, `--cutoff FLOAT`, `--hard-cutoff FLOAT`, `--central-species STR`, `--ligand-species STR`, `--central-index INT` (repeatable), `--ligand-index INT` (repeatable), `--disorder-policy {major,exclusive,as_refined}`, `--json` |
| `mck analyze edit BEFORE AFTER` | Check an edited structure against its source | `--edit {disorder,add-h,desolvate,slab}` (required), `--miller H K L`, `--vacuum FLOAT`, `--min-thickness FLOAT`, `--json` |
| `mck analyze sanity-check INPUT` | Run structural sanity checks | `--resolve-disorder`, `--strict-formula`, `--independent-assemblies`, `--checks STR`, `--profile {complete-crystal,fragment}`, `--skip-check NAME` (repeatable; includes `nonbonded_contacts`), `--hard-clash-scale FLOAT`, `--hard-clash-tolerance FLOAT`, `--intermolecular-clash-scale FLOAT`, `--intermolecular-clash-tolerance FLOAT`, `--ignore-hh/--no-ignore-hh`, `--max-clashes INT`, `--bond-min-factor FLOAT`, `--bond-max-factor FLOAT`, `--isolated-elements STR`, `-o/--output OUTPUT`, `--json` |
| `mck analyze net-topology [INPUT]` | Report periodic rank, topology proof, point and vertex symbols, linking, and duality | `--graph PATH`, `--policy PATH`, `--nodes {atom_sites,molecular_units,coordination_centres,explicit_nodes}`, `--edges {supplied,coordination_shell,contacts,hydrogen_bonds,user_edges}`, `--cutoff FLOAT`, `--disorder {major,as_refined,explicit}`, `--independent-assemblies`, `--ring-length INT`, `--coordination-depth INT`, `--json` |

`mck analyze sanity-check` checks the structure as loaded. A disordered CIF keeps every refined site, so two alternative positions of one atom can be reported as a clash. Each frame of the JSON report gives `partial_occupancy_sites` and `disorder_resolved`, and the text output warns when partial-occupancy sites were checked. `--resolve-disorder` checks one ordered replica of a CIF instead, with `--strict-formula` and `--independent-assemblies` as for `mck io info`. A pass then describes that replica, not every alternative, and sites that keep a partial occupancy after resolution are still counted.

`mck analyze net-topology --json` uses schema `mck.net_topology/v1`. An identified candidate includes `symbols` (point and vertex symbols, or `not_computed`). The CLI does not read a caller-supplied tiling, so its duality field stays `not_assessed` unless a later Python call passes `duality=`. That argument can add a witness of kind `space_filling_tiling` or `tiling_dual`. The field meanings are in [Periodic net topology](net-topology.md).

`mck analyze polyhedron-network --json` includes `occupancy_sum` and `competes_for_site` on each shell and ligand vertex. `configuration_status` is `unresolved` when one of those sites has partial occupancy and no exclusive alternative; the report warning says the contacts and dimensionality are conditional on that occupancy. `--center-kind` selects the geometric centroid, centre of mass, or heavy-atom centroid after atoms stored across a cell face are unwrapped along bonds.

`mck io info` is the human-readable molecular-crystal inventory: it reports
recognized molecular units alongside cell and disorder details. Use
`mck analyze summary --json` for the stable, generic structure facts consumed
by scripts.

`mck io info` reports three facts independently: whether disorder
resolution (configuration selection) was applied, the site or atom count of
the current loaded configuration, and whether non-unit occupancies remain
on that loaded model.

When resolution has not been applied and the loaded model still has
partial occupancies or unresolved disorder metadata, the current-model
count is labelled `Total sites (including disorder, unit cell)` for a
fully periodic crystal, or `Total sites (including disorder, loaded
structure)` otherwise, together with the corresponding occupancy sum.
Those periodic counts are symmetry-expanded unit-cell totals, not an
ordered-atom total and not the raw `_atom_site` ASU loop length. A warning
explains this and, for CIF input, gives a copy-pasteable command to
inspect an ordered replica:

```bash
mck io info --resolve-disorder structure.cif
```

`--resolve-disorder` is only applied when the input format implements
disorder resolution (CIF). ExtXYZ, POSCAR/CONTCAR, and MRYX reject the flag
instead of ignoring it. The summary reports `Total atoms (ordered unit cell)`
(or `Total atoms (ordered loaded structure)` when the model is not fully
periodic) only when resolution was actually applied and the loaded model
has no remaining non-unit occupancies. Retained disorder-group labels on
fully occupied sites do not change that wording. When the source CIF can
be scanned, it also prints `Source refined sites (unit cell)` or
`Source refined sites (loaded structure)`.

If resolution was applied but some loaded sites still have non-unit
occupancy, the summary reports `Disorder resolution: applied`,
`Total sites (selected replica)`, `Partial-occupancy sites`, and the
loaded-model occupancy sum. That is not treated as a solver failure, and
the warning does not ask the user to re-run `--resolve-disorder`. Fully
ordered structures with no resolution provenance keep the `Total atoms`
label and do not warn.

## Common Patterns

### Disorder Resolution

```bash
# View disorder information. If resolution has not been applied and the
# loaded model still has partial occupancies or unresolved disorder
# metadata, the site count is not an ordered-atom total and a warning
# shows this command for CIF input:
mck io info structure.cif
mck io info --resolve-disorder structure.cif

# Generate optimal ordered replica
mck operate disorder structure.cif -o ordered.cif

# Generate 10 random configurations
mck operate disorder structure.cif -o replicas.cif --method random --count 10

# Every random replica is a draw, so it need not equal the optimal one. Without
# --seed the command prints the seed it used (also in --report).
mck operate disorder structure.cif -o replicas.cif --method random --seed 42

# Write a parent-symmetry audit JSON beside the replicas
mck operate disorder structure.cif -o replicas.cif --method enumerate --count 8 \
  --report disorder_audit.json

# Keep parent-closed replicas from an exhaustive enumerate. A positive
# --count limits the beam before this filter.
mck operate disorder structure.cif -o consistent.cif --method enumerate \
  --count 0 --symmetry-consistent

# Map replicas 0, 1, 2, 3 to a 2 x 2 x 1 supercell. Translation order is
# (0,0,0), (0,1,0), (1,0,0), (1,1,0): k varies fastest, then j, then i.
mck operate disorder-supercell structure.cif -o supercell.cif \
  --scale 2 2 1 --method enumerate \
  --replica-index 0 --replica-index 1 --replica-index 2 --replica-index 3
```

Long CIF reads and disorder calculations report their stage and elapsed time
on stderr every ten seconds. Use `mck --quiet` to suppress progress.
`mck operate disorder` warns about unresolved overlaps on stderr and includes
the contact details in `geometry_findings` with `--report`. See
[disorder integrity](disorder-integrity.md) for the ice and PART rules.

`mck operate disorder` reports replicas that retain partial occupancy.
Warnings, JSON `replica_index` values, and `_replica{idx}` filenames all use
the same 0-based index. When using `--report`, read each replica's
`remaining_partial_occupancy_sites` count. A fully occupied result has a
count of zero; otherwise `partial_sites` says which sites are left and why.
`mck operate disorder-supercell` emits the same residual-
occupancy warning for the assembled supercell; an MWIS of non-conflicting
sites is not a fully occupied ordered structure.

POSCAR and plain XYZ cannot express occupancy. The shared export layer
refuses to write a structure that still has partial occupancy to those
formats unless you pass `--allow-lossy-occupancy`. CIF and ExtXYZ keep
occupancy. The same flag is accepted by the other structure-writing
`operate` and `io` commands that use this export path.

`--coupled` is the legacy group lock described in
[Disorder integrity](disorder-integrity.md); it is not a parent-group filter.
Use `--report` / `--symmetry-consistent` for parent
closure. The filter keeps a replica only when its completed audit closes.
An empty beam says whether every candidate was unassessed, every candidate
was assessed and does not close, or the beam mixed those two. An unassessed
cell is not reported as a proved failure. `--strict-formula` and
`--independent-assemblies` are opt-in on
`disorder`, `disorder-supercell`, and on any command that loads a CIF with
`--resolve-disorder` (`io info`, `io molecules`, `io extract-molecule`,
`io convert`, `operate nanocluster`, `operate void`, `operate supercell`).
Omitting them keeps legacy assembly heuristics and soft formula filtering.
On the load commands the two flags require `--resolve-disorder`. See
[Disorder export and ordered-structure integrity](disorder-integrity.md).

### Molecule Extraction

Species IDs in the molecule inventory are assigned by the same
`StoichiometryAnalyzer` classifier used by `mck io extract-molecule` and
`mck operate desolvate`. They are local to the current structure and
molecule traversal order, not stable cross-structure chemical IDs.
Reversing the order of two isomers with the same formula (for example
C–C–O and C–O–C) can swap `C2O_1` and `C2O_2`. Read IDs from
`mck io molecules` on the same loaded structure you will extract or
desolvate. `mck operate desolvate` rejects unmatched `--targets`
selectors before deletion unless `--allow-unmatched` is passed.
The command resolves a desolvation plan against the loaded structure
and then applies that plan to the same crystal and selectors. A plan
is valid only for the structure and selectors it was resolved from;
the API rejects a reused plan on a different or mutated crystal, or
with a different target list.

```bash
# List all molecules with species IDs
mck io molecules structure.cif --json

# Extract largest molecule
mck io extract-molecule structure.cif -o molecule.xyz --largest

# Extract by formula
mck io extract-molecule structure.cif -o caffeine.xyz --formula C8H10N4O2

# Extract all molecules as separate files
mck io extract-molecule structure.cif -o mol.xyz --all
```

### Cluster Carving

```bash
# 3-shell cluster around carbon atoms
mck operate cluster structure.cif -o cluster.xyz --seed-element C --mode bond_shells

# Radius cutoff with hydrogen caps
mck operate cluster structure.cif -o cluster.xyz --seed-index 42 --mode rcut --rcut 12.0 --cap-distance 1.1
```

### Topology-Preserving Nanoclusters

`nanocluster` selects complete molecules or complete translated source-cell
packets. It never cuts atoms or adds caps. With no `--target-units`, the preset
shape is applied exactly. With `--target-units N`, the nearest `N` units by the
shape field are selected from the preset's bounding box.

```bash
# Fixed 60 Å sphere, selecting complete molecules by geometric centroid
mck operate nanocluster structure.cif -o sphere.extxyz \
  --shape sphere --radius 30 --vacuum 10

# Exactly 537 complete source-cell packets in a needle-shaped search box
mck operate nanocluster adn.cif -o needle.extxyz \
  --shape box --size 30 30 600 --topology-unit unit_cell --target-units 537

# Finite cylinder along x, selecting molecules by center of mass
mck operate nanocluster structure.cif -o cylinder.extxyz \
  --shape cylinder --radius 25 --height 100 --axis x --center-kind com

# Pure-BFDH morphology with a largest Cartesian span of 60 Å. For CIF input,
# facet equivalence and systematic absences use the source CIF space group.
mck operate nanocluster disordered.cif -o bfdh.extxyz \
  --shape bfdh --max-dimension 60 --max-index 2 --resolve-disorder

# Restrict BFDH construction to explicit facet families. Disable the default
# systematic-absence filter only when intentionally retaining extinct planes.
mck operate nanocluster structure.cif -o bfdh_100.extxyz \
  --shape bfdh --max-dimension 60 --no-extinction-filter \
  --miller 1 0 0 --miller 0 1 0 --miller 0 0 1
```

For a 12-atom source cell, the fixed-count example always contains exactly
`537 × 12 = 6444` atoms, independent of whether the search box is needle-like,
plate-like, or nearly isotropic. Custom implicit functions are available through
the Python API only. BFDH uses all allowed families through `--max-index 2` by
default; repeated `--miller` options replace that automatic candidate set.
Explicit families remain subject to the source space group's systematic-
absence filter by default. Use `--no-extinction-filter` to retain an explicitly
requested extinct family.

### Topology-Preserving Voids

`void` removes whole topology-derived molecules or polyatomic ions and retains
the source lattice and PBC. It does not cut atoms, rebuild bonds, or add caps.
The default `target_spec` is the simplest source species ratio. With
`--target-units N`, each species contributes exactly `N × ratio` molecules,
making different shapes directly comparable by missing composition, mass, and
atom count.

```bash
# Fixed-count spherical void with an explicit neutral ionic formula unit
mck operate void ordered.extxyz -o sphere_void.extxyz \
  --shape sphere --radius 18 --center-frac 0.5 0.5 0.5 \
  --target-units 48 \
  --species C6H14N2_1 1 --species ClO4_1 3 --species H4N_1 1 \
  --species-charge C6H14N2_1 2 --species-charge ClO4_1 -1 \
  --species-charge H4N_1 1 --json-sidecar sphere_void.json

# Periodically continuous cylinder along the reduced [1 1 0] lattice direction
mck operate void ordered.extxyz -o through_void.extxyz \
  --shape through-cylinder --radius 10 --direction-hkl 1 1 0
```

`centroid`, `any_atom`, and `all_atoms` change geometric hit testing only;
every selected object is still removed whole. With no fixed count,
`--boundary-policy inside` removes the largest complete stoichiometric packet
contained by the raw hits, while `cover` supplements each deficient species
with outside candidates having the smallest positive implicit-field values.
If charge validation is requested, the
charge map must cover every target species and both the formula unit and final
removed cluster must be neutral.

For large production models, use `--resolve-disorder` on CIF input or resolve
an ordered replica first. Without it, unresolved partial occupancies issue a
warning and are recorded in metadata/sidecars; they are never silently chosen.
Three-dimensional MOFs and other infinite bonded networks are not supported by
`nanocluster` or `void`: these commands do not sever or cap framework bonds.

### Surface Slabs

```bash
# (001) slab with 5 layers and 15 Å vacuum
mck operate slab structure.cif -o slab_001.cif --miller 0 0 1 --layers 5 --vacuum 15.0
```

### Crystal Reorientation

```bash
# Reorient crystal so [110] direction is along Z (for MSST shock simulations)
mck operate reorient structure.cif -o reoriented.cif --direction 1 1 0

# Align [111] along X axis
mck operate reorient structure.cif -o reoriented.cif --direction 1 1 1 --target-axis x
```

## See Also

- [API Documentation](api.md) — Python library reference
- [Tutorials](tutorials.md) — Step-by-step guides
- [Architecture](architecture.md) — Design rationale
- [Periodic quotient graphs](periodic-graph.md) — shared periodic multigraph
- [Periodic net topology](net-topology.md) — nets, linking, and duality
