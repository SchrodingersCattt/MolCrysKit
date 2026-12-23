# Quick Reference

The common tasks on one page. Print it with `mck quickref`. It replaces reading
the package source for these tasks.

## Look

```bash
mck io molecules input.cif --json
mck analyze summary input.cif --json
```

`io molecules` lists every component with `species_id`, formula, centroid and
atom indices.

## Edit and check in one command

```bash
mck operate disorder input.cif -o ordered.cif --check
mck operate add-h ordered.cif -o hydrogenated.cif --check
mck operate desolvate input.cif -o dry.cif --targets H2O_1 --check
mck operate slab bulk.cif -o slab.cif --miller 1 0 0 --min-thickness 15 --vacuum 15 --check
```

`--check` reads the written file back and compares it with the input: full
occupancy, unmoved atoms, whole components, clashes and bonds, and for a slab
the plane, thickness and vacuum. It exits 1 when a check fails and keeps the
file. When it passes, do not repeat those checks in a script of your own; check
only what the task asks beyond them, such as the last line `not checked`.

For a file you built another way:

```bash
mck analyze edit input.cif output.cif --edit desolvate --json
```

Slabs need whole molecules, so a plane may give a slab thicker than the
minimum. Remove solvent by the `species_id` of the same input file. `add-h`
does not decide protonation.

## Python

```python
import numpy as np
from molcrys_kit.io import read_mol_crystal, write_cif
from molcrys_kit.structures import MolecularCrystal

crystal = read_mol_crystal("input.cif", attach_chemistry=False)
lattice = np.asarray(crystal.lattice)          # rows are a, b, c in Angstrom
for molecule in crystal.molecules:             # each one is unwrapped
    symbols = molecule.get_chemical_symbols()
    xyz = molecule.get_positions()             # Cartesian
    centre = molecule.get_centroid()
kept = [m for m in crystal.molecules if "O" in m.get_chemical_symbols()]
write_cif(MolecularCrystal(lattice, kept, crystal.pbc), "kept.cif")
```

Molecules behave like ASE `Atoms`: `copy()`, `translate(v)` and `rotate(...)`
work. A periodic image is `m.copy()` translated by `np.array([i, j, k]) @ lattice`.
`crystal.get_bond_records()` gives bonds with their periodic images.

Coordination polyhedra:

```bash
mck analyze polyhedra input.cif --central Pb --ligand I --json
```

For anything else, open the matching page from the skill index. Look at the
source only when a documented command fails.

---
→ [Verification](./verification.md) covers paths, ensembles and other edits;
[the skill index](../SKILL.md) lists the remaining pages.
