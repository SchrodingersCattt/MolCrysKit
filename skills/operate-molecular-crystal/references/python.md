# Python API for Edits

Use this when no `mck` command does the edit, for example a custom selection of
molecules. It replaces reading the package source for the calls below.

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

- Molecules behave like ASE `Atoms`: `copy()`, `translate(v)`, `rotate(...)`.
- A periodic image is `m.copy()` translated by `np.array([i, j, k]) @ lattice`.
- `crystal.get_bond_records()` gives bonds with their periodic images.
- `attach_chemistry=False` skips bond orders. Leave it out when you need them.

Check a file written this way against its source:

```bash
mck analyze edit input.cif kept.cif --edit desolvate --json
```

---
→ [Verification](./verification.md) covers edits that this command does not.
