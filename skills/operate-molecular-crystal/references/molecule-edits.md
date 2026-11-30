# Molecule and Bond Edits

These edits are public-API-only. Every function returns a new object and does
not mutate its input.

```python
import numpy as np

from molcrys_kit.io import read_mol_crystal, write_cif
from molcrys_kit.operations import (
    replace_molecule,
    rotate_fragment_about_bond,
    rotate_fragment_in_crystal,
    rotate_molecule,
    translate_atom,
    translate_molecule,
    partition_at_bond,
)

crystal = read_mol_crystal("bulk.cif")
crystal = translate_molecule(crystal, 0, np.array([0.2, 0.0, 0.0]))
crystal = translate_atom(crystal, 0, 1, np.array([0.1, 0.0, 0.0]))
crystal = rotate_molecule(
    crystal,
    0,
    np.array([0.0, 0.0, 1.0]),
    15.0,
    center="com",
)
crystal = replace_molecule(crystal, 1, "replacement.xyz", clash_threshold=1.2)
write_cif(crystal, "edited.cif")
```

Indices are zero-based. Translations default to Cartesian angstrom and may be
`fractional=True`. Rotation angles are degrees; `center` is `"com"` or
`"centroid"`. `translate_atom` uses a molecule-local atom index, keeps the
input bond graph, and does not infer bonds or relax the structure.
Replacement may try random orientations without exposing a seed; record that
limitation.

For an acyclic bond, inspect the graph partition and rotate one rigid
fragment. By default the side containing `atom_j` moves. Angles follow the
right-hand rule from `atom_i` to `atom_j`:

```python
partition = partition_at_bond(crystal.molecules[0], atom_i=3, atom_j=4)
rotated_molecule = rotate_fragment_about_bond(
    crystal.molecules[0],
    atom_i=3,
    atom_j=4,
    angle=60.0,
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

The molecule must have contiguous coordinates. The operation does not wrap
the fragment back into the primary cell. A ring bond raises
`RingBondRotationError`; a disconnected graph raises
`BondRotationSelectionError`. This is not a ring-puckering method.

---
→ Return to [verification](./verification.md) after completing the edit.
