# Coordination Polyhedra and CShM

```bash
mck analyze polyhedra input.cif \
  --central Zn --ligand O --level atom --json
mck analyze polyhedra input.cif \
  --central Zn --ligand H2O --level molecule --cutoff 6.0 --json
```

Record center/ligand identity, level, neighbors, distances, coordination
number, cutoff, and shape evidence. `atom` uses coordinating atoms;
`molecule` uses molecular units or moieties. An explicit cutoff is a chemical
model. Coordination number alone does not define polyhedron shape.

Use detailed CShM only when the question requires distinguishing close
reference shapes:

```python
from molcrys_kit.analysis import classify_shell, cshm, find_polyhedra
from molcrys_kit.io import read_mol_crystal

crystal = read_mol_crystal("input.cif")
records = find_polyhedra(crystal, central="Zn", ligand="O", level="atom")
```

Use the selected record's centered ligand coordinates with `classify_shell` or
`cshm`. Report the reference shape, score, neighbors, cutoff, and ambiguity
between close candidates.
