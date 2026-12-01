# Convert, Extract, and Interchange Formats

```bash
mck io convert input.cif -o output.extxyz
mck io convert input.extxyz -o POSCAR
mck io extract-molecule input.cif -o molecule.xyz \
  --index 0 --json-sidecar molecule.json
```

Use CIF for crystallographic exchange, POSCAR/VASP for VASP, ExtXYZ for
round-trips and multi-frame paths, and XYZ only for an isolated molecule or
cluster. Plain XYZ loses periodic metadata. Conversion changes representation,
not protonation, connectivity, disorder, or clashes. `--resolve-disorder` is
opt-in and follows the inspect-page rules.

Mercury `.mryx` is accepted by the shared loader (first stored structure by
default). `--structure-index` is MRYX-only; negative indices count from the
end:

```bash
mck io convert document.mryx -o stored.extxyz --structure-index 1
```

Imported MRYX sites are not symmetry-expanded. Occupancy, bond, and disorder
semantics are not decoded; occupancies are unspecified. `--resolve-disorder`
is rejected for MRYX. The Python readers require the `desktop` extra:

```python
from molcrys_kit.io import read_mryx, read_mryx_atoms, write_extxyz

crystal = read_mryx("document.mryx")
frames = read_mryx_atoms("document.mryx", index=":")
write_extxyz(crystal, "stored-sites.extxyz")
```

pymatgen conversion preserves per-site occupancy, oxidation state, and H/D
isotope identity. Prefer these helpers over ASE adaptors that reject
disordered structures:

```python
from molcrys_kit.io import from_pymatgen_structure, to_pymatgen_structure

structure = to_pymatgen_structure(crystal)
crystal = from_pymatgen_structure(structure)
```

For multi-frame ExtXYZ, read every frame explicitly. A default ASE-style read
may return only the last frame.

---
→ Return to [verification](./verification.md) after completing the conversion.
