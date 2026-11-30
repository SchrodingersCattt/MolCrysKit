# Inspect Loaded Sites and Disorder Policy

Use this page before an edit that depends on how the structure was loaded. It
does not resolve disorder.

```bash
mck io info input.cif
```

`mck io info` prints `MolecularCrystal.summary()` for the loaded object,
including `Total atoms` as the atom count in identified molecules after load,
plus cell parameters, a per-molecule list, and a CIF disorder scan. Default
load keeps every refined site (`disorder_policy="as_refined"`), so alternate
disorder sites may be included. Occupancy is not a completed chemical
composition, and export is not disorder resolution.

```bash
mck io info input.cif --resolve-disorder
```

`--resolve-disorder` is opt-in on `io info`, `io molecules`,
`io extract-molecule`, `io convert`, `operate supercell`,
`operate nanocluster`, and `operate void`. `--strict-formula` and
`--independent-assemblies` require `--resolve-disorder`. Leaving them off
keeps legacy assembly heuristics and soft formula filtering. The flag is
rejected for Mercury `.mryx` input.

```python
from molcrys_kit.io import read_mol_crystal

crystal = read_mol_crystal("input.cif")  # disorder_policy="as_refined"
# Explicit alternatives: disorder_policy="major" or "exclusive".
# resolve_disorder=True builds an ordered replica at read time.
```

Never silently resolve disorder to obtain a favourable model.

---
→ Return to [verification](./verification.md) after inspecting or loading.
