# Inspect Loaded Sites and Disorder Policy

Use this page for a human-readable inventory of the current object and for
read-time disorder policy. It does not resolve disorder.

```bash
mck io info input.cif
```

`mck io info` prints `MolecularCrystal.summary()` for the loaded object,
including `Total atoms` as the atom count in identified molecules after load,
plus cell parameters, a per-molecule list, and a CIF disorder scan (`Atoms
with occupancy < 1.0`, assemblies, and disorder groups when present). For
stable machine-readable structure facts, use `mck analyze summary --json`
instead.

Default load keeps every refined site (`disorder_policy="as_refined"`). That
inventory can include alternate disorder sites, so `Total atoms` is not an
ordered-atom count and occupancy is not a completed chemical composition.

```bash
mck io info input.cif --resolve-disorder
```

`--resolve-disorder` is opt-in: it resolves disorder before molecule
identification and may change molecule identity and `Total atoms`.
`--strict-formula` and `--independent-assemblies` apply only together with
`--resolve-disorder`. Leaving them off keeps legacy assembly heuristics and
soft formula filtering. Never silently resolve disorder to obtain a
favourable model.

Python reads use the same default:

```python
from molcrys_kit.io import read_mol_crystal

crystal = read_mol_crystal("input.cif")  # disorder_policy="as_refined"
# Explicit alternatives: disorder_policy="major" or "exclusive".
# resolve_disorder=True builds an ordered replica at read time.
print(crystal.summary())
```

`--resolve-disorder` is rejected for Mercury `.mryx` input; raw groups stay in
metadata only. Export is not disorder resolution.
