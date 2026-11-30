# Components

```bash
mck io molecules input.cif --json
```

Report zero-based molecule index, topology-aware species ID, formula, count,
and centroid. State whether the inventory represents unresolved disorder or an
ordered realization. Change bond scale only after inspecting a concrete
missing or implausible bond.

Default load keeps every refined site. `--resolve-disorder` is opt-in and,
with `--strict-formula` or `--independent-assemblies`, follows the same rules
as `mck io info`. Do not silently resolve disorder to change the component
list.
