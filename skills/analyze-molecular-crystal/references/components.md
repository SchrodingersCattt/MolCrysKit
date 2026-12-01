# Components

```bash
mck io molecules input.cif --json
```

Report zero-based molecule index, species ID, formula, count, and centroid.
Species IDs come from the shared StoichiometryAnalyzer classifier and are
local to the current structure and molecule traversal order, not stable
cross-structure chemical IDs. State whether the inventory represents unresolved disorder or an
ordered realization. Change bond scale only after inspecting a concrete
missing or implausible bond.

Default load keeps every refined site. `--resolve-disorder` is opt-in and,
with `--strict-formula` or `--independent-assemblies`, follows the same rules
as `mck io info`. Do not silently resolve disorder to change the component
list.
