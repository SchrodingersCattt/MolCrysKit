# Remove Solvent or Guests

List component IDs once, on the same structure you will desolvate:

```bash
mck io molecules input.cif --json
mck operate desolvate input.cif -o dry.cif \
  --targets H2O_1 --targets C2H6O_1
```

Use the exact `species_id` values from that inventory to select particular
species. Use a full formula such as `H2O` to remove every species with that
formula.

Species IDs are local to the current structure and molecule traversal
order. They are not stable cross-structure chemical IDs: reversing the
order of two isomers with the same formula (for example C–C–O and
C–O–C) can swap `C2O_1` and `C2O_2`. Inventory, extract-molecule, and
desolvate share the same `StoichiometryAnalyzer` classifier, so an
inventory ID names the same species as desolvate.

By default every `--targets` selector must match. An unmatched selector
is rejected before any molecule is deleted. Pass `--allow-unmatched` to
continue when some selectors match nothing.

A `DesolvationPlan` returned by the API is valid only for the structure
and selectors it was resolved from. Callers may precompute and inspect a
plan, then pass it to `remove_solvents` for the same crystal and
targets (this is also the CLI path). Reusing a plan on a different
crystal, a mutated molecule list, or a different target list is
rejected before any molecule is deleted.

Check the command's matched/unmatched selectors and removal count, confirm
that it removed the selected complete components, and reassess composition,
charge, coordination, and the need for relaxation.

---
→ Add `--check` to verify the result. Use [verification](./verification.md) only
for ensembles or when you cannot use it.
