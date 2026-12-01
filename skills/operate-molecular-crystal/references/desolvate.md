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

Check the command's matched/unmatched selectors and removal count, confirm
that it removed the selected complete components, and reassess composition,
charge, coordination, and the need for relaxation.

---
→ Return to [verification](./verification.md) after completing the edit.
