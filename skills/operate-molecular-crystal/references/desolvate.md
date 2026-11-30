# Remove Solvent or Guests

List component IDs once:

```bash
mck io molecules input.cif --json
mck operate desolvate input.cif -o dry.cif \
  --targets H2O_1 --targets C2H6O_1
```

Use the exact `species_id` values from the inventory to select particular
species. Use a full formula such as `H2O` to remove every species with that
formula. Check the command's removal count, confirm that it removed the
selected complete components, and reassess composition, charge, coordination,
and the need for relaxation.

---
→ Return to [verification](./verification.md) after completing the edit.
