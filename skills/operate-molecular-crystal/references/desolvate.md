# Remove Solvent or Guests

List component IDs once:

```bash
mck io molecules input.cif --json
mck operate desolvate input.cif -o dry.cif \
  --targets H2O_1 --targets C2H6O_1
```

Use the saved species IDs, not a guessed formula substring. Confirm that only
the selected complete components were removed and reassess composition, charge,
coordination, and the need for relaxation.

---
→ Return to [verification](./verification.md) after completing the edit.
