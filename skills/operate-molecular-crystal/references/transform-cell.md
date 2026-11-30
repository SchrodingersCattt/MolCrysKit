# Transform the Periodic Cell

Change the periodic cell while keeping molecules intact:

```bash
mck operate transform-cell input.cif -o transformed.cif \
  --lattice 10 0 0 0 12 0 0 0 15 \
  --position-mode rigid_molecule --wrap-mode centroid --json
```

Supply either `--lattice` or `--matrix` as nine numbers, not both.
`--position-mode` is `rigid_molecule` (default) or `affine`. `--wrap-mode`
is `centroid` (default), `atom`, or `none`. `--json` prints the integrity
report. Follow with `mck analyze cell-integrity` when the audit itself is
the question. This changes the cell description; it does not relax the
structure or repair chemistry.

---
→ Return to [verification](./verification.md) after completing the edit.
