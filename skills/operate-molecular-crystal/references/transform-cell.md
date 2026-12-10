# Transform the Periodic Cell

Change the periodic cell while keeping molecules intact:

```bash
mck operate transform-cell input.cif -o transformed.cif \
  --lattice 10 0 0 0 12 0 0 0 15 \
  --position-mode rigid_molecule --wrap-mode centroid --json
```

Supply either `--lattice` or `--matrix` as nine numbers, not both.
`--position-mode` is `rigid_molecule` (default), `affine`, or
`rigid_fractional_com`. `--wrap-mode` is `centroid` (default), `atom`, or
`none`. `--json` prints the integrity report. Follow with
`mck analyze cell-integrity` when the audit itself is the question. This
changes the cell description; it does not relax the structure or repair
chemistry.

Choose the position mode by what must stay fixed:

- `rigid_molecule`: Cartesian positions. Molecular centres do not follow the
  lattice.
- `affine`: fractional position of every atom. Molecules are strained.
- `rigid_fractional_com`: each molecule's shape and orientation, and its
  mass-weighted fractional centre of mass. Use it for packing-distance or
  density scans, always starting from the original structure.

```bash
mck operate transform-cell input.cif -o expanded.cif \
  --matrix 1.05 0 0 0 1.05 0 0 0 1.05 \
  --position-mode rigid_fractional_com --wrap-mode centroid --json
```

`rigid_fractional_com` refuses periodic (rank > 0) components, unresolved
disorder, malformed or self-contradictory bond records, and `--wrap-mode atom`.
In the `--json` report, check `details.contacts` for overlaps created by the new
packing; they are reported, not repaired, and the audit can still pass.

Write `.extxyz` when absolute coordinates matter. CIF keeps the molecule
partition of this mode, but rounds coordinates, wraps atoms into the cell, and
may rotate the Cartesian frame of a sheared cell, so a strict comparison with
the source can fail after reading it back.

---
→ Return to [verification](./verification.md) after completing the edit.
