# Cell Integrity

```bash
mck analyze cell-integrity input.cif --json
```

Audit lattice handedness, molecule images, and transform provenance after a
cell change or when those invariants matter. For multi-frame ExtXYZ, every
frame is checked. Report which frames passed and which checks failed.

The same audit is available as `check_cell_integrity` in
`molcrys_kit.analysis`. This is a geometry and provenance audit, not a
surface-energy or chemistry repair.
