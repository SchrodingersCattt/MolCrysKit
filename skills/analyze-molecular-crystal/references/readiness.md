# Structure Summary and Readiness

```bash
mck analyze summary input.cif --json
mck analyze sanity-check input.cif --json
```

Summary reports composition, cell, symmetry, Wyckoff sites, and disorder. Its
formula is reduced; atom/species counts are crystallographic sites, with
partial occupancy reported separately. The sanity suite checks clashes,
isolated atoms, hydrogen presence, formula consistency, and bond distances.

A frame with `partial_occupancy_sites` above zero and `disorder_resolved` false
was checked with every alternative position occupied. For a CIF, rerun with
`--resolve-disorder` before calling its clashes a defect of the structure.

For readiness, stop after summary and sanity-check unless either result names a
specific unresolved condition. A successful parser does not prove chemical
correctness. For site inventory and load-time disorder policy, use the inspect
page rather than treating summary atom counts as an ordered composition.
