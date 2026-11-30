# Periodic Chains and Bundle Validation

Build a geometry-native periodic chain from an explicit JSON request, then
validate the structure and sidecar:

```bash
mck build chain request.json --output bundle
mck validate-periodic-bundle bundle/structure.cif --json
```

The request supplies a row-vector cell, PBC flags, templates, ports,
connection rules, chain count, and any closure constraints. The authoritative
output is one structure file plus `structure.json`; the default structure
format is CIF. POSCAR, XYZ, and ExtXYZ are selected with `--format` or a
known suffix.

These commands require the `desktop` extra to run; their help remains
available in a core-only install. The builder preserves fragment geometry
and does not infer bonds, valence, charge, or a force field, and it never
calls MD to repair geometry. CIF/POSCAR/XYZ do not carry all geometry-native
arrays, so the sidecar remains authoritative. `mck validate-periodic-bundle`
checks that bundle before downstream use.

---
→ Return to [verification](./verification.md) after completing the build.
