# Add Missing Hydrogen

```bash
mck operate add-h ordered.cif -o hydrogenated.cif
mck operate add-h ordered.cif -o hydrogenated.cif \
  --target-elements N --target-elements O --optimize-torsion
```

`--target-elements` is a whitelist. Formula-moiety metadata can constrain the
expected count but does not establish protonation. Compare the actual H count,
formula, X-H distances, clashes, and component charge before accepting.
`--no-formula-moiety` disables the CIF formula-moiety H-count correction.

---
→ Add `--check` to verify the result. Use [verification](./verification.md) only
for ensembles or when you cannot use it.
