# Finite Particle or Periodic Void

```bash
mck operate nanocluster ordered.cif -o particle.extxyz \
  --shape ellipsoid --semi-axes 20 35 60 --vacuum 10 \
  --json-sidecar particle.json
mck operate void ordered_supercell.extxyz -o void.extxyz \
  --shape cylinder --radius 10 --height 40 --axis-vector 1 1 0.5 \
  --target-units 48 --json-sidecar void.json
```

`nanocluster` keeps selected complete units as a nonperiodic particle; `void`
removes selected complete units from a periodic host. These operations do not
cap a three-dimensional framework network. `--resolve-disorder` is opt-in and
follows the inspect-page rules.

---
→ Return to [verification](./verification.md) after completing the edit.
