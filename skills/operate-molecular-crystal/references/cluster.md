# Capped QM Cluster

```bash
mck operate cluster bulk.cif -o cluster \
  --mode bond_shells --seed-index 42 --max-atoms 500 --freeze-shell 1
mck operate cluster bulk.cif -o cluster \
  --mode rcut --seed-index 42 --rcut 12 --freeze-shell 1
```

`bond_shells` follows topology; `rcut` follows a geometric embedding radius.
Use either seed element or seed indices, not both. Keep every generated XYZ with
its JSON sidecar and inspect each cap.

---
→ Return to [verification](./verification.md) after completing the edit.
