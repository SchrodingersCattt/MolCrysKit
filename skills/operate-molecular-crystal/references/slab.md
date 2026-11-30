# Surface Slab

```bash
mck analyze bfdh bulk.cif --max-index 2 --top-n 10
mck operate slab bulk.cif -o slab_001.cif \
  --miller 0 0 1 --layers 5 --vacuum 15 --terminations tasker_preferred
```

BFDH shortlists facets from interplanar spacing; it is not a surface-energy
calculation. Choose layer count or physical thickness from the task and inspect
plausible terminations when surface chemistry matters. Preserve whole molecular
units.

---
→ Return to [verification](./verification.md) after completing the edit.
