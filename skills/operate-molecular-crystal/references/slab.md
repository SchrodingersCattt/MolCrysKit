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

### Check the finished slab

Use `get_surface_basis(h, k, l, bulk.lattice)` from
`molcrys_kit.operations.surface` for the parent plane's integer basis.
The function returns a matrix with basis vectors as columns. Given
`basis`, the in-plane vectors are `(basis.T @ bulk.lattice)[:2]`. For
`(0, 2, 1)`, a primitive pair in bulk lattice coordinates is
`(1, 0, 0)` and `(0, 1, -2)`. Using `(2, 0, 0)` as the first vector
doubles the area and can cause a valid primitive slab to fail a metric check.

Compare the in-plane lengths and angle in equivalent bases, allowing integer
in-plane replicas. Export can rotate the slab into its own Cartesian frame.
Measure the occupied span and the periodic empty gap along the surface normal
from the written coordinates when the caller gives numerical minima.
Reuse a completed geometry check while the structure file has the same content.

---
→ Add `--check` to verify the result. Use [verification](./verification.md) only
for ensembles or when you cannot use it.
