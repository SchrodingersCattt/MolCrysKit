# Supercell

```bash
mck operate supercell bulk.cif -o bulk_2x2x2.cif --scale 2 2 2
```

Choose replication from the physical cutoff or convergence question. Confirm
vectors and atom/component counts scale by the product. Use
`--resolve-disorder` only when one ordered realization is intended.
`--strict-formula` and `--independent-assemblies` are optional, default off,
and on this command apply only together with `--resolve-disorder`.

To place selected disorder replicas into translated cells, use
`mck operate disorder-supercell` rather than this command's resolve flag.

---
→ Return to [verification](./verification.md) after completing the edit.
