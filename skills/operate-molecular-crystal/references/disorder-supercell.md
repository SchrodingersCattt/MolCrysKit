# Disorder Supercell Assembly

Assemble selected ordered replicas into translated cells. This is a replica
placement recipe, not a silent `--resolve-disorder` flag on `supercell`.

```bash
mck operate disorder-supercell structure.cif -o supercell.cif \
  --scale 2 2 1 --method enumerate \
  --replica-index 0 --replica-index 1 --replica-index 2 --replica-index 3
```

`--replica-index` is required once per supercell image. Translation order is
`(0,0,0)`, then `k` fastest, then `j`, then `i`. For a `2 2 1` cell the four
images above map to `(0,0,0)`, `(0,1,0)`, `(1,0,0)`, and `(1,1,0)`.

`--method` is `optimal`, `random`, or `enumerate`. `--seed` applies to
`random`. `--coupled`, `--symmetry-consistent`, `--strict-formula`, and
`--independent-assemblies` have the same meaning as on `mck operate
disorder`. Preserve every replica index, method, seed, and coupling choice.
The result is an assembled model, not a proof that the parent state is
ordered or unique.

---
→ Return to [verification](./verification.md) after completing the edit.
