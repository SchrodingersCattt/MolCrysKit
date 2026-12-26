# Disorder to Ordered Structures

```bash
mck operate disorder input.cif -o ordered.cif --method optimal
mck operate disorder input.cif -o ensemble.cif --method random --count 20 --seed 42
mck operate disorder input.cif -o states.cif --method enumerate --count 20
```

`optimal` gives one occupancy-favoured model, not a proven dominant state,
and may lower the space group below the parent group. Use `random` for a
reproducible ensemble and `enumerate` only for a bounded state space.
Every `random` replica is a distinct occupancy-weighted draw, not the
`optimal` model, and `--count` is a maximum. Without `--seed` the seed used is
printed. A seed repeats a run only with the same input, options and
molcrys_kit version. Without a declared formula, check the composition of
drawn replicas against `optimal`.
Symmetry-expanded copies choose independently by default. `--coupled` is the
legacy group lock, not a guarantee that distinct assemblies stay apart; use
`--independent-assemblies` for that. For parent-group closure use
`--report audit.json` and optionally `--symmetry-consistent`. The filter
keeps a replica only when its completed audit closes. An unassessed cell is
not kept and is not reported as a proved failure. A positive `--count`
limits the beam before that filter; `--report` still runs the audit.

Check `remaining_partial_occupancy_sites` in each replica's JSON report.
Warnings, JSON `replica_index` values, and `_replica{idx}` filenames share
the same 0-based index. If the count is positive, `partial_sites` (also on
stderr) names each site and why the CIF does not tell whether this cell has it.
Delete that group or set it to 1; running the command again does not decide it. POSCAR
and plain XYZ cannot express occupancy and are refused unless you pass
`--allow-lossy-occupancy`. `mck operate disorder-supercell` reports residual
partial occupancy on the assembled supercell the same way.

`--strict-formula` needs a verified, parseable `_chemical_formula_moiety` and
`_cell_formula_units_Z`. A successful match does not prove protonation,
charge, or connectivity. Never silently pick a favourable disorder model.

To assemble selected replicas into translated cells, use the disorder
supercell page rather than treating this command as a supercell builder.

---
→ Add `--check` to verify the result. Use [verification](./verification.md) only
for ensembles or when you cannot use it.
