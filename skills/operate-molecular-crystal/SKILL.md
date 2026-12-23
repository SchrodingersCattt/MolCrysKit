---
name: operate-molecular-crystal
description: "Use before editing or converting molecular, ionic, or framework structures: disorder, H, slabs, clusters, guests, defects, orientation, or pathways. Not for analysis or rendering."
---

# Operate Molecular Crystals

Use MolCrysKit for structure edits where molecular identity, periodic topology,
or crystallographic metadata matters.

For explicit install or source-change requests, read
[installation](./references/installation.md); PyPI is the default.

## Common edits

```bash
mck io molecules input.cif --json      # components, species_id, atom indices
mck operate disorder input.cif -o ordered.cif --check
mck operate add-h ordered.cif -o hydrogenated.cif --check
mck operate desolvate input.cif -o dry.cif --targets H2O_1 --check
mck operate slab bulk.cif -o slab.cif --miller 1 0 0 --min-thickness 15 --vacuum 15 --check
```

These need no further page. `--check` reads the written file back, compares it
with the input and exits 1 on failure. When it passes, do not repeat it in a
script; check only what the task asks beyond it, such as its `not checked` line.
Open [disorder](./references/disorder.md), [add hydrogen](./references/add-h.md),
[desolvate](./references/desolvate.md) or [slab](./references/slab.md) only for
other options or when a check fails.

## Other edits

Read exactly one operation page, run the documented command, then validate the
written file as [verification](./references/verification.md) says:

- load flags or `mck io info`: [inspect](./references/inspect.md)
- convert, extract, `.mryx`, pymatgen: [convert](./references/convert.md)
- move, rotate or replace molecules, `translate_atom`, bond rotation:
  [molecule edits](./references/molecule-edits.md)
- disorder replicas in a supercell: [disorder supercell](./references/disorder-supercell.md)
- [vacancy](./references/vacancy.md), [supercell](./references/supercell.md),
  [reorient](./references/reorient.md), [transform cell](./references/transform-cell.md)
- QM cluster: [cluster](./references/cluster.md)
- finite particle or void: [nanocluster and void](./references/nanocluster-and-void.md)
- interpolation or path refinement: [interpolate](./references/interpolate.md)
- [periodic chains](./references/periodic-chains.md) and bundle validation
- packing transfer or typed chemical edits:
  [forward construction](./references/forward-construction.md)
- anything no command covers: [Python API](./references/python.md)

Do not install packages, read package source or run help commands as a
preflight. Use `--help` once if a command rejects an option, and
[runtime recovery](./references/runtime.md) if `mck` is missing or too old.

## Boundaries

- Resolve disorder before a calculation that requires full occupancy; preserve
  every replica ID, method, count, seed, and coupling choice.
- Add H only after choosing the intended protonation and charge state.
- Select removable components by species IDs from the current structure inventory; IDs are local to that structure and traversal order.
- Slabs and finite models must preserve whole molecular units unless an explicit
  capped-cluster operation defines the cut.
- Conversion does not repair chemistry.
- Never silently change the requested structure, operation, or physical model.
- Keep the original input, exact command, output, warnings, and verification
  report. A zero exit code is not chemical validation.
