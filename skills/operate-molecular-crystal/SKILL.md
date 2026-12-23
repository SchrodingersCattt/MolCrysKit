---
name: operate-molecular-crystal
description: "Use before editing or converting molecular, ionic, or framework structures: disorder, H, slabs, clusters, guests, defects, orientation, or pathways. Not for analysis or rendering."
---

# Operate Molecular Crystals

Use MolCrysKit for structure edits where molecular identity, periodic topology,
or crystallographic metadata matters.

For explicit install or source-change requests, read
[installation](./references/installation.md); PyPI is the default.

## Direct path

1. Start from the caller's structure. Do not install packages, read repository
   docs, or run help commands as a preflight.
2. For disorder, hydrogen, solvent removal or a slab, the
   [quick reference](./references/quick-reference.md) is enough; it is also
   what `mck quickref` prints.
   Read exactly one operation page for anything else:
   - inspect, load flags, or `mck io info`: [inspect](./references/inspect.md)
   - convert, extract, Mercury `.mryx`, or pymatgen:
     [convert](./references/convert.md)
   - translate, rotate, replace, `translate_atom`, or bond rotation:
     [molecule edits](./references/molecule-edits.md)
   - disorder replicas: [disorder](./references/disorder.md)
   - disorder supercell assembly:
     [disorder supercell](./references/disorder-supercell.md)
   - add hydrogen: [add hydrogen](./references/add-h.md)
   - remove solvent or guests: [desolvate](./references/desolvate.md)
   - vacancy: [vacancy](./references/vacancy.md)
   - slab: [slab](./references/slab.md)
   - QM cluster: [cluster](./references/cluster.md)
   - supercell: [supercell](./references/supercell.md)
   - finite particle or periodic void:
     [nanocluster and void](./references/nanocluster-and-void.md)
   - reorientation: [reorient](./references/reorient.md)
   - interpolation or path refinement:
     [interpolate](./references/interpolate.md)
   - transform cell: [transform cell](./references/transform-cell.md)
   - periodic chains or bundle validation:
     [periodic chains](./references/periodic-chains.md)
   - forward construction, packing transfer, or typed chemical edits:
     [forward construction](./references/forward-construction.md)
3. Run the documented `mck operate ...`, `mck io ...`, `mck build ...`, or
   public API directly. Use `--help` once only if that exact command rejects
   an option.
4. Pass `--check` where the command has it. Otherwise read
   [verification](./references/verification.md) and validate the written
   structure. Then report the output path and actual composition.

Read [runtime recovery](./references/runtime.md) only when `mck` is missing or
the installed command reports a version/capability error.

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
