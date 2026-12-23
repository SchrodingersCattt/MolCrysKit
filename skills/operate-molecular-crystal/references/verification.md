# Verify the Written Structure

Run after an operation, not as a repeated preflight. Choose the protocol
that matches the product. Do not invent an output file for a read-only
inspection, and do not treat a last-frame check as evidence that a whole
path or ensemble passed.

`mck operate disorder`, `add-h`, `desolvate` and `slab` accept `--check`, which
covers the single-structure steps below for that edit. For a file made another
way, use `mck analyze edit input.cif output.cif --edit slab --json`. Do not
repeat a check that already passed on the same file.

## Which commands see every frame

Shared `load_crystal()` returns only the last frame of a multi-frame ExtXYZ
file. The existing CLI therefore splits as follows:

| Command | Multi-frame ExtXYZ | CIF / POSCAR |
|---|---|---|
| `mck analyze sanity-check` | every frame | the single structure |
| `mck analyze cell-integrity` | every frame | the single structure |
| `mck analyze summary` | last frame only | the single structure |
| `mck io info`, `mck io molecules` | last frame only | the single structure |

There is no CLI command that checks adjacent-frame continuity (overlaps,
bad periodic mapping, or implausible cell changes between neighbours).

When a command writes JSON, inspect the reported status fields rather than
the process exit code alone. `mck analyze sanity-check` exposes `n_failed`,
`n_passed`, and per-frame `passed`. `mck analyze cell-integrity` exposes
`n_frames` and per-frame `passed`, but not top-level `n_failed`. A zero
exit code is not proof that every frame passed.

## Product types

### Single structure

Use the written file:

```bash
mck analyze summary output.cif --json
mck analyze sanity-check output.cif --json -o output.sanity.json
```

Also run `mck io molecules output.cif --json` when component identity or count
is part of the operation. After a cell change, run
`mck analyze cell-integrity output.cif --json`.

For custom Python checks that only use CIF coordinates and molecular
connectivity, read with `read_mol_crystal(path, attach_chemistry=False)`.
Use the default chemistry snapshot when the check needs inferred bond orders.

### Multi-frame path

The typical CLI interpolate product is a multi-frame ExtXYZ file
(`path.extxyz`). Verify every frame, then inspect adjacent-frame continuity.
`mck analyze sanity-check` and `mck analyze cell-integrity` already read every
ExtXYZ frame; use those, not `mck analyze summary`:

```bash
mck analyze sanity-check path.extxyz --json -o path.sanity.json
mck analyze cell-integrity path.extxyz --json
```

Confirm the JSON `n_frames` value against the expected image count. For
`mck analyze sanity-check`, also inspect `n_failed` and `n_passed` and
each frame's `passed` field. For `mck analyze cell-integrity`, inspect
each frame's `passed` field; that command reports `n_frames` and
per-frame results but does not emit top-level `n_failed` / `n_passed`.
A zero process exit code is not proof that every frame passed; both
commands can exit 0 after reporting failed frames in JSON. Do not cite
`mck analyze summary path.extxyz` or `mck io info` as a path-wide
result; both see only the last frame.

There is no existing all-frame continuity or adjacent-frame command. After
the per-frame checks, load every frame in Python and inspect adjacent pairs
for overlaps, periodic-mapping jumps, atom-order changes, and implausible
cell changes:

```python
from molcrys_kit.io import read_extxyz

frames = read_extxyz("path.extxyz", index=":")
if not isinstance(frames, list):
    frames = [frames]
# Compare each frames[i] with frames[i + 1]. A passing sanity-check on
# every isolated frame does not prove continuity between neighbours.
```

### Disorder ensemble

`mck operate disorder` writes one ExtXYZ file containing every replica, or a
numbered CIF/POSCAR set (`stem_replica0.cif`, `stem_replica1.cif`, ...).
For an ExtXYZ ensemble, use the same all-frame `sanity-check` and
`cell-integrity` commands as a path. Confirm `n_frames` and, as above,
inspect `n_failed` / `n_passed` (when present) and each frame's `passed`
field; a zero exit code is not a passing ensemble. For a numbered
file set, run those commands on each replica file; the CLI does not discover
sibling replica files automatically. A last-frame or first-file check is not
a check of the ensemble.

### Periodic bundle

Validate the structure together with the authoritative sidecar:

```bash
mck validate-periodic-bundle bundle/structure.cif --json
```

### Read-only inspection

Inspect the original input with `mck io info` as documented on the inspect
page. Do not invent an output file to satisfy this protocol.

## Invariants

Check the invariant that matches the edit:

| Edit | Required evidence |
|---|---|
| Inspect / load | load policy, site vs ordered interpretation |
| Disorder | replica count, full occupancy where required, method/seed/coupling |
| Disorder supercell | replica indices, scale, translation order, method/seed |
| Add H | actual formula/H count, protonation, X-H geometry, no new clashes |
| Slab | Miller orientation, intact units, thickness, vacuum, termination, charge |
| Cluster | seed, shells/cutoff, caps, sidecar |
| Supercell | vectors and atom/component counts scale correctly |
| Vacancy/desolvation | only selected components removed; resulting charge known |
| Reorientation | direction, handedness, cell, and PBC |
| Interpolation | endpoints, atom order, mapping, and every intermediate frame |
| Transform cell | lattice or matrix, position/wrap mode, integrity report |
| Periodic chain | structure plus sidecar; validate-periodic-bundle result |
| Forward / chemical edit | contracts, status, formula/charge assumptions; CF0 is not a minimum |
| Conversion / MRYX | cell, PBC, coordinates, species, and frame count survive; MRYX is stored sites only |
| Molecule or bond edit | indices, remaining graph, clashes, no silent wrap or ring cut |

Visualization is not a bundled skill. Visual inspection is required when
geometry changed; use the optional `molcrys-kit[vis]` extra (nglview/py3Dmol)
or a separately installed MatterVis environment rather than custom plotting
or a fake skill name.

Deliver the original input, exact command, output, version, parameters,
assumptions, warnings, summary/sanity results, and sidecars. Report observed
composition and counts from the output; never copy an intended formula into the
report without checking it.
