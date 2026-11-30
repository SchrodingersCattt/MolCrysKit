# Export and Handoff

Read this for exporter details or post-export checks. If you already have
refcodes and only need the command, the skill entrypoint is enough. Before
sharing, publishing, or reporting a dataset, also read
[provenance and licensing](./provenance-and-licensing.md).

## Bundled exporter

Run from the skill directory:

```bash
python scripts/demo_csd_disorder_workflow.py \
  --refcodes ABACIR ABABUB \
  --output-dir csd_export
```

Or provide one identifier per line:

```bash
python scripts/demo_csd_disorder_workflow.py \
  --refcodes-file refcodes.txt \
  --output-dir csd_export
```

The script writes:

```text
csd_export/
├── cifs/<REFCODE>.cif
└── retrieval_manifest.json
```

It exports only. It does not resolve disorder, add hydrogen, or analyze structures.

The retrieval manifest always includes `csd_database_version` (the installed CSD
database version from `ccdc.io.csd_version(return_current_version=True)`, or
`unknown` if that API cannot report it) in addition to `ccdc_api_version`.
Keep the manifest with the CIF files. The API version is not a substitute for
the database version.

The exporter records `_space_group_IT_number` and the CCDC setting when the API
exposes them. CCDC 3.6/3.7 does not expose a Hall symbol through `Crystal`, so
the CIF contains an explicit `?` for `_space_group_name_Hall` instead of an
inferred setting. Ordered entries whose `disordered_molecule` is unavailable
fall back to `molecule`; null fractional-coordinate or bond handles are
skipped with warnings (BENZEN02 has riding H sites without coordinates in this
API).

## Why not use a built-in CIF writer blindly

Some CCDC writer paths omit `_atom_site_occupancy`, `_atom_site_disorder_group`, or `_atom_site_disorder_assembly`. The bundled exporter reads `crystal.disordered_molecule`, extracts those fields explicitly, and records partial-occupancy statistics.

After export, inspect the CIF and manifest. For a disordered entry, require the expected occupancy/disorder tags and compare atom counts with the CCDC object.

## MolCrysKit handoff

After export, use the bundled `analyze-molecular-crystal` skill to inspect the
CIF, inventory molecules, and run sanity checks, and the bundled
`operate-molecular-crystal` skill to resolve disorder or apply other structure
edits. Keep retrieval and structural modeling as separate, auditable stages.
Do not copy operate or analyze recipes into this page, and do not implement a
second disorder solver in the retrieval script.

## Disorder integrity

CCDC group IDs may start at zero or be absent. The exporter numbers the
actual groups with positive IDs and preserves distinct assemblies. Ambiguous
or contradictory labels require review; ungrouped partial occupancies may
represent independent vacancies and are reported explicitly. Check the
manifest and atom-site rows before any later ordering step. Exporter group
numbers are local to each assembly. Export is not disorder resolution.
