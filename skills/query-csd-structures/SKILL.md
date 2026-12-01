---
name: query-csd-structures
description: 'Query and export crystal structures from the Cambridge Structural Database with the CCDC Python API. Use when retrieving CSD refcodes, building reproducible CSD searches and filters, exporting CIF files while preserving occupancy and disorder metadata, creating retrieval manifests, or handing CSD structures to MolCrysKit. Requires a licensed CSD installation.'
---

# Query CSD Structures

Retrieve licensed CSD data reproducibly and export analysis-ready CIF files without silently losing disorder metadata.

MolCrysKit is needed only for the optional handoff below. If it is not installed,
see [installation](./references/installation.md); PyPI is the default.

## Exact-refcode export

If the caller already has refcodes, export now with the bundled [export script](./scripts/demo_csd_disorder_workflow.py). Do not read the query page first. Read [CSD environment](./references/csd-environment.md) only if the CCDC API is missing or the interpreter is unverified. Provenance is still required: keep the retrieval manifest with the exported CIF files and confirm it records the installed CSD database version.

```bash
python scripts/demo_csd_disorder_workflow.py \
  --refcodes ABACIR ABABUB \
  --output-dir csd_export
```

When running from another directory, use the path to this skill's bundled script. The script lazily imports `ccdc`, exports one metadata-preserving CIF per refcode, and writes `retrieval_manifest.json`. Confirm that manifest includes `csd_database_version` (the installed CSD database version, or `unknown` if the API cannot report it) together with the CCDC Python API version, requested refcodes, successes, and failures. The CCDC Python API version is not a substitute for the database version; the same refcode can differ across database releases. Do not omit `csd_database_version`, and do not invent a version.

Read [export and handoff](./references/export-and-handoff.md) only for exporter details or post-export checks. Read [query and filter](./references/query-and-filter.md) only when you must search before export. Read [provenance and licensing](./references/provenance-and-licensing.md) before sharing files, publishing, or reporting a dataset.

## Search before export

Use the CCDC Python API for text, substructure, similarity, or numeric searches. Keep search logic separate from export: save the resulting identifiers, then pass the stable refcode list to the bundled exporter.

Do not embed credentials or licensed coordinates in the skill. Do not substitute an unlicensed web scrape for the CSD API.

## Handoff to MolCrysKit

After export, switch to the bundled `analyze-molecular-crystal` and
`operate-molecular-crystal` skills for diagnosis, disorder resolution, and
later analysis. Do not reimplement those recipes here. Retrieval and export
are not disorder resolution.

## Non-negotiable rules

- Use the licensed CCDC Python API and record the installed CSD database version, not only the CCDC Python API version.
- Preserve `_atom_site_occupancy`, disorder group, and disorder assembly fields when present.
- Treat retrieval/export separately from disorder resolution and scientific analysis.
- Keep a manifest of every requested refcode, success, failure, output path, and `csd_database_version`.
- Respect CSD redistribution and publication licensing requirements.
