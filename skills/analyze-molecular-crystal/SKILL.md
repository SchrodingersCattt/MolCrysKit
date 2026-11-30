---
name: analyze-molecular-crystal
description: "Use only for non-visual crystal analysis: readiness, components, disorder, interactions, coordination, facets, charge, or pores. Never for drawings, trajectories, or vibrations."
---

# Analyze Molecular Crystals

Answer the stated structural-chemistry question with MolCrysKit. Do not turn a
focused question into a full audit. For explicit install or source-change
requests, read [installation](./references/installation.md); PyPI is the default.

## Direct path

1. Start with `mck analyze summary input.cif --json`.
2. Read exactly one matching page:
   - site inventory or load-time disorder: [inspect](./references/inspect.md)
   - readiness or sanity: [readiness](./references/readiness.md)
   - component identity or count: [components](./references/components.md)
   - interactions: [interactions](./references/interactions.md)
   - BFDH facets: [bfdh](./references/bfdh.md)
   - coordination polyhedra or CShM: [polyhedra](./references/polyhedra.md)
   - bond orders: [bond orders](./references/bond-orders.md)
   - cell integrity: [cell integrity](./references/cell-integrity.md)
   - polyhedron networks: [polyhedron network](./references/polyhedron-network.md)
   - net topology: [net topology](./references/net-topology.md)
   - stoichiometry, formal charge, volume, or local environment:
     [advanced analyses](./references/advanced-analyses.md)
   - names or SMILES: [chemistry notation](./references/chemistry-notation.md)
3. Run the listed command or public API directly. Use `--help` once only if
   that exact command rejects an option.
4. Apply the corresponding limits in
   [reporting](./references/reporting.md), retain machine-readable output, and
   answer the original question.

Read [runtime recovery](./references/runtime.md) only when `mck` is missing or
reports a version/capability error.

## When extra checks are justified

- For readiness, stop after summary and sanity-check unless either result names a
  specific unresolved condition.
- Compare ordered replicas when disorder changes the requested observable.
- Visualization is not a bundled skill. Include a figure only when spatial
  arrangement is required evidence, using the optional `molcrys-kit[vis]` extra
  (nglview/py3Dmol) or a separately installed MatterVis environment.

## Boundaries

- Geometry-based interaction scores are not energies.
- BFDH ranks morphology candidates, not surface stability.
- Coordination number alone does not define polyhedron shape.
- Charge guesses, protonation, cutoffs, probe radii, and sampling parameters are
  assumptions and must be reported.
- Never silently replace unresolved disorder with one favorable ordered model.
