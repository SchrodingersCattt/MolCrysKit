# Polyhedron Network

```bash
mck analyze polyhedron-network input.cif \
  --central Zn --ligand O --json
```

Build a periodic coordination-polyhedron network for one centre type.
`--center-kind` selects the geometric centroid, centre of mass, or heavy-atom
centroid after atoms stored across a cell face are unwrapped along bonds.
Optional `--cutoff`, `--hard-cutoff`, species, and index filters narrow the
shell.

JSON output includes `occupancy_sum` and `competes_for_site` on each shell
and ligand vertex. `configuration_status` is `unresolved` when a site has
partial occupancy and no exclusive alternative; contacts and dimensionality
are then conditional on that occupancy. `--disorder-policy` is
`major`, `exclusive`, or `as_refined`. Do not silently pick a favourable
disorder model.
