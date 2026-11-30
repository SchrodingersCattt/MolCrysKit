# Periodic Net Topology

```bash
mck analyze net-topology input.cif --json
```

Report periodic rank, topology proof, point and vertex symbols, linking, and
duality. `--json` uses schema `mck.net_topology/v1`. Optional `--graph` and
`--policy` supply a precomputed graph or policy file. `--nodes` and `--edges`
select how the site graph is built; `--disorder` is `major`, `as_refined`, or
`explicit`.

An identified candidate includes `symbols` (point and vertex symbols, or
`not_computed`). The CLI does not read a caller-supplied tiling, so duality
stays `not_assessed` unless a later Python call passes `duality=`. That
argument can add a witness of kind `space_filling_tiling` or `tiling_dual`.
Statuses and field meanings are in the package net-topology documentation.
This is a topology report, not an energy ranking. Do not silently pick a
favourable disorder model.
