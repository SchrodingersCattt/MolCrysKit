# Inspect Loaded Sites and Disorder Policy

Use this page for a human-readable inventory of the current object and for
read-time disorder policy. It does not resolve disorder.

```bash
mck io info input.cif
```

`mck io info` starts from `MolecularCrystal.summary()` for the loaded
object, then replaces the atom-count line to match the loaded model's
actual state. It also reports cell parameters, a per-molecule list, and a
CIF disorder scan (`Atoms with occupancy < 1.0`, assemblies, and disorder
groups when present). For stable machine-readable structure facts, use
`mck analyze summary --json` instead.

The command reports three facts independently: whether disorder resolution
was applied, the site or atom count of the current loaded configuration,
and whether non-unit occupancies remain on that model.

- Fully ordered structures with no resolution provenance keep the
  `Total atoms` label and do not warn.
- If resolution has not been applied and the loaded model still has
  partial occupancies or unresolved disorder metadata, the count is
  `Total sites (including disorder, unit cell)` for a fully periodic
  crystal, or `Total sites (including disorder, loaded structure)`
  otherwise, together with `Occupancy sum (...)`. Periodic counts are
  symmetry-expanded unit-cell sites, not an ordered-atom total and not
  the raw `_atom_site` ASU loop length. A warning explains this and, for
  CIF input, gives a quoted, copy-pasteable
  `mck io info --resolve-disorder` command (POSIX `shlex.quote()` or
  Windows cmd.exe-safe quoting).
- Default load keeps every refined site (`disorder_policy="as_refined"`).
  That inventory can include alternate disorder sites. Occupancy is not a
  completed chemical composition.

```bash
mck io info input.cif --resolve-disorder
```

`--resolve-disorder` is a request, not proof of success. It is applied
only for CIF input. ExtXYZ, POSCAR/CONTCAR, and MRYX reject the flag
instead of ignoring it.

The summary reports `Total atoms (ordered unit cell)` (or
`Total atoms (ordered loaded structure)` when the model is not fully
periodic) only when resolution was actually applied
(`disorder_provenance` is present) and the loaded model has no remaining
non-unit occupancies. Retained PART/group labels on fully occupied sites
still get this wording. When the source CIF can be scanned, it may also
print `Source refined sites (unit cell)` or
`Source refined sites (loaded structure)`.

If resolution was applied but some loaded sites still have non-unit
occupancy, the summary reports `Disorder resolution: applied`,
`Total sites (selected replica)`, `Partial-occupancy sites`, and the
loaded occupancy sum, plus a warning that this is not a fully occupied
atom count. That is not a solver failure; do not tell the user to re-run
`--resolve-disorder`.

`--strict-formula` and `--independent-assemblies` apply only together
with `--resolve-disorder`. Leaving them off keeps legacy assembly
heuristics and soft formula filtering. Never silently resolve disorder
to obtain a favourable model.

Python reads use the same default:

```python
from molcrys_kit.io import read_mol_crystal

crystal = read_mol_crystal("input.cif")  # disorder_policy="as_refined"
# Explicit alternatives: disorder_policy="major" or "exclusive".
# resolve_disorder=True builds an ordered replica at read time.
print(crystal.summary())
```

`MolecularCrystal.summary()` still prints `Total atoms`. The CLI labels
above apply to `mck io info`, not to that Python method. Export is not
disorder resolution.
