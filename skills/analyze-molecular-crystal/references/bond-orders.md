# Bond Orders

```bash
mck analyze bond-orders input.cif --json
mck analyze bond-orders input.cif --json --strict --charge 0
```

This command reports covalent bond orders and formal charges. It annotates
chemistry on a copy of the loaded structure and does not modify the input.
`--strict` fails when a complete, unambiguous assignment is unavailable.
`--charge` requires that total formal charge on each component.

Perception can be indeterminate or mixed across components. Report status,
assumptions, and alternatives; do not treat a guessed assignment as unique
chemistry. For the public Python surface use `annotate_chemistry` and
`infer_bond_orders` from `molcrys_kit.chemistry`.
