# Forward Construction and Typed Chemical Edits

These constructors are public-API-only. They require a complete, ordered
full cell or an explicit construction context. They do not infer or repair
chemistry, add hydrogen, or select a potential. A constructed CF0 is a
hypothetical frozen geometry, not a local minimum and not experimental
realizability.

Forward construction takes a cell, complete symmetry, and rigid pose(s):

```python
from molcrys_kit.operations import (
    analyze_molecular_pose,
    construct_molecular_crystal,
    prepare_construction_context,
    prepare_context_from_cif,
)

context = prepare_context_from_cif("parent.cif")
# Or prepare_construction_context(lattice, symmetry, ...).
# analyze_molecular_pose(context, pose) reports site symmetry and maps.
crystal = construct_molecular_crystal(context, poses, strict=True, ordered=True)
```

`construct_molecular_crystal` can enforce `expected_formula`, `formula_unit`
with `Z`, and `expected_charge`. Charge checks fail as indeterminate if any
contributing formal charge is unknown. Statistical disorder uses
`construct_statistical_disorder` and a versioned companion; do not treat
companion export as resolved occupancy.

Typed edits and packing transfer act on caller-declared roles, charges, and
mappings. Cross-stoichiometry needs an explicit `StoichiometryPolicy`.
Missing evidence is refused rather than guessed:

```python
from molcrys_kit.operations import (
    CrystalEditSpec,
    apply_chemical_edit,
    transfer_packing,
    write_cf0,
)

result = apply_chemical_edit(parent, inventory, CrystalEditSpec(edit, role="counterion"), seed=42)
transferred = transfer_packing(composition, template, plan, seed=42)
```

Inspect `result.status` before writing a CF0. Never silently change the
requested chemistry or packing model.

---
→ Return to [verification](./verification.md) after completing the construction.
