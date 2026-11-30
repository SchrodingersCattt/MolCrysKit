# Chemical Names and Line Notation

These helpers name or encode entities only within the implemented, bounded
rule families. They are not general IUPAC PIN coverage and must not be
presented as a complete chemical nomenclature engine.

```python
from molcrys_kit.chemistry import (
    from_iupac_name,
    from_line_notation,
    iupac_to_smiles,
    name_crystal,
    name_entity,
    notations_equivalent,
    smiles_to_iupac,
    to_line_notation,
)
from molcrys_kit.io import read_mol_crystal

crystal = read_mol_crystal("input.cif")
print(name_crystal(crystal))

notation = to_line_notation(from_line_notation("CCO"))
print(notation)
print(smiles_to_iupac("CCO", strict=True))
print(iupac_to_smiles("ethanol"))
```

`to_line_notation` / `from_line_notation` use deterministic OpenSMILES or the
lossless MCK-LN 1 extension. `name_entity` and `name_crystal` stay inside the
implemented IUPAC subset; `strict=True` fails rather than guessing.
`from_iupac_name` parses only the bounded self-contained subset.
`smiles_to_iupac` can require reversibility. Report
`NamingIndeterminateError`, `NamingParseError`, or `LineNotationError`
instead of inventing a name. Certified published reference names are a closed
registry, not a claim of general coverage.
