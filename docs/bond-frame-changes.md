# Bond data under frame changes

The regression matrix in `tests/unit/operations/test_bond_data_invariants.py`
checks the current contracts. The shared frame-change operation proposed
below is future work.

## The problem

The contact of a bond is `v = r_j - r_i + n @ A`. The integer vector `n` only
means something together with the chosen atom images `r` and the row-vector
lattice `A`. It is stored in several places, and `r` and `A` are changed by many
operations, each of which refreshes the places it knows about.

| Place | Frame-dependent content |
|---|---|
| `CrystalMolecule.graph` | edge `vector`, `image_shift`, `distance` |
| `molecule.info["bond_records"]` | `vector`; `right_image_shift` counted from the source sites |
| `molecule.chemical_entity` | bond `atom2_image_shift`, `translation_generators`, `Embedding` |
| `MolecularCrystal.chemistry` | a second copy of the entities |
| ASE `atoms.info` | the serialised records and entities |

`CrystalMolecule.copy` shares the entity because entities are immutable
snapshots. That is safe for elements, orders and charges, and not for the
shifts and coordinates stored beside them.

## What the matrix finds

The matrix normalises a record to the stored atom positions with
`n = right_image_shift - site_image_j + site_image_i`. It compares oriented
atom IDs, the integer offset, bond role, vector and length. Reversing a bond
reverses both its vector and offset. A simple graph must represent every
distinct non-self pair and may choose one of its parallel contacts. Full
records keep self contacts and all parallel images. Replica tests follow
source labels and lattice translations through replication and cutting.

A finite molecule can have nonzero offsets. Only residual translations around
cycles constrain a rigid rotation in a fixed cell. The symmetry path lifts
the molecule for fitting and returns each atom to its source image convention.
Molecule rotations also compute the centre of mass or centroid on the intact
finite molecule. During edits the graph retains its contact offsets and roles,
including contacts recovered by distance after ASE wrapping. Replicating a
contact at the covalent distance limit preserves its original classification.
Fractional symmetry operations move the alternative chemical assignments
along with the selected components. Open axes keep their absolute coordinates.

The shared position setter moves embedded coordinates with the graph vectors
and records, so `Embedding` means current coordinates. The remaining gaps in
`KNOWN_GAPS` have one cause.

| Cause | Operations |
|---|---|
| A new `MolecularCrystal` is built without `chemistry` | molecule edits, removals, chemical edit, `interpolate_crystal_vc` |

Reorientation and slab construction warn when they omit attached chemistry.
The supercell builders record unavailable copies in
`metadata["molcrys_supercell_chemistry"]`.

A partly annotated crystal cannot be read back from its own `to_ase`. That is
deliberate, so the matrix lists it as intended. Direct writes (`set_positions`, `Atoms.rotate`) bypass every refresh and are
documented as doing so.

## Proposal: one frame change

Every operation that keeps the atoms of a molecule can be described by four
things:

```python
positions     # new Cartesian positions of the molecule's atoms
lattice       # the lattice they are expressed in
coefficients  # integer 3x3 M acting on translations, identity by default
images        # integer g per atom: the image its representative moved to
```

and every stored shift follows one law:

```
n'_ij = n_ij @ M + g_i - g_j
```

These are the two laws of `molcrys_kit.periodic.transforms`: `apply_node_gauge`
(the `g` term) and `apply_unimodular_basis` (`M = inv(B)` for `L' = B @ L`).
A lattice symmetry that acts on fractional coordinates as `f' = R f + t` has
`M = R.T`. Translations, perturbations and strains have `M = I`. Translation
generators transform as `g @ M`; contact vectors, embedded coordinates and
`cell_A` are computed from `(positions, lattice, n')`.

`transform_cell` and `transform_crystal_fractional` already apply this law, each
through its own helper in `structures/crystal.py`. The entry point should extend
`_set_positions_carrying_bonds` in `structures/molecule.py`, which eight
operation modules already call, rather than add a parallel path. It already
updates the graph, the records and the embedding together. `crystal.chemistry`
should be assembled from the molecule entities by the `MolecularCrystal`
constructor, so that building a new crystal cannot leave it behind. Moving one
molecule of a crystal in place updates that molecule's entity only, not the
copy in `crystal.chemistry`.

Operations that change which atoms a molecule has do not fit this law. They
either carry the bonds explicitly (hydrogen completion, chemical edit) or drop
the chemistry and say so in `metadata`.

## Migration

Each step is a separate pull request that removes entries from `KNOWN_GAPS`.
The strict `xfail` marks fail as soon as a gap closes, so the table cannot lag.

1. Move embedded coordinates in the shared position setter. Done.
2. Assemble `crystal.chemistry` in the constructor.
3. Extend the setter with `coefficients` and `images`. Use it from
   `transform_cell`, `transform_crystal_fractional` and `reorient_crystal`,
   replacing their separate refresh helpers.

Later, if copies still diverge: keep `n` in one `PeriodicQuotientGraph` per
molecule and derive the other places on demand.

## Compatibility costs

- `ChemicalBond`, `Embedding` and the entity classes keep their fields. A moved
  molecule gets a new entity object, so code comparing entities with `is` would
  see a change.
- `Embedding` means the current coordinates, not the coordinates at annotation
  time. The changelog records this behaviour change.
- Stereochemical descriptors survive rigid motions only. Edits that distort a
  molecule must drop or recompute them rather than move them along.
- `BondRecord.right_image_shift` stays counted from the source sites and keeps
  differing from `ChemicalBond.atom2_image_shift`; unifying them would break the
  record contract.
- Reading back a partly annotated crystal would change a deliberate refusal in
  the ASE metadata reader, and needs a decision on the existing
  `_molcrys_finite_chemistry_v1` payloads.

## Not in the matrix yet

Path generation, `transfer_packing`, ring operations and functions that return
bare molecules or poses are listed in `NOT_YET_COVERED` with the reason.
