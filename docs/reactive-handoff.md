# Reactive paths: declared endpoints and the handoff to external engines

MolCrysKit builds, validates and exports geometric initial paths. It does not
implement a nudged elastic band (NEB) optimizer, does not run a calculator and
does not choose an electronic state. This note describes the three pieces
around `interpolate_reactive_path`:

1. an endpoint builder that applies a *declared reaction* to a periodic frame;
2. a versioned handoff contract on plain ASE images;
3. engine-side examples that consume the contract: a reference NEB driver that
   uses ASE's own NEB, and an input writer for one electronic-structure code.

Two statements hold for everything below. An exported path is an initial
guess, and a lower energy of an initial path is not evidence of a better
minimum-energy path. A barrier exists only for a converged band, and only for
the calculator, charge and multiplicity it was computed with.

## Declared reactions and endpoints

A `DeclaredReaction` is a list of explicit `BondChange` records plus the
electron bookkeeping that belongs to them:

| Field | Meaning |
| --- | --- |
| `bond_changes` | atom pairs that are bonded at one endpoint and not at the other |
| `formal_charge_changes` | `(atom, change)` pairs; they must sum to zero |
| `radical_changes` | `(atom, change)` pairs in the number of unpaired electrons on an atom |
| `placements` | optional `AtomPlacement` rules that generate the product geometry |
| `expected_elements` | optional `(atom, symbol)` checks |

`ReactiveElectronicState` declares the reactant side: the total charge of the
cell, the spin multiplicity `2S + 1` of the surface the path is meant for,
nonzero formal charges by atom index (all other atoms are declared neutral)
and reactant radical sites. One multiplicity applies to the whole path.

Three constructors cover common declarations. They only fill the record
above; there is no separate code path behind them, and none assumes a
particular element, ion or ring.

| Constructor | Bond changes | Bookkeeping | Product geometry |
| --- | --- | --- | --- |
| `DeclaredReaction.atom_transfer(donor, atom, acceptor, transferred_charge=q)` | donor-atom broken, acceptor-atom formed | donor `-q`, acceptor `+q` | atom placed on the acceptor-donor line at a bond length from the acceptor |
| `DeclaredReaction.proton_transfer(donor, hydrogen, acceptor)` | same | `q = +1`; the atom must be H | same |
| `DeclaredReaction.bond_cleavage(i, j, electrons="heterolytic", electron_pair_to=i)` | i-j broken | `i` `-1`, `j` `+1`, no radical site | none: supply a product frame |
| `DeclaredReaction.bond_cleavage(i, j, electrons="homolytic")` | i-j broken | one radical site on each atom | none: supply a product frame |

The default bond length of a placement is the sum of the two covalent radii
in `molcrys_kit.constants`; pass `bond_length_A` to override it. The placement
direction is the minimum image, so the acceptor may sit across a cell face.

```python
from molcrys_kit.operations import (
    DeclaredReaction,
    ReactiveElectronicState,
    ReactivePathConfig,
    build_reactive_endpoints,
    interpolate_reactive_endpoints,
    write_reactive_path_trajectory,
)

endpoints = build_reactive_endpoints(
    frame,  # MolecularCrystal or ase.Atoms with a cell and pbc
    DeclaredReaction.proton_transfer(donor=12, hydrogen=31, acceptor=57),
    electronic_state=ReactiveElectronicState(
        total_charge=0, multiplicity=1, formal_charges={12: +1, 57: -1}
    ),
    source="frame 1200 of run A",  # free-text provenance label
)
result = interpolate_reactive_endpoints(endpoints, config=ReactivePathConfig(n_images=9))
write_reactive_path_trajectory(result, "band.extxyz")
```

Atom indices refer to the flat atom order of the frame: the rows of an ASE
`Atoms` object, or of `frame.to_ase()` for a `MolecularCrystal`. A reaction
without placement rules needs a product geometry from the caller:

```python
endpoints = build_reactive_endpoints(
    frame,
    DeclaredReaction.bond_cleavage(4, 9, electrons="homolytic"),
    electronic_state=ReactiveElectronicState(total_charge=0, multiplicity=1),
    product_frame=opened_frame,
    product_index_by_reactant="identity",  # or a permutation, or shared atom_id arrays
)
```

`build_reactive_endpoints` returns `ReactiveEndpoints`: two `MolecularCrystal`
objects with one cell, one `pbc` and one atom order (the product is stored in
reactant order, so the returned mapping is the identity and the mapping of a
supplied frame is kept in the provenance), the bond changes, and a
`ReactiveBookkeeping` record. The record lists the fragments (connected
components of the perceived bond graph), their charges, formal charges and
radical sites at both endpoints, the electron count, and `unrestricted`, which
is true when either endpoint has a radical site or the multiplicity is not
one. Provenance holds the declaration, the geometry source, the bond scale and
SHA-256 hashes of both geometries; it has no time stamp, so equal inputs give
equal records.

`interpolate_reactive_endpoints` calls `interpolate_reactive_path`. Unless
`rigid_groups` is passed, the pieces left after removing the changing bonds
move as rigid groups when they pass the interpolator's rigid-fit tolerance,
and all other atoms move on straight minimum-image lines. It stores the
bookkeeping under `result.metadata["electronic_state"]` and the provenance
under `result.metadata["endpoint_provenance"]`.

### Refusals

The builder checks the declaration against both geometries and raises a
`ReactiveEndpointError` subclass. `error.state` is a stable name.

| `state` | Class | Raised when |
| --- | --- | --- |
| `unbalanced_charge` | `UnbalancedChargeError` | formal charges do not sum to the total charge, or the reaction changes the total charge |
| `unmatched_formula` | `FormulaMismatchError` | the product frame has another composition |
| `undeclared_topology_change` | `UndeclaredTopologyChangeError` | a bond differs between the endpoints and is not declared |
| `declared_bond_change_not_observed` | `DeclaredBondChangeError` | a declared pair is not in its declared state in a geometry |
| `cell_pbc_mismatch` | `CellMismatchError` | the product frame has another cell or `pbc`, or a cell is singular |
| `missing_atom_mapping` | `MissingAtomMappingError` | a product frame has no complete, element-preserving mapping |
| `inconsistent_charge_multiplicity` | `ChargeMultiplicityError` | the multiplicity cannot belong to the electron count or to the declared radical sites |
| `no_product_geometry` | `UnsupportedReactionError` | no placement rule and no product frame |
| `invalid_declaration` | `ReactiveEndpointError` | indices, elements or counts are not usable |

A triplet path needs two radical sites declared at both endpoints. A homolytic
cleavage of a closed-shell reactant on a singlet path is recorded as an
open-shell singlet (`unrestricted` true). The builder does not decide which of
these states is physically relevant.

### Limits

Bonds are perceived with the covalent-radius rule of the interpolator
(`bond_scale` times the element-class threshold). The endpoints are geometric
constructions and are not relaxed. The unit tests use synthetic periodic
geometries only; fixtures derived from simulated frames are not part of this
repository yet.

## Handoff contract, version 1.0

`reactive_path_to_ase_images(result, charge=..., multiplicity=...)` returns
fresh ASE images. `write_reactive_path_trajectory` writes them to `.extxyz` or
ASE `.traj`; `read_reactive_path_trajectory` and
`reactive_path_from_ase_images` read them back as a `ReactiveHandoff` whose
`result` is the reconstructed `ReactivePathResult`. Charge and multiplicity
may be omitted only when the result already records an electronic state. An
export without a declared state, or with a multiplicity that the electron
count cannot have, raises `ReactiveHandoffError`.

`Atoms.info` keys:

| Key | Type | Content |
| --- | --- | --- |
| `mck_handoff_schema` | str | `molcrys_kit.reactive_handoff` |
| `mck_handoff_version` | str | `MAJOR.MINOR`, currently `1.0` |
| `path_kind` | str | `reactive` |
| `path_image_index` | int | position in the band, from 0 |
| `path_image_count` | int | number of images in the band |
| `path_lambda` | float | interpolation parameter in `[0, 1]`, increasing |
| `path_method` | str | rigid interpolation metric of the generator |
| `charge` | int | declared total charge of the periodic cell, in e |
| `multiplicity` | int | declared spin multiplicity `2S + 1` |
| `mck_handoff_payload` | str | JSON object, percent-encoded, identical on every image |
| `mck_handoff_image` | str | JSON object, percent-encoded: generator diagnostics of this image |

Decode either JSON value with
`json.loads(urllib.parse.unquote(atoms.info[key]))`. The payload holds:

| Payload key | Content |
| --- | --- |
| `schema`, `version`, `image_count`, `charge`, `multiplicity` | repeated identity and state |
| `electronic_state` | the bookkeeping record, or the declared charge, multiplicity and electron count |
| `atom_mapping` | `product_index_by_reactant` and `product_image_shifts` |
| `bond_changes` | one record per declared pair: `atoms`, `reactant_bonded`, `product_bonded`, and distances and thresholds when the generator validated them |
| `bond_scale` | scale of the bond rule used by the generator |
| `path` | the generator metadata (`method`, rigid groups, free atoms, arcs, endpoint error) |
| `provenance` | `generator`, `generator_schema`, `path_sha256`, `endpoints`, `user` |

`Atoms.arrays` keys, one row per atom:

| Key | Content |
| --- | --- |
| `reactant_index` | reactant atom index of the row (the row number) |
| `product_index` | row of the same atom in the product input frame |
| `product_image_shift` | integer lattice shift applied to the product coordinate so the path is continuous |
| `reactant_molecule_index` | molecule partition of the reactant input, as provenance only |
| `atom_id` | caller identity, when the input carried it |

What an external driver may assume:

- every image has the same atom order, the same elements, the same cell and
  the same `pbc`; the path is fixed-cell;
- row `i` is the same atom in every image, and image 0 and the last image are
  the endpoints when their `path_lambda` is 0 and 1;
- coordinates are continuous along the band and are not wrapped per image, so
  displacements between neighbouring images need no minimum-image step;
- `charge` and `multiplicity` are the declared state for every image;
- the payload is authoritative. ASE `.traj` files keep `info` and drop custom
  arrays; the arrays only repeat the mapping for formats that keep them.

Some facts are stored more than once so that a plain ASE consumer finds them
without decoding JSON. The copies and their authority:

| Fact | Authoritative copy | Other copies the reader compares |
| --- | --- | --- |
| total charge, multiplicity | payload `charge`, `multiplicity` | `info['charge']`, `info['multiplicity']` on every image; payload `electronic_state.charge`, `electronic_state.multiplicity` |
| image count | number of images read | payload `image_count`; `info['path_image_count']` on every image |
| image index | position in the sequence | `info['path_image_index']`; `image_index` in `mck_handoff_image` |
| path parameter | `info['path_lambda']` | `lambda` in `mck_handoff_image` |
| atom mapping, image shifts | payload `atom_mapping` | payload `path.product_index_by_reactant`, `path.product_image_shifts`; arrays `reactant_index`, `product_index`, `product_image_shift` when present |
| bond changes, bond scale | payload `bond_changes`, `bond_scale` | payload `path.bond_changes`, `path.bond_scale` |
| schema, version, path kind | payload `schema`, `version` | `info['mck_handoff_schema']`, `info['mck_handoff_version']`, `info['path_kind']` on every image |
| payload itself | image 0 | the payload of every other image |

A disagreement raises `ReactiveHandoffFormatError` and names the affected
field. On export and import, `electronic_state.n_electrons` must equal the
sum of the atomic numbers minus the declared total charge.
`product_image_shifts` must be zero along each non-periodic axis, and
`bond_changes` may declare each unordered atom pair only once.

What it may not assume: that the images are relaxed, that the endpoints are
minima, that the declared state is the ground state, or that bonds outside
the declared list stay intact during an optimization. Check the last point
with `check_reactive_bond_invariant(images)`. It perceives bonds per image and
reports every pair that formed or broke relative to the first image without
being declared, and whether the declared pairs are in their declared states
at the endpoints.

A reader refuses another schema name or major version with
`ReactiveHandoffVersionError`. A higher minor version only adds keys and stays
readable. A missing or undecodable payload, a missing payload key, mixed
payloads, a wrong image order, a non-increasing `path_lambda`, a changed cell,
an incomplete mapping, any duplicated field that disagrees with its
authoritative copy, or an impossible charge and multiplicity raise
`ReactiveHandoffFormatError`. Nothing is repaired.

`write_reactive_path` (extxyz plus a JSON sidecar) is unchanged and is not
part of this contract.

## Reference driver

`examples/reactive_neb_driver.py` is an external driver, not part of the
package. It imports only public MolCrysKit names and ASE:

```
python examples/reactive_neb_driver.py band.extxyz --calculator lj --workdir neb_run
python examples/reactive_neb_driver.py --synthetic-example --workdir neb_demo
```

`run_neb(source, calculator=..., workdir=..., settings=NEBSettings(...))`
reads contract images, attaches one calculator per image, and runs
`ase.mep.NEB` (climbing image by default) with an ASE optimizer at fixed cell.
The calculator is a registered name or a factory `factory(state, **parameters)`.

**Electronic state.** `state` is one `DeclaredElectronicState`: `charge`,
`multiplicity`, `unrestricted`, `n_electrons`, formal charges and radical
sites of the reactant and of the product, and `record`, the unmodified
`electronic_state` object of the payload. The driver also sets initial charges
and initial magnetic moments on the images where the declaration determines
them. An endpoint image gets the formal charges of its side; an interior image
gets them only on atoms where both sides agree, and the atoms that change are
listed in the report. Moments are set to one per radical site only when the
radical count equals `multiplicity - 1` at both endpoints. Any other coupling,
such as an open-shell singlet, is not fixed by the declaration; nothing is
set, and the report says so. `emt` and `lj` are registered for tests and
cannot represent an electronic state. A handoff that is charged, has a
multiplicity other than one or is marked unrestricted is refused with
`unsupported_electronic_state` unless the calculator declares support:
`register_calculator(name, factory, supports_electronic_state=True)`, or a
`supports_electronic_state = True` attribute on a factory passed directly.

**Endpoints.** The ASE and CP2K examples share
`check_reactive_neb_band(handoff)`. It requires at least three images with
`path_lambda` 0 and 1 at the ends. Both examples refuse bands with incorrect
declared endpoint bonds. The ASE driver also checks for undeclared bond
changes. Generic handoff export and import support interior-only paths.
The ASE driver reports forward and reverse barriers relative to single-point
energies of the supplied endpoint geometries.

**Constraints.** `FixAtoms` constraints already on the images are kept and
combined with `NEBSettings.fixed_atoms`. The report lists the combined set and
the part carried by the images, and the stored band keeps the constraints the
images came with. Images that carry different constraints, another constraint
type, or constraints that leave no atom free end as `constraint_conflict`.

Each run writes three files to `workdir`:

- `neb_log.json`: settings, the report, the initial run identity
  (`binding`), a SHA-256 digest of the saved band, and per-step energies and
  forces. The record is deterministic.
- `neb_band.extxyz`: the current band as contract images.
- `neb_report.txt`: the convergence report.

**Restart.** `restart=True` requires both `neb_log.json` and
`neb_band.extxyz` from the same run. It checks the saved band against the
log's digest before continuing from that band and appending to the step log.
The identity covers the initial geometry and lambdas, unordered bond
changes, bond scale, product mapping and image shifts, declared electronic
state, calculator and parameters, and fixed atoms from the images and
settings. Calculator identity uses the registered name or declared factory
name, its module and qualified name, and the supplied parameters. Changes
inside a factory with the same identity are outside that comparison.
Missing, incomplete, older or mismatched checkpoints produce
`restart_mismatch` and leave the existing files untouched.

`NEBReport.status` is one of:

| Status | Meaning | `raise_for_status()` |
| --- | --- | --- |
| `converged` | band force within `fmax`; forward and reverse barriers are reported | no error |
| `unconverged` | the step budget ran out; no barrier is reported | `NEBUnconvergedError` |
| `broken_constraint` | an undeclared bond formed or broke in the input or the optimized band, the cell changed, or a fixed atom moved | `NEBConstraintError` |
| `calculator_error` | the calculator raised | `NEBCalculatorError` |
| `missing_endpoints` | the band lacks an interior image or a `path_lambda` 0 or 1 endpoint | `NEBMissingEndpointsError` |
| `unsupported_electronic_state` | charged or open-shell handoff and a calculator without declared support; not run | `NEBElectronicStateError` |
| `restart_mismatch` | missing, incomplete or mismatched restart checkpoint | `NEBRestartMismatchError` |
| `constraint_conflict` | image constraints differ between images, are not `FixAtoms`, or leave no atom free | `NEBConstraintConflictError` |

## Input decks for other engines

`molcrys_kit.io.write_neb_input(images, directory, engine=...)` validates the
images against the contract and calls a writer:

```
writer(handoff, directory, **options) -> list[pathlib.Path]
```

`handoff` is the `ReactiveHandoff`. A writer writes text files only, keeps the
coordinates as they are, and writes the declared charge and multiplicity
explicitly. `register_neb_input_writer(name, writer)` adds one;
`available_neb_input_writers()` lists them. Adding a code does not change the
contract.

The package itself contains no writer for a particular code and no engine
keywords: `available_neb_input_writers()` is empty until a writer is
registered. A writer is a few dozen lines:

```python
from molcrys_kit.io import register_neb_input_writer, write_neb_input

def write_my_code(handoff, directory, *, title="band"):
    deck = directory / f"{title}.in"
    lines = [f"charge {handoff.charge}", f"multiplicity {handoff.multiplicity}"]
    lines += [" ".join(f"{value:.10f}" for value in row) for row in handoff.images[0].cell]
    deck.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [deck]

register_neb_input_writer("my-code", write_my_code)
write_neb_input(images, "run", engine="my-code", title="band")
```

`examples/neb_input_cp2k.py` is a complete worked example for one code. It
lives outside the package, registers itself through `register_cp2k_writer()`,
writes a small `BAND` deck with the cell, `CHARGE`, `MULTIPLICITY` and one
`&REPLICA` per image, and includes a parser for inspection. The writer
requires full periodicity, rejects ASE image constraints and site-specific
electronic states, and requires any `unrestricted` option to agree with the
declared spin treatment. Its numerical settings are starting values. The
example has been tested by reading the generated deck back in Python.
