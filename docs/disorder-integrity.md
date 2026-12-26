# Disorder export and ordered-structure integrity

A CIF atom-site disorder group is scoped to its assembly. CCDC group
identifiers can be zero, absent, or reused, and an alternative site label may
appear with a trailing question mark. The repository and skill exporters assign
positive group identifiers within each assembly and preserve exact labels
before considering an alias. Conflicting exact labels or incomplete disorder
hierarchies are rejected; ungrouped partially occupied atoms are reported for
review because they can be vacancies rather than errors.

## Independent assemblies

The legacy disorder solver uses geometric heuristics that also accommodate CIFs
where assembly labels name alternative fragments. Equivalent numeric group
labels from different multi-group assemblies can therefore change a result in
legacy mode. If the source establishes that such assemblies are independent,
set `independent_assemblies=True` or pass `--independent-assemblies`. In
this mode, different multi-group assemblies are not made mutually exclusive
merely because their local group numbers differ; geometric overlaps remain
checked. This does not claim that single-group or ambiguous assemblies are
independent. Legacy mode warns when multiple multi-group assemblies are present,
but absence of that warning is not proof of correctness.

The flag is accepted by `mck operate disorder`, `mck operate disorder-supercell`,
and by `read_mol_crystal(..., resolve_disorder=True, independent_assemblies=True)`.
CLI loads that only set `--resolve-disorder` (`io info`, `io molecules`,
`io extract-molecule`, `io convert`, `operate nanocluster`, `operate void`,
`operate supercell`) accept the same flag and forward it. The default remains
false. Exporter group numbers stay local to each assembly (numbered from 1
within that assembly) and are not remapped onto one global sequence.

To see which independent choices the solver inferred for an input, and which
alternatives each choice has, build the experimental
[disorder decision model](disorder-decisions.md).

## Random replicas and seeds

Every `method="random"` replica is a draw, including the first: one
alternative per disorder decision, with probability proportional to its
summed occupancy. The `optimal` ordering has no special position and appears
only if drawn.

- Replicas of one call are **distinct**, but not a uniform sample of
  configurations. Fewer than `generate_count` are returned, with a warning,
  when no more are found.
- Each draw is first repaired, among equally occupied alternatives, to the
  element, molecule and neighbour counts the occupancies fix.
- Candidates are ranked by the departures the replica check below finds, then
  by a mismatch with a parseable declared formula, then by a contact below
  0.65 Å or fewer NH4 molecules than `optimal`. Only the best rank found is
  returned; a candidate that departs from the CIF's counts never ranks with one
  that agrees. Departures the CIF itself causes count only beyond those of
  `optimal`. `strict_formula=True` raises on a formula mismatch. If drawing
  finds too few, the highest-weight combinations and `optimal` are tried in a
  weighted random order, so a state among very many can be missed.
- `enumerate` ranks candidates the same way, returns each structure once and
  all with the element totals of the first. It drops other totals rather than
  repeating a replica, and warns when fewer than `generate_count` remain.
- Each replica's `disorder_provenance` records `random_seed`, `replica_index`,
  `requested_count` and `molcrys_kit_version`. With `random_seed=None` a new
  32-bit seed is drawn from system entropy and recorded. The same input,
  options, seed and version return the same list, and a smaller
  `generate_count` returns its first items.
- `kept_indices` identifies a structure exactly. A seed only reproduces a
  draw with the same molcrys_kit version.

## Proton-disordered hydrogen-bond networks (ice rules)

Ice, clathrate hydrates and water or hydroxyl networks are often refined with a
half-occupied H near both ends of every O-H...O contact and no disorder groups.
An ordered model must put at most one H on each hydrogen bond and leave every
donor with its own number of H, the rounded sum of the occupancies of its H
sites. `generate_ordered_replicas_from_disordered_sites` detects such networks
from element, occupancy and periodic geometry and orders them with an exact
search (`molcrys_kit/analysis/disorder/ice_rules.py`; thresholds in
`ICE_RULE_CONFIG`). No flag is needed, and `read_mol_crystal(...,
resolve_disorder=True)` and `mck operate disorder` use the same path.

A network is treated when two partial H sites on
different fully occupied O, N or F donors 2.3-3.2 Å apart, are less than 1.5 Å
from each other, and every donor of the connected network has a whole number
of H (within 0.12). Chosen H are written with occupancy 1.

- `optimal` returns one deterministic ordering; `random` returns distinct
  seeded orderings (not a uniform sample of configurations); `enumerate`
  lists them, all of them for `generate_count=0` up to 4096. Fewer replicas
  than requested are returned when no more orderings exist.
- The cell dipole moment is **not** required to vanish and orderings are not
  ranked by it, nor by any energy. Screen polar orderings separately if the
  application needs a non-polar cell. Parent symmetry is not imposed, and
  `coupled` does not apply to the network.
- `IceRuleError` (a `ValueError`) is raised when no ordering satisfies the
  rules, or when the search budget ends first; the message says which.
- Other disorder in the same crystal (PART groups, guests) goes to the general
  solver. The two are chosen independently: an `UnresolvedDisorderWarning` is
  issued when another disordered site lies within 1.5 Å of the network.
- PART numbers on the H do not matter: all, some or none of the H may carry
  one, in any scheme. Which positions exclude each other is read from the
  geometry. Two H also share a bond when both point along a donor-donor line
  of at most 3.2 Å, however far apart they are.
- A fully occupied H holds its bond, so a partial H of the other end goes
  elsewhere. Atoms that only accept (a halide) need no H of their own.
- The network goes to the general solver, and an `UnresolvedDisorderWarning`
  gives the reason, where a donor has a fractional number of H, where its H
  shares a PART with partly occupied non-H atoms of the same molecule, or
  where full H already hold the bonds that partial ones need. That solver does
  not enforce H counts. Donors that are themselves partly occupied are not
  part of a network either.
- Every replica is checked for hydrogen bonds with two H (`shared_hbond` in
  `geometry_findings`), whichever way it was made.
- The experimental decision model (`build_disorder_model`) does not apply ice
  rules.

## Whole molecules on symmetry elements

A small molecule or ion on a site of high symmetry is refined as a few atoms of
low occupancy, each with up to 48 images. One orientation then holds
`occupancy x images` of every listed atom, and which images belong together is
not written down. `molcrys_kit/analysis/disorder/whole_orientations.py` lists
the complete orientations of such a place and chooses one for each:

1. a place is a point about which every listed atom adds up to a whole number;
2. one orientation is built from images of the listed fragment, moved as a
   whole; where several images are needed, those that keep the listed bond
   lengths and repel each other least are taken;
3. the site symmetry gives the other orientations; alternatives written as
   PARTs that together fill the place are listed too;
4. one orientation per place is taken so that neighbours, and the ordered part
   of the structure, do not collide.

It is used first where the places hold all the disorder and an orientation
needs several images of one atom. Otherwise it is tried only when the checks
find a fault in the usual result, and kept only if they find less in it and the
element totals are no further off. `random` starts from a draw by occupancy and
turns only molecules that collide, so it is not a uniform sample; `enumerate`
returns different arrangements, not all of them. `coupled` has no effect on
these places, nor is `symmetry_consistent` supported for them.

Not covered: molecules bonded to partly occupied atoms outside the place
(frameworks), places whose occupancies give no whole number, cells of more than
6000 sites. Those are resolved as described below.

## Whole alternatives and counts

The resolver takes from `group_disorder` which partial sites are one
alternative of a place, and chooses such an alternative as a whole, so that an
anion or a CF3 group is not assembled from two orientations. It does this only
where the alternatives are complete: they hold non-H atoms, belong to a
molecule, their mean occupancies add up to one within 0.1, and, for untagged
sites, each can exist as written. Elsewhere the exclusion graph decides as
before.

The result is then held to two relations of the refinement itself. An ordered
centre has as many neighbours as their occupancies add up to, and a cell holds
the occupancy sum of each element. Among alternatives of equal occupancy the
resolver takes those that meet them (symmetry copies of a half NO, half CN
ligand pair come out one each), and it completes partly occupied H shells.

Every replica is checked against the input. The warning class says whose fault
a difference is; all are subclasses of `UnresolvedDisorderWarning` and are
raised at most once per call.

| Warning | Meaning |
| --- | --- |
| `ReplicaCompositionWarning` | The split may be wrong: a replica keeps a different number of neighbours, of atoms per element or a molecule that the moiety does not list, although the CIF allows the right one. |
| `ReplicaGeometryWarning` (a subclass of the above) | The split may be wrong: atoms are all there but joined or placed unlike anything the CIF states. |
| `ReplicaInputWarning` | The CIF contradicts itself or is incomplete (formula against occupancies, a partner site that is missing); the replica follows the occupancies, but the split cannot be verified against such a file and may also be wrong. Filtering `ReplicaCompositionWarning` does not catch it. |

The findings are stored in `disorder_provenance.composition_findings` and
`geometry_findings`, `mck operate disorder` prints them on stderr and
`--report` writes them. `cause` is `resolver` for the first two classes, and
`incomplete_input` or `input_disagreement` for the third. The formula times Z
outranks the occupancy sums. `strict_formula=True` still raises.

Composition is compared as follows: neighbour counts of ordered centres,
element totals (a total that is not a whole number is reported when the replica is off by more than
one atom and a tenth of it),
molecules against the moiety, and, where the replica holds exactly the H of the
formula, molecules whose H differ by two or more. Geometry is compared with the
listed coordinates (distances within one orientation), with the CIF's
`_geom_bond` table (two atoms bonded in the replica that the table never joins;
a table that names atoms the file lacks is ignored), and with the occupancies
(a bond between very different occupancies where a matching alternative was
left out). Whatever the CIF says, a replica is also reported when two atoms are
closer than any bond or two terminal ligands of one atom are at an impossible
angle involving a partial site.

The final contact check also covers fully occupied atoms and combined ice
and guest selections. It examines periodic images on the actual periodic
axes, including skew cells. Contacts below 0.65 Å or heavy-atom contacts
below 70% of the sum of the two covalent radii trigger
`ReplicaGeometryWarning`. The overlap finding includes the closest pair's
labels, distance in Å, image shift on the second atom and short contact count.
An ordered input without alternatives keeps its sites even if they clash.
A missing fully occupied site without a PART is reported even if a nearby
site was retained. These final diagnostics do not rerank the candidates.

`random` and `enumerate` use the candidate checks described in
[random replicas and seeds](#random-replicas-and-seeds).

Partly occupied H that exclude nothing (half an NH on each of four ions) are
dropped down to the cell's occupancy sum, taken from the molecules furthest
above their own sum, where the formula does not contradict the occupancies.

Without a usable moiety the check compares element totals with
`_chemical_formula_sum` times Z. A moiety may write several ions as one unit:
a molecule it does not list is reported only if it cannot be one of the parts
of a listed unit that the input's alternatives never join.

**No warning does not mean the result is right.** The check can only compare
with what the CIF states. It cannot see a wrong choice that keeps the counts
and uses only listed distances and bonds (for example swapped disorder group
labels, or two isomers of the same formulas), it judges no geometry that the CIF
itself lists, and it says nothing about protonation or charge. Inspect replicas
before relying on them.

## Whole-cell integer program

The resolver builds a structure step by step and then repairs it. Where that
structure has a resolver fault, or a row left empty or doubled at a position that
elements trade, all partly occupied sites are also chosen at once (`whole_cell.py`) from the conflict graph and the bonds the
CIF lists. A bond the CIF
lists is never broken, so a listed molecule is taken whole or left out, even where
that misses a row or an element total; a solution that breaks more listed bonds,
or leaves more pieces of molecules, than the structure it would replace is not
used.  In order of weight:

1. every asymmetric-unit row keeps the floor or ceiling of
   `occupancy x images`;
2. each element adds up to what the formula leaves for it, or, where the
   formula and the occupancies differ by an atom or more, to the nearest
   integer of the occupancy sum;
3. among the roundings left, the one closest to the occupancies is taken.

A partly occupied row that excludes nothing is kept whole. Only where faults
remain is it also chosen by its occupancy, and that solution is used if it has
fewer of them. Where a structure has a fault and the conflicts alone allow no
selection that fills every row, a finding names the row and the shortfall.
`random` drops a replica it cannot replace rather than list it beside better
ones, so it may return fewer than asked.

The solution goes through the same cleanup and checks. It is used only if it
has strictly fewer resolver faults, or as few with every traded row right and the
same composition, and no more distorted geometry, contacts or formula
mismatches.

This does not guarantee item 1 for every row. Elsewhere the images of a row are
one choice of orientation, which the conflict graph, an assembly or a decision
may take for all of them, so one alternative can hold every image and the other
none.

`random` draws the rounding of each row in proportion to its fraction. The
element total is fixed first, so where it differs from the occupancy sum the
expected row counts are not the occupancies: Na 0.21 and 0.36 on four images
each give two Na per cell, not 2.28.

SciPy 1.10 or newer is needed (`scipy.optimize.milp`; the `desktop` extra asks for
it). Without it this step is skipped and the replicas are those of the
step-by-step path, which keeps element totals but not necessarily the count of
each row. Where the program would have been used, an `UnresolvedDisorderWarning`
says so and the provenance notes record it.

The program has no time limit, so a result does not depend on the speed of the
machine. Its limits count sites, constraints and branch-and-bound nodes. When one
is reached the step-by-step structure stands and the provenance notes say why.

## Validate output

To see which alternatives of a CIF exclude each other, and why, run
`python scripts/visualize_disorder_graphs.py structure.cif -o places.png`
(needs matplotlib; `--help` lists the options).

`--strict-formula` (or `strict_formula=True`) requires a parseable and
verified `_chemical_formula_moiety` and `_cell_formula_units_Z`; it fails
when generated candidates do not match. The default emits a warning and keeps
legacy best-effort behavior. The same default applies when
`read_mol_crystal` or a `--resolve-disorder` load omits `strict_formula`.
`disorder-supercell` forwards the flag into the replica resolver before
cells are assembled. A declared formula can itself be incomplete,
incorrect, or describe a framework, so strict mode must be used only with a
verified reference. Chemical formula alone does not establish molecular graph,
protonation, charge, or force-field suitability. Validate these independently.

The formula check reads the same metadata on every install profile. Both the
pymatgen reader and the core-install reader
(`molcrys_kit.compat.cifparse`, installed by `pip install molcrys-kit` without
the `desktop` extra) take
`_chemical_formula_moiety` and `_cell_formula_units_Z` from the first parsed
data block, so seeded `random` and `enumerate` candidates are identical on
phone and desktop. Without that metadata the filter is skipped, which is why
a stripped-down reader once returned fewer candidates. Rules shared by both
readers:

- CIF data names are case-insensitive: `_Cell_Formula_Units_z` is the same
  tag as `_cell_formula_units_Z`. An exact spelling wins over a differently
  cased duplicate.
- Quoted and semicolon (multi-line) values are accepted. Whitespace runs,
  including line breaks, in the formula moiety are normalized to single
  spaces when the moiety is extracted. The lightweight parser itself keeps
  other semicolon text fields (names, descriptions, provenance) verbatim,
  including line breaks, blank lines and indentation.
- A missing moiety, `?` or `.` means "no moiety" (`formula_moiety is None`),
  not the literal text `?`.
- Z must be a positive integer, optionally written as `4.0` or with a
  standard uncertainty such as `4(1)`. Missing, `?`/`.`, non-numeric, zero,
  negative and non-integral values (for example the refinement artefact
  `0.99984`) give `z_value is None` and skip the filter; they are never
  truncated to a count. `strict_formula=True` then fails because the
  declaration is not usable.

Random sampling can return the same candidate more than once. That is part of
the contract and is preserved; use `enumerate` for distinct alternatives.

Regression cases in `tests/data/cif/synthetic_*assemblies.cif` and
`synthetic_water_orientation.cif` are synthetic. They check independent
assemblies, all four choices in a two-by-two synthetic model, equivalent
group-number mappings, molecular formula counts,
strict-mode failure, label aliases, and compatibility with legacy fixtures.
No database coordinates or private experimental metadata are needed.

## Symmetry operation loops

`read_cif_symmetry` and `scan_cif_disorder` keep an explicit
`_space_group_symop_operation_xyz` or `_symmetry_equiv_pos_as_xyz` loop when
that loop contains more than the identity. The Hermann–Mauguin name and the
IT number are labels on the loop. They supply operations only when a non-P1
CIF has no operation beyond identity, which emits
`SymmetryAutoExpandedWarning`. A longer loop is not rewritten when it is
unclosed, when its translations were edited by hand, or when it is not the
named space group. The operation list is the symmetry.

Disorder resolution expands those operations before it chooses alternatives.
A wrong loop therefore moves special-position molecules. The usual cage on a
threefold axis is the case to check: the asymmetric unit needs the axial
atoms once, at occupancy 1, and one bridge per orientation. The threefold
operation builds the other bridges. If the written operations do not fix that
axial site, each nitrogen is copied as a general position, the bridges do not
close, and the ordered replica is a P1 packing of overlapping fragments.
`write_cif` writes a resolved replica as P1 by default
(`representation="p1"`). That P1 cell is the expanded ordered model.

Build or repair the loop before resolving disorder:

- Copy the parent refinement's operation list unchanged, or omit the loop
  and keep `_space_group_IT_number` so identity-only input expands from the
  declared group.
- A site whose parent `_atom_site_site_symmetry_order` is 3 must be invariant
  under two non-identity operations of the loop. Stabilizer order 1 means
  the loop does not contain that axis.
- Atoms shared by every orientation stay at occupancy 1 and outside the
  disorder assembly. Atoms that differ between orientations are the partial
  sites, and the occupancies inside one assembly sum to 1. Do not also list
  the symmetry copies of those bridges in the asymmetric unit.
- After disorder resolution, site arrays are copied from the source CIF
  indices that survive in the independent set, once molecule boundaries are
  fixed. Bonding therefore still runs on default full occupancies.
- **A kept site is written with occupancy 1 where the file shows that its place
  is always filled.** That is so if
  - it and the alternatives left out, all excluding each other, add up to one
    (within 0.08), whatever kind of conflict excludes them;
  - a left-out neighbour has exactly the rest of its occupancy (`x` and `1 - x`);
  - its symmetry images were chosen from, as many as `occupancy x images` says,
    or likewise the sites of one element in solvents and ions without an
    alternative;
  - it won over another PART, another special-position orientation or its own
    symmetry image; or
  - it is bonded to such a site and refined with it (same PART and occupancy).
- **Otherwise it keeps its refined occupancy**, because the file does not say
  whether one given cell has it: a solvent of occupancy 0.75 with nothing listed
  for the other quarter of the cells. `disorder_provenance.partial_sites` (and
  `partial_sites` with `--report`) lists label, element, occupancy, positions and
  reason; the CLI prints them. Decide yourself whether to delete such a group or
  set it to 1.
- Void carving and nanocluster sidecars set ``input_disorder.all_atom_ordered``
  when the crystal has solver ``disorder_provenance`` (incompatible alternative
  sites were removed). Retained ``disorder_group`` / ``assembly`` labels and
  partial site occupancies are source metadata on the replica, not unresolved
  disorder. Stats also expose ``retained_disorder_group_label_count`` and
  ``nonunit_occupancy_count`` for review.
- `strict_formula=True` rejects candidates that do not match
  `_chemical_formula_moiety` times `_cell_formula_units_Z`. The default warns
  and still returns a best-effort crystal. Write the moiety as discrete
  residues, not as a copy of `_chemical_formula_sum`. The check compares
  element totals and, when every residue count is integral, per-molecule
  formulas. A connected framework is one molecule, so a residue list can
  still fail that second stage when the residues share a bonding graph.
  Inspect element totals and molecule formulas separately.
- Independent disorders that reuse local group numbers (an anion assembly
  and a molecular rotamer, both numbered 1 and 2) need
  `independent_assemblies=True`. Legacy mode can tie those assemblies
  together by group number and warns when several multi-group assemblies
  are present. `coupled=True` locks symmetry copies that share a disorder
  group number. That lock still reaches a distinct assembly when at least one
  of the two labels is not a multi-group assembly; `independent_assemblies=True`
  is what separates those assemblies. It does not force approximate
  parent-symmetry images into one component choice. `coupled=False` lets each
  symmetry copy choose separately.

## Parent-symmetry audit

Every ordered replica carries `disorder_provenance` with kept and dropped
source indices. By default the resolver also attaches a parent-symmetry
audit (`symmetry_audit=True`):

- for each parent operation: mapping residual, unmapped atom count, and which
  disorder component each kept component maps onto. The residual is the exact
  closest lattice image inside the audit tolerance. The integer box is fixed
  by the cell metric's least eigenvalue, not by a 27-image window. An
  orthogonal metric uses fractional rounding. A missing parent symmetry, a
  degenerate metric, or a proven box that exceeds
  `PARENT_SYMMETRY_EXACT_PAIR_BUDGET`, leaves `respects_parent_group` null and
  records that closure was not assessed. That null is not a report that the
  replica breaks the parent group. `symmetry_consistent` and `symmetry_audit`
  share one audit per candidate when both are requested.
- for each disordered asymmetric-unit parent: declared versus kept occupancy
  bookkeeping
- `respects_parent_group` is true only when every parent operation closes and
  occupancy bookkeeping succeeds

`mck operate disorder ... --report audit.json` writes that provenance as JSON.
`--symmetry-consistent` keeps only generated candidates whose completed
audit closes. An unassessed cell is not kept. If the beam is then empty, the
error says whether every candidate was unassessed, every candidate was
assessed and does not close, or the beam mixed those two. An unassessed
metric is never described as a proved failure. A positive `--count` on
`enumerate` limits that beam before the filter; count `0` enumerates
exhaustively first. The filter does not claim that no parent-closed packing
exists outside the beam.
`method=optimal` may still return a subgroup packing; the audit and provenance
notes make that explicit. `--no-symmetry-audit` skips the audit object.
`--report` still runs the audit, because the JSON is the audit. The
`method=optimal` note is attached either way.

## Residual occupancy and lossy export

An MWIS of non-conflicting sites is not a fully occupied ordered structure.
`mck operate disorder` and `mck operate disorder-supercell` report remaining
partial-occupancy sites. Replica warnings, JSON `replica_index` values, and
`_replica{idx}` filenames use the same 0-based index.

The shared `write_structure` export path consults `describe_structure_export`.
If the structure still has partial occupancy and the format cannot express it
(POSCAR, plain XYZ), the write is refused unless `--allow-lossy-occupancy` is
set. CIF and ExtXYZ preserve occupancy. A permitted lossy write still warns
when occupancy is dropped.


## Progress and reproducible timing

CIF reads, site grouping and disorder resolution report the current stage
and elapsed time through the `molcrys_kit.progress` logger at INFO level,
at most once per ten seconds. Nested stages share a timer. In Python,
configure an INFO handler before calling the API. The CLI uses stderr and
`mck --quiet` suppresses progress while retaining warnings.

Run the same benchmark script from the changed checkout against each
worktree with one desktop environment. For example, with the worktrees in
sibling directories and a separately downloaded public CIF,

```sh
for tree in ../old ../base .; do
  PYTHONPATH="$tree" python benchmarks/disorder_scaling.py --repeats 3 \
    --synthetic --audit optimal --audit random 7707559.cif \
    tests/data/cif/cod_1538173_ice_ih.cif tests/data/cif/cod_4314166_disorder.cif
done
```

The script sets numerical thread counts to one, times the Click entry points
in process and emits JSON lines with individual seconds, medians and output
digests. Pass `--cold` to launch the installed `mck` for every sample,
including startup and using text inventory. The optional Python audits repeat selections with seed 42 and report
retained atoms, missing full sites, per-molecule formulas, periodic contacts
below 0.65 Å and warning counts. Compare matching environments and inputs.
The synthetic Fm-3m controls deliberately vary density at fixed fractional
coordinates. Their timings and reproducibility are useful even when the
input has no chemically meaningful unique solution. Normal tests check
work counts, clique prefixes and score equivalence instead of wall time.
