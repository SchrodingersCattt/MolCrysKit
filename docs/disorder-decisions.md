# Disorder decision model (experimental)

`generate_ordered_replicas_from_disordered_sites` returns finished replicas.
The decision model in `molcrys_kit.analysis.disorder` names the local choices
behind those replicas, records which choice each replica made, and lets a
caller restrict the choices before any replica is built.

This is the first part of the design discussed in issue #157. It is
experimental: class names, identifier format, and the serialised layout
(`molcrys.disorder_decision_model.v1`) may change. `optimal`, `random`, and
`enumerate` behave as before, with or without `coupled`.

```python
from molcrys_kit.analysis.disorder import (
    AllowedAlternatives,
    HomogeneousOrbit,
    build_disorder_model,
)

model = build_disorder_model("input.cif")
print(model.describe())

orbit = model.orbits[0]
result = model.enumerate(
    constraints=[
        HomogeneousOrbit(orbit.id),
        AllowedAlternatives(orbit=orbit.id, alternatives=orbit.alternative_keys[1:]),
    ],
    limit=100,
)
for replica, record in zip(result, result.records):
    provenance = replica.disorder_provenance
    print(provenance.requested_assignment, provenance.constraint_status)
    if not record.realizes_request:
        print(provenance.realized_assignment, record.removed_site_indices)
print(result.truncated, [item.reason for item in result.rejected])
```

## Records

All records describe crystallographic input only: source sites, disorder groups
and assemblies, occupancies, element counts, and symmetry operations. Nothing
is inferred about bonding or chemistry, so conformer disorder, solvent or ion
substitution, and coordination disorder are described the same way.

| Record | Meaning |
| --- | --- |
| `DisorderDecision` | One independent local choice. Exactly one alternative is selected. |
| `DisorderAlternative` | One site selection of a decision: site labels, source indices, per-site occupancies and symmetry-operation indices, disorder groups, assemblies, occupancy weight, element counts, and whether the solver reference picks it. |
| `DisorderOrbit` | The decisions built from the same asymmetric-unit sites, one per symmetry copy, when that can be established; otherwise one decision and the reason. |
| `DisorderModel` | Decisions, orbits, the sites every replica keeps (`fixed_site_indices`), the sites no alternative keeps (`excluded_site_indices`), the solver reference assignment, and notes. |

A model is read from one `DisorderSolver` run. Its decisions are the connected
components the solver enumerates over, and its alternatives are the lists that
`method="enumerate"` multiplies out. A component with one alternative is not a
decision; its sites are fixed. `coupled` and `independent_assemblies` have the
meaning they have in the replica generator, and the model describes the
decisions of that configuration. With `coupled=True` the symmetry copies of one
labelled assembly are one decision.

`occupancy_weight` is the solver's ranking score: the sum of the site
occupancies of an alternative. The weight of an assignment is the product of
those scores. Neither is a Boltzmann factor or a statistical probability, and
the order of replicas is an order of that score only.

Each decision also carries three flags reported by the solver's search for
alternatives, not inferred from the length of the list:

- `alternatives_complete`: the search finished and nothing was dropped.
- `alternatives_truncation`: why it is incomplete. `scan_stopped` means the scan
  limit was reached, `collection_overflow` means more candidates were found than
  the solver collects, and `cut` means the list was cut to the per-component
  limit of 32.
- `reference_inserted`: the solver added its reference selection because the
  search had not returned it.

`model.describe()` returns a text summary. `model.to_dict()` returns a
JSON-serialisable description that carries the schema tag.

## Identifiers

Identifiers are built from source-site labels and symmetry-operation indices.
Group numbers and iteration order of the solver graph do not appear in them.

| Identifier | Form | Example |
| --- | --- | --- |
| Orbit | `orbit:` + the labels of every site in the decision | `orbit:N1A+N1B+N2A+N2B` |
| Decision | orbit labels + `@op` + the symmetry-operation indices of its sites | `decision:N1A+N1B+N2A+N2B@op1` |
| Alternative | decision id + `/` + the labels the alternative keeps | `decision:N1A+N1B+N2A+N2B@op1/N1B+N2B` |
| Alternative key | the labels the alternative keeps | `N1B+N2B` |

A decision whose sites come from several operations is its own orbit, and both
ids end in all of its operation indices, for example `orbit:N1A*2+N1B*2@op0.1`.

A label that occurs n times is written `label*n`. A label list longer than 48
characters is cut to its first two labels and closed with a digest of the full
list. Names that would collide receive a digest suffix.

Rules:

- Identifiers are the same on every build of the same input.
- `model.id_basis` states what they are built from, and `describe()` and
  `to_dict()` repeat it. With `site_label_and_symmetry_operation` they do not
  change when the atom-site loop of the CIF is reordered. This basis requires
  that every expanded site has a recorded symmetry-operation index that names
  an operation of the input, and that each label and operation pair occurs
  once, which means unique atom-site labels.
- With `site_label_and_source_index` (no usable symmetry provenance, or
  repeated labels) the identifiers contain a digest of source-site indices.
  They hold for one row order only.
- They change when a site label changes, when the symmetry-operation list is
  reordered, or when the solver groups sites into different components. A
  change of the scoring or inference backend (issue #98) can therefore change
  which decisions exist. The identifier format does not depend on the backend.
- `source_indices` index the symmetry-expanded site list of one build. They
  change with the row order of the input and are not an identity.

## Orbits and equivalent alternatives

Orbit membership is declared only for simple replication: every site of a
decision was generated by one symmetry operation. Two such decisions are in one
orbit when they are built from the same asymmetric-unit sites and divide those
sites into alternatives the same way. Their alternatives are equivalent when
they keep the same asymmetric-unit sites. That label set is the alternative
`key`. The test reads the symmetry-operation index that `scan_cif_disorder`
records for each expanded site. No geometry is compared.

Three cases are refused instead of guessed. Each such decision is its own
orbit with `equivalence == "unavailable"`, and `equivalence_note` and the model
notes give the reason:

- The sites of a decision come from several symmetry operations. This happens
  for a fragment that straddles a special position and for every labelled
  assembly under `coupled=True`. Equal label sets do not show which operation
  would map one such decision, or its alternatives, onto another.
- Two alternatives of one decision keep the same labels.
- Symmetry provenance is missing, or the recorded operation indices do not
  match the symmetry operations of the input (for example a crystal without
  per-site operation arrays, or a P1 export with custom indices).
  `symmetry_provenance` is then `"unavailable"`.

In these cases `HomogeneousOrbit` and `CoupleDecisions` raise
`OrbitEquivalenceError`. Selecting alternatives of one decision by id, key, or
predicate still works.

A strict test would find a symmetry operation g with g(D_i) = D_j and
g(A_i,k) = A_j,k for every alternative k, where D is a decision's site set and
A an alternative's. That is future work and would reuse the parent-symmetry
audit. Until then the label test is kept only where one operation generates
each decision.

## Requested and realized assignments

Solver post-processing can add or remove sites after an assignment is selected,
so a replica does not always realize what was requested. Each replica returned
by `DisorderModel.enumerate` therefore carries, on `disorder_provenance`:

- `requested_assignment`: decision id to alternative id, as enumeration
  selected it.
- `realized_assignment`: read back from the kept sites. A decision maps to the
  alternative whose sites are exactly the kept sites of that decision, or to
  `None` when no alternative matches.
- `constraint_status`: the caller's constraints judged on the realized
  assignment. `"satisfied"` means every constraint was checked and holds, which
  is also the value when there are no constraints. `"violated"` means at least
  one fails, and `violated_constraints` lists those. `"not_assessed"` means none
  is known to fail and at least one concerns a decision with no realized
  alternative.

A replica changed by post-processing is still returned. The status reports the
outcome and does not turn a site repair into a refusal. The other provenance
fields are unchanged. `DisorderProvenance.to_dict()` includes these keys when
they are set, so they follow the replica into `to_ase().info` and into a
replica supercell.

`result.records[i]` describes `result[i]` with the same three values
(`violated_constraints` holds positions in `result.constraints`) and:

- `selected_site_indices`: fixed sites plus the requested alternatives.
- `kept_site_indices`: the sites the replica keeps after solver
  post-processing.
- `reproduces_kept_sites`: whether the two sets are equal. When they differ,
  `added_site_indices` and `removed_site_indices` hold the difference.
- `realizes_request`: whether the realized assignment equals the requested one.

`model.selected_site_indices(assignment)` computes the selection for any
complete assignment. `model.match_assignment(kept_indices)` reads an assignment
back from kept indices, for example from an `optimal` or `random` replica.
`model.assess_constraints(assignment, constraints)` returns the status and the
violated positions for any assignment, including one with `None` entries.

## Constraints

Constraints restrict the per-decision choices before the product is formed.
Allowed and excluded selections, including predicates, each concern one
decision and shorten its list. Each set of coupled decisions is then compiled
into one joint decision with one alternative per shared key, whose weight is
the product of the members' weights. The ranking runs over these independent
decisions, so a `limit` returns the highest-weight admitted assignments. No
constraint type makes a choice depend on an earlier pick.

| Constraint | Effect |
| --- | --- |
| `AllowedAlternatives(alternatives=..., decision=..., orbit=..., where=...)` | Keep only the selected alternatives in each decision in scope. |
| `ExcludedAlternatives(...)` | Remove the selected alternatives. Same selection rules. |
| `HomogeneousOrbit(orbit)` | Every decision of the orbit selects the alternative with the same key. An orbit of n decisions with m alternatives contributes m states instead of m^n. |
| `CoupleDecisions(decisions)` | The same rule for a named subset of one orbit. |

Selection:

- `alternatives` takes alternative identifiers. With `decision=` or `orbit=` it
  also takes alternative keys, which select the equivalent alternative in each
  decision in scope.
- `where` takes a predicate over `DisorderAlternative`, for example
  `lambda alt: 2 in alt.disorder_groups` or
  `lambda alt: alt.occupancy_weight > 0.5`. Without a scope it applies to every
  decision. A predicate is Python-only; `to_dict()` records that one was used
  and does not serialise it.
- Give `alternatives` or `where`, not both, and `decision` or `orbit`, not
  both.

Validation happens before any replica is built:

| Error | Raised when |
| --- | --- |
| `UnknownDisorderIdError` | A decision, orbit, or alternative identifier is not in the model, or an alternative lies outside the named scope. |
| `EmptyAllowedSetError` | An `AllowedAlternatives` constraint admits no alternative of a decision in its scope. |
| `OrbitEquivalenceError` | Equivalent alternatives cannot be established, or coupled decisions belong to different orbits. |
| `NoFeasibleAssignmentError` | One constraint alone leaves a decision without an alternative. |
| `InconsistentConstraintsError` | Each constraint is satisfiable alone and the combination is not. Subclass of `NoFeasibleAssignmentError`. |

All of them derive from `DisorderConstraintError`, a `ValueError`.

## Counting, limits, and what is reported

`model.count(constraints)` returns a `DisorderCount` without building a
replica:

- `assignments` is the number of admitted decision assignments.
- `assignments_exact` is false when the solver reported an incomplete
  alternative search for a decision (`alternatives_complete` is false),
  because further alternatives may exist.
- As a number of replicas the count is an upper bound (`replica_bound`).
  Enumeration merges assignments that select the same sites, stops at `limit`
  or at the solver cap of 4096, and reports assignments removed by solver
  post-processing.

`model.enumerate(constraints, limit)` returns a `DisorderEnumeration`:

- `truncated` and `truncation_reason` (`"limit"` or `"enumeration_cap"`) say
  whether admitted assignments were left out. `limit` is a top-N cap with the
  meaning of a positive `generate_count` in `method="enumerate"`.
- `rejected` lists admitted assignments that the solver did not return, each
  with a reason: `formula_filter`, `symmetry_filter`, or
  `composition_differs_from_first_replica`.
- `assignments_expanded` is the number of partial assignments formed while
  ranking.
- `notes` say how many replicas do not realize their requested assignment and
  how many have a constraint status other than `satisfied`.

Replica order is the order of `method="enumerate"`: the solver reference first
when it satisfies the constraints, then decreasing joint occupancy weight, with
ties broken by site count and then by source-site index. The order is the same
on every run of the same input. Because the last tie-break reads source-site
indices, reordering the atom-site loop can reorder replicas of equal weight.
The identifiers and the set of assignments do not change.

## Relation to `method="enumerate"`

Enumeration goes through `DisorderSolver.solve`, so motif repair,
special-position completion, orphan-hydrogen removal, the formula filter, and
reconstruction are the same code. Without constraints, `model.enumerate()`
returns the replicas of `method="enumerate"` in the same order, with one
difference: `enumerate` replaces a replica whose element totals differ from the
first replica by a copy of the first replica, and the model lists that
assignment in `rejected` instead of returning the copy.

Post-processing can reduce different assignments to the same kept sites, for
example when it removes hydrogen sites left without a bonded partner. Such
replicas are returned separately, as `enumerate` returns them. Their records
have `reproduces_kept_sites == False` and a realized assignment that differs
from the requested one, and the result notes give the number of distinct site
sets.

This check limits substitution disorder. When the alternatives of a decision
differ in composition, only assignments with the composition of the first
replica are returned in one call. To obtain another composition, constrain the
decisions so that the first admitted assignment has it.

## Not implemented

From the proposal in issue #157, this note covers read-only introspection,
assignment provenance, and Python constraints. The following are not
implemented:

- A selective-coupling argument on `generate_ordered_replicas_from_disordered_sites`
  or a coupling policy object. `coupled` remains one global flag; selective
  coupling is available only through `HomogeneousOrbit` and `CoupleDecisions`
  on a model built with `coupled=False`.
- Population constraints (a fixed number or fraction of each alternative),
  explicit patterns as a constraint type, and serialisable constraints.
- Chemical, coordination, stereochemical, or conformer classification of
  alternatives and replicas, and user aliases for alternatives.
- Command-line or configuration-file access.
- Decisions that take a compatible subset of alternatives. Every decision is
  exactly-one.

## Relation to scoring changes

The model consumes whatever components and alternatives the solver produces.
It adds no inference of its own and does not expose graph node or group
numbers. If the conflict-graph heuristics are replaced by a scoring backend
(issue #98), the same records and constraints apply to the decisions that
backend produces. The set of decisions for a given CIF, and therefore their
identifiers, may differ between backends.

The `model_building` package describes hypotheses over asymmetric-unit sites
supplied by the caller (`SiteAlternatives`, `ImageReference`). The decision
model describes the choices the solver derived for the expanded cell. A site
label here corresponds to a `label:<label>` site id there, and a
symmetry-operation index to `ImageReference.operation_index`. The two are not
linked in code, because the solver does not record the lattice shift an
`ImageReference` requires.
