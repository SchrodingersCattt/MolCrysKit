# Numerical testing

How MolCrysKit tests decide that a numerical result is right. A test that
fails because of floating-point round-off, a different BLAS, a SciPy release or
the order in which equivalent answers are enumerated tells a reviewer nothing
about the science, and it teaches contributors to ignore red CI. A test that is
loosened until it cannot fail tells them nothing either. This page states how
to keep both properties: no failures without a scientific cause, and no
scientific regression that goes unseen.

The audit that motivated this page, with the status of every item, is in
[numerical-testing-audit.md](numerical-testing-audit.md). Tolerance classes of
the kinematics package are defined in
[kinematics.md, section 5](kinematics.md#5-tolerance-classes)
(`KinematicTolerances`); this page does not replace them.

## 1. Choose the oracle by the mathematical nature of the result

Ask first what kind of answer the code returns. The acceptance criterion
follows from that, not from whatever the current implementation prints.

| Nature of the result | The contract is | Accept with | Do not |
|---|---|---|---|
| **Analytic** (closed form, a rigid rotation, an exact lattice identity) | the value of the formula | an absolute tolerance in physical units, or a few ulp of the magnitude involved | pin the digits the machine printed; use `rtol` near zero |
| **Unique numerical solution** (convex fit, linear solve, Kabsch fit with a gap in the spectrum) | the value of the unique optimum | tolerance from the solver's declared accuracy (a residual or a conditioning bound) | exact equality; assert iteration counts |
| **Equivalence class** (symmetry-equivalent mappings, ties between equally good candidates, degenerate eigenvectors) | the class, not a representative | the set of members, a canonical form, or a quantity invariant over the class (eigenvalues, a projector, a cost) | assert which member comes first; compare eigenvectors of a degenerate eigenvalue |
| **Feasibility search** (restoration that stops at the first feasible point) | feasibility of whatever point it stops at | an independent validator that measures the returned object (distances, bounds, fixed knots) and reports no violation | assert the end state, the loss history or the cycle count |
| **Non-convex optimisation** (multi-start, local minima, force fields) | a bound and a monotonicity statement | the objective no worse than the start and no worse than a reference fit with more restarts; constraints satisfied | assert one local minimum, or the label that follows from it, under a random start |
| **Random sampling** | a distribution or an invariant of every sample | a fixed seed (`np.random.default_rng(seed)`), membership in the enumerated set, same seed gives the same sequence | an unseeded generator; the global `np.random` state; an expected sequence that is only the output of one NumPy release |
| **Pure refactor** (code moved, nothing meant to change) | same behaviour as before, in the same environment | an old-versus-new comparison run in one process | a number recorded on one machine and replayed on another |
| **Discrete / combinatorial** (counts, graphs, topology) | the exact combinatorial answer | exact equality, after canonical ordering | tolerance on a count; rounding coordinates to decide identity |

Two rules apply to every row.

1. A parity test between old and new code proves only that nothing moved. It
   never replaces a test of the scientific property. Keep both when both exist.
2. A recorded value from one run is the output of one environment, not a
   specification. It may be a regression detector in a pinned environment
   (section 6); it is not an acceptance criterion elsewhere.

## 2. Invariants that are never relaxed

Numerical slack is allowed for real-valued quantities only. These are compared
exactly, or against the declared threshold, whatever the platform:

- **topology**: the bond graph, ring membership, connectivity, counts of
  contacts and entities;
- **identity**: atom ids and order, species, disorder group, which atom is
  which after an operation;
- **periodic image**: the lattice translation attached to every contact or
  bond `(i, j, offset)`, the periodicity flags;
- **composition**: formulas and stoichiometry, occupancies where the writer
  and reader are exact;
- **declared constraints**: a distance bound, a contact threshold, a volume
  ratio bound, a fixed endpoint. The test measures the returned geometry
  against the declared value with a tolerance that is smaller than anything the
  user could mean (1e-9 A against a 1.0 A threshold, for example) and does
  not trust the solver's own report of success;
- **result status**: `converged`, `infeasible`, `budget_exhausted` and the
  like are exact strings. A status test never uses a tolerance.

When two answers are equally valid, say so in the test: assert the set, the
canonical key, or the invariant, and name the property that makes them
equivalent. Never choose the member that the current enumeration order returns
first.

## 3. Tolerances: where the number comes from

Every tolerance has a unit and a reason written next to it. A bare `1e-6` does
not pass review.

- **Positions and distances**: angstrom. The rigid-body fixtures use the
  `rigid_position_A` class (1e-10 A), general forward kinematics and
  round trips `position_A` (1e-8 A), endpoint fits `fit_position_A`
  (1e-6 A), see `KinematicTolerances`. A tolerance on a result that is the sum
  of `n` rounded operations on coordinates of size `L` is `k * n * eps * L`
  with `eps = np.finfo(float).eps` and a small `k`; write it that way, not as
  a literal, when the coordinates are not O(1).
- **Quantities that are exactly zero**: always pass an absolute tolerance.
  `assert_allclose` and `approx` default to `atol=0` or to a relative band,
  and a coordinate that is 0.0 in exact arithmetic is 1e-17 after a rotation.
  `rtol` alone is for quantities bounded away from zero.
- **Angles**: radians. `arccos` of a cosine near +-1 cannot resolve an angle
  below about `sqrt(eps)` = 1.5e-8 rad, because it amplifies a one-ulp error
  of the cosine by `1/sin(angle)`. Use `atan2` of the norm of the skew part and
  the trace, or state the resolution. Torsions from `atan2` carry a few ulp of
  pi.
- **Differences of nearly equal numbers**: an energy such as
  `(threshold - distance)**2` with an overlap of 1e-10 A is a catastrophic
  cancellation of numbers of size 2 A. Recompute the expected value from the
  returned geometry, or give an absolute tolerance of
  `2 * overlap * k * eps * |x|`, not a relative one.
- **Dimensionless ratios** (volume ratio, strain): the determinant or the
  matrix logarithm is good to a few ulp; 1e-9 is the usual test bound and still
  far below any physical meaning.
- **Occupancies**: use the library's own feasibility tolerance
  (`OCCUPANCY_FIT_FEASIBILITY_TOLERANCE`), not a new literal.
- **Text round trips** (extxyz, CIF, POSCAR): half a unit in the last printed
  decimal, in the unit that was printed, mapped through the cell when the file
  stores fractional coordinates.
- **Constants**: a tolerance that is part of the behaviour under test comes
  from `molcrys_kit/constants/` or from the object that owns it. A test that
  repeats a library constant by hand disagrees with the code the day the
  constant changes.

Never loosen a tolerance to make a failing test pass. First find out what the
quantity is (an optimum, a tie, a cancellation, a text round trip) and change
the criterion to the one that states what must hold. If the honest tolerance is
larger than the old one, the old one was not the contract.

## 4. Determinism

- **Random numbers**: `np.random.default_rng(seed)` for every test that draws.
  The legacy global `np.random.seed` is acceptable only where the library
  function takes no generator, and the test says so. A test must not depend
  on the exact stream of a NumPy release for its outcome; assert what holds
  for every valid sample.
- **Ties and ordering**: sort by a canonical key, compare as sets or
  multisets, or compare an invariant (section 1). Do not rely on the order in
  which `networkx`, `scipy.linalg` or `numpy.linalg` return equivalent
  results, and do not decide identity from coordinates rounded to a fixed
  number of decimals (a value on a rounding tie flips with one ulp).
- **Degenerate eigenvalues and singular values**: compare the values and the
  projector onto the eigenspace, never one basis vector of it.
- **Iteration counts, search traces, internal state**: not a contract unless a
  public document says so. A budget is asserted as an upper bound (`<=
  max_evaluations`), and a test that needs the solver to fail at a given
  budget forces the failure (monkeypatch the corrector) instead of sitting on
  the exact `max_nfev` at which SciPy's trust-region step happens to stop.
- **Wall-clock time**: never in a correctness test. A deterministic work
  budget (evaluations, enumerated translations, calls to an expensive kernel)
  detects a complexity regression without noise. An elapsed-time limit is a
  performance test and carries `@pytest.mark.performance` (section 6).
  `max_wall_seconds=0` and a patched clock are fine in correctness tests: they
  are deterministic.
- **Libraries and platform**: a test passes on every supported NumPy, SciPy,
  ASE, BLAS and operating system, or it is a reference test in a pinned
  environment (section 6). Byte-identical compressed output, the path of the
  checkout, and the thread count are environment, not behaviour.

## 5. Tests that must survive round-off: perturbation, validator, negative control

For any result that is not unique (feasibility searches, optimisations, tie
breaking), a single run proves little: it checks one of many valid answers.
Write the test in three parts. The model is
`tests/unit/kinematics/test_interval_numerical_stability.py`.

1. **An independent validator.** A function that takes the returned object and
   measures the declared contract from its geometry: positions from the
   forward map, minimum-image distances from ASE, the cell from the cell
   chart. It must not read the solver's report to decide success. The report's
   own claims (status, volume range, residuals) are compared with the
   measurement as a second step.
2. **Deterministic perturbations.** Run the scenario at the input and at the
   input shifted by plus and minus 1e-13 (relative, or a rigid translation by
   a few tens of angstrom, or a changed budget). The perturbation is far below
   any physical meaning and moves the end point of the search. The same
   validator must report no violation at every end point. Do not assert that
   the end points differ; that is a property of the arithmetic, not a
   contract.
3. **A negative control.** Feed the validator paths that break the contract
   (an unrepaired path, a bound the path leaves, a moved fixed knot, renumbered
   progress values) and require every one to be refused. A validator that has
   never refused anything may be accepting everything.

Then prove the test can fail for the right reason. Break the production code
in a throwaway process, not in the repository, and run the test:

```powershell
python scripts/mutation_probe.py `
    --patch "molcrys_kit.operations.kinematic_interval:_restoration_loss=lambda scanner: 0.0" `
    -- tests/unit/kinematics/test_interval_numerical_stability.py -m numerical_stability
```

`scripts/mutation_probe.py` replaces the named attribute in-process before
pytest starts, so nothing on disk changes. A mutation that no test catches is
either equivalent on the scenarios (say so in the pull request) or points at a
missing test.

## 6. Layers of CI

| Layer | Where | What it establishes |
|---|---|---|
| Full suite | `unit-tests` job, Ubuntu, Python 3.10 to 3.12 | everything, under the default dependency resolution |
| Numerical stability | `numerical-stability` job, Ubuntu, Windows and macOS | the tests marked `numerical_stability` hold on every operating system and BLAS: lightweight scenarios with perturbation and an independent validator |
| Fixed-environment reference | `reference-environment` job, pinned versions | the tests marked `reference_environment` reproduce recorded values of *unique* results (well-posed fits) in the one software environment they were recorded in; they detect change, they do not certify science |
| Performance | `performance` job, report only | the tests marked `performance` keep their elapsed-time limits; a miss is a warning, never a correctness failure |

**Environment record.** Every pytest run prints the platform, Python, NumPy,
SciPy, ASE, NetworkX, spglib and SymPy versions, the BLAS and LAPACK NumPy was
built against, the threads configuration, the CPU count, and the CPU model with
its SIMD level in the report header. Set `MCK_NUMERICAL_ENV_JSON=<file>` to
write the same record as JSON (CI uploads it with each numerical job). A
numerical failure report without this record cannot be compared with another.

**Reference tests.** A reference test compares a computed value with one stored
in `tests/data/numerical_reference/`. The file carries the record of the
environment it was generated in. The tests run only when
`MCK_REFERENCE_ENVIRONMENT=1`, which only the pinned job sets; there they fail
if the environment record differs from the stored one (somebody changed a pin
without regenerating), and otherwise compare at a stated tolerance. To
regenerate after a deliberate environment change, run the pinned job's
recording step and commit the artifact it uploads; never generate reference
values on a laptop.

**Record only unique results.** Pinning the libraries does not pin a
non-unique result. The first version of the reference test recorded the end
state of a feasibility-only restoration. With numpy 2.2.6, scipy 1.15.3,
ase 3.26.0 and one runner image, one CI run reproduced the recording and the
next landed on another valid answer (closest pair 1.0087 Å instead of
1.0079 Å, 7e-4 Å away): hosted runners of one image differ in CPU, a different
instruction set changes round-off, and a search that stops at the first
feasible point amplifies it. Forcing other OpenBLAS kernels on one machine
moved the same end state by only 1e-14 Å, so the jump is a property of the
search, not of the arithmetic alone. That result is accepted by an independent
validator (section 5); the reference test records what is well-posed instead,
the fitted state of a rigid chain, which moves by at most 6e-11 Å under a
1e-13 Å jitter of its input. Its tolerance (1e-8 Å) is about 170 times that
spread and 2e6 times below the perturbation the second case fits. Add a value to
a reference file only after measuring its spread this way.

**Performance.** A test that asserts elapsed time carries
`@pytest.mark.performance` and still asserts the result it times. Its
correctness twin asserts the same result with a deterministic work budget or
with no budget. `pytest -m "not performance"` is the correctness suite;
`pytest -m performance` is the timing suite.

## 7. Review checklist for a numerical test

- Which row of the table in section 1 is this result, and does the assertion
  match the contract column?
- Is every tolerance in a named unit, with a reason, and not a copy of a
  library constant?
- Is an exact-zero quantity compared with an absolute tolerance?
- Would a change of ordering, an equivalent operation order, a one-ulp change
  or a different SciPy release flip the test? Try 1e-13 perturbations.
- Does the test avoid the solver's report as its only evidence?
- Is there a negative control or a mutation that shows it fails when the
  algorithm is wrong?
- Does it avoid wall-clock time, unseeded random numbers, iteration counts and
  recorded values from another machine?
- Do topology, identity, periodic image, composition and declared constraints
  stay exact?
