# Contributing

## Architecture and canonical implementations

Use the [capability ownership map](docs/architecture.md#capability-ownership-and-dependency-direction)
before proposing or implementing an algorithm. Identify the existing owner,
related implementations and callers. Reuse or extend that implementation
rather than adding a second production authority for the same semantics.

Incremental, regression-tested changes are preferred over both sweeping
rewrites and additive duplication. When extracting a shared kernel, preserve
public imports and behavior with thin compatibility adapters; migrate callers
and retire superseded production logic. A temporary migration path requires
a linked issue, accountable owner, rationale and explicit removal gate.
Separate backends are justified by measured performance, dependency profiles
or independent verification, and must have a shared documented semantic
contract and parity/regression tests. Distinct domain policies are not
duplicate mathematical engines; do not merge them by silently changing
scientific defaults.

For a PR that adds or modifies algorithms, shared abstractions, or
cross-package dependencies, fill in **Architecture Impact** in the PR body.
For an unrelated change, one reasoned `Architecture: N/A` line is sufficient.

Review bar:

- **P0**: conflicting implementations demonstrably cause critical incorrect
  scientific results or corrupt structural invariants.
- **P1**: new unjustified duplicate production algorithms, violation of an
  explicit dependency boundary, or missing migration/exit plan for newly
  introduced parallel implementations.
- **P2**: local organization and naming improvements without a correctness
  or dependency-contract violation.

The static architecture contract test
(`tests/unit/contracts/test_architecture_layers.py`) ratchets selected
internal import boundaries of the shared kernels. The few exact exceptions are
consumer-side adapters with a stated reason in the test and in
`docs/architecture.md`; do not add one to land new code. Such a test cannot
establish semantic nonduplication: code review and cross-backend behavioral
tests remain necessary.


## Numerical tests

A numerical test must fail for a scientific reason or not at all. The rules
are in [docs/numerical-testing.md](docs/numerical-testing.md); the audit of the
existing suite, with the status of each item, is in
[docs/numerical-testing-audit.md](docs/numerical-testing-audit.md). In short:

- choose the acceptance criterion by the mathematical nature of the result
  (analytic, unique solution, equivalence class, feasibility search,
  non-convex optimisation, random sampling, pure refactor), not by what the
  code printed on your machine;
- state every tolerance in a physical unit with a reason, use an absolute
  tolerance for quantities that are zero in exact arithmetic, and never loosen
  a tolerance, mark `xfail` or delete a case to turn CI green;
- keep topology, atom identity, periodic images, composition and declared
  constraints exact;
- test results that are not unique (feasibility searches, ties, multi-start
  optimisation) with an independent validator, deterministic 1e-13
  perturbations and a negative control, and show with a mutation that the
  criterion can fail (`scripts/mutation_probe.py`);
- keep wall-clock limits out of correctness tests (`@pytest.mark.performance`
  for the limit, a deterministic work budget for the correctness twin), seed
  every random draw, and treat recorded values as change detectors for the
  pinned `reference-environment` job only.

Review bar: a numerical test that depends on round-off, enumeration order,
library version or platform for its outcome is **P1**. CI has three
numerical layers on top of the full suite: `numerical-stability` (every
operating system), `reference-environment` (pinned libraries) and
`performance` (report only); each pytest run prints the numerical environment
in its header.

## Documentation ships with the change

A pull request that changes user-facing behavior, the public API, the CLI,
CIF or other I/O contracts, or crystallographic invariants must update the
stable documentation in the **same** pull request. A docs-only follow-up is
the exception, not the default.

The pull request description is the process gate. Use the template sections
**Summary**, **How to verify**, and **Documentation** so a reviewer can see
what changed and how to verify it.

### In scope

Update a stable docs entry point in the same pull request when the change
touches any of the following:

- Public Python API surface (`molcrys_kit` exports, signatures, defaults)
- CLI flags or subcommands (`docs/cli.md`)
- CIF, forward, disorder, or companion contracts
- Bond, chemistry, or symmetry semantics
- Architecture or how-to-use flows

Primary homes:

- `docs/api.md`
- `docs/cli.md`
- `docs/architecture.md`
- `docs/bonds.md`
- `docs/tutorials.md`
- a focused design note when that note is the stable home for the change

Update `AGENTS.md` when the pull request adds or changes a standing rule for
people and agents who modify this repository.

### Out of scope

These changes do not need a stable-doc edit. Write the following declaration
on its own line in the pull request body, outside HTML comments and fenced
code blocks, followed by a one-line reason. A bare `Docs: N/A` does not count:

```
Docs: N/A — one-line reason
```

Out of scope:

- Pure refactors with identical public behavior
- Test-only or CI-only changes
- Private helper renames
- Docs-only pull requests

### Review bar

Missing documentation on an in-scope pull request is review **P1**. The
warn-only check below does not replace that review.

### What counts as truth

Prefer machine-checkable sources of truth where they exist: API docs, golden
files, and contract tests. Prose covers what those checks cannot.

Do not treat an ephemeral change log, release note, or pull request comment
as a substitute for the stable handbook, API, CLI, or contract pages.

### Pull request template

`.github/pull_request_template.md` asks for:

- docs paths touched, or `Docs: N/A` with a one-line reason (a bare
  `Docs: N/A` does not count)
- whether the public API, CLI, CIF/I-O contracts, or crystallographic invariants changed (yes/no)
- whether `AGENTS.md` was updated if a standing rule changed
- a project-agnostic checkbox confirming the pull request has no internal project names, private paths, or unpublished data or CIF files

The example declaration in the template sits inside a code fence on purpose.
Copy it out of the fence when you use it.

### Warn-only check

On pull requests, `Docs ship with code (warn)` in
`.github/workflows/unit-tests.yml` warns when files under `molcrys_kit/`
change, no file under `docs/` changes, and the body has no `Docs: N/A`
declaration with a one-line reason outside HTML comments and fenced code
blocks. A bare `Docs: N/A` does not silence the warning. The job emits a
warning annotation and does not fail the build. Silence from that job is not
approval: reviewers still apply the P1 bar when an in-scope change updates
the wrong page, or when a contract changes without a `molcrys_kit/` diff.
