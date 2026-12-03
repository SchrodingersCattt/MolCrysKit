# Kinematics acceptance and follow-up

This is the evidence map for the first implementation in PR #256 and the
scoped acceptance of [#118](https://github.com/SchrodingersCattt/MolCrysKit/issues/118)
and [#247](https://github.com/SchrodingersCattt/MolCrysKit/issues/247). Paths
are geometric initializers; their parameter is not time and no energy, NEB,
barrier, or transition-state claim follows from these tests. Validation checks
the sampled images, not every point of a continuous interval.

## Milestones

| Milestone | Evidence and delivered scope |
| --- | --- |
| M0: contracts | [Kinematics conventions](kinematics.md), `tests/unit/kinematics/test_tolerance_contract.py`, `test_import_contract.py`, and `tests/unit/contracts/test_dependency_boundary.py`. |
| M1: core | `test_decomposition.py`, `test_forward.py`, `test_inverse.py`, and `test_benchmark_readiness.py` cover finite components, derivatives, fits, and paths. Affine body charts remain the default. `test_nonlinear_body_geometry.py` covers chart dispatch through `value`, `jvp` and `vjp`. |
| M2: constraints | `test_constraints.py`, `test_generic_ik.py`, `test_ring_builder.py`, `test_ring_continuation.py`, and `test_ring_unsaturation.py`; complete endpoint and sampled hard constraints are checked independently. |
| M3: crystal extension | `test_cartesian_cell_chart.py`, `test_periodic_distance_derivative.py`, `test_review_cellstate_constraints.py`, and `test_benchmark_readiness.py` cover current-cell geometry, Cartesian strain and rigid molecules in skew cells. |
| M4: optional optimization | `test_optimize.py`, `test_review_optimizer_contacts.py`, `test_review_optimizer_mesh_budget.py`, `test_contact_policy.py`, `test_optimizer_reference_contract.py`, and `test_reference_metric_positive.py` exercise fixed-cell optimization. `test_trajectory_gradient.py`, `test_variable_cell_contact.py`, and `test_bounded_search.py` cover the analytic gradient, variable-cell contact coverage, and bounded multi-start search. |
| M5: integration | `test_bridge.py`, `test_benchmark_readiness.py`, `tests/unit/operations/test_constrained_ring_adapter.py`, `test_kinematic_compat.py`, and [examples](../examples/) cover export, a supported legacy ring route, and fixed-cell path-coordinate targets. |

## The eleven #247 acceptance criteria

1. **Rigid and branched FK:** `test_forward.py` and `test_acceptance_contract.py`
   check analytic transforms, proper rotations, ownership and tight rigid
   distance tolerances.
2. **Derivatives:** `test_forward.py`, `test_cartesian_cell_chart.py`,
   `test_observables.py`, and `test_periodic_distance_derivative.py` compare
   representative analytic directional derivatives with independent central
   differences; singular branches are refused or diagnosed. The reproducible
   `test_derivative_step_study.py` uses steps from 1e-2 to 1e-5 on a coupled
   joint/root/cell chart, checks second-order convergence before roundoff, and
   applies a mixed error threshold of 1e-5 to the two smallest steps.
3. **Tolerance classes:** `test_tolerance_contract.py`, `test_inverse.py`,
   and `test_ring_builder.py` distinguish rigid numerical precision, fit,
   closure, angular and caller-declared deformation tolerances.
4. **Endpoint contracts:** `test_review_endpoints_pair.py`,
   `test_review_flexible_anchors.py`, `test_fit_shared_solver.py`, and
   `test_approximate_endpoint_contract.py` exercise strict, bounded flexible,
   rejected and explicitly approximate fits without snapping. The benchmark
   readiness test also uses an experimentally sourced acetaminophen molecule
   and a deliberately synthetic small endpoint deformation; it is not an
   independent pair of experimental polymorph endpoints.
5. **Hard constraints and rings:** `test_constraint_kind_contract.py`,
   `test_ring_builder.py`, `test_ring_continuation.py`,
   `test_ring_review_guards.py`, and `test_ring_unsaturation.py` check hard
   residuals, simple-ring closure, refusal and declared non-single-bond guards.
6. **Lifts, equivalence and gauges:** `test_review_endpoints_mic.py`,
   `test_target_identity_lifting.py`, `test_cartesian_cell_chart.py`, and
   `test_periodic_distance_derivative.py` cover seams, skew/partial PBC,
   mappings and right-handed unimodular basis changes; for partial PBC the
   change must preserve the periodic sublattice. The admissible cell domain
   remains GL+(3); a left-handed basis must be reoriented before input. A
   general root-choice invariance study remains part of #248 H5.
7. **Nested ownership:** `test_forward.py` and `test_decomposition.py` check
   composed root/joint motion and reject overlapping ownership.
8. **Paths, screening and optimization:** `test_paths.py`,
   `test_contact_policy.py`, `test_review_optimizer_contacts.py`,
   `test_review_optimizer_mesh_budget.py`, and `test_optimizer_reference_contract.py`
   check sampled resampling, contact rules, mesh scaling, frozen
   lists, restart budgets, and independent final screens. Adaptive continuation
   stores internal nodes and still certificates only the sampled frames.
   `test_trajectory_gradient.py` checks the analytic whole-path gradient,
   including frozen-list contact and the fixed reference metric, against
   central differences. Variable-cell contact optimization is admitted only
   inside the strain-ball and shared-skin coverage bound.
9. **Honest result statuses:** `test_review_contracts.py`, `test_generic_ik.py`,
   `test_continuation_validation_contract.py`, and `test_scheduled_optimizer_guard.py`
   distinguish accepted, invalid, incomplete, unsupported, inadequate and
   budget-limited outcomes. Failure to find a path is not proof of nonexistence.
10. **Integration, tests and benchmark interface:** `test_import_contract.py`,
    `test_bridge.py`, `test_benchmark_readiness.py`, the operations adapter
    tests and documentation contracts exercise the available interfaces. The
    import contract also blocks all optional desktop packages in a fresh process
    while building and evaluating fixed-cell molecular models and the zero-strain
    cell chart. Nonzero cell-strain evaluation requires SciPy. The benchmark
    test is an interface smoke test; it does not execute the #248 harness, which
    remains to be integrated there. The
    optional constrained ring mode preserves the legacy default. The intentional
    `CellChart` change to Cartesian right strain and Frobenius strain limits is
    a documented numerical-contract change; old left-strain vectors must not be
    interpreted as new Cartesian strain vectors without conversion.
11. **Examples:** `examples/kinematic_ring_example.py`,
    `examples/constrained_ring_example.py`, and
    `examples/kinematic_path_example.py` demonstrate hinged, ring and explicitly
    mapped non-reactive crystal paths, respectively.

## Advanced geometric initialization milestone

[#269](https://github.com/SchrodingersCattt/MolCrysKit/issues/269) and
[#273](https://github.com/SchrodingersCattt/MolCrysKit/issues/273) track the
scoped milestone in [PR #270](https://github.com/SchrodingersCattt/MolCrysKit/pull/270).
The evidence is listed above and in
[section 13 of the kinematics conventions](kinematics.md#13-implementation-status).
M1 covers nonlinear body-chart dispatch through `value`, `jvp` and `vjp`.
M4 and criterion 8 cover adaptive continuation with a sampled certificate,
the analytic trajectory gradient, variable-cell contact optimization inside
its coverage bound, and bounded multi-start search. The same follow-up adds
classified fused, spiro and bridged ring systems and the legacy-workflow
adapter for supported fixed-cell restraints. These are geometric extensions
of the #256 contracts.

`test_interval_contacts.py` exercises the independent, budgeted contact
screen on a path with valid output nodes and a clash between them. It also
checks variable-cell self-images, typed evaluation failures, and budget
accounting. `test_benchmark_readiness.py` exercises exact mapped endpoint
reconstruction, interval contacts, and 21-image ASE/ExtXYZ export with stable
atom IDs for both fixed and changing cells. This is the geometry handoff for
[#248](https://github.com/SchrodingersCattt/MolCrysKit/issues/248).

## Future kinematics extensions

- Global search and additional branch planners with independently comparable budgets.
- Continuous clearance certificates and contact-driven repair between stored nodes.
- Automatic decomposition of arbitrary polycycles and internal-coordinate cut trees.
- High-level ring continuation with generic observables and progress controls,
  numeric CP conditioning diagnostics, and further protected-geometry fixtures
  such as conjugated amides.
- Endpoint-driven flexibility for a singly attached branch, with attachment motion
  and internal shape tested independently.
- Additional legacy adapters once their cell, contact, and constraint contracts are defined.

## Research validation

The independent benchmark and its H1–H5 hypotheses remain in
[#248](https://github.com/SchrodingersCattt/MolCrysKit/issues/248)
(KinePath).
Passing the smoke tests in this map is not evidence that any hypothesis has
passed. A general root-choice invariance study remains part of #248 H5, and
criterion 10 does not execute the #248 harness.
