import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.geometry.contacts import ContactRules, iter_contact_violations
from molcrys_kit.geometry.regions import ImplicitShape, RegionConstraint
from molcrys_kit.kinematics import RingPolicy, TemplateKinematics
from molcrys_kit.kinematics.decomposition import DecompositionPolicy
from molcrys_kit.kinematics.forward import apply_tangent, tangent_slices, tangent_size
from molcrys_kit.operations import (
    ArticulatedPolicy, EnsemblePolicy, MolecularPose, MolecularTemplate, PackingComponent,
    PackingDomain, PackingOptions, PackingProblem, PackingRegion, PackingStatus, pack_molecules,
)


def _butane():
    return MolecularTemplate(
        Atoms("C4", positions=[[0, 0, 0], [1.5, 0, 0], [2.2, 1.3, 0], [3.65, 1.3, .4]]),
        identifier="butane-skeleton", bonds=((0, 1, 1), (1, 2, 1), (2, 3, 1)),
    )


def test_pack_mixed_ensemble_in_skew_slab_with_fixed_host():
    template = _butane()
    points = template.atoms.copy()
    points.positions[-1, 2] = .35
    variant = MolecularTemplate(points, template.identifier, bonds=template.bonds)
    neon = MolecularTemplate(Atoms("Ne"), "neon")
    box = PackingDomain([[16., 0., 0.], [3., 14., 0.], [.2, 0., 14.]], (True, True, False))
    host = Atoms("CCC", positions=[[1, 1, 1], [4, 1, 1], [8, 1, 1]])
    before = host.positions.copy()
    region = PackingRegion(RegionConstraint(
        ImplicitShape.box((11, 10, 9)), center=(8.5, 7., 7.), image="unwrapped",
    ))
    problem = PackingProblem(box, (
        PackingComponent(template, 2, EnsemblePolicy((template, variant), (0., 1.)), regions=(region,)),
        PackingComponent(neon, 4),
    ), host=host, contact_policy=ContactRules(default_A=1.25))
    options = PackingOptions(seed=44)
    first, second = pack_molecules(problem, options), pack_molecules(problem, options)
    assert first.accepted, first.to_dict()
    assert second.accepted
    assert len(first.crystal.molecules) == 6
    assert first.conformer_indices == (1, 1, 0, 0, 0, 0)
    assert len(first.crystal.get_bond_records()) == 6
    np.testing.assert_array_equal(host.positions, before)
    np.testing.assert_array_equal(first.host.positions, before)
    np.testing.assert_array_equal(first.to_ase().positions, second.to_ase().positions)
    flat = first.to_ase(include_host=True)
    assert len(flat) == 15
    assert len(set(first.to_ase().arrays[KEY_ATOM_ID])) == 12
    owners = (*np.repeat(["a", "b"], 4), "c", "d", "e", "f", "host", "host", "host")
    violations = iter_contact_violations(
        flat.positions, box.cell, box.pbc, rules=ContactRules(default_A=1.25, exclude_same_instance_zero=True),
        atom_ids=tuple(map(str, range(len(flat)))), atom_types=flat.get_chemical_symbols(), owners=owners,
        backend="ase",
    )
    assert not list(violations)


def test_articulated_torsion_solves_constraint_that_pins_rigid_template():
    template = _butane()
    policy = ArticulatedPolicy()
    compiled = TemplateKinematics.compile(template, decomposition=policy.decomposition)
    joint = compiled.model.joints[0].joint_id
    step = np.zeros(tangent_size(compiled.model))
    step[tangent_slices(compiled.model)[f"joint:{joint}"]] = 1.3
    target = compiled.model.forward(apply_tangent(compiled.model, compiled.reference_state, step)) + 5.
    bounds = np.eye(3) * 16
    pose = MolecularPose(template, (template.anchor() + 5.) / 16.)
    regions = tuple(
        PackingRegion(RegionConstraint(ImplicitShape.sphere(.13), center=center), (index,))
        for index, center in enumerate(target)
    )
    domain = PackingDomain(bounds, (False, False, False))
    rigid = PackingComponent(template, 1, initial_poses=(pose,), regions=regions)
    options = PackingOptions(seed=4, max_attempts=1, max_iterations=240)
    problem = PackingProblem(domain, (rigid,), contact_policy=ContactRules(default_A=.8), region_tolerance_A=1e-5)
    from dataclasses import replace

    fixed = pack_molecules(problem, options)
    articulate = replace(rigid, conformation=ArticulatedPolicy(joint_bounds_rad={joint: (0., 1.7)}))
    flexible = pack_molecules(replace(problem, components=(articulate,)), options)
    assert fixed.status is PackingStatus.BUDGET_EXHAUSTED
    assert flexible.accepted, flexible.to_dict()
    assert len(flexible.crystal.get_bond_records()) == 3
    coordinate = flexible.states[0].values[compiled.model.layout.slice_for(f"joint:{joint}")][0]
    assert .9 < coordinate <= 1.7
    lengths = np.linalg.norm(np.diff(flexible.to_ase().positions, axis=0), axis=1)
    np.testing.assert_allclose(lengths, np.linalg.norm(np.diff(template.atoms.positions, axis=0), axis=1))


def test_supported_nonplanar_ring_and_unsupported_open_ring():
    phases = np.arange(5) * (2 * np.pi / 5)
    points = np.column_stack((1.4 * np.cos(phases), 1.4 * np.sin(phases), .16 * np.cos(2 * phases)))
    template = MolecularTemplate(Atoms("C5", positions=points), bonds=(
        (0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 0, 1),
    ))
    domain = PackingDomain(np.eye(3) * 14)
    options = PackingOptions(seed=12)
    supported = pack_molecules(PackingProblem(domain, (
        PackingComponent(template, 2, ArticulatedPolicy(ring=RingPolicy((0, 1, 2, 3, 4)))),
    )), options)
    assert supported.accepted, supported.to_dict()
    assert len(supported.crystal.get_bond_records()) == 10
    from molcrys_kit.kinematics.constraints import constraints_satisfied

    model = TemplateKinematics.compile(template, ring=RingPolicy((0, 1, 2, 3, 4))).model
    assert all(constraints_satisfied(model, state, model.invariants) for state in supported.states)
    rejected = pack_molecules(PackingProblem(domain, (
        PackingComponent(template, 1, ArticulatedPolicy(ring=RingPolicy((0, 1, 2)))),
    )), options)
    assert not rejected.accepted
    assert rejected.status in {PackingStatus.UNSUPPORTED, PackingStatus.INVALID_INPUT}
    assert "bonded cyclic order" in rejected.message


@pytest.mark.parametrize("max_iterations", [0, 1])
def test_self_images_cannot_be_escaped_by_translation(max_iterations):
    component = PackingComponent(MolecularTemplate(Atoms("Ne")), 1)
    problem = PackingProblem(PackingDomain(np.eye(3), (True, False, False)), (component,))
    options = PackingOptions(seed=5, max_attempts=1, insertion_trials=1, max_iterations=max_iterations)
    result = pack_molecules(problem, options)
    expected = PackingStatus.CONSTRAINT_VIOLATION if max_iterations == 0 else PackingStatus.BUDGET_EXHAUSTED
    assert result.status is expected
    assert result.crystal is None and result.instances == ()
    assert result.max_contact_violation_A == pytest.approx(.5)


def test_torsion_clears_a_fixed_steric_obstacle_with_the_same_inventory():
    from dataclasses import replace

    template = _butane()
    positions = template.atoms.positions + 5.
    domain = PackingDomain(np.eye(3) * 16., (False, False, False))
    host = Atoms("Ne", positions=[positions[-1] + [0, .2, .1]])
    component = PackingComponent(
        template, 1, initial_poses=(MolecularPose(template, positions[0] / 16., anchor=0),),
        regions=tuple(
            PackingRegion(RegionConstraint(ImplicitShape.sphere(.08), center=point), (index,))
            for index, point in enumerate(positions[:3])
        ),
    )
    problem = PackingProblem(
        domain, (component,), host=host, contact_policy=ContactRules(default_A=.8, tolerance_A=1e-5),
        region_tolerance_A=1e-5,
    )
    options = PackingOptions(seed=4, max_attempts=1, max_iterations=240)
    rigid = pack_molecules(problem, options)
    flexible = pack_molecules(replace(
        problem, components=(replace(component, conformation=ArticulatedPolicy()),),
    ), options)
    assert rigid.status is PackingStatus.BUDGET_EXHAUSTED
    assert rigid.max_contact_violation_A > .05
    assert flexible.accepted, flexible.to_dict()
    assert flexible.max_contact_violation_A == 0.
    assert abs(flexible.states[0].values[-1]) > .2


def test_projected_ring_steps_change_puckering_and_keep_closure():
    phases = np.arange(5) * (2 * np.pi / 5)
    reference = np.column_stack((
        1.4 * np.cos(phases), 1.4 * np.sin(phases), .16 * np.cos(2 * phases),
    ))
    bonds = ((0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 0, 1))
    template = MolecularTemplate(Atoms("C5", positions=reference), bonds=bonds)
    target = reference * [1., 1., -1.] + 5.
    policy = RingPolicy((0, 1, 2, 3, 4), angle_policy="free")
    component = PackingComponent(
        template, 1, ArticulatedPolicy(ring=policy),
        initial_poses=(MolecularPose(template, (template.anchor() + 5.) / 16.),),
        regions=tuple(
            PackingRegion(RegionConstraint(ImplicitShape.sphere(.08), center=point), (index,))
            for index, point in enumerate(target)
        ),
    )
    result = pack_molecules(PackingProblem(
        PackingDomain(np.eye(3) * 16., (False, False, False)), (component,),
        contact_policy=ContactRules(default_A=.8), region_tolerance_A=1e-5,
    ), PackingOptions(seed=4, max_attempts=1, max_iterations=50))
    assert result.accepted, result.to_dict()
    final = result.to_ase().positions
    assert np.max(np.linalg.norm(final - target, axis=1)) <= .08001
    initial_bonds = np.linalg.norm(reference - np.roll(reference, 1, axis=0), axis=1)
    final_bonds = np.linalg.norm(final - np.roll(final, 1, axis=0), axis=1)
    np.testing.assert_allclose(final_bonds, initial_bonds, atol=1e-6)


def test_articulated_policy_refuses_ring_with_decomposition():
    """Python API must match the CLI: ring and decomposition are exclusive."""
    with pytest.raises(ValueError, match="choose ring or torsional decomposition"):
        ArticulatedPolicy(
            ring=RingPolicy((0, 1, 2, 3, 4)),
            decomposition=DecompositionPolicy(allow_untyped_bridges=True),
        )
    # Default torsional packing still exposes a typed decomposition policy.
    assert ArticulatedPolicy().decomposition.allow_untyped_bridges is False
    # Ring-only construction leaves decomposition unset rather than silently ignoring one.
    assert ArticulatedPolicy(ring=RingPolicy((0, 1, 2, 3, 4))).decomposition is None

