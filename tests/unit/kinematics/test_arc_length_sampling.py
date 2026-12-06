import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    CellPolicy, ContactPolicy, FlexibilityPolicy, KinematicModel, apply_tangent, tangent_size, tangent_slices,
)
from molcrys_kit.kinematics._contact_objective import _cartesian_chord_contact_loss
from molcrys_kit.operations import ArcLengthMetric, ArcLengthSampling, interpolate_kinematic, path_from_states
from molcrys_kit.structures.crystal import MolecularCrystal


def test_arc_schedule_inverts_uneven_knots_and_exports_exact_count():
    structure = Atoms("He", positions=[[0., 0., 0.]])
    model = KinematicModel.from_structure(structure)
    states = []
    block = model.layout.slice_for(f"root:{model.layout.roots[0].body_id}")
    for x in (0., 1., 4.):
        state = model.reference_state().as_array()
        state[block.start + 4] = x
        states.append(model.state_from_array(state))
    path = path_from_states(model, states, lambdas=[0., 0.75, 1.])
    sampling = ArcLengthSampling(n_images=5)
    report = path.arc_length_schedule(sampling)
    assert report.total_length == pytest.approx(4.)
    assert report.integration_error == pytest.approx(0.)
    assert report.chord_cv == pytest.approx(0., abs=1e-12)
    assert report.s_grid == pytest.approx((0., 0.75, 5./6, 11./12, 1.))
    exported = path.to_ase_images(template=structure, sampling=sampling)
    assert [image.positions[0, 0] for image in exported] == pytest.approx(range(5))
    saved = path.to_ase_images(template=structure, sampling=report)
    assert [image.positions[0, 0] for image in saved] == pytest.approx(range(5))
    assert path.n_frames == 3


def test_cell_metric_and_stationary_curve():
    positions = np.zeros((1, 3))
    first = (positions, np.eye(3))
    second = (positions, np.diag([2., 1., 1.]))
    assert ArcLengthMetric()(first, second) == 0
    assert ArcLengthMetric(2)(first, second) == pytest.approx(1.5)
    model = KinematicModel.from_structure(Atoms("He", positions=positions))
    path = path_from_states(model, [model.reference_state(), model.reference_state()])
    result = path.arc_length_schedule(ArcLengthSampling(3))
    assert result.s_grid == (0., .5, 1.)
    assert result.total_length == result.chord_cv == 0.


def test_chord_refinement_preserves_curve_and_reduces_chord_variation():
    structure = Atoms("He", positions=[[0., 0., 0.]])
    model = KinematicModel.from_structure(structure)
    body = model.layout.roots[0].body_id
    root = model.layout.slice_for(f"root:{body}")
    states = []
    for point in ((0., 0., 0.), (1., 0., 0.), (1., 2., 0.)):
        values = model.reference_state().as_array()
        values[root.start+4:root.stop] = point
        states.append(model.state_from_array(values))
    path = path_from_states(model, states)
    arc = path.arc_length_schedule(ArcLengthSampling(5))
    chords = path.arc_length_schedule(ArcLengthSampling(5, chord_tolerance=.01))
    assert arc.chord_cv > .04
    assert chords.chord_cv < .01
    assert chords.s_grid[0] == 0. and chords.s_grid[-1] == 1.
    assert chords.total_length == arc.total_length


def test_contact_refinement_moves_samples_on_the_curve_to_clear_a_chord():
    a = np.array([-1.2, 0., 0.])
    model = KinematicModel.from_structure(MolecularCrystal(
        20*np.eye(3), [Atoms("C", positions=[[0., 0., 0.]]), Atoms("C", positions=[a])],
        pbc=(False, False, False),
    ))
    root = tangent_slices(model)[f"root:{model.layout.roots[1].body_id}"]
    states = []
    for point in (a, (-1.2, 1.2, 0.), (.6, 1.2, 0.)):
        step = np.zeros(tangent_size(model))
        step[root.start+3:root.stop] = np.asarray(point)-a
        states.append(apply_tangent(model, model.reference_state(), step))
    path = path_from_states(model, states, lambdas=(0., .4, 1.), contact_policy=ContactPolicy(1.18))
    unadjusted = path.arc_length_schedule(ArcLengthSampling(3, chord_tolerance=.25))
    adjusted = path.arc_length_schedule(ArcLengthSampling(3, chord_tolerance=.25, chord_contact_budget=40))
    frames = path.to_ase_images(sampling=unadjusted)
    policy = path.contact_policy.bind(model)
    loss = _cartesian_chord_contact_loss(
        model, policy, (frames[0].positions, frames[0].cell.array),
        (frames[1].positions, frames[1].cell.array), {},
    )
    assert loss > 0.
    assert adjusted.s_grid[0] == 0. and adjusted.s_grid[-1] == 1.
    assert abs(adjusted.s_grid[1] - .4) < abs(unadjusted.s_grid[1] - .4)
    assert adjusted.chord_contact_loss_A2 == pytest.approx(0.)
    assert 0 < adjusted.chord_contact_evaluations <= 40
    assert adjusted.chord_cv <= .25


def test_cartesian_chord_scores_the_exact_shifted_minimum_in_a_changing_cell():
    left_cell = np.diag([8., 20., 20.])
    right_cell = np.diag([9., 20., 20.])
    left = np.array([[0., 0., 0.], [8., -1., .6]])
    right = np.array([[0., 0., 0.], [9., 1., .6]])
    model = KinematicModel.from_structure(MolecularCrystal(
        left_cell, [Atoms("C", positions=[point]) for point in left], pbc=(True, True, True),
    ))
    policy = ContactPolicy(1.).bind(model)
    assert _cartesian_chord_contact_loss(model, policy, (left, left_cell), (right, right_cell), {}) == pytest.approx(.16)


def test_smooth_path_positions_derivatives_and_arc_are_invariant_under_sampling():
    initial = Atoms("C3", positions=[[0., 0., 0.], [1.48, 0., 0.], [.74, 1.29, 0.]],
                    cell=np.diag([10., 11., 12.]), pbc=True)
    finish = initial.copy()
    finish.positions[1, 1] += .06
    finish.set_cell(np.diag([10.5, 11., 12.]), scale_atoms=False)
    model = KinematicModel.from_structure_pair(initial, finish, cell=CellPolicy(),
                                               flexibility=FlexibilityPolicy(mode="bounded_exact"))
    start, stop = model.paired_endpoint_states
    assert any(mode.interpolation == "smoothstep" for mode in model.modes)
    sparse = interpolate_kinematic(model, start, stop, n_images=2)
    sampled = interpolate_kinematic(model, start, stop, n_images=9)
    inserted = sparse.resampled(3).resampled(7)
    spec = ArcLengthSampling(8, metric=ArcLengthMetric(cell_weight=2.))
    for path in (sampled, inserted):
        assert path.control_progress == (0., 1.)
        assert path.arc_length_schedule(spec) == sparse.arc_length_schedule(spec)
        for progress in (.13, .25, .49, .75):
            assert np.array_equal(path.positions_at(progress), sparse.positions_at(progress))
            assert np.array_equal(path.positions_derivative_at(progress), sparse.positions_derivative_at(progress))
        assert len(path.to_ase_images(sampling=spec, template=initial)) == 8


def test_circular_arc_and_plateau_inversion():
    model = KinematicModel.from_structure(Atoms("C2", positions=[[-.75, 0., 0.], [.75, 0., 0.]]))
    start = model.reference_state()
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    step = np.zeros(tangent_size(model))
    step[root.start + 2] = np.pi / 2
    end = apply_tangent(model, start, step)
    path = path_from_states(model, (start, start, end), lambdas=(0., .4, 1.))
    report = path.arc_length_schedule(ArcLengthSampling(5))
    assert report.total_length == pytest.approx(np.sqrt(2)*.75*np.pi/2, rel=1e-5)
    assert report.s_grid == pytest.approx((0., .55, .7, .85, 1.), abs=1e-6)
