import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import KinematicModel
from molcrys_kit.operations import ArcLengthMetric, ArcLengthSampling, path_from_states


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
