"""Output sampling preserves the source curve and stored frame identities."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import KinematicModel, apply_tangent, tangent_size, tangent_slices
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.operations import (
    ArcLengthSampling,
    ArcLengthSchedule,
    KinematicPath,
    UniformIndexSampling,
    UniformProgressSampling,
    interpolate_kinematic,
    path_from_states,
    path_to_ase_images,
    sample_path_frames,
)
from molcrys_kit.structures.crystal import MolecularCrystal


def test_discrete_index_selection_is_exact_and_preserves_objects():
    frames = [Atoms("He", positions=[[index, 0, 0]]) for index in range(1000)]
    sampled = sample_path_frames(frames, sampling=UniformIndexSampling(10))
    assert sampled == frames[::111]
    assert all(frame is frames[index] for frame, index in zip(sampled, range(0, 1000, 111)))
    assert sample_path_frames(range(4), sampling=UniformIndexSampling(np.int64(3))) == [0, 2, 3]
    assert sample_path_frames(range(4), sampling=UniformIndexSampling(4)) == list(range(4))


@pytest.mark.parametrize("strategy", [UniformIndexSampling, UniformProgressSampling])
@pytest.mark.parametrize("count", [True, 0, 1, -2, 2.0, "2"])
def test_sampling_requires_at_least_two_integer_images(strategy, count):
    with pytest.raises(KinematicError, match="integer >= 2"):
        strategy(count)


@pytest.mark.parametrize("sampling", [UniformProgressSampling(3), ArcLengthSampling(3)])
def test_discrete_frames_refuse_off_grid_strategies(sampling):
    with pytest.raises(KinematicError, match="discrete frame sampling requires UniformIndexSampling"):
        sample_path_frames(range(4), sampling=sampling)
    with pytest.raises(KinematicError, match="3 output images from 2 eligible frames"):
        sample_path_frames(range(2), sampling=UniformIndexSampling(3))


def _crystal_path_states():
    crystal = MolecularCrystal(np.eye(3) * 10, [Atoms("He", positions=[[1, 1, 1]])])
    crystal.metadata["test_tag"] = "preserved"
    model = KinematicModel.from_structure(crystal)
    start = model.reference_state()
    root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
    step = np.zeros(tangent_size(model))
    step[root.start + 3] = 4.0
    return model, start, apply_tangent(model, start, step)


def test_index_exports_use_stored_nodes_without_changing_the_path(monkeypatch):
    model, start, end = _crystal_path_states()
    path = interpolate_kinematic(model, start, end, n_images=1000)
    states, lambdas, knots = path.states, path.lambdas, path.control_progress

    def reject_evaluation(*args):
        pytest.fail("index sampling must use stored states")

    monkeypatch.setattr(KinematicPath, "evaluate", reject_evaluation)
    images = path.to_ase_images(sampling=UniformIndexSampling(10))
    indices = list(range(0, 1000, 111))
    assert [frame.info["kinematic_frame_index"] for frame in images] == indices
    for ordinal, (index, image) in enumerate(zip(indices, images, strict=True)):
        np.testing.assert_array_equal(image.positions, path.positions(index))
        assert image.info["path_sampling"] == {
            "strategy": "uniform-index", "requested_frame_count": 1000,
            "stored_frame_count": 1000, "eligible_frame_count": 1000,
            "export_frame_count": 10, "nodes": "output", "require_waypoints": False,
            "export_index": ordinal, "source_index": index, "progress": lambdas[index],
        }

    crystals = path.to_crystal_frames(sampling=UniformIndexSampling(2))
    assert [frame.metadata["path_sampling"]["source_index"] for frame in crystals] == [0, 999]
    assert all(frame.metadata["test_tag"] == "preserved" for frame in crystals)
    assert path.states is states and path.lambdas is lambdas and path.control_progress == knots


def test_progress_export_uses_the_native_partial_interval():
    model, start, end = _crystal_path_states()
    path = path_from_states(model, (start, start, end), lambdas=(0.2, 0.3, 0.8))
    frames = path.to_crystal_frames(sampling=UniformProgressSampling(4))
    progress = np.linspace(0.2, 0.8, 4)
    assert [frame.metadata["path_sampling"]["progress"] for frame in frames] == list(progress)
    assert [frame.metadata["path_sampling"]["source_index"] for frame in frames] == [0, None, None, 2]
    for frame, lam in zip(frames, progress, strict=True):
        np.testing.assert_allclose(frame.to_ase().positions, path.positions_at(lam))
    assert path.n_frames == 3

    with pytest.raises(KinematicError, match="progress sampling and stored-node export"):
        path.to_crystal_frames(nodes="stored", sampling=UniformProgressSampling(4))
    with pytest.raises(KinematicError, match="arc sampling and stored-node export"):
        path.to_ase_images(nodes="stored", sampling=ArcLengthSampling(4))

    discrete_path = SimpleNamespace(model=model, states=path.states, lambdas=path.lambdas)
    with pytest.raises(KinematicError, match="native path evaluator"):
        path_to_ase_images(discrete_path, sampling=UniformProgressSampling(4))

def test_progress_export_matches_floatish_waypoints_without_exact_identity():
    """Stored progress must match schedule samples within tolerance.

    Exact ``float`` dictionary keys miss values such as a stored ``0.1 + 0.2``
    versus a grid entry of ``0.3``, leaving ``source_index is None`` and a false
    ``omits required waypoints`` refusal when roles are present.
    """
    model, start, end = _crystal_path_states()
    stored_progress = 0.1 + 0.2
    assert stored_progress != 0.3
    path = path_from_states(
        model,
        (start, start, end),
        lambdas=(0.0, stored_progress, 1.0),
    )
    schedule = ArcLengthSchedule(
        s_grid=(0.0, 0.3, 1.0),
        total_length=1.0,
        integration_error=0.0,
        chord_cv=0.0,
    )
    frames = path.to_ase_images(sampling=schedule)
    assert [frame.info["path_sampling"]["source_index"] for frame in frames] == [0, 1, 2]
    assert frames[1].info["path_sampling"]["progress"] == 0.3

    # Continuation-style roles are what ``require_waypoints`` consults. Attach them
    # on a thin namespace so the same float miss would refuse under exact-key lookup.
    role_path = SimpleNamespace(
        model=path.model,
        states=path.states,
        lambdas=path.lambdas,
        source=path.source,
        branch_policy=path.branch_policy,
        approximate=path.approximate,
        provenance=dict(path.provenance),
        contact_policy=None,
        node_roles=("output", "waypoint", "output"),
        evaluate=path.evaluate,
        n_frames=path.n_frames,
    )
    kept = path_to_ase_images(role_path, sampling=schedule, require_waypoints=True)
    assert [frame.info["path_sampling"]["source_index"] for frame in kept] == [0, 1, 2]
    assert kept[1].info["kinematic_node_role"] == "waypoint"

