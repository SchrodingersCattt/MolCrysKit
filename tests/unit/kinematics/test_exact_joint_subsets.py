import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.kinematics.decomposition import DecompositionPolicy, FlexibilityPolicy
from molcrys_kit.kinematics.errors import EndpointRepresentationError
from molcrys_kit.kinematics.forward import local_mode_displacements
from molcrys_kit.kinematics.model import KinematicModel


def _pair_with_one_rotated_bridge():
    points = [[0, 0, 0], [1.5, 0, 0], [2.2, 1.33, 0], [3.73, 1.33, 0],
              [4.4, 2.65, 0], [5.9, 2.65, 0], [-.4, .9, .4], [6.3, 3.55, .4]]
    initial = Atoms("C6H2", positions=points)
    initial.set_array(KEY_ATOM_ID, np.asarray([str(index) for index in range(len(points))]))
    moved_edge = ("0", "1")
    reference = KinematicModel.from_structure(
        initial, decomposition=DecompositionPolicy(rotatable_policy="none", force_joints=(moved_edge,))
    )
    values = reference.reference_state().as_array()
    values[reference.layout.slice_for(f"joint:{reference.joints[0].joint_id}")] = 1.5
    final = initial.copy()
    final.positions = reference.forward(reference.state_from_array(values))
    return initial, final, moved_edge


def test_bounded_joint_subset_preserves_forced_bridges_and_reconstructs_endpoint():
    initial, final, moved_edge = _pair_with_one_rotated_bridge()
    decomposition = DecompositionPolicy(force_joints=(moved_edge,))
    fitted = KinematicModel.from_structure_pair(
        initial, final, decomposition=decomposition,
        flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.3,
                                      joint_subset_budget=16),
    )
    report = fitted.provenance["components"][0]["joint_subset_search"]
    assert moved_edge in [tuple(sorted(joint.chemical_anchor)) for joint in fitted.joints]
    assert report["attempts"] <= report["budget"]
    assert report["dropped"]
    assert report["refined_attempts"] == 0
    first, last = fitted.paired_endpoint_states
    np.testing.assert_allclose(fitted.forward(first), initial.positions, atol=1e-8)
    np.testing.assert_allclose(fitted.forward(last), final.positions, atol=1e-8)


def test_bounded_joint_subset_reports_budget_exhaustion_without_switching_models():
    initial, final, _ = _pair_with_one_rotated_bridge()
    # Lengthen a mapped edge beyond what either atom can carry under this cap.
    edge = final.positions[0] - final.positions[1]
    final.positions[0] += .08 * edge / np.linalg.norm(edge)
    with pytest.raises(EndpointRepresentationError, match=r"no bounded joint partition in 1 attempt"):
        KinematicModel.from_structure_pair(
            initial, final, flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.01,
                                                          joint_subset_budget=1),
        )


def test_downstream_atoms_determine_pose_of_degenerate_child():
    initial, final, moved_edge = _pair_with_one_rotated_bridge()
    decomposition = DecompositionPolicy(force_joints=(moved_edge,))
    skeleton = KinematicModel.from_structure(initial, decomposition=decomposition)
    values = skeleton.reference_state().as_array()
    twists = (.75, -.35, .5, -.3, .38)
    for joint, angle in zip(skeleton.joints, twists, strict=True):
        values[skeleton.layout.slice_for(f"joint:{joint.joint_id}")] = angle
    final.positions = skeleton.forward(skeleton.state_from_array(values))
    fitted = KinematicModel.from_structure_pair(
        initial, final, decomposition=decomposition,
        flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.03),
    )
    child = fitted.body(fitted.joints[0].child_body_id)
    assert len(child.atom_ids) == 1  # no angular information about that bond axis
    assert len(fitted.joints) == len(twists)
    diagnostic = next(iter(fitted.provenance["bounded_exact_seed"]["skeleton_fit"].values()))
    assert diagnostic["initial_max_local_displacement_A"] > .5
    assert diagnostic["skeleton_max_position_error_A"] < 1e-7
    assert diagnostic["selected_max_local_displacement_A"] < 1e-7
    np.testing.assert_allclose(fitted.forward(fitted.paired_endpoint_states[1]), final.positions, atol=1e-8)


def test_subset_search_refines_single_declared_partition_before_rejecting_seed():
    initial, final, _ = _pair_with_one_rotated_bridge()
    declared = (("0", "1"), ("1", "2"), ("2", "3"), ("3", "4"), ("4", "5"))
    decomposition = DecompositionPolicy(rotatable_policy="none", force_joints=declared)
    skeleton = KinematicModel.from_structure(initial, decomposition=decomposition)
    values = skeleton.reference_state().as_array()
    twists = (0.75, -0.35, 0.5, -0.3, 0.38)
    for joint, angle in zip(skeleton.joints, twists, strict=True):
        values[skeleton.layout.slice_for(f"joint:{joint.joint_id}")] = angle
    final.positions = skeleton.forward(skeleton.state_from_array(values))
    final.positions[-1] += (0.015, 0.006, -0.004)

    mapping = {atom_id: atom_id for atom_id in skeleton.atom_ids}
    cap = 0.50
    fitted = KinematicModel.from_structure_pair(
        initial,
        final,
        mapping=mapping,
        decomposition=decomposition,
        flexibility=FlexibilityPolicy(
            mode="bounded_exact", max_local_displacement_A=cap, joint_subset_budget=1
        ),
    )
    search = fitted.provenance["components"][0]["joint_subset_search"]
    assert search["attempts"] == search["budget"] == search["refined_attempts"] == 1
    assert search["dropped"] == []
    assert fitted.pair_mapping == mapping
    assert {frozenset(joint.chemical_anchor) for joint in fitted.joints} == set(
        map(frozenset, declared)
    )
    diagnostic = next(
        iter(fitted.provenance["bounded_exact_seed"]["skeleton_fit"].values())
    )
    assert diagnostic["initial_max_local_displacement_A"] > cap
    start, stop = fitted.paired_endpoint_states
    np.testing.assert_allclose(fitted.forward(start), initial.positions, atol=1e-8)
    np.testing.assert_allclose(fitted.forward(stop), final.positions, atol=1e-8)
    realized = local_mode_displacements(fitted, stop)
    assert (
        0.0
        < max(np.linalg.norm(delta, axis=1).max() for delta in realized.values())
        <= cap
    )


def test_transported_pose_reduces_maximum_even_when_least_squares_pose_exceeds_bound():
    start = Atoms("C3", positions=[[0., 0., 0.], [1.5, 0., 0.], [3., 0., 0.]])
    stop = start.copy()
    stop.positions[-1, 0] += .15
    fitted = KinematicModel.from_structure_pair(
        start, stop, decomposition=DecompositionPolicy(rotatable_policy="none"),
        flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.09),
    )
    note = next(iter(fitted.provenance["bounded_exact_seed"]["skeleton_fit"].values()))
    assert note["initial_max_local_displacement_A"] == pytest.approx(.1)
    assert note["refined_transported_poses"]
    assert note["selected_max_local_displacement_A"] == pytest.approx(.075, abs=1e-6)
    np.testing.assert_allclose(fitted.forward(fitted.paired_endpoint_states[1]), stop.positions, atol=1e-8)
