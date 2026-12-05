import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.kinematics.decomposition import DecompositionPolicy, FlexibilityPolicy
from molcrys_kit.kinematics.errors import EndpointRepresentationError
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
    with pytest.raises(EndpointRepresentationError, match="local displacement"):
        KinematicModel.from_structure_pair(
            initial, final, decomposition=decomposition,
            flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.3),
        )
    fitted = KinematicModel.from_structure_pair(
        initial, final, decomposition=decomposition,
        flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.3,
                                      joint_subset_budget=16),
    )
    report = fitted.provenance["components"][0]["joint_subset_search"]
    assert moved_edge in [tuple(sorted(joint.chemical_anchor)) for joint in fitted.joints]
    assert report["attempts"] <= report["budget"]
    assert report["dropped"]
    first, last = fitted.paired_endpoint_states
    np.testing.assert_allclose(fitted.forward(first), initial.positions, atol=1e-8)
    np.testing.assert_allclose(fitted.forward(last), final.positions, atol=1e-8)


def test_bounded_joint_subset_reports_budget_exhaustion_without_switching_models():
    initial, final, _ = _pair_with_one_rotated_bridge()
    with pytest.raises(EndpointRepresentationError, match=r"no bounded joint partition in 1 attempt"):
        KinematicModel.from_structure_pair(
            initial, final, flexibility=FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.3,
                                                          joint_subset_budget=1),
        )
