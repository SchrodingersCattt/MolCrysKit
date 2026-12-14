"""Contracts for the CoFrame entry point (``operations.coframe``).

All structures are synthetic. Checks on intermediate frames are *sampled*:
they hold at the returned frames and certify nothing between them.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

import dataclasses

from molcrys_kit.constants.coframe import (
    COFRAME_ENDPOINT_TOLERANCE_A,
    COFRAME_METADATA_KEY,
)
from molcrys_kit.constants.config import ROTATION_ZERO_ANGLE_TOLERANCE_RAD
from molcrys_kit.structures.molecule import _refresh_contiguous_bond_geometry
from molcrys_kit.operations import (
    CoFrameAmbiguousMappingError,
    CoFrameCellError,
    CoFrameConnectivityError,
    CoFrameCorrespondenceError,
    CoFrameEndpointError,
    CoFrameError,
    CoFrameMode,
    CoFrameResidualPolicy,
    CoFrameResidualPolicyError,
    CoFrameStereoError,
    interpolate_coframe,
    interpolate_crystal,
    interpolate_crystal_vc,
    match_molecules,
    match_molecules_vc,
)
from molcrys_kit.operations.path_constraints import SignedVolumeCoordinate
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule
from molcrys_kit.utils.geometry import (
    cart_to_frac,
    frac_to_cart,
    get_rotation_matrix,
)

PBC = (True, True, True)
SKEW = np.array([[9.0, 0.0, 0.0], [1.5, 10.0, 0.0], [0.7, -1.1, 11.0]])
SKEW_END = np.array([[9.6, 0.0, 0.0], [1.1, 10.5, 0.0], [0.4, -0.9, 11.8]])
ORIGIN = np.array([4.0, 4.5, 5.0])

_TETRAHEDRON = np.array(
    [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
) / np.sqrt(3.0)
_ARM_LENGTHS = np.array([1.09, 1.36, 1.77, 1.93])
# One four-coordinate centre with four different substituents: the atom
# mapping is unique and the centre has a definite handedness.
ASYMMETRIC_SYMBOLS = "CHFClBr"
ASYMMETRIC = np.vstack([np.zeros(3), _TETRAHEDRON * _ARM_LENGTHS[:, None]])
WATER = np.array([[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]])


def _molecule(positions, symbols=ASYMMETRIC_SYMBOLS) -> CrystalMolecule:
    return CrystalMolecule(
        Atoms(symbols, positions=np.asarray(positions, dtype=float), pbc=False),
        check_pbc=False,
    )


def _crystal(lattice, *molecules) -> MolecularCrystal:
    return MolecularCrystal(np.asarray(lattice, dtype=float), list(molecules), pbc=PBC)


def _posed(positions, axis, angle, shift):
    """Rotate about the centroid, then translate."""
    unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    rotation = get_rotation_matrix(unit, angle)
    center = positions.mean(axis=0)
    return (positions - center) @ rotation.T + center + np.asarray(shift, dtype=float)


def _deformed(positions=ASYMMETRIC):
    """Stretch one bond and bend another; the bond graph is unchanged."""
    flexible = positions.copy()
    flexible[4] *= 1.05
    flexible[1] += np.array([0.05, -0.08, 0.03])
    return flexible


def _flexible_pair(angle=0.9, lattice_end=None, shift=(0.7, -0.4, 0.2)):
    start = _crystal(SKEW, _molecule(ASYMMETRIC + ORIGIN))
    end_positions = _posed(_deformed() + ORIGIN, [1.0, 2.0, 3.0], angle, shift)
    end = _crystal(SKEW if lattice_end is None else lattice_end, _molecule(end_positions))
    return start, end


def _geometry_bytes(frames) -> bytes:
    parts = []
    for frame in frames:
        parts.append(np.ascontiguousarray(frame.lattice, dtype=float).tobytes())
        for molecule in frame.molecules:
            parts.append(np.ascontiguousarray(molecule.get_positions(), dtype=float).tobytes())
            parts.append("".join(molecule.get_chemical_symbols()).encode())
    return b"".join(parts)


def _error_modulo_lattice(found, target, lattice) -> float:
    """Largest deviation after removing one common lattice translation."""
    delta = np.asarray(found) - np.asarray(target)
    common = delta.mean(axis=0)
    fractional = cart_to_frac(common, lattice)
    remainder = frac_to_cart(fractional - np.round(fractional), lattice)
    return max(
        float(np.max(np.linalg.norm(delta - common, axis=1))),
        float(np.linalg.norm(remainder)),
    )


def _max_step(frames) -> float:
    """Largest sampled per-atom displacement between consecutive frames."""
    largest = 0.0
    for before, after in zip(frames[:-1], frames[1:]):
        for mol_before, mol_after in zip(before.molecules, after.molecules):
            step = mol_after.get_positions() - mol_before.get_positions()
            largest = max(largest, float(np.max(np.linalg.norm(step, axis=1))))
    return largest


def _bond_set(positions, symbols=ASYMMETRIC_SYMBOLS):
    graph = _molecule(positions, symbols).get_graph()
    return {frozenset((int(i), int(j))) for i, j in graph.edges()}


# ── rigid mode: parity with the existing entry points ───────────────────────


@pytest.mark.parametrize("method", ["se3_screw", "com_so3", "slerp"])
@pytest.mark.parametrize("include_endpoints", [True, False])
def test_rigid_fixed_cell_geometry_is_identical_to_interpolate_crystal(
    method, include_endpoints
):
    start, end = _flexible_pair()
    old = interpolate_crystal(
        start, end, method=method, n_images=6, include_endpoints=include_endpoints
    )
    new = interpolate_coframe(
        start, end, mode="rigid", method=method, n_images=6,
        include_endpoints=include_endpoints,
    )
    assert len(new) == len(old) == 6
    assert _geometry_bytes(new) == _geometry_bytes(old)


@pytest.mark.parametrize("include_endpoints", [True, False])
def test_rigid_variable_cell_geometry_is_identical_to_interpolate_crystal_vc(
    include_endpoints,
):
    start, end = _flexible_pair(lattice_end=SKEW_END)
    old = interpolate_crystal_vc(
        start, end, n_images=5, include_endpoints=include_endpoints
    )
    new = interpolate_coframe(
        start, end, variable_cell=True, n_images=5,
        include_endpoints=include_endpoints,
    )
    assert _geometry_bytes(new) == _geometry_bytes(old)


def test_rigid_default_arguments_match_the_existing_defaults():
    start, end = _flexible_pair()
    assert _geometry_bytes(interpolate_coframe(start, end)) == _geometry_bytes(
        interpolate_crystal(start, end)
    )


def test_rigid_partial_selection_and_supplied_matches_are_identical():
    spectator = _molecule(ASYMMETRIC + ORIGIN + np.array([0.0, 4.5, 0.0]))
    start, end = _flexible_pair()
    start = _crystal(SKEW, start.molecules[0], spectator)
    end = _crystal(SKEW, end.molecules[0], spectator)
    matches = match_molecules(start, end)
    old = interpolate_crystal(start, end, molecule_indices=[0], matches=matches, n_images=4)
    new = interpolate_coframe(start, end, molecule_indices=[0], matches=matches, n_images=4)
    assert _geometry_bytes(new) == _geometry_bytes(old)

    start_vc = start
    end_vc = _crystal(SKEW_END, end.molecules[0], spectator)
    vc_matches = match_molecules_vc(start_vc, end_vc)
    old_vc = interpolate_crystal_vc(
        start_vc, end_vc, molecule_indices=[0], matches=vc_matches, n_images=4
    )
    new_vc = interpolate_coframe(
        start_vc, end_vc, variable_cell=True, molecule_indices=[0],
        matches=vc_matches, n_images=4,
    )
    assert _geometry_bytes(new_vc) == _geometry_bytes(old_vc)


def test_rigid_mode_keeps_the_rigid_endpoint_contract():
    """The rigid mode is not upgraded: a deformed end molecule is not reached."""
    start, end = _flexible_pair(lattice_end=SKEW_END)
    frames = interpolate_coframe(start, end, variable_cell=True, n_images=5)
    error = _error_modulo_lattice(
        frames[-1].molecules[0].get_positions(),
        end.molecules[0].get_positions(),
        SKEW_END,
    )
    assert error > 1.0e-2


def test_rigid_mode_refuses_conformational_only_options():
    start, end = _flexible_pair()
    with pytest.raises(CoFrameError, match="not switched implicitly"):
        interpolate_coframe(start, end, residual_policy="linear")
    with pytest.raises(CoFrameError, match="not switched implicitly"):
        interpolate_coframe(start, end, stereo_policy="report")


# ── conformational mode: endpoint reconstruction ────────────────────────────


@pytest.mark.parametrize("method", ["se3_screw", "com_so3", "slerp"])
def test_conformational_fixed_cell_reproduces_both_mapped_endpoints(method):
    start, end = _flexible_pair()
    frames = interpolate_coframe(
        start, end, mode=CoFrameMode.CONFORMATIONAL, method=method, n_images=7
    )
    assert len(frames) == 7
    np.testing.assert_allclose(
        frames[0].molecules[0].get_positions(),
        start.molecules[0].get_positions(),
        atol=COFRAME_ENDPOINT_TOLERANCE_A,
    )
    error = _error_modulo_lattice(
        frames[-1].molecules[0].get_positions(), end.molecules[0].get_positions(), SKEW
    )
    assert error <= COFRAME_ENDPOINT_TOLERANCE_A
    np.testing.assert_allclose(frames[-1].lattice, SKEW, atol=0.0)


def test_conformational_variable_skew_cell_reproduces_both_mapped_endpoints():
    start, end = _flexible_pair(lattice_end=SKEW_END)
    frames = interpolate_coframe(
        start, end, mode="conformational", variable_cell=True, n_images=7
    )
    np.testing.assert_allclose(frames[0].lattice, SKEW, atol=1.0e-10)
    np.testing.assert_allclose(frames[-1].lattice, SKEW_END, atol=1.0e-10)
    np.testing.assert_allclose(
        frames[0].molecules[0].get_positions(),
        start.molecules[0].get_positions(),
        atol=COFRAME_ENDPOINT_TOLERANCE_A,
    )
    error = _error_modulo_lattice(
        frames[-1].molecules[0].get_positions(),
        end.molecules[0].get_positions(),
        SKEW_END,
    )
    assert error <= COFRAME_ENDPOINT_TOLERANCE_A


def test_conformational_and_rigid_agree_when_the_endpoints_are_rigid():
    start = _crystal(SKEW, _molecule(ASYMMETRIC + ORIGIN))
    end = _crystal(
        SKEW, _molecule(_posed(ASYMMETRIC + ORIGIN, [1.0, 2.0, 3.0], 0.9, [0.7, -0.4, 0.2]))
    )
    rigid = interpolate_coframe(start, end, n_images=5)
    flexible = interpolate_coframe(start, end, mode="conformational", n_images=5)
    for frame_rigid, frame_flexible in zip(rigid, flexible):
        np.testing.assert_allclose(
            frame_flexible.molecules[0].get_positions(),
            frame_rigid.molecules[0].get_positions(),
            atol=1.0e-9,
        )


def test_conformational_centre_of_mass_follows_the_rigid_pose_path():
    start, end = _flexible_pair()
    rigid = interpolate_coframe(start, end, method="slerp", n_images=6)
    flexible = interpolate_coframe(
        start, end, mode="conformational", method="slerp", n_images=6
    )
    for frame_rigid, frame_flexible in zip(rigid, flexible):
        np.testing.assert_allclose(
            frame_flexible.molecules[0].get_center_of_mass(),
            frame_rigid.molecules[0].get_center_of_mass(),
            atol=1.0e-9,
        )


def test_conformational_interior_frames_exclude_endpoints_and_keep_the_count():
    start, end = _flexible_pair()
    with_ends = interpolate_coframe(start, end, mode="conformational", n_images=5)
    interior = interpolate_coframe(
        start, end, mode="conformational", n_images=3, include_endpoints=False
    )
    assert len(interior) == 3
    assert _geometry_bytes(interior) == _geometry_bytes(with_ends[1:-1])
    assert interior[0].metadata[COFRAME_METADATA_KEY]["endpoint_max_error_A"] is None


def test_conformational_single_frame_is_the_start_structure():
    start, end = _flexible_pair()
    frames = interpolate_coframe(start, end, mode="conformational", n_images=1)
    assert len(frames) == 1
    np.testing.assert_allclose(
        frames[0].molecules[0].get_positions(),
        start.molecules[0].get_positions(),
        atol=COFRAME_ENDPOINT_TOLERANCE_A,
    )


def test_inputs_are_not_mutated():
    start, end = _flexible_pair(lattice_end=SKEW_END)
    before = (_geometry_bytes([start]), _geometry_bytes([end]), dict(start.metadata))
    interpolate_coframe(start, end, mode="conformational", variable_cell=True, n_images=3)
    assert before == (_geometry_bytes([start]), _geometry_bytes([end]), dict(start.metadata))


# ── rotations near 0 and 180 degrees ────────────────────────────────────────


@pytest.mark.parametrize("angle", [0.0, 1.0e-9, np.pi - 1.0e-4, np.pi - 1.0e-9, np.pi])
@pytest.mark.parametrize("variable_cell", [False, True])
def test_near_degenerate_rotations_stay_endpoint_exact_and_finite(angle, variable_cell):
    start, end = _flexible_pair(
        angle=angle, lattice_end=SKEW_END if variable_cell else None
    )
    frames = interpolate_coframe(
        start, end, mode="conformational", variable_cell=variable_cell, n_images=9
    )
    for frame in frames:
        assert np.all(np.isfinite(frame.molecules[0].get_positions()))
    record = frames[-1].metadata[COFRAME_METADATA_KEY]
    assert record["endpoint_max_error_A"] <= COFRAME_ENDPOINT_TOLERANCE_A


@pytest.mark.parametrize("method", ["se3_screw", "com_so3", "slerp"])
@pytest.mark.parametrize("shift", [(6.0, 8.0, 0.0), (10.0, 0.0, 0.0), (0.5, -0.4, 0.2)])
@pytest.mark.parametrize(
    "angle",
    [1.0e-12, 1.0e-10, 1.0e-9, 5.0e-9, 9.9e-9, 1.0e-8, 1.1e-8, 2.0e-8, 1.0e-7, 1.0e-5, 1.0e-3],
)
def test_a_small_rotation_with_a_large_shift_reaches_the_end_structure_in_rigid_mode(
    angle, shift, method
):
    """Rotation of 1e-8 rad and a 10 A shift: the screw motion must end on the target.

    ``se3_screw`` maps the pose through the SE(3) logarithm and back. The
    translational part of that map multiplied the shift by a matrix whose
    ``[w]x`` term, ``(1 - cos t) / t**2``, is exactly zero for ``t < 1.5e-8``,
    so the end frame missed the end structure by up to 2e-8 A, twice
    ``COFRAME_ENDPOINT_TOLERANCE_A``, for a rotation as small as 1e-8 rad.
    """
    positions = ASYMMETRIC + ORIGIN
    start = _crystal(SKEW, _molecule(positions))
    end = _crystal(SKEW, _molecule(_posed(positions, [1.0, 2.0, 3.0], angle, shift)))
    frames = interpolate_coframe(start, end, mode="rigid", method=method, n_images=5)
    error = _error_modulo_lattice(
        frames[-1].molecules[0].get_positions(), end.molecules[0].get_positions(), SKEW
    )
    assert error <= COFRAME_ENDPOINT_TOLERANCE_A


@pytest.mark.parametrize(
    "variable_cell, method",
    # A variable cell interpolates orientations by quaternion SLERP only.
    [(False, "se3_screw"), (False, "com_so3"), (False, "slerp"), (True, "slerp")],
)
@pytest.mark.parametrize("angle", [1.0e-9, 1.0e-8, 2.0e-8, 1.0e-6])
def test_a_small_rotation_with_a_large_shift_reaches_the_end_structure_when_deformed(
    angle, variable_cell, method
):
    lattice_end = SKEW_END if variable_cell else SKEW
    start, end = _flexible_pair(angle=angle, lattice_end=lattice_end, shift=(6.0, 8.0, 0.0))
    frames = interpolate_coframe(
        start, end, mode="conformational", method=method,
        variable_cell=variable_cell, n_images=5,
    )
    error = _error_modulo_lattice(
        frames[-1].molecules[0].get_positions(), end.molecules[0].get_positions(), lattice_end
    )
    assert error <= COFRAME_ENDPOINT_TOLERANCE_A
    assert (
        frames[-1].metadata[COFRAME_METADATA_KEY]["endpoint_max_error_A"]
        <= COFRAME_ENDPOINT_TOLERANCE_A
    )

def test_half_turn_is_flagged_and_zero_turn_is_not():
    start = _crystal(SKEW, _molecule(ASYMMETRIC + ORIGIN))
    half_turn = _crystal(
        SKEW, _molecule(_posed(ASYMMETRIC + ORIGIN, [1.0, 2.0, 3.0], np.pi, [0.3, 0.0, 0.0]))
    )
    frames = interpolate_coframe(start, half_turn, mode="conformational", n_images=3)
    entry = frames[0].metadata[COFRAME_METADATA_KEY]["correspondence"][0]
    assert entry["rotation_near_pi"] is True
    assert entry["rotation_angle_deg"] == pytest.approx(180.0, abs=1.0e-4)

    still = interpolate_coframe(start, start, mode="conformational", n_images=3)
    entry = still[0].metadata[COFRAME_METADATA_KEY]["correspondence"][0]
    assert entry["rotation_near_pi"] is False
    # A zero turn is the identity to round-off: below the angle that
    # rotation_to_axis_angle reports as zero (it used to be 1.2e-6 deg).
    assert entry["rotation_angle_deg"] <= np.degrees(ROTATION_ZERO_ANGLE_TOLERANCE_RAD)
    assert _max_step(still) <= COFRAME_ENDPOINT_TOLERANCE_A


@pytest.mark.parametrize("method", ["se3_screw", "com_so3", "slerp"])
@pytest.mark.parametrize("seed", range(12))
def test_a_molecule_mapped_onto_itself_survives_coordinate_round_off(method, seed):
    """Two copies that differ by 1e-13 relative noise are a zero turn.

    The fitted rotation is then the identity up to round-off. ``arccos`` of its
    trace cannot resolve angles below 1.5e-8 rad, so the rotation read as a turn
    of that size about an arbitrary axis and the interpolated last frame missed
    the end structure by more than ``COFRAME_ENDPOINT_TOLERANCE_A`` (13 of 40
    origins failed for ``se3_screw`` and ``com_so3``). The outcome must not
    depend on where the molecule sits in the cell.
    """
    rng = np.random.default_rng(seed)
    base = ASYMMETRIC + ORIGIN + rng.uniform(-3.0, 3.0, size=3)
    noise = rng.normal(size=base.shape) * 1.0e-13 * np.abs(base).max()
    start = _crystal(SKEW, _molecule(base))
    end = _crystal(SKEW, _molecule(base + noise))

    frames = interpolate_coframe(
        start, end, mode="conformational", method=method, n_images=3
    )

    entry = frames[0].metadata[COFRAME_METADATA_KEY]["correspondence"][0]
    assert entry["rotation_near_pi"] is False
    assert entry["rotation_angle_deg"] <= np.degrees(ROTATION_ZERO_ANGLE_TOLERANCE_RAD)
    assert _max_step(frames) <= COFRAME_ENDPOINT_TOLERANCE_A
    np.testing.assert_allclose(
        frames[0].molecules[0].get_positions(), base, rtol=0, atol=COFRAME_ENDPOINT_TOLERANCE_A
    )
    np.testing.assert_allclose(
        frames[-1].molecules[0].get_positions(),
        base + noise,
        rtol=0,
        atol=COFRAME_ENDPOINT_TOLERANCE_A,
    )


# ── periodic images ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("variable_cell", [False, True])
def test_periodic_crossing_uses_the_short_image_and_stays_continuous(variable_cell):
    lattice = np.eye(3) * 10.0
    lattice_end = np.eye(3) * 10.5 if variable_cell else lattice
    start = _crystal(lattice, _molecule(ASYMMETRIC + np.array([9.4, 5.0, 5.0])))
    end = _crystal(
        lattice_end,
        _molecule(_posed(_deformed() + np.array([0.5, 5.2, 5.1]), [0.0, 0.0, 1.0], 0.4, [0, 0, 0])),
    )
    frames = interpolate_coframe(
        start, end, mode="conformational", variable_cell=variable_cell, n_images=9
    )
    error = _error_modulo_lattice(
        frames[-1].molecules[0].get_positions(),
        end.molecules[0].get_positions(),
        lattice_end,
    )
    assert error <= COFRAME_ENDPOINT_TOLERANCE_A
    # The end image lies across the cell face, one lattice vector from the input.
    shift = frames[-1].molecules[0].get_positions() - end.molecules[0].get_positions()
    np.testing.assert_allclose(shift, np.tile(lattice_end[0], (5, 1)), atol=1.0e-8)
    # Sampled continuity: no frame-to-frame jump of the order of a cell length.
    assert _max_step(frames) < 1.0


# ── sampled path diagnostics ────────────────────────────────────────────────


def test_sampled_max_step_shrinks_with_the_sampling_density():
    """Sampled discontinuity check: halving the spacing halves the largest step."""
    start, end = _flexible_pair(lattice_end=SKEW_END)
    for variable_cell, final in ((False, _flexible_pair()[1]), (True, end)):
        coarse = interpolate_coframe(
            start, final, mode="conformational", variable_cell=variable_cell, n_images=11
        )
        fine = interpolate_coframe(
            start, final, mode="conformational", variable_cell=variable_cell, n_images=21
        )
        assert _max_step(fine) < 0.6 * _max_step(coarse)
        assert _max_step(coarse) < 1.0


@pytest.mark.parametrize("variable_cell", [False, True])
def test_sampled_frames_keep_the_endpoint_bond_graph(variable_cell):
    """Sampled check only; the residual is not an internal-coordinate constraint."""
    start, end = _flexible_pair(lattice_end=SKEW_END if variable_cell else None)
    reference = _bond_set(start.molecules[0].get_positions())
    assert reference == _bond_set(end.molecules[0].get_positions())
    frames = interpolate_coframe(
        start, end, mode="conformational", variable_cell=variable_cell, n_images=13
    )
    for frame in frames:
        assert _bond_set(frame.molecules[0].get_positions()) == reference


def test_sampled_frames_keep_the_signed_volume_of_the_centre():
    start, end = _flexible_pair()
    frames = interpolate_coframe(start, end, mode="conformational", n_images=13)
    coordinate = SignedVolumeCoordinate(0, 1, 2, 3)
    signs = {
        np.sign(
            coordinate.value_and_gradient(
                frame.molecules[0].get_positions(), np.eye(3), np.zeros(3, dtype=bool)
            )[0]
        )
        for frame in frames
    }
    assert len(signs) == 1
    stereo = frames[0].metadata[COFRAME_METADATA_KEY]["stereo"]
    assert stereo == {
        "policy": "refuse",
        "checked_centers": 1,
        "indeterminate_centers": 0,
        "flipped_centers": [],
    }


def test_sampled_intermolecular_clearance_of_a_two_molecule_path():
    """Sampled clearance at the returned frames; not a continuous certificate."""
    offset = np.array([0.0, 5.0, 0.0])
    start = _crystal(
        SKEW, _molecule(ASYMMETRIC + ORIGIN), _molecule(ASYMMETRIC + ORIGIN + offset)
    )
    end = _crystal(
        SKEW,
        _molecule(_posed(_deformed() + ORIGIN, [1.0, 2.0, 3.0], 0.9, [0.2, 0.0, 0.1])),
        _molecule(_posed(_deformed() + ORIGIN + offset, [3.0, 1.0, 2.0], 0.5, [0.0, 0.2, 0.0])),
    )
    frames = interpolate_coframe(start, end, mode="conformational", n_images=11)
    closest = min(
        float(
            np.min(
                np.linalg.norm(
                    frame.molecules[0].get_positions()[:, None, :]
                    - frame.molecules[1].get_positions()[None, :, :],
                    axis=2,
                )
            )
        )
        for frame in frames
    )
    assert closest > 2.0


# ── non-selected molecules ──────────────────────────────────────────────────


def _two_molecule_pair(lattice_end):
    offset = np.array([0.0, 5.0, 0.0])
    start = _crystal(
        SKEW, _molecule(ASYMMETRIC + ORIGIN), _molecule(ASYMMETRIC + ORIGIN + offset)
    )
    end = _crystal(
        lattice_end,
        _molecule(_posed(_deformed() + ORIGIN, [1.0, 2.0, 3.0], 0.9, [0.2, 0.0, 0.1])),
        _molecule(_posed(_deformed() + ORIGIN + offset, [3.0, 1.0, 2.0], 0.5, [0.0, 0.2, 0.0])),
    )
    return start, end


def test_non_selected_molecules_keep_their_start_geometry_in_a_fixed_cell():
    start, end = _two_molecule_pair(SKEW)
    frames = interpolate_coframe(
        start, end, mode="conformational", molecule_indices=[0], n_images=5
    )
    for frame in frames:
        assert (
            frame.molecules[1].get_positions().tobytes()
            == start.molecules[1].get_positions().tobytes()
        )
    record = frames[-1].metadata[COFRAME_METADATA_KEY]
    assert record["selected_molecules"] == [0]
    assert [item["selected"] for item in record["correspondence"]] == [True, False]
    error = _error_modulo_lattice(
        frames[-1].molecules[0].get_positions(), end.molecules[0].get_positions(), SKEW
    )
    assert error <= COFRAME_ENDPOINT_TOLERANCE_A


def test_non_selected_molecules_track_the_cell_like_the_rigid_variable_cell_path():
    start, end = _two_molecule_pair(SKEW_END)
    flexible = interpolate_coframe(
        start, end, mode="conformational", variable_cell=True,
        molecule_indices=[0], n_images=5,
    )
    rigid = interpolate_crystal_vc(start, end, molecule_indices=[0], n_images=5)
    for frame_flexible, frame_rigid in zip(flexible, rigid):
        assert (
            frame_flexible.molecules[1].get_positions().tobytes()
            == frame_rigid.molecules[1].get_positions().tobytes()
        )
    # The spectator is carried with the cell, not moved onto the end structure.
    assert not np.allclose(
        flexible[-1].molecules[1].get_positions(),
        end.molecules[1].get_positions(),
        atol=1.0e-3,
    )


def test_unknown_molecule_index_is_refused():
    start, end = _flexible_pair()
    with pytest.raises(CoFrameCorrespondenceError, match="Unknown molecule indices"):
        interpolate_coframe(start, end, molecule_indices=[7])


# ── correspondence: ambiguity and explicit mappings ─────────────────────────


def _water_pair():
    lattice = np.eye(3) * 8.0
    start = _crystal(lattice, _molecule(WATER + 3.0, "OHH"))
    end = _crystal(
        lattice, _molecule(_posed(WATER + 3.0, [0.0, 0.0, 1.0], 0.5, [0.2, 0.0, 0.0]), "OHH")
    )
    return start, end


def test_ambiguous_atom_mapping_is_refused_in_conformational_mode():
    start, end = _water_pair()
    with pytest.raises(CoFrameAmbiguousMappingError, match="other atom mapping"):
        interpolate_coframe(start, end, mode="conformational")
    # The rigid mode keeps the behaviour of the existing matcher.
    assert len(interpolate_coframe(start, end, n_images=3)) == 3


@pytest.mark.parametrize("order", [[0, 1, 2], [0, 2, 1]])
def test_explicit_atom_mapping_resolves_an_ambiguous_molecule(order):
    start, end = _water_pair()
    frames = interpolate_coframe(
        start, end, mode="conformational", atom_mappings={0: order}, n_images=5
    )
    entry = frames[-1].metadata[COFRAME_METADATA_KEY]["correspondence"][0]
    assert entry["atom_mapping"] == order
    assert entry["source"] == "caller"
    np.testing.assert_allclose(
        frames[-1].molecules[0].get_positions(),
        end.molecules[0].get_positions()[order],
        atol=COFRAME_ENDPOINT_TOLERANCE_A,
    )


def test_supplied_matches_are_used_as_given():
    start, end = _water_pair()
    matches = match_molecules(start, end)
    frames = interpolate_coframe(start, end, mode="conformational", matches=matches, n_images=3)
    entry = frames[0].metadata[COFRAME_METADATA_KEY]["correspondence"][0]
    assert entry["source"] == "caller"
    assert entry["atom_mapping"] == [int(value) for value in matches[0].atom_mapping]


def test_truncated_mapping_search_is_refused():
    methane = np.vstack([np.zeros(3), _TETRAHEDRON * 1.09])
    lattice = np.eye(3) * 8.0
    start = _crystal(lattice, _molecule(methane + 3.0, "CHHHH"))
    end = _crystal(
        lattice, _molecule(_posed(methane + 3.0, [1.0, 2.0, 3.0], 0.2, [0.1, 0.0, 0.0]), "CHHHH")
    )
    with pytest.raises(CoFrameAmbiguousMappingError, match="max_isomorphisms=4"):
        interpolate_coframe(start, end, mode="conformational", max_isomorphisms=4)


@pytest.mark.parametrize(
    "mapping, message",
    [
        ({0: [0, 1, 1]}, "permutation"),
        ({0: [1, 0, 2]}, "different elements"),
        ({3: [0, 1, 2]}, "has no match"),
    ],
)
def test_malformed_atom_mappings_are_refused(mapping, message):
    start, end = _water_pair()
    with pytest.raises(CoFrameCorrespondenceError, match=message):
        interpolate_coframe(start, end, mode="conformational", atom_mappings=mapping)


def test_wrong_match_type_and_missing_assignment_are_refused():
    start, end = _flexible_pair(lattice_end=SKEW_END)
    with pytest.raises(CoFrameCorrespondenceError, match="VCMoleculeMatch"):
        interpolate_coframe(
            start, end, variable_cell=True, matches=match_molecules(start, start)
        )
    other = _crystal(SKEW, _molecule(WATER + 3.0, "OHH"))
    with pytest.raises(CoFrameCorrespondenceError, match="No unmatched molecule"):
        interpolate_coframe(start, other)


# ── connectivity and stereochemistry ────────────────────────────────────────


def test_incompatible_connectivity_is_refused():
    start, _ = _flexible_pair()
    broken = ASYMMETRIC.copy()
    broken[4] *= 2.2  # the C-Br contact is no longer a bond
    end = _crystal(SKEW, _molecule(broken + ORIGIN))
    assert _bond_set(broken) != _bond_set(ASYMMETRIC)
    with pytest.raises(CoFrameConnectivityError, match="different bond graphs"):
        interpolate_coframe(start, end, mode="conformational")


def test_inverted_centre_is_refused_by_default_and_reported_on_request():
    start = _crystal(SKEW, _molecule(ASYMMETRIC + ORIGIN))
    mirrored = ASYMMETRIC.copy()
    mirrored[:, 0] *= -1.0
    end = _crystal(SKEW, _molecule(mirrored + ORIGIN))
    with pytest.raises(CoFrameStereoError, match="opposite signed volume"):
        interpolate_coframe(start, end, mode="conformational")

    frames = interpolate_coframe(
        start, end, mode="conformational", stereo_policy="report", n_images=5
    )
    stereo = frames[0].metadata[COFRAME_METADATA_KEY]["stereo"]
    assert stereo["policy"] == "report"
    assert stereo["flipped_centers"] == [[0, 0]]
    error = _error_modulo_lattice(
        frames[-1].molecules[0].get_positions(), end.molecules[0].get_positions(), SKEW
    )
    assert error <= COFRAME_ENDPOINT_TOLERANCE_A


def test_planar_four_coordinate_centre_is_indeterminate_not_compared():
    square = np.array(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-1.6, 0.0, 0.0], [0.0, 1.8, 0.0], [0.0, -1.9, 0.0]]
    )
    start = _crystal(SKEW, _molecule(square + ORIGIN))
    end = _crystal(SKEW, _molecule(_posed(square + ORIGIN, [0.0, 0.0, 1.0], 0.3, [0.1, 0, 0])))
    frames = interpolate_coframe(start, end, mode="conformational", n_images=3)
    stereo = frames[0].metadata[COFRAME_METADATA_KEY]["stereo"]
    assert stereo["checked_centers"] == 0
    assert stereo["indeterminate_centers"] == 1


# ── cells ───────────────────────────────────────────────────────────────────


def test_different_lattices_require_an_explicit_variable_cell_request():
    start, end = _flexible_pair(lattice_end=SKEW_END)
    for mode in ("rigid", "conformational"):
        with pytest.raises(CoFrameCellError, match="variable_cell=True"):
            interpolate_coframe(start, end, mode=mode)


def test_invalid_cells_are_refused():
    start, end = _flexible_pair()
    singular = SKEW.copy()
    singular[2] = singular[0]
    not_finite = SKEW.copy()
    not_finite[1, 1] = np.nan
    for lattice, message in ((singular, "singular"), (not_finite, "finite")):
        bad = _crystal(SKEW, end.molecules[0])
        bad.lattice = lattice
        with pytest.raises(CoFrameCellError, match=message):
            interpolate_coframe(start, bad, variable_cell=True)

    mirrored = SKEW_END.copy()
    mirrored[0] *= -1.0
    left_handed = _crystal(mirrored, end.molecules[0])
    with pytest.raises(CoFrameCellError, match="non-positive determinant"):
        interpolate_coframe(start, left_handed, variable_cell=True)

    slab = MolecularCrystal(SKEW, [end.molecules[0]], pbc=(True, True, False))
    with pytest.raises(CoFrameCellError, match="periodic directions"):
        interpolate_coframe(start, slab)


# ── options, policies, and metadata ─────────────────────────────────────────


def test_unknown_options_are_refused_by_name():
    start, end = _flexible_pair()
    with pytest.raises(CoFrameError, match="Unknown CoFrame mode"):
        interpolate_coframe(start, end, mode="flexible")
    with pytest.raises(CoFrameError, match="Unknown interpolation method"):
        interpolate_coframe(start, end, method="cartesian")
    with pytest.raises(CoFrameError, match="Unknown residual policy"):
        interpolate_coframe(start, end, mode="conformational", residual_policy="cubic")
    with pytest.raises(CoFrameError, match="Unknown stereo policy"):
        interpolate_coframe(start, end, mode="conformational", stereo_policy="ignore")
    with pytest.raises(CoFrameError, match="SLERP only"):
        interpolate_coframe(start, end, variable_cell=True, method="se3_screw")
    with pytest.raises(CoFrameError, match="True or False"):
        interpolate_coframe(start, end, variable_cell="yes")
    with pytest.raises(ValueError, match="n_images"):
        interpolate_coframe(start, end, n_images=0)


def test_named_errors_remain_value_errors():
    for error in (
        CoFrameAmbiguousMappingError,
        CoFrameCellError,
        CoFrameConnectivityError,
        CoFrameCorrespondenceError,
        CoFrameEndpointError,
        CoFrameResidualPolicyError,
        CoFrameStereoError,
    ):
        assert issubclass(error, CoFrameError)
    assert issubclass(CoFrameError, ValueError)
    assert issubclass(CoFrameAmbiguousMappingError, CoFrameCorrespondenceError)


def test_callable_residual_policy_replaces_the_schedule_not_the_endpoints():
    start, end = _flexible_pair()

    def smoothstep(context):
        residual = context.target - context.reference

        def shape(lam):
            return context.reference + (3.0 * lam**2 - 2.0 * lam**3) * residual

        return shape

    linear = interpolate_coframe(
        start, end, mode="conformational",
        residual_policy=CoFrameResidualPolicy.LINEAR, n_images=5,
    )
    custom = interpolate_coframe(
        start, end, mode="conformational", residual_policy=smoothstep, n_images=5
    )
    record = custom[0].metadata[COFRAME_METADATA_KEY]
    assert record["residual_policy"].startswith("callable:")
    assert record["residual_policy"].endswith("smoothstep")
    assert linear[0].metadata[COFRAME_METADATA_KEY]["residual_policy"] == "linear"
    for index in (0, 2, 4):  # smoothstep(lam) == lam at 0, 1/2, and 1
        np.testing.assert_allclose(
            custom[index].molecules[0].get_positions(),
            linear[index].molecules[0].get_positions(),
            atol=1.0e-9,
        )
    assert not np.allclose(
        custom[1].molecules[0].get_positions(),
        linear[1].molecules[0].get_positions(),
        atol=1.0e-4,
    )


def test_residual_policy_that_misses_the_endpoint_is_reported():
    start, end = _flexible_pair()

    def frozen(context):
        return lambda lam: context.reference

    with pytest.raises(CoFrameResidualPolicyError, match="misses the mapped end shape"):
        interpolate_coframe(start, end, mode="conformational", residual_policy=frozen)
    # The contract does not depend on endpoint frames being generated.
    with pytest.raises(CoFrameResidualPolicyError, match="molecule 0 at path parameter 1"):
        interpolate_coframe(
            start, end, mode="conformational", residual_policy=frozen,
            include_endpoints=False,
        )

    def wrong_start(context):
        return lambda lam: context.target

    with pytest.raises(CoFrameResidualPolicyError, match="misses the start shape"):
        interpolate_coframe(
            start, end, mode="conformational", residual_policy=wrong_start,
            include_endpoints=False,
        )

    def malformed(context):
        return lambda lam: context.reference[:2]

    with pytest.raises(CoFrameResidualPolicyError, match="invalid shape"):
        interpolate_coframe(start, end, mode="conformational", residual_policy=malformed)
    with pytest.raises(CoFrameResidualPolicyError, match="must return a function"):
        interpolate_coframe(
            start, end, mode="conformational", residual_policy=lambda context: None
        )
    assert issubclass(CoFrameResidualPolicyError, CoFrameError)
    assert not issubclass(CoFrameResidualPolicyError, CoFrameEndpointError)


def test_residual_policy_is_checked_at_every_sampled_path_parameter():
    start, end = _flexible_pair()

    def interior_nan(context):
        residual = context.target - context.reference

        def shape(lam):
            if 0.0 < lam < 1.0:
                return np.full_like(context.reference, np.nan)
            return context.reference + lam * residual

        return shape

    for include_endpoints in (True, False):
        with pytest.raises(
            CoFrameResidualPolicyError, match="invalid shape for molecule 0 at path parameter 0.25"
        ):
            interpolate_coframe(
                start, end, mode="conformational", residual_policy=interior_nan,
                n_images=5 if include_endpoints else 3,
                include_endpoints=include_endpoints,
            )


def test_residual_policy_must_keep_the_mass_weighted_centre():
    start, end = _flexible_pair()

    def drifting(context):
        residual = context.target - context.reference

        def shape(lam):
            bump = np.array([0.3, 0.0, 0.0]) * lam * (1.0 - lam)
            return context.reference + lam * residual + bump

        return shape

    with pytest.raises(
        CoFrameResidualPolicyError, match="mass-weighted centre .* molecule 0 at path parameter 0.5"
    ):
        interpolate_coframe(
            start, end, mode="conformational", residual_policy=drifting, n_images=3
        )


@pytest.mark.parametrize(
    "mode, variable_cell, algorithm, method",
    [
        ("rigid", False, "CoFrame", "se3_screw"),
        ("conformational", False, "CoFrame", "se3_screw"),
        ("rigid", True, "VC-CoFrame", "slerp"),
        ("conformational", True, "VC-CoFrame", "slerp"),
    ],
)
def test_metadata_records_algorithm_mode_and_correspondence(
    mode, variable_cell, algorithm, method
):
    start, end = _flexible_pair(lattice_end=SKEW_END if variable_cell else None)
    start.metadata["caller_tag"] = "kept"
    frames = interpolate_coframe(
        start, end, mode=mode, variable_cell=variable_cell, n_images=4
    )
    for index, frame in enumerate(frames):
        record = frame.metadata[COFRAME_METADATA_KEY]
        assert record["algorithm"] == algorithm
        assert record["mode"] == mode
        assert record["variable_cell"] is variable_cell
        assert record["rigid_method"] == method
        assert record["frame_index"] == index
        assert record["path_parameter"] == pytest.approx(index / 3.0)
        assert record["n_images"] == 4 and record["include_endpoints"] is True
        assert record["selected_molecules"] == [0]
        (entry,) = record["correspondence"]
        assert (entry["molecule_start"], entry["molecule_end"]) == (0, 0)
        assert entry["atom_mapping"] == [0, 1, 2, 3, 4]
        assert entry["source"] == "matcher"
        assert ("stereo" in record) == (mode == "conformational")
        assert record["residual_policy"] == ("linear" if mode == "conformational" else None)
    # Records are independent per frame, and fixed-cell frames keep caller metadata.
    frames[0].metadata[COFRAME_METADATA_KEY]["correspondence"][0]["atom_mapping"].append(9)
    assert frames[1].metadata[COFRAME_METADATA_KEY]["correspondence"][0]["atom_mapping"] == [
        0, 1, 2, 3, 4,
    ]
    if not variable_cell:
        assert frames[0].metadata["caller_tag"] == "kept"
    assert COFRAME_METADATA_KEY not in start.metadata


def test_metadata_survives_an_ase_round_trip_as_plain_data():
    import json

    start, end = _flexible_pair()
    frame = interpolate_coframe(start, end, mode="conformational", n_images=3)[1]
    record = frame.to_ase().info[COFRAME_METADATA_KEY]
    assert json.loads(json.dumps(record)) == record


# ── caller-supplied correspondence is still validated ───────────────────────


@pytest.mark.parametrize("mode", ["rigid", "conformational"])
@pytest.mark.parametrize("variable_cell", [False, True])
def test_supplied_matches_rules(mode, variable_cell):
    start, end = _two_molecule_pair(SKEW_END if variable_cell else SKEW)
    matcher = match_molecules_vc if variable_cell else match_molecules
    matches = matcher(start, end)

    def run(**options):
        return interpolate_coframe(
            start, end, mode=mode, variable_cell=variable_cell, n_images=3, **options
        )

    automatic = run()
    complete = run(matches=matches)
    assert _geometry_bytes(complete) == _geometry_bytes(automatic)
    assert {
        item["source"] for item in complete[0].metadata[COFRAME_METADATA_KEY]["correspondence"]
    } == {"caller"}

    with pytest.raises(CoFrameCorrespondenceError, match="matches is empty"):
        run(matches=[])
    with pytest.raises(CoFrameCorrespondenceError, match=r"do not cover molecules \[1\]"):
        run(matches=matches[:1])
    with pytest.raises(CoFrameCorrespondenceError, match="Unknown molecule indices"):
        run(matches=matches[:1], molecule_indices=[1])
    with pytest.raises(CoFrameCorrespondenceError, match="at most once"):
        run(matches=[matches[0], matches[0]])

    partial = run(matches=matches[:1], molecule_indices=[0])
    record = partial[0].metadata[COFRAME_METADATA_KEY]
    assert record["selected_molecules"] == [0]
    assert [item["molecule_start"] for item in record["correspondence"]] == [0]

    repeated = dataclasses.replace(matches[0], atom_mapping=np.array([0, 1, 1, 3, 4]))
    with pytest.raises(CoFrameCorrespondenceError, match="permutation"):
        run(matches=[repeated, matches[1]])
    swapped = dataclasses.replace(matches[0], atom_mapping=np.array([1, 0, 2, 3, 4]))
    with pytest.raises(CoFrameCorrespondenceError, match="different elements"):
        run(matches=[swapped, matches[1]])
    # A match that is not selected is validated as well.
    with pytest.raises(CoFrameCorrespondenceError, match="different elements"):
        run(matches=[matches[0], dataclasses.replace(matches[1], atom_mapping=swapped.atom_mapping)],
            molecule_indices=[0])
    with pytest.raises(CoFrameCorrespondenceError, match="different elements"):
        run(atom_mappings={0: [1, 0, 2, 3, 4]})
    with pytest.raises(CoFrameCorrespondenceError, match="permutation"):
        run(atom_mappings={0: [0, 1, 2, 3]})


# ── cached bond geometry follows the coordinates ────────────────────────────


def _with_bond_records(positions, lattice):
    """A molecule with a cell, edge vectors, and explicit signed bond records.

    The last record is a contact to the next cell along b, which the simple
    bond graph cannot hold.
    """
    molecule = CrystalMolecule(
        Atoms(ASYMMETRIC_SYMBOLS, positions=positions, cell=lattice, pbc=True),
        check_pbc=False,
    )
    molecule.get_graph()
    _refresh_contiguous_bond_geometry(molecule)
    images = np.floor(cart_to_frac(positions, lattice) + 1.0e-12).astype(int)
    records = []
    for left, right, extra in [(0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 4, 0), (1, 4, 1)]:
        shift = images[right] - images[left] + np.array([0, extra, 0])
        vector = positions[right] - positions[left] + np.array([0, extra, 0]) @ lattice
        records.append(
            {
                "left": left,
                "right": right,
                "right_image_shift": [int(value) for value in shift],
                "vector": [float(value) for value in vector],
                "role": "covalent" if not extra else "contact",
            }
        )
    molecule.info["bond_records"] = records
    for name, column in zip(("frac_x", "frac_y", "frac_z"), cart_to_frac(positions, lattice).T):
        molecule.set_array(name, column.copy())
    return molecule, images


def _assert_bond_geometry_matches(frame_molecule, start_molecule, start_images, lattice):
    positions = frame_molecule.get_positions()
    start_graph = start_molecule.get_graph()
    graph = frame_molecule.get_graph()
    assert {frozenset(edge) for edge in graph.edges()} == {
        frozenset(edge) for edge in start_graph.edges()
    }
    for atom_i, atom_j, data in graph.edges(data=True):
        left, right = sorted((int(atom_i), int(atom_j)))
        assert set(data) == set(start_graph.edges[atom_i, atom_j])
        np.testing.assert_allclose(data["vector"], positions[right] - positions[left], atol=1e-10)
        assert data["distance"] == pytest.approx(
            np.linalg.norm(positions[right] - positions[left]), abs=1e-10
        )
        assert not np.any(data["image_shift"])
    records = frame_molecule.info["bond_records"]
    start_records = start_molecule.info["bond_records"]
    assert len(records) == len(start_records)
    for record, original in zip(records, start_records):
        assert (record["left"], record["right"], record["role"]) == (
            original["left"], original["right"], original["role"],
        )
        assert record["right_image_shift"] == original["right_image_shift"]
        left, right = record["left"], record["right"]
        extra = (
            np.asarray(record["right_image_shift"])
            - (start_images[right] - start_images[left])
        )
        np.testing.assert_allclose(
            record["vector"],
            positions[right] - positions[left] + extra @ np.asarray(lattice),
            atol=1e-10,
        )
    for name in ("frac_x", "frac_y", "frac_z"):
        assert name not in frame_molecule.arrays


@pytest.mark.parametrize("mode", ["rigid", "conformational"])
@pytest.mark.parametrize("variable_cell", [False, True])
def test_cached_bond_geometry_follows_a_molecule_across_a_cell_face(mode, variable_cell):
    lattice = np.eye(3) * 10.0
    lattice_end = np.diag([10.6, 10.3, 9.8]) if variable_cell else lattice
    # The molecule straddles the x = 10 face at the start and ends inside the
    # next cell, so the per-atom lattice images change along the path.
    start_positions = ASYMMETRIC + np.array([9.6, 5.0, 5.0])
    end_positions = _posed(
        _deformed() + np.array([11.9, 5.3, 5.2]), [1.0, 2.0, 3.0], 1.1, [0.0, 0.0, 0.0]
    )
    start_molecule, images = _with_bond_records(start_positions, lattice)
    assert len({tuple(row) for row in images}) > 1
    start = _crystal(lattice, start_molecule)
    end = _crystal(lattice_end, _molecule(end_positions))
    before = [dict(record) for record in start.molecules[0].info["bond_records"]]

    frames = interpolate_coframe(
        start, end, mode=mode, variable_cell=variable_cell, n_images=5
    )
    for frame in frames:
        molecule = frame.molecules[0]
        _assert_bond_geometry_matches(molecule, start.molecules[0], images, frame.lattice)
        if variable_cell:
            np.testing.assert_allclose(np.asarray(molecule.get_cell()), frame.lattice, atol=1e-12)
    moved = frames[-1].molecules[0]
    assert not np.allclose(
        moved.info["bond_records"][0]["vector"], before[0]["vector"], atol=1e-3
    )
    final_images = np.floor(cart_to_frac(moved.get_positions(), lattice_end) + 1e-12).astype(int)
    assert not np.array_equal(final_images, images)
    # The start crystal is untouched.
    assert start.molecules[0].info["bond_records"] == before
    assert "frac_x" in start.molecules[0].arrays


@pytest.mark.parametrize("mode", ["rigid", "conformational"])
@pytest.mark.parametrize("variable_cell", [False, True])
def test_bond_refresh_adds_no_records_the_start_molecule_lacks(mode, variable_cell):
    start, end = _flexible_pair(lattice_end=SKEW_END if variable_cell else None)
    start_graph = start.molecules[0].get_graph()
    assert "bond_records" not in start.molecules[0].info
    frames = interpolate_coframe(
        start, end, mode=mode, variable_cell=variable_cell, n_images=4
    )
    for frame in frames:
        molecule = frame.molecules[0]
        positions = molecule.get_positions()
        assert "bond_records" not in molecule.info
        graph = molecule.get_graph()
        assert {frozenset(edge) for edge in graph.edges()} == {
            frozenset(edge) for edge in start_graph.edges()
        }
        for atom_i, atom_j, data in graph.edges(data=True):
            assert set(data) == set(start_graph[atom_i][atom_j]) == {"distance", "role"}
            assert data["role"] == start_graph[atom_i][atom_j]["role"]
            assert data["distance"] == pytest.approx(
                np.linalg.norm(positions[atom_i] - positions[atom_j]), abs=1e-10
            )
    if mode == "conformational":
        stretched = frames[-1].molecules[0].get_graph().edges[0, 4]["distance"]
        assert stretched == pytest.approx(1.05 * _ARM_LENGTHS[3], abs=1e-8)


@pytest.mark.parametrize("mode", ["rigid", "conformational"])
@pytest.mark.parametrize("variable_cell", [False, True])
def test_full_path_needs_a_bijection_between_start_and_end_molecules(mode, variable_cell):
    lattice_end = SKEW_END if variable_cell else SKEW
    start, end = _two_molecule_pair(lattice_end)
    matcher = match_molecules_vc if variable_cell else match_molecules
    matches = matcher(start, end)
    extra = _molecule(ASYMMETRIC + ORIGIN + np.array([0.0, 2.5, 4.0]))
    larger_end = _crystal(lattice_end, *end.molecules, extra)

    def run(**options):
        return interpolate_coframe(
            start, larger_end, mode=mode, variable_cell=variable_cell, n_images=3,
            **options,
        )

    # Caller matches cover every start molecule but leave end molecule 2 unpaired.
    with pytest.raises(CoFrameCorrespondenceError, match=r"do not cover end molecules \[2\]"):
        run(matches=matches)
    # The automatic matchers require equal molecule counts, with or without a selection.
    with pytest.raises(CoFrameCorrespondenceError, match="same number of molecules"):
        run()
    with pytest.raises(CoFrameCorrespondenceError, match="same number of molecules"):
        run(molecule_indices=[0])
    # An explicit selection allows a partial correspondence.
    partial = run(matches=matches, molecule_indices=[0, 1])
    reference = interpolate_coframe(
        start, end, mode=mode, variable_cell=variable_cell, n_images=3, matches=matches
    )
    assert _geometry_bytes(partial) == _geometry_bytes(reference)
    assert len(partial[0].molecules) == 2
    # An end molecule is never paired twice, selection or not.
    reused = [matches[0], dataclasses.replace(matches[1], idx_b=matches[0].idx_b)]
    for options in ({}, {"molecule_indices": [0]}, {"molecule_indices": [0, 1]}):
        with pytest.raises(CoFrameCorrespondenceError, match="at most once"):
            run(matches=reused, **options)
