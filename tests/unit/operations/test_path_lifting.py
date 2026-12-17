"""Molecular path lifting, explicit branches and segment geometry.

Every fixture is a small synthetic cell built here: bent three-atom molecules
in cubic, skewed and strained cells. Nothing depends on a published structure.
"""

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation

from molcrys_kit.operations import (
    ArcLengthMetric,
    LiftingConfig,
    LiftingPlan,
    PathLiftingError,
    SegmentConvention,
    lift_path,
)
from molcrys_kit.operations._periodic_path_geometry import nearest_image
from molcrys_kit.structures.crystal import MolecularCrystal

SHAPE = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
CUBE = np.eye(3) * 10.0


def _molecules(centers, cell, pbc=(True, True, True)):
    positions = np.vstack([np.asarray(c, dtype=float) + SHAPE for c in centers])
    return Atoms("OHH" * len(centers), positions=positions, cell=cell, pbc=pbc)


def _wrap_whole_molecules(atoms):
    """Move each molecule by one lattice vector so its first atom is in the cell."""
    wrapped = atoms.copy()
    cell = np.asarray(wrapped.cell[:], dtype=float)
    for start in range(0, len(wrapped), 3):
        fractional = wrapped.positions[start] @ np.linalg.inv(cell)
        shift = (np.floor(fractional) * np.asarray(wrapped.pbc)) @ cell
        wrapped.positions[start : start + 3] -= shift
    return wrapped


def _plan(n_molecules, pbc=(True, True, True)):
    edges = []
    for m in range(n_molecules):
        edges += [(3 * m, 3 * m + 1, (0, 0, 0)), (3 * m, 3 * m + 2, (0, 0, 0))]
    return LiftingPlan.from_edges(3 * n_molecules, edges, pbc)


def _drift(cell, start, step, count):
    return [
        _molecules([np.asarray(start) + k * np.asarray(step)], cell)
        for k in range(count)
    ]


# ---------------------------------------------------------------- plan ------


def test_plan_finds_molecules_and_zero_gauge_for_contiguous_storage():
    plan = _plan(2)
    assert [unit.atom_indices for unit in plan.units] == [(0, 1, 2), (3, 4, 5)]
    assert all(unit.kind == "molecule" for unit in plan.units)
    assert not plan.gauge.any()
    np.testing.assert_array_equal(plan.unit_of_atom, [0, 0, 0, 1, 1, 1])
    assert plan.to_dict()["diagnostics"]["molecule_count"] == 2


def test_gauge_follows_declared_images_of_a_molecule_split_by_a_face():
    # O at x = 9.8, one H stored on the far side of the face.
    atoms = Atoms(
        "OHH",
        positions=[[9.8, 1.0, 1.0], [0.76, 1.0, 1.0], [9.56, 1.93, 1.0]],
        cell=CUBE,
        pbc=True,
    )
    plan = LiftingPlan.from_edges(3, [(0, 1, (1, 0, 0)), (0, 2, (0, 0, 0))])
    np.testing.assert_array_equal(plan.gauge, [[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    lifted = lift_path([atoms], plan)
    positions = lifted.positions(0)
    assert np.linalg.norm(positions[1] - positions[0]) == pytest.approx(0.96)
    # The caller's coordinates are not modified.
    assert atoms.positions[1, 0] == pytest.approx(0.76)


def test_components_with_translation_rank_are_refused_or_lifted_per_atom():
    chain = [(0, 1, (0, 0, 0)), (1, 0, (1, 0, 0))]
    with pytest.raises(PathLiftingError, match="translation rank 1"):
        LiftingPlan.from_edges(2, chain)
    plan = LiftingPlan.from_edges(2, chain, periodic_components="per_atom")
    assert [unit.kind for unit in plan.units] == ["periodic_atom", "periodic_atom"]
    assert [unit.source_rank for unit in plan.units] == [1, 1]
    assert plan.diagnostics["periodic_component_atoms"] == [0, 1]
    assert not plan.gauge.any()


def test_a_cell_face_crossing_loop_is_a_finite_molecule():
    # A closed triangle whose edge images sum to zero is rank 0.
    plan = LiftingPlan.from_edges(
        3, [(0, 1, (0, 0, 0)), (1, 2, (1, 0, 0)), (0, 2, (1, 0, 0))]
    )
    assert plan.units[0].atom_indices == (0, 1, 2)
    np.testing.assert_array_equal(plan.gauge, [[0, 0, 0], [0, 0, 0], [1, 0, 0]])


@pytest.mark.parametrize(
    "edges, pbc, message",
    [
        ([(0, 5, (0, 0, 0))], (True, True, True), "outside"),
        ([(0, 1, (0.5, 0, 0))], (True, True, True), "exact integers"),
        ([(0, 1, (0, 0, 1))], (True, True, False), "non-periodic"),
        ([(0, 0, (0, 0, 0))], (True, True, True), "self edge"),
        ([(0, 1)], (True, True, True), "atom_i, atom_j, image_shift"),
    ],
)
def test_invalid_declared_edges_are_rejected(edges, pbc, message):
    with pytest.raises(PathLiftingError, match=message):
        LiftingPlan.from_edges(3, edges, pbc)


def test_plan_from_crystal_matches_the_crystal_molecules_and_connectivity():
    atoms = _molecules([[2.0, 2.0, 2.0], [6.0, 6.0, 6.0]], CUBE)
    atoms.set_array("molecule_index", np.array([0, 0, 0, 1, 1, 1]))
    atoms.set_array("atom_id", np.arange(6))
    crystal = MolecularCrystal.from_ase_atoms(atoms)
    plan = LiftingPlan.from_crystal(crystal)
    partition = crystal.to_ase().arrays["molecule_index"]
    for unit in plan.units:
        assert len({int(partition[i]) for i in unit.atom_indices}) == 1
    assert len(plan.units) == len(crystal.molecules)
    report = crystal.get_connectivity_report()
    assert all(item.rank == 0 for item in report.components)
    assert plan.diagnostics["edge_count"] == len(crystal.get_bond_records())
    assert not plan.gauge.any()


# ------------------------------------------------------------ lifting -------


def test_wrapped_molecules_are_lifted_to_the_continuous_trajectory():
    step = np.array([1.7, 0.4, -0.3])
    truth = _drift(CUBE, [8.5, 1.0, 0.5], step, 14)
    given = [_wrap_whole_molecules(frame) for frame in truth]
    assert any(
        not np.allclose(a.positions, b.positions) for a, b in zip(given, truth)
    )
    lifted = lift_path(given, _plan(1))
    offset = given[0].positions - truth[0].positions
    for k, frame in enumerate(truth):
        np.testing.assert_allclose(lifted.positions(k), frame.positions + offset, atol=1e-12)
    assert lifted.diagnostics["max_unit_step_A"] == pytest.approx(
        np.linalg.norm(step), abs=1e-9
    )
    assert lifted.diagnostics["max_edge_length_change_A"] < 1e-12
    assert not lifted.pinned and not lifted.ambiguous_steps
    # One integer image per molecule: internal distances never change.
    for k in range(len(given)):
        d = lifted.positions(k)
        assert np.linalg.norm(d[1] - d[0]) == pytest.approx(0.96)


def test_each_molecule_is_lifted_on_its_own_branch():
    step = np.array([[1.9, 0.0, 0.0], [-1.9, 0.0, 0.0]])
    start = np.array([[8.0, 2.0, 2.0], [2.0, 6.0, 6.0]])
    truth = [_molecules(start + k * step, CUBE) for k in range(9)]
    given = [_wrap_whole_molecules(frame) for frame in truth]
    lifted = lift_path(given, _plan(2))
    offset = given[0].positions - truth[0].positions
    for k, frame in enumerate(truth):
        np.testing.assert_allclose(lifted.positions(k), frame.positions + offset, atol=1e-12)
    assert not np.array_equal(lifted.unit_images[-1, 0], lifted.unit_images[-1, 1])


def test_lifting_follows_a_skewed_cell():
    cell = np.array([[10.0, 0.0, 0.0], [4.0, 9.0, 0.0], [1.0, 2.0, 8.0]])
    step = np.array([1.1, 0.8, 0.6])
    truth = _drift(cell, [0.3, 0.2, 0.1], step, 20)
    given = [_wrap_whole_molecules(frame) for frame in truth]
    lifted = lift_path(given, _plan(1))
    offset = given[0].positions - truth[0].positions
    for k, frame in enumerate(truth):
        np.testing.assert_allclose(lifted.positions(k), frame.positions + offset, atol=1e-10)


def test_explicit_end_image_is_kept_not_replaced_by_the_minimum_image():
    start = _molecules([[1.0, 5.0, 5.0]], CUBE)
    end = _molecules([[8.0, 5.0, 5.0]], CUBE)
    plan = _plan(1)
    default = lift_path([start, end], plan)
    np.testing.assert_array_equal(default.unit_images[1, 0], [-1, 0, 0])
    assert np.linalg.norm(default.unit_segment_vectors()[0, 0]) == pytest.approx(3.0)
    pinned = lift_path([start, end], plan, pinned={(1, 0): (0, 0, 0)})
    np.testing.assert_array_equal(pinned.unit_images[1, 0], [0, 0, 0])
    np.testing.assert_allclose(pinned.positions(1), end.positions)
    assert np.linalg.norm(pinned.unit_segment_vectors()[0, 0]) == pytest.approx(7.0)
    assert pinned.pinned == ((1, 0),)
    assert pinned.to_dict()["pinned"] == [[1, 0]]
    # The explicit image is used even where it is far longer than a cell.
    far = lift_path([start, end], plan, pinned={(1, 0): (2, -1, 0)})
    np.testing.assert_allclose(
        far.positions(1), end.positions + np.array([20.0, -10.0, 0.0])
    )


def test_a_pinned_middle_frame_is_the_start_of_the_continuation():
    frames = _drift(CUBE, [1.0, 5.0, 5.0], [1.0, 0.0, 0.0], 6)
    lifted = lift_path(frames, _plan(1), pinned={(2, 0): (3, 0, 0)})
    np.testing.assert_array_equal(lifted.unit_images[2, 0], [3, 0, 0])
    np.testing.assert_array_equal(lifted.unit_images[:, 0], [[0, 0, 0]] * 2 + [[3, 0, 0]] * 4)
    # The jump into the pinned frame is visible, not hidden.
    assert lifted.diagnostics["max_unit_step_A"] == pytest.approx(31.0)


def test_pins_outside_the_plan_are_rejected():
    frames = _drift(CUBE, [1.0, 5.0, 5.0], [1.0, 0.0, 0.0], 3)
    with pytest.raises(PathLiftingError, match="pinned frame"):
        lift_path(frames, _plan(1), pinned={(3, 0): (0, 0, 0)})
    with pytest.raises(PathLiftingError, match="pinned unit"):
        lift_path(frames, _plan(1), pinned={(1, 1): (0, 0, 0)})
    with pytest.raises(PathLiftingError, match="exact integers"):
        lift_path(frames, _plan(1), pinned={(1, 0): (0.5, 0, 0)})
    flat = [frame.copy() for frame in frames]
    for frame in flat:
        frame.pbc = (True, True, False)
    with pytest.raises(PathLiftingError, match="non-periodic"):
        lift_path(flat, _plan(1, (True, True, False)), pinned={(1, 0): (0, 0, 1)})


def test_a_declared_bond_longer_than_half_a_cell_stays_on_its_branch():
    cell = np.diag([4.0, 6.0, 6.0])
    # Bond vector 3.0 A along x: the minimum image would be 1.0 A the other way.
    plan = LiftingPlan.from_edges(2, [(0, 1, (0, 0, 0))])

    def frame(x):
        return Atoms("CC", positions=[[x, 3.0, 3.0], [x + 3.0, 3.0, 3.0]], cell=cell, pbc=True)

    frames = [frame(0.5 + 0.4 * k) for k in range(6)]
    lifted = lift_path(frames, plan)
    for k in range(6):
        positions = lifted.positions(k)
        assert positions[1, 0] - positions[0, 0] == pytest.approx(3.0)
    assert lifted.diagnostics["max_edge_length_change_A"] < 1e-12
    # A minimum-image view of the same bond is the other branch.
    vector, _ = nearest_image(frames[0].positions[1] - frames[0].positions[0], cell, (True,) * 3)
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_the_default_step_is_the_exact_minimum_image_in_skewed_cells():
    rng = np.random.default_rng(7)
    plan = LiftingPlan.from_edges(1, [], (True, True, True))
    for _ in range(40):
        cell = np.diag(rng.uniform(6.0, 9.0, 3)) + rng.uniform(-3.0, 3.0, (3, 3)) * np.tri(3, k=-1)
        first = Atoms("H", positions=[rng.uniform(0, 1, 3) @ cell], cell=cell, pbc=True)
        second = Atoms("H", positions=[rng.uniform(0, 1, 3) @ cell], cell=cell, pbc=True)
        lifted = lift_path([first, second], plan)
        vector, shift = nearest_image(
            second.positions[0] - first.positions[0], cell, (True, True, True)
        )
        if lifted.ambiguous_steps:
            continue
        np.testing.assert_array_equal(lifted.unit_images[1, 0], shift)
        np.testing.assert_allclose(lifted.segment_vectors()[0, 0], vector, atol=1e-10)


def test_ties_are_reported_and_resolve_to_the_smallest_shift():
    plan = _plan(1)
    start = _molecules([[2.0, 5.0, 5.0]], CUBE)
    end = _molecules([[7.0, 5.0, 5.0]], CUBE)  # exactly half a cell away
    lifted = lift_path([start, end], plan)
    assert len(lifted.ambiguous_steps) == 1
    tie = lifted.ambiguous_steps[0]
    assert tie["frame"] == 1 and tie["unit"] == 0
    assert tie["tied_images"] == [[-1, 0, 0], [0, 0, 0]]
    assert tie["chosen"] == [-1, 0, 0]
    assert lifted.to_dict()["ambiguous_steps"][0]["unit"] == 0


def test_a_replaceable_metric_changes_the_choice_and_the_default_does_not():
    plan = _plan(1)
    start = _molecules([[2.0, 5.0, 5.0]], CUBE)
    end = _molecules([[6.0, 5.0, 5.0]], CUBE)  # 4 A one way, 6 A the other
    default = lift_path([start, end], plan)
    np.testing.assert_array_equal(default.unit_images[1, 0], [0, 0, 0])
    same = lift_path([start, end], plan, config=LiftingConfig(metric=ArcLengthMetric()))
    np.testing.assert_array_equal(same.unit_images, default.unit_images)

    def reluctant_in_plus_x(first, second):
        move = second[0] - first[0]
        return float(np.sqrt(np.sum(move**2) + 100.0 * np.sum(np.maximum(move[:, 0], 0.0) ** 2)))

    custom = lift_path(
        [start, end], plan, config=LiftingConfig(metric=reluctant_in_plus_x)
    )
    np.testing.assert_array_equal(custom.unit_images[1, 0], [-1, 0, 0])
    assert custom.config.metric_name == "reluctant_in_plus_x"
    bad = LiftingConfig(metric=lambda a, b: -1.0)
    with pytest.raises(PathLiftingError, match="non-negative scalar"):
        lift_path([start, end], plan, config=bad)


def test_directions_along_a_non_periodic_axis_are_never_imaged():
    pbc = (True, True, False)
    plan = _plan(1, pbc)
    frames = [
        _molecules([[8.0 + 1.5 * k, 2.0, 25.0 - 4.0 * k]], np.diag([10.0, 10.0, 1.0]), pbc)
        for k in range(6)
    ]
    # Wrap with a unit-height box, then declare the slab with an empty third vector.
    given = [_wrap_whole_molecules(frame) for frame in frames]
    for frame in given:
        frame.cell = np.diag([10.0, 10.0, 0.0])
    lifted = lift_path(given, plan)
    assert not lifted.unit_images[:, :, 2].any()
    np.testing.assert_allclose(lifted.positions()[:, :, 2], np.array([f.positions[:, 2] for f in given]))
    assert np.max(np.abs(np.diff(lifted.positions()[:, 0, 0]))) == pytest.approx(1.5)


def test_frames_that_do_not_match_the_plan_are_rejected():
    plan = _plan(1)
    base = _molecules([[1.0, 1.0, 1.0]], CUBE)
    with pytest.raises(PathLiftingError, match="atoms"):
        lift_path([base, _molecules([[1, 1, 1], [5, 5, 5]], CUBE)], plan)
    other = base.copy()
    other.set_chemical_symbols(["N", "H", "H"])
    with pytest.raises(PathLiftingError, match="identical atom order"):
        lift_path([base, other], plan)
    open_box = base.copy()
    open_box.pbc = (True, True, False)
    with pytest.raises(PathLiftingError, match="periodic directions"):
        lift_path([base, open_box], plan)
    broken = base.copy()
    broken.positions[0, 0] = np.nan
    with pytest.raises(PathLiftingError, match="finite"):
        lift_path([base, broken], plan)
    with pytest.raises(PathLiftingError, match="at least 1"):
        lift_path([], plan)
    with pytest.raises(TypeError):
        lift_path([base], "plan")


def test_per_atom_wrapping_is_caught_by_the_bond_length_guard():
    truth = _drift(CUBE, [9.2, 5.0, 5.0], [0.2, 0.0, 0.0], 4)
    broken = [frame.copy() for frame in truth]
    broken[2].positions[1, 0] -= 10.0  # one atom wrapped alone
    report_only = lift_path(broken, _plan(1))
    assert report_only.diagnostics["max_edge_length_change_A"] > 5.0
    with pytest.raises(PathLiftingError, match="split by wrapping"):
        lift_path(broken, _plan(1), config=LiftingConfig(max_edge_length_change_A=0.5))


def test_lifting_an_existing_periodic_path_changes_nothing():
    from molcrys_kit.operations import PeriodicPathConfig, interpolate_periodic_paths

    def crystal(x):
        atoms = _molecules([[x, 5.0, 5.0]], CUBE)
        atoms.set_array("molecule_index", np.zeros(3, dtype=int))
        atoms.set_array("atom_id", np.arange(3))
        return MolecularCrystal.from_ase_atoms(atoms)

    start, end = crystal(2.0), crystal(7.5)
    result = interpolate_periodic_paths(
        start,
        end,
        product_index_by_reactant=[0, 1, 2],
        config=PeriodicPathConfig(n_images=7, max_candidates=2),
    )
    plan = LiftingPlan.from_crystal(start)
    for candidate in result.candidates:
        lifted = lift_path(candidate.images, plan)
        assert not lifted.unit_images.any()
        np.testing.assert_allclose(
            lifted.positions(), [image.positions for image in candidate.images], atol=1e-12
        )


def test_to_atoms_returns_lifted_frames_without_stale_caches():
    truth = _drift(CUBE, [8.0, 5.0, 5.0], [1.5, 0.0, 0.0], 5)
    given = [_wrap_whole_molecules(frame) for frame in truth]
    given[0].info["_molcrys_bond_records"] = ["stale"]
    lifted = lift_path(given, _plan(1))
    frames = lifted.to_atoms()
    assert len(frames) == 5
    for k, frame in enumerate(frames):
        np.testing.assert_allclose(frame.positions, lifted.positions(k))
        np.testing.assert_allclose(frame.cell[:], CUBE)
        assert frame.info["path_lifted"] is True
    assert "_molcrys_bond_records" not in frames[0].info
    assert "_molcrys_bond_records" in given[0].info


# ----------------------------------------------------- segment geometry -----


def _strained(scale_a, scale_b, count=2):
    cells = [CUBE * s for s in np.linspace(scale_a, scale_b, count)]
    return cells


def test_mean_cell_vectors_ignore_a_common_image_and_cartesian_ones_do_not():
    cells = _strained(1.0, 1.1)
    # The same fractional site, written one cell apart in the two frames.
    first = _molecules([[0.2 * 10.0, 3.0, 3.0]], cells[0])
    second = _molecules([[0.2 * 11.0, 3.3, 3.0]], cells[1])
    plan = _plan(1)
    lifted = lift_path([first, second], plan, pinned={(0, 0): (2, 0, 0), (1, 0): (2, 0, 0)})
    mean = lifted.segment_vectors(SegmentConvention.MEAN_CELL)[0]
    cartesian = lifted.segment_vectors(SegmentConvention.CARTESIAN)[0]
    f0 = lifted.fractional[0]
    f1 = lifted.fractional[1]
    np.testing.assert_allclose(mean, (f1 - f0) @ (0.5 * (cells[0] + cells[1])), atol=1e-12)
    # Exact identity: Cartesian = mean-cell + ((f0 + f1) / 2) @ (L1 - L0).
    drift = 0.5 * (f0 + f1) @ (cells[1] - cells[0])
    np.testing.assert_allclose(cartesian, mean + drift, atol=1e-12)
    # The image (2, 0, 0) contributes 2 * (L1 - L0) to the Cartesian vector only.
    unpinned = lift_path([first, second], plan, pinned={(0, 0): (0, 0, 0), (1, 0): (0, 0, 0)})
    np.testing.assert_allclose(unpinned.segment_vectors()[0], mean, atol=1e-12)
    np.testing.assert_allclose(
        cartesian - unpinned.segment_vectors(SegmentConvention.CARTESIAN)[0],
        np.broadcast_to(np.array([2.0, 0.0, 0.0]) @ (cells[1] - cells[0]), cartesian.shape),
        atol=1e-12,
    )


def test_segment_vectors_agree_with_the_cartesian_difference_in_one_cell():
    truth = _drift(CUBE, [1.0, 2.0, 3.0], [0.7, 0.2, -0.4], 5)
    lifted = lift_path(truth, _plan(1))
    expected = np.diff([frame.positions for frame in truth], axis=0)
    for convention in SegmentConvention:
        np.testing.assert_allclose(lifted.segment_vectors(convention), expected, atol=1e-12)
    np.testing.assert_allclose(lifted.cell_steps(), 0.0, atol=1e-15)
    lengths = lifted.segment_lengths()
    np.testing.assert_allclose(lengths, np.linalg.norm(expected.reshape(4, -1), axis=1))


def test_reversing_a_variable_cell_path_negates_every_mean_cell_vector():
    cells = [CUBE, CUBE * 1.08, CUBE * 1.15]
    frames = [
        _molecules([[1.0 + k, 2.0, 3.0 + 0.5 * k]], cell) for k, cell in enumerate(cells)
    ]
    forward = lift_path(frames, _plan(1))
    backward = lift_path(frames[::-1], _plan(1))
    np.testing.assert_allclose(
        forward.segment_vectors(), -backward.segment_vectors()[::-1], atol=1e-12
    )
    np.testing.assert_allclose(
        forward.segment_lengths(), backward.segment_lengths()[::-1], atol=1e-12
    )


def test_cell_steps_are_the_cell_term_of_the_arc_length_metric():
    cells = [CUBE, np.array([[10.5, 0.4, 0.0], [0.2, 10.2, 0.3], [0.0, 0.1, 11.0]])]
    frames = [_molecules([[1.0, 2.0, 3.0 + k]], cell) for k, cell in enumerate(cells)]
    lifted = lift_path(frames, _plan(1))
    step = lifted.cell_steps()[0]
    atomic = lifted.segment_lengths()[0]
    weighted = LiftingConfig(metric=ArcLengthMetric(cell_weight=2.0))
    total = lift_path(frames, _plan(1), config=weighted).segment_lengths()[0]
    assert total**2 == pytest.approx(atomic**2 + (2.0 * np.linalg.norm(step)) ** 2)
    assert np.linalg.norm(step) > 0


def test_the_cell_dependent_metric_is_called_with_the_two_points_of_a_segment():
    seen = []

    def spy(first, second):
        seen.append((first, second))
        return float(np.linalg.norm(second[0] - first[0]))

    cells = [CUBE, CUBE * 1.1]
    frames = [_molecules([[1.0, 2.0, 3.0]], cell) for cell in cells]
    lifted = lift_path(frames, _plan(1), config=LiftingConfig(metric=spy))
    seen.clear()
    lifted.segment_lengths()
    (first, second), = seen
    np.testing.assert_allclose(first[1], cells[0])
    np.testing.assert_allclose(second[1], cells[1])
    mean = 0.5 * (cells[0] + cells[1])
    np.testing.assert_allclose(second[0] - first[0], lifted.segment_vectors()[0])
    np.testing.assert_allclose(first[0], lifted.fractional[0] @ mean)


def test_cells_written_in_different_bases_are_refused():
    first = _molecules([[1.0, 2.0, 3.0]], CUBE)
    # The same cube with its first two vectors exchanged: the mean cell is singular.
    swapped = _molecules([[1.0, 2.0, 3.0]], CUBE[[1, 0, 2]])
    with pytest.raises(PathLiftingError, match="different lattice bases"):
        lift_path([first, swapped], _plan(1))
    # A rotated basis has an invertible mean cell but a large relative change.
    turned = _molecules([[1.0, 2.0, 3.0]], np.array([[0.0, 10.0, 0.0], [-10.0, 0.0, 0.0], [0.0, 0.0, 10.0]]))
    with pytest.raises(PathLiftingError, match="relative change"):
        lift_path([first, turned], _plan(1))
    relaxed = LiftingConfig(max_relative_cell_step=10.0)
    assert lift_path([first, turned], _plan(1), config=relaxed).n_frames == 2


def test_a_strained_cell_keeps_a_unit_on_its_image():
    cells = [CUBE * (1.0 + 0.02 * k) for k in range(8)]
    # The first atom sits at the fixed fractional site (0.9, 0.5, 0.5) while the cell grows.
    frames = [_molecules([np.array([0.9, 0.5, 0.5]) @ cell], cell) for cell in cells]
    lifted = lift_path(frames, _plan(1))
    assert not lifted.unit_images.any()
    # A co-moving atom has no mean-cell vector; its Cartesian vector is the dilation.
    np.testing.assert_allclose(lifted.segment_vectors()[:, 0, :], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        lifted.segment_vectors(SegmentConvention.CARTESIAN)[:, 0, :],
        np.broadcast_to(np.array([0.9, 0.5, 0.5]) * 0.2, (7, 3)),
        atol=1e-12,
    )
    assert np.all(np.linalg.norm(lifted.cell_steps(), axis=(1, 2)) > 0)
    # Lifted one cell over, the molecule is still co-moving: same mean-cell vectors.
    shifted = lift_path(frames, _plan(1), pinned={(0, 0): (3, 0, 0), (1, 0): (3, 0, 0)})
    np.testing.assert_allclose(
        shifted.segment_vectors()[0], lifted.segment_vectors()[0], atol=1e-12
    )


def test_single_frame_paths_have_no_segments():
    lifted = lift_path([_molecules([[1.0, 2.0, 3.0]], CUBE)], _plan(1))
    assert lifted.segment_vectors().shape == (0, 3, 3)
    assert lifted.unit_segment_vectors().shape == (0, 1, 3)
    assert lifted.segment_lengths().shape == (0,)
    assert lifted.cell_steps().shape == (0, 3, 3)
    assert lifted.diagnostics["max_unit_step_A"] == 0.0
    with pytest.raises(PathLiftingError, match="segment index"):
        lifted.segment_points(0)


def test_configuration_is_validated():
    with pytest.raises(PathLiftingError, match="convention"):
        LiftingConfig(convention="oblique")
    assert LiftingConfig(convention="cartesian").convention is SegmentConvention.CARTESIAN
    with pytest.raises(PathLiftingError, match="callable"):
        LiftingConfig(metric=3.0)
    with pytest.raises(PathLiftingError, match="non-negative"):
        LiftingConfig(tie_tolerance=-1.0)
    with pytest.raises(PathLiftingError, match="positive"):
        LiftingConfig(max_relative_cell_step=0.0)
    with pytest.raises(PathLiftingError, match="max_edge_length_change_A"):
        LiftingConfig(max_edge_length_change_A=-1.0)
    with pytest.raises(PathLiftingError, match="periodic_components"):
        LiftingPlan.from_edges(1, [], periodic_components="freeze")


def test_default_margin_follows_the_supplied_basis_not_the_lattice():
    """The same lattice on another basis has a different default margin."""
    from molcrys_kit.operations.path_lifting import _shortest_periodic_vector

    cell = np.array([[10.0, 0.0, 0.0], [6.0, 8.0, 0.0], [0.0, 0.0, 10.0]])
    mask = np.ones(3, dtype=bool)
    original = _shortest_periodic_vector(cell, mask)
    assert original == pytest.approx(10.0)
    # (1, -1, 0) is a shorter lattice vector than any supplied row.
    shorter = np.linalg.norm(cell[0] - cell[1])
    assert shorter < original
    rebased = np.array([[1, -1, 0], [0, 1, 0], [0, 0, 1]], dtype=float) @ cell
    assert _shortest_periodic_vector(rebased, mask) == pytest.approx(shorter)
    assert abs(np.linalg.det(rebased)) == pytest.approx(abs(np.linalg.det(cell)))


@pytest.mark.parametrize("anchor", [0, 10, 50])
def test_cartesian_lifting_takes_the_shortest_step_far_from_the_origin(anchor):
    """The strain drift grows with the image index; the search must follow it."""
    cells = [CUBE, np.diag([10.2, 10.0, 10.0])]
    frames = [_molecules([[1.0, 1.0, 1.0]], cells[0])]
    frames.append(_molecules([[1.1, 1.0, 1.0]], cells[1]))
    plan = _plan(1)
    config = LiftingConfig(convention="cartesian")

    def length(image):
        pins = {(0, 0): (anchor, 0, 0), (1, 0): (image, 0, 0)}
        return lift_path(frames, plan, pinned=pins, config=config).segment_lengths()[0]

    lifted = lift_path(frames, plan, pinned={(0, 0): (anchor, 0, 0)}, config=config)
    best = min(range(anchor - 6, anchor + 7), key=length)
    assert lifted.unit_images[1, 0].tolist() == [best, 0, 0]
    assert lifted.segment_lengths()[0] == pytest.approx(length(best), abs=1e-9)


def _chain_frames(axis_start, axis_end, positions_start, positions_end):
    """Two frames of one molecule in a cell that is periodic along one row."""
    pbc = (True, False, False)
    frames = []
    for axis, positions in ((axis_start, positions_start), (axis_end, positions_end)):
        cell = np.array([axis, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        frames.append(Atoms("OHH", positions=positions, cell=cell, pbc=pbc))
    return frames, _plan(1, pbc)


def test_a_slightly_tilted_one_dimensional_cell_is_not_refused():
    """The canonical open rows of these two nearly equal cells differ."""
    frames, plan = _chain_frames(
        [10.0, 0.0, 1e-3],
        [10.0, 1e-3, 0.0],
        SHAPE + [1.0, 2.0, 3.0],
        SHAPE + [1.1, 2.0, 3.0],
    )
    lifted = lift_path(frames, plan)
    moved = frames[1].positions - frames[0].positions
    np.testing.assert_allclose(lifted.segment_vectors()[0], moved, atol=1e-3)


def _tilt(axis, direction, angle):
    """Rotation that tilts ``axis`` without turning anything about it."""
    normal = np.cross(axis, direction)
    return Rotation.from_rotvec(angle * normal / np.linalg.norm(normal)).as_matrix()


@pytest.mark.parametrize("direction", [[0.0, 1.0, 0.0], [0.0, -0.4, 1.0]])
def test_tilting_a_one_dimensional_frame_rigidly_adds_no_motion(direction):
    axis = np.array([10.0, 0.0, 1e-3])
    rotation = _tilt(axis, direction, 0.2)
    start = SHAPE + [1.0, 2.0, 3.0]
    frames, plan = _chain_frames(axis, axis @ rotation, start, start @ rotation)
    np.testing.assert_allclose(lift_path(frames, plan).segment_vectors(), 0.0, atol=1e-9)


def test_reversing_a_one_dimensional_path_reverses_its_segment():
    axis = np.array([10.0, 0.0, 1e-3])
    rotation = _tilt(axis, [0.0, -0.4, 1.0], 0.2)
    start = SHAPE + [1.0, 2.0, 3.0]
    end = (start + [0.3, -0.2, 0.4]) @ rotation
    forward, plan = _chain_frames(axis, axis @ rotation, start, end)
    backward, _ = _chain_frames(axis @ rotation, axis, end, start)
    np.testing.assert_allclose(
        lift_path(backward, plan).segment_vectors(),
        -lift_path(forward, plan).segment_vectors(),
        atol=1e-9,
    )
