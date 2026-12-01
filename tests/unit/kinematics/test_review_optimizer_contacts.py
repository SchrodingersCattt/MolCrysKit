"""Review regressions for the periodic contact screen (P1-4a / P1-4b).

Two defects are pinned here:

* the frozen pair/image list used a minimum-image displacement to *enumerate*
  offsets and the raw displacement to *evaluate* them, so a listed offset could
  describe one image while the scored distance described another (a pair at
  0.4 A in a 10 A cell was scored at 9.6 A and produced no repulsion);
* the offset candidates came from a per-axis range, which is not a bound for a
  skewed cell: with ``L1 = (10, 0, 0)`` and ``L2 = (9.999, 0.1, 0)`` the offset
  ``(10, -10, 0)`` is about 1 A long, far outside a per-axis box of reach two.

Every fixture is hand-built and deterministic; the brute-force reference in
:func:`_brute_force_pairs` is an explicit wide offset box, which is only usable
in a test because it enumerates the same documented convention
``d = ||x_first - x_second + m L||`` directly.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    CellPolicy,
    KinematicError,
    KinematicModel,
    apply_tangent,
    current_lattice,
    evaluate_positions,
    tangent_slices,
    tangent_size,
)
from molcrys_kit.kinematics.optimize import (
    TrajectoryObjective,
    contact_energy,
)
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.utils.lattice_mic import minimum_image_cartesian

# ── fixtures ─────────────────────────────────────────────────────────


def wrapped_pair_model(length: float = 10.0) -> KinematicModel:
    """Two single-atom molecules at 0.2 A and 9.8 A in a ``length`` cubic cell."""
    crystal = MolecularCrystal(
        np.diag([length, length, length]),
        [
            Atoms("C1", positions=[[0.2, 0.0, 0.0]]),
            Atoms("C1", positions=[[9.8, 0.0, 0.0]]),
        ],
    )
    return KinematicModel.from_structure(crystal)


def skewed_pair_model() -> KinematicModel:
    """Two atoms in a strongly skewed triclinic cell.

    ``L1 = (4, 0, 0)`` and ``L2 = (-3, 0.5, 0)`` are almost anti-parallel, so
    the offset ``(4, 5, 0)`` is only ``2.5 A`` long (and ``||(4, 5, 0)||`` in
    index space is far outside the per-axis reach ``ceil(4.5 / 4 + 1) = 3`` the
    old candidate box used for the first axis). The first atom sits
    ``(0.6, 0.8, 0)`` away from the image through that offset, i.e. a 1 A
    contact that only a far offset can describe.
    """
    cell = np.array(
        [
            [4.0, 0.0, 0.0],
            [-3.0, 0.5, 0.0],
            [0.0, 0.0, 6.0],
        ]
    )
    crystal = MolecularCrystal(
        cell,
        [
            Atoms("C1", positions=[[-0.4, -1.7, 0.0]]),
            Atoms("C1", positions=[[0.0, 0.0, 0.0]]),
        ],
    )
    return KinematicModel.from_structure(crystal)


def single_atom_cell_model(length: float = 3.5) -> KinematicModel:
    """One carbon in a small cubic cell: three canonical self-images exist."""
    crystal = MolecularCrystal(
        np.diag([length, length, length]),
        [Atoms("C1", positions=[[0.0, 0.0, 0.0]])],
    )
    return KinematicModel.from_structure(crystal)


def cell_slot_pair_model(length: float = 10.0) -> KinematicModel:
    """The wrapped pair with a variable-cell slot (state-dependent lattice)."""
    crystal = MolecularCrystal(
        np.diag([length, length, length]),
        [
            Atoms("C1", positions=[[0.2, 0.0, 0.0]]),
            Atoms("C1", positions=[[9.8, 0.0, 0.0]]),
        ],
    )
    return KinematicModel.from_structure(crystal, cell=CellPolicy())


def _brute_force_pairs(
    model: KinematicModel,
    positions: np.ndarray,
    radius: float,
    reach: int,
) -> set[tuple[str, str, tuple[int, int, int]]]:
    """Explicit wide-box enumeration of ``(id, id, m)`` with ``d < radius``.

    An independent, deliberately naive reference: every offset of the box is
    scored with the documented convention ``d = ||x_first - x_second + m L||``,
    self pairs are canonicalised and the zero offset is never a contact.
    """
    lattice = np.asarray(model.view.lattice, dtype=float)
    ids = model.atom_ids
    found: set[tuple[str, str, tuple[int, int, int]]] = set()
    for first in range(positions.shape[0]):
        for second in range(first, positions.shape[0]):
            delta = positions[first] - positions[second]
            offsets = set()
            for a in range(-reach, reach + 1):
                for b in range(-reach, reach + 1):
                    for c in range(-reach, reach + 1):
                        offset = (a, b, c)
                        if np.linalg.norm(delta + np.array(offset) @ lattice) < radius:
                            offsets.add(offset)
            if first == second:
                offsets = {
                    max(offset, tuple(-value for value in offset))
                    for offset in offsets
                    if any(offset)
                }
            for offset in offsets:
                found.add((ids[first], ids[second], offset))
    return found


def _minimum_screened_distance(
    model: KinematicModel,
    positions: np.ndarray,
    pairs: set[tuple[str, str, tuple[int, int, int]]],
) -> float:
    """Smallest image distance of a discovered pair list (independent check)."""
    lattice = np.asarray(model.view.lattice, dtype=float)
    index_of = {atom_id: index for index, atom_id in enumerate(model.atom_ids)}
    return min(
        float(
            np.linalg.norm(
                positions[index_of[first]]
                - positions[index_of[second]]
                + np.array(offset) @ lattice
            )
        )
        for first, second, offset in pairs
    )


# ── P1-4a: one reference frame ───────────────────────────────────────


def test_contact_scoring_uses_the_raw_displacement_convention():
    """A 0.4 A contact across the cell boundary must be scored as a contact."""
    model = wrapped_pair_model(10.0)
    state = model.reference_state()
    positions = evaluate_positions(model, state)
    raw = float(np.linalg.norm(positions[0] - positions[1]))
    assert raw == pytest.approx(9.6, rel=1e-12)
    energy, diagnostics = contact_energy(model, state, include_pairs=True)
    assert diagnostics["minimum_distance_A"] == pytest.approx(0.4, rel=1e-9)
    assert diagnostics["offset_convention"] == "d = ||x_first - x_second + m L||"
    assert diagnostics["pairs"] == (("m0:a0", "m1:a0", (1, 0, 0)),)
    separation = diagnostics["contact_min_separation_A"]
    assert energy == pytest.approx((separation - 0.4) ** 2, rel=1e-9)
    assert energy > 0.0


def test_declared_offsets_are_filtered_in_the_same_convention():
    """A declared offset is scored with the raw-displacement convention."""
    model = wrapped_pair_model(10.0)
    state = model.reference_state()
    covering = TrajectoryObjective(image_offsets=((1, 0, 0),))
    energy, diagnostics = contact_energy(model, state, covering, include_pairs=True)
    assert diagnostics["pairs"] == (("m0:a0", "m1:a0", (1, 0, 0)),)
    assert diagnostics["minimum_distance_A"] == pytest.approx(0.4, rel=1e-9)
    assert energy > 0.0
    far = TrajectoryObjective(image_offsets=((0, 0, 0),))
    # A caller-provided search list is not an exclusion rule and must not
    # silently hide the actual 0.4 A periodic contact.
    with pytest.raises(KinematicError, match="does not cover"):
        contact_energy(model, state, far, include_pairs=True)


# ── P1-4b: rigorous offsets for skewed cells ─────────────────────────


def test_the_reported_counterexample_offset_is_outside_the_old_box():
    """``(10, -10, 0)`` is about 1 A long although the old box had reach 1."""
    cell = np.array(
        [
            [10.0, 0.0, 0.0],
            [9.999, 0.1, 0.0],
            [0.0, 0.0, 10.0],
        ]
    )
    shift = np.array([10.0, -10.0, 0.0]) @ cell
    assert float(np.linalg.norm(shift)) == pytest.approx(1.00005, rel=1e-4)
    old_reach = int(np.ceil(4.5 / float(np.linalg.norm(cell[0])) + 1.0))
    assert old_reach == 2
    assert max(abs(value) for value in (10, -10, 0)) > old_reach


def test_skewed_cell_enumerates_offsets_beyond_a_per_axis_box():
    """The 1 A image through ``(4, 5, 0)`` must be found and must repel."""
    model = skewed_pair_model()
    state = model.reference_state()
    positions = evaluate_positions(model, state)
    radius = 4.5  # default contact_cutoff_A + contact_skin_A
    energy, diagnostics = contact_energy(model, state, include_pairs=True)
    discovered = set(diagnostics["pairs"])
    wide = _brute_force_pairs(model, positions, radius, reach=13)
    narrow = _brute_force_pairs(model, positions, radius, reach=3)
    assert discovered == wide
    assert narrow <= discovered
    assert ("m0:a0", "m1:a0", (4, 5, 0)) in discovered
    lattice = np.asarray(model.view.lattice, dtype=float)
    assert float(
        np.linalg.norm(
            positions[0] - positions[1] + np.array([4.0, 5.0, 0.0]) @ lattice
        )
    ) == pytest.approx(1.0, rel=1e-12)
    # The old per-axis box had reach ceil(4.5 / 4 + 1) = 3 for the first axis
    # and could never even consider the offsets this contact needs.
    assert any(max(abs(value) for value in offset) > 3 for _f, _s, offset in discovered)
    assert diagnostics["minimum_distance_A"] == pytest.approx(
        _minimum_screened_distance(model, positions, discovered), rel=1e-12
    )
    assert diagnostics["minimum_distance_A"] < 1.6
    assert energy > 0.0


def test_self_images_are_screened_and_the_state_lattice_matches_the_reference():
    """Self-images are canonical, and a model without a cell slot is degenerate."""
    model = single_atom_cell_model(3.5)
    state = model.reference_state()
    assert np.array_equal(current_lattice(model, state), model.view.lattice)
    energy, diagnostics = contact_energy(model, state, include_pairs=True)
    assert diagnostics["pairs"] == (
        ("m0:a0", "m0:a0", (0, 0, 1)),
        ("m0:a0", "m0:a0", (0, 1, 0)),
        ("m0:a0", "m0:a0", (1, 0, 0)),
    )
    assert diagnostics["minimum_distance_A"] == pytest.approx(3.5, rel=1e-12)
    # No cell slot: the anchor lattice is the state lattice, which is the
    # reference lattice, and the diagnostics say so instead of hiding it.
    assert diagnostics["lattice_source"] == "cell_slot_absent"
    assert energy == 0.0


def test_contact_screen_uses_the_state_lattice_of_a_cell_slot_model():
    """With a cell slot the screen must follow ``current_lattice``, not the view."""
    model = cell_slot_pair_model(10.0)
    reference = model.reference_state()
    step = np.zeros(tangent_size(model))
    step[tangent_slices(model)["cell"]] = np.array([-0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    state = apply_tangent(model, reference, step)
    lattice = current_lattice(model, state)
    assert not np.allclose(lattice, model.view.lattice)
    positions = evaluate_positions(model, state)
    delta = positions[0] - positions[1]
    expected = float(np.linalg.norm(minimum_image_cartesian(delta, lattice, model.pbc)))
    from_view = float(
        np.linalg.norm(minimum_image_cartesian(delta, model.view.lattice, model.pbc))
    )
    assert abs(expected - from_view) > 1e-3
    energy, diagnostics = contact_energy(model, state)
    assert diagnostics["minimum_distance_A"] == pytest.approx(expected, rel=1e-9)
    assert diagnostics["lattice_source"] == "first_screened_frame_of_a_cell_slot"
    assert (
        energy
        == pytest.approx(
            (diagnostics["contact_min_separation_A"] - expected) ** 2, rel=1e-6
        )
        or energy == 0.0
    )
