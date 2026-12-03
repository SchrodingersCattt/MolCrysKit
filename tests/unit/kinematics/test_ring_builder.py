"""Monocyclic model construction uses the general geometry and invariants."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.kinematics import (
    CellPolicy,
    DecompositionPolicy,
    KinematicModel,
    apply_tangent,
    constraint_jacobian,
    constraint_residuals,
    tangent_size,
)
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_path import interpolate_kinematic
from molcrys_kit.structures.crystal import MolecularCrystal


def cyclic_structure(n: int, *, substituent: bool = False):
    angles = np.arange(n) * 2.0 * np.pi / n
    radius = 1.5 / (2.0 * np.sin(np.pi / n))
    points = np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), 0.12 * np.cos(2 * angles)]
    )
    if substituent:
        points = np.vstack((points, points[0] + [1.45, 0.0, 0.0]))
    return Atoms(f"C{len(points)}", positions=points)


@pytest.mark.parametrize("size", [5, 6, 7])
def test_ring_model_has_one_gauge_fixed_shape_and_all_bond_invariants(size):
    structure = cyclic_structure(size)
    ring = build_ring_model(structure, RingPolicy(range(size)))
    model = ring.model
    state = model.reference_state()
    assert len(ring.active_dofs()) == 3 * size - 6
    assert len(model.invariants) == size
    assert np.allclose(model.forward(state), structure.positions, atol=1e-12)
    assert all(
        not report.violated()
        for report in constraint_residuals(model, state, model.invariants)
    )
    delta = np.zeros(tangent_size(model))
    delta[ring.active_dofs()[0]] = 0.1
    moved = apply_tangent(model, state, delta)
    assert any(
        report.violated()
        for report in constraint_residuals(model, moved, model.invariants)
    )
    path = interpolate_kinematic(model, state, moved, n_images=2)
    assert not validate_kinematic_path(path).check("constraint_satisfaction").passed


def test_substituent_is_transported_with_the_ring_attachment_frame():
    structure = cyclic_structure(6, substituent=True)
    ring = build_ring_model(structure, RingPolicy(range(6)))
    model = ring.model
    reference = model.reference_state()
    delta = np.zeros(tangent_size(model))
    delta[ring.active_dofs()[0]] = 0.1
    moved = model.forward(apply_tangent(model, reference, delta))
    assert len(model.bodies) == 2
    assert np.linalg.norm(moved[0] - moved[6]) == pytest.approx(
        np.linalg.norm(structure.positions[0] - structure.positions[6]), abs=1e-10
    )
    assert not np.allclose(moved[6], structure.positions[6])


def test_explicit_stereocenter_is_a_model_invariant_with_derivative():
    structure = cyclic_structure(6, substituent=True)
    ring = build_ring_model(structure, RingPolicy(range(6), stereo_centers=(0,)))
    stereo = next(
        item for item in ring.model.invariants if item.name.startswith("stereo_")
    )
    state = ring.model.reference_state()
    assert not constraint_residuals(ring.model, state, (stereo,))[0].violated()
    jacobian = constraint_jacobian(ring.model, state, stereo)
    step = 1e-6
    for index in ring.active_dofs()[:3]:
        direction = np.zeros(tangent_size(ring.model))
        direction[index] = step
        numeric = (
            stereo.residual(ring.model, apply_tangent(ring.model, state, direction))
            - stereo.residual(ring.model, apply_tangent(ring.model, state, -direction))
        ) / (2 * step)
        assert np.allclose(jacobian[:, index], numeric, atol=1e-6, rtol=1e-5)


def test_ring_builder_refuses_unsupported_or_ambiguous_cycles():
    structure = cyclic_structure(6)
    with pytest.raises(KinematicError, match="bonded cyclic order"):
        build_ring_model(structure, RingPolicy(range(4)))
    with pytest.raises(KinematicError, match="unique"):
        build_ring_model(structure, RingPolicy([0, 1, 2, 3, 3, 5]))
    points = np.vstack(
        (structure.positions, structure.positions[0] + structure.positions[1])
    )
    with pytest.raises(UnsupportedStructureError, match="fused|bridged|spiro"):
        build_ring_model(Atoms("C7", positions=points), RingPolicy(range(6)))


def test_model_factory_accepts_ring_policy_and_preserves_periodic_cell():
    structure = cyclic_structure(6)
    crystal = MolecularCrystal(np.diag([20.0, 20.0, 20.0]), [structure])
    model = KinematicModel.from_structure(
        crystal, flexibility=RingPolicy(range(6)), cell=CellPolicy(max_strain=0.1)
    )
    assert model.layout.cell is not None
    assert len(model.invariants) == 6
    assert np.allclose(model.forward(model.reference_state()), structure.positions)
    with pytest.raises(UnsupportedStructureError, match="non-default decomposition"):
        KinematicModel.from_structure(
            structure,
            flexibility=RingPolicy(range(6)),
            decomposition=DecompositionPolicy(rotatable_policy="none"),
        )
