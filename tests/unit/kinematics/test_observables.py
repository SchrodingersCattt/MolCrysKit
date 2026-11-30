"""Independent derivative and convention checks for geometric observations."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.ring_conformation import (
    puckering_coordinates,
    reconstruct_z_from_modes,
)
from molcrys_kit.kinematics import (
    CellPolicy,
    KinematicModel,
    apply_tangent,
    tangent_size,
)
from molcrys_kit.kinematics.observables import (
    AtomDistance,
    AtomPosition,
    BondAngle,
    CremerPopleObservable,
    DegenerateObservableError,
    DihedralAngle,
    GeometryObservable,
    GeometrySnapshot,
    GeometryTangent,
    ObservableError,
    SignedVolume,
)
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule
from molcrys_kit.utils.geometry import dihedral_angle
from molcrys_kit.utils.puckering import cp_to_polar, fourier_matrix, polar_to_cp


def snapshot(positions, *, lattice=None, pbc=(False, False, False)):
    ids = tuple(f"a{i}" for i in range(len(positions)))
    return GeometrySnapshot(ids, np.asarray(positions, dtype=float), lattice, pbc)


def moved(geometry, tangent, scale):
    lattice = geometry.lattice
    if lattice is not None and tangent.lattice is not None:
        lattice = lattice + scale * tangent.lattice
    return GeometrySnapshot(
        geometry.atom_ids,
        geometry.positions + scale * tangent.positions,
        lattice,
        geometry.pbc,
    )


def check_derivatives(observable, geometry, tangent, cotangent, *, step=1e-6):
    value = observable.value(geometry)
    assert isinstance(observable, GeometryObservable)
    assert len(observable.units) == len(value)
    forward = observable.value(moved(geometry, tangent, step))
    backward = observable.value(moved(geometry, tangent, -step))
    numerical = observable.residual(forward, backward) / (2 * step)
    actual = observable.jvp(geometry, tangent)
    np.testing.assert_allclose(actual, numerical, rtol=2e-6, atol=2e-8)
    adjoint = observable.vjp(geometry, cotangent)
    inner = float(np.sum(adjoint.positions * tangent.positions))
    if tangent.lattice is not None and adjoint.lattice is not None:
        inner += float(np.sum(adjoint.lattice * tangent.lattice))
    assert float(np.dot(cotangent, actual)) == pytest.approx(inner, abs=1e-10)


def ring_positions(n, amplitude=0.2):
    angle = 2 * np.pi * np.arange(n) / n
    return np.column_stack(
        (1.5 * np.cos(angle), 1.5 * np.sin(angle), amplitude * np.cos(2 * angle + 0.3))
    )


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("amplitude", [0.0, 0.2])
def test_cp_shared_kernel_matches_legacy_and_has_derivatives(n, amplitude):
    import networkx as nx

    positions = ring_positions(n, amplitude)
    molecule = CrystalMolecule(Atoms("C" * n, positions=positions), check_pbc=False)
    molecule._graph = nx.cycle_graph(n)
    legacy = puckering_coordinates(molecule, range(n))
    geometry = snapshot(positions)
    observable = CremerPopleObservable(geometry.atom_ids)
    values = observable.value(geometry)
    assert values.shape == (n - 3,)
    expected = []
    for q, phase in zip(legacy.amplitudes, legacy.phases):
        if np.isnan(phase):
            expected.append(q)
        else:
            expected.extend((q * np.cos(phase), q * np.sin(phase)))
    np.testing.assert_allclose(values, expected, atol=1e-12)
    np.testing.assert_allclose(
        fourier_matrix(n).T @ values, legacy.z_displacements, atol=1e-12
    )
    np.testing.assert_allclose(
        reconstruct_z_from_modes(n, legacy.amplitudes, legacy.phases),
        legacy.z_displacements,
        atol=1e-12,
    )
    rng = np.random.default_rng(1000 + n)
    tangent = GeometryTangent(rng.normal(size=(n, 3)))
    check_derivatives(observable, geometry, tangent, rng.normal(size=n - 3))


def test_cp_degeneracy_is_not_confused_with_a_planar_ring():
    planar = snapshot(ring_positions(6, 0.0))
    observable = CremerPopleObservable(planar.atom_ids)
    np.testing.assert_allclose(observable.value(planar), np.zeros(3), atol=1e-14)
    assert np.isfinite(observable.jvp(planar, GeometryTangent(np.ones((6, 3))))).all()
    line = snapshot(np.column_stack((np.arange(6), np.zeros((6, 2)))))
    with pytest.raises(DegenerateObservableError, match="collinear"):
        observable.value(line)


def test_cp_polar_conversion_checks_terminal_and_preserves_signed_even_mode():
    vector = polar_to_cp(6, np.array([0.4, -0.3]), np.array([0.7, np.nan]))
    amplitudes, phases = cp_to_polar(6, vector)
    np.testing.assert_allclose(amplitudes, [0.4, -0.3])
    assert phases[0] == pytest.approx(0.7)
    assert np.isnan(phases[1])
    with pytest.raises(ValueError, match="shape"):
        polar_to_cp(6, np.array([0.4]), np.array([0.7]))
    with pytest.raises(ValueError, match="terminal phase"):
        polar_to_cp(6, np.array([0.4, 0.3]), np.array([0.7, 0.0]))


@pytest.mark.parametrize(
    "observable",
    [
        AtomPosition("a2"),
        BondAngle("a0", "a1", "a2"),
        DihedralAngle("a0", "a1", "a2", "a3"),
        SignedVolume("a0", "a1", "a2", "a3"),
    ],
)
def test_cartesian_observable_derivatives_match_independent_difference(observable):
    points = np.array(
        [[0.1, 0.2, 0.3], [1.4, 0.1, 0.0], [2.0, 1.2, 0.4], [2.3, 1.8, 1.5]]
    )
    geometry = snapshot(points)
    tangent = GeometryTangent(np.random.default_rng(42).normal(size=points.shape))
    check_derivatives(observable, geometry, tangent, np.ones(len(observable.units)))
    if isinstance(observable, DihedralAngle):
        assert observable.value(geometry)[0] == pytest.approx(dihedral_angle(*points))


def test_dihedral_residual_wraps_across_the_pi_seam():
    observable = DihedralAngle("a0", "a1", "a2", "a3")
    assert observable.residual(
        np.array([-np.pi + 0.02]), np.array([np.pi - 0.03])
    ) == pytest.approx([0.05])


def test_periodic_distance_jvp_vjp_include_cell_tangent():
    lattice = np.array([[10.0, 0, 0], [1.0, 8.0, 0], [0, 0, 9.0]])
    geometry = snapshot(
        [[0.2, 1.0, 0], [9.7, 1.1, 0.2]], lattice=lattice, pbc=(True, True, False)
    )
    observable = AtomDistance("a0", "a1", (-1, 0, 0))
    tangent = GeometryTangent(
        np.array([[0.2, -0.1, 0.3], [-0.1, 0.3, 0.4]]), np.diag([0.1, 0.2, 0.0])
    )
    check_derivatives(observable, geometry, tangent, np.array([2.3]))
    assert np.linalg.norm(observable.vjp(geometry, np.array([1.0])).lattice) > 0.0
    with pytest.raises(ObservableError, match="non-periodic"):
        AtomDistance("a0", "a1", (0, 0, 1)).value(geometry)


def test_snapshot_and_tangent_push_forward_real_variable_cell_state():
    crystal = MolecularCrystal(
        np.diag([10.0, 10.0, 10.0]), [Atoms("C", positions=[[1, 2, 3]])]
    )
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.1))
    state = model.reference_state()
    step = np.random.default_rng(23).normal(size=tangent_size(model))
    geometry = GeometrySnapshot.from_state(model, state)
    tangent = GeometryTangent.from_state_step(model, state, step)
    observable = AtomPosition(model.atom_ids[0])
    numerical = (
        observable.value(
            GeometrySnapshot.from_state(
                model, apply_tangent(model, state, step, scale=1e-6)
            )
        )
        - observable.value(
            GeometrySnapshot.from_state(
                model, apply_tangent(model, state, step, scale=-1e-6)
            )
        )
    ) / 2e-6
    np.testing.assert_allclose(observable.jvp(geometry, tangent), numerical, atol=1e-7)
    assert not geometry.positions.flags.writeable
    assert not geometry.lattice.flags.writeable
    assert not tangent.positions.flags.writeable


def test_degenerate_angles_and_bad_geometry_are_typed():
    geometry = snapshot([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    with pytest.raises(DegenerateObservableError, match="collinear"):
        BondAngle("a0", "a1", "a2").jvp(geometry, GeometryTangent(np.ones((4, 3))))
    with pytest.raises(DegenerateObservableError, match="collinear"):
        DihedralAngle("a0", "a1", "a2", "a3").value(geometry)
    with pytest.raises(ObservableError, match="unique"):
        GeometrySnapshot(("same", "same"), np.zeros((2, 3)))
