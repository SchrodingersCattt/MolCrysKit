"""The legacy entry point can opt into the shared constrained ring solver."""

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.ring_conformation import puckering_coordinates
from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.operations import interpolate_molecule_with_internal_dofs
from molcrys_kit.operations._path_core import interpolate_rigid_positions
from molcrys_kit.kinematics.observables import GeometrySnapshot
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.ring_conformation import (
    RingEndpointMismatchError,
    set_ring_conformation,
)
from molcrys_kit.structures.molecule import CrystalMolecule
from molcrys_kit.utils.geometry import get_rotation_matrix


def ring_pair(*, deform=True):
    angle = np.arange(6) * np.pi / 3
    positions = np.column_stack(
        (1.5 * np.cos(angle), 1.5 * np.sin(angle), 0.14 * np.cos(2 * angle))
    )
    symbols = ["C", "N", "O", "S", "P", "Cl"]
    a = CrystalMolecule(Atoms(symbols, positions=positions))
    graph = nx.cycle_graph(6)
    nx.set_node_attributes(graph, dict(enumerate(symbols)), "symbol")
    a._graph = graph
    shape = positions.copy()
    if deform:
        shape[:, 2] *= -1
    rotation = get_rotation_matrix(np.array([0.3, 0.4, 0.5]), 0.6)
    b = CrystalMolecule(Atoms(symbols, positions=shape @ rotation.T + [2, -1.5, 0.8]))
    b._graph = graph.copy()
    return a, b, rotation


def test_constrained_ring_reaches_both_endpoints_and_preserves_ring_bonds():
    a, b, _ = ring_pair()
    a_before, b_before = a.positions.copy(), b.positions.copy()
    frames = interpolate_molecule_with_internal_dofs(
        a, b, n_images=5, ring_atoms=tuple(range(6)), ring_method="constrained"
    )
    assert len(frames) == 5
    np.testing.assert_allclose(frames[0].positions, a.positions, atol=1e-6)
    np.testing.assert_allclose(frames[-1].positions, b.positions, atol=1e-6)
    np.testing.assert_array_equal(a.positions, a_before)
    np.testing.assert_array_equal(b.positions, b_before)
    for frame in frames:
        assert frame.info["kinematic_legacy_ring_method"] == "constrained"
        for i in range(6):
            j = (i + 1) % 6
            assert frame.get_distance(i, j) == pytest.approx(
                a.get_distance(i, j), abs=1e-6
            )
    initial_cp = puckering_coordinates(frames[0], tuple(range(6))).amplitudes
    final_cp = puckering_coordinates(frames[-1], tuple(range(6))).amplitudes
    assert np.linalg.norm(frames[2].positions - frames[0].positions) > 0.1
    assert np.all(np.isfinite(initial_cp)) and np.all(np.isfinite(final_cp))


@pytest.mark.parametrize("method", ["se3_screw", "com_so3", "slerp"])
def test_constrained_ring_composes_the_requested_rigid_path(method):
    a, b, rotation = ring_pair(deform=False)
    frames = interpolate_molecule_with_internal_dofs(
        a, b, n_images=3, ring_method="constrained", rigid_method=method
    )
    center = a.positions.mean(axis=0)
    expected = interpolate_rigid_positions(
        a.positions,
        center=center,
        rotation=rotation,
        translation=b.positions.mean(axis=0) - center,
        lam=0.5,
        method=method,
    )
    np.testing.assert_allclose(frames[1].positions, expected, atol=1e-6)


def test_default_still_matches_the_legacy_mode():
    a, b, _ = ring_pair()
    implicit = interpolate_molecule_with_internal_dofs(a, b, n_images=3)
    explicit = interpolate_molecule_with_internal_dofs(
        a, b, n_images=3, ring_method="legacy"
    )
    for left, right in zip(implicit, explicit):
        np.testing.assert_array_equal(left.positions, right.positions)


def test_ring_policy_accepts_stable_ids_as_well_as_indices():
    a, b, _ = ring_pair(deform=False)
    ids = np.array([f"atom-{i}" for i in range(6)])
    a.set_array(KEY_ATOM_ID, ids.copy())
    b.set_array(KEY_ATOM_ID, ids.copy())
    frames = interpolate_molecule_with_internal_dofs(
        a, b, n_images=2, ring_method="constrained", ring_policy=RingPolicy(tuple(ids))
    )
    np.testing.assert_allclose(frames[-1].positions, b.positions, atol=1e-6)
    assert tuple(frames[-1].arrays[KEY_ATOM_ID]) == tuple(ids)


def test_constrained_ring_transports_an_attached_branch():
    a, _, _ = ring_pair()
    symbols = a.get_chemical_symbols() + ["F"]
    points = np.vstack((a.positions, a.positions[0] + [1.4, 0.0, 0.0]))
    a = CrystalMolecule(Atoms(symbols, positions=points))
    graph = nx.cycle_graph(6)
    graph.add_edge(0, 6)
    nx.set_node_attributes(graph, dict(enumerate(symbols)), "symbol")
    a._graph = graph
    ring = build_ring_model(a, RingPolicy(range(6)))
    cp = ring.observable.value(
        GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    )
    target = set_ring_conformation(
        a, range(6), target_cp=-cp, active_dofs=ring.active_dofs()
    )
    rotation = get_rotation_matrix(np.array([0.2, 0.5, 0.3]), 0.4)
    b = target.copy()
    b.positions[:] = target.positions @ rotation.T + [1.0, 2.0, -0.5]
    frames = interpolate_molecule_with_internal_dofs(
        a, b, n_images=3, ring_method="constrained"
    )
    np.testing.assert_allclose(frames[-1].positions, b.positions, atol=1e-6)
    for frame in frames:
        assert frame.get_distance(0, 6) == pytest.approx(a.get_distance(0, 6), abs=1e-6)


def test_constrained_adapter_refuses_unsupported_or_incompatible_inputs():
    a, b, _ = ring_pair()
    with pytest.raises(UnsupportedStructureError, match="at least two"):
        interpolate_molecule_with_internal_dofs(
            a, b, n_images=1, ring_method="constrained"
        )
    with pytest.raises(UnsupportedStructureError, match="bridge torsions"):
        interpolate_molecule_with_internal_dofs(
            a, b, ring_method="constrained", torsion_bonds=[(0, 1)]
        )
    with pytest.raises(KinematicError, match="indices must be integers"):
        interpolate_molecule_with_internal_dofs(
            a, b, ring_method="constrained", ring_atoms=[0, 1, 2, 3, 4, 5.9]
        )
    with pytest.raises(ValueError, match="ring_method"):
        interpolate_molecule_with_internal_dofs(a, b, ring_method="unknown")
    periodic = b.copy()
    periodic.set_cell(np.eye(3) * 20)
    periodic.set_pbc((True, True, True))
    with pytest.raises(UnsupportedStructureError, match="isolated molecules"):
        interpolate_molecule_with_internal_dofs(a, periodic, ring_method="constrained")
    bad = b.copy()
    bad.positions[0] += [0.5, 0.0, 0.0]
    with pytest.raises(RingEndpointMismatchError):
        interpolate_molecule_with_internal_dofs(a, bad, ring_method="constrained")
