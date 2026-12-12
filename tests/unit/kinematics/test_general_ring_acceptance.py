"""Conformational acceptance for cycles that are not limited to five–seven atoms.

Fixtures are constructed polygons. These checks are geometric constraints.
They are not an energy surface, a nudged elastic band, a transition state,
or a KinePath / #248 hypothesis result. Clearance is sampled.
"""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import constraint_residuals
from molcrys_kit.kinematics.contact_policy import ContactPolicy
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.observables import (
    AtomDistance,
    AtomPosition,
    DihedralAngle,
    GeometrySnapshot,
)
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.kinematics.ring_system import RingSystemPolicy, build_ring_system_model
from molcrys_kit.kinematics.solver import IKProblem, IKStatus, solve_kinematic_ik
from molcrys_kit.kinematics.tasks import ObservableTarget
from molcrys_kit.operations.ring_conformation import (
    _require_cp_plane,
    set_ring_conformation,
)
from molcrys_kit.utils.puckering import (
    DegeneratePuckeringGeometryError,
    reference_plane,
)
from .test_ring_systems import fused_naphthalene


def _scalar(value) -> float:
    return float(np.asarray(value, dtype=float).reshape(-1)[0])


def _polygon(n: int, bond: float = 1.5, flap: float = 0.0) -> np.ndarray:
    radius = bond / (2.0 * np.sin(np.pi / n))
    angles = np.arange(n) * 2.0 * np.pi / n
    positions = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), np.zeros(n))
    )
    if flap:
        positions[1::2, 2] = flap
        positions[0::2, 2] = -0.5 * flap
    return positions


def _bonds_hold(model, state, reference_lengths, tolerance=1e-4) -> None:
    positions = model.forward(state)
    ids = model.provenance["ring_bond_edges"]
    index = model.view.index_of
    lengths = [
        np.linalg.norm(positions[index[source]] - positions[index[target]])
        for source, target in ids
    ]
    assert np.allclose(lengths, reference_lengths, atol=tolerance, rtol=0.0)
    assert all(
        not report.violated()
        for report in constraint_residuals(model, state, model.invariants)
    )


def test_fixed_cyclopropane_has_no_internal_motion():
    positions = _polygon(3, bond=1.51)
    ring = build_ring_model(Atoms("C3", positions=positions), RingPolicy(range(3)))
    assert ring.mode_id is None
    assert ring.model.provenance["ring_chart"] == "rigid"
    assert ring.model.provenance["shape_dimension"] == 3
    assert ring.model.provenance["feasible_dimension"] == 0
    assert ring.model.provenance["bond_constraint_count"] == 3
    assert ring.active_dofs() == ()
    angles = np.asarray(ring.model.provenance["reference_angles_rad"])
    assert angles.shape == (3,)
    assert np.allclose(angles, angles[0], atol=1e-8)
    assert not np.allclose(angles, np.deg2rad(109.5))
    flexible = build_ring_model(
        Atoms("C3", positions=positions),
        RingPolicy(range(3), bond_policy="bounded", bond_bounds_A=((1.2, 1.8),) * 3),
    )
    assert flexible.mode_id is not None
    assert flexible.model.provenance["ring_chart"] == "cartesian"
    assert flexible.model.provenance["feasible_dimension"] is None
    atoms = Atoms("C3", positions=positions)
    reference = ring.model.reference_state()
    start = np.asarray(ring.model.forward(reference), dtype=float)
    moved = start[0] + np.array([0.0, 0.0, 0.4])
    driven = set_ring_conformation(
        atoms,
        range(3),
        targets=(
            ObservableTarget(
                AtomPosition(ring.atom_ids[0]), moved, mode="hard", tolerance=1e-4
            ),
        ),
        active_dofs=ring.active_dofs(),
        return_result=True,
        max_iterations=40,
    )
    assert not driven.accepted
    assert not driven.solver.accepted
    assert driven.solver.status is IKStatus.TARGET_NOT_REACHED
    assert driven.solver.message == (
        "hard target cannot be reached because there are no active degrees of freedom"
    )
    final = np.asarray(ring.model.forward(driven.solver.state), dtype=float)
    motion = final - start
    assert float(np.sqrt(np.mean(np.sum(motion * motion, axis=1)))) == 0.0
    assert float(np.max(np.abs(motion))) == 0.0
    _bonds_hold(ring.model, driven.solver.state, ring.bond_lengths_A)
    unmet_soft = solve_kinematic_ik(
        IKProblem(
            ring.model,
            reference,
            objectives=(
                ObservableTarget(
                    AtomDistance(ring.atom_ids[0], ring.atom_ids[1]),
                    [ring.bond_lengths_A[0] + 0.4],
                    mode="soft",
                    weight=1.0,
                ),
            ),
            active_dofs=ring.active_dofs(),
            max_iterations=5,
        )
    )
    assert unmet_soft.status is IKStatus.SOLVER_FAILED
    assert unmet_soft.message == (
        "no active degrees of freedom for soft-objective minimization"
    )
    satisfied = solve_kinematic_ik(
        IKProblem(
            ring.model,
            reference,
            active_dofs=ring.active_dofs(),
            max_iterations=5,
        )
    )
    assert satisfied.message != (
        "hard target cannot be reached because there are no active degrees of freedom"
    )
    satisfied_positions = np.asarray(ring.model.forward(satisfied.state), dtype=float)
    assert np.array_equal(satisfied_positions, start)


def test_cyclobutane_butterfly_changes_the_dihedral_and_keeps_bonds():
    positions = _polygon(4, bond=1.55)
    atoms = Atoms("C4", positions=positions)
    ring = build_ring_model(atoms, RingPolicy(range(4)))
    assert ring.model.provenance["shape_dimension"] == 6
    assert ring.model.provenance["feasible_dimension"] == 2
    ids = ring.atom_ids
    dihedral = DihedralAngle(ids[0], ids[1], ids[2], ids[3])
    start = _scalar(
        dihedral.value(
            GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
        )
    )
    result = set_ring_conformation(
        atoms,
        range(4),
        targets=(
            ObservableTarget(dihedral, [start + 0.45], mode="hard", tolerance=1e-4),
        ),
        return_result=True,
        max_iterations=80,
    )
    assert result.accepted, result.message
    final = _scalar(
        dihedral.value(GeometrySnapshot.from_state(ring.model, result.solver.state))
    )
    assert abs(final - start) > 0.2
    _bonds_hold(ring.model, result.solver.state, ring.bond_lengths_A)


@pytest.mark.parametrize("size", [5, 6, 7, 8])
def test_monocycle_dihedral_drive_changes_conformation(size):
    positions = _polygon(size, flap=0.05 if size > 5 else 0.0)
    atoms = Atoms(f"C{size}", positions=positions)
    ring = build_ring_model(atoms, RingPolicy(range(size)))
    ids = ring.atom_ids
    reference = ring.model.reference_state()
    start = ring.model.forward(reference)[0]
    moved = start + np.array([0.0, 0.0, 0.2])
    result = set_ring_conformation(
        atoms,
        range(size),
        targets=(
            ObservableTarget(AtomPosition(ids[0]), moved, mode="hard", tolerance=1e-3),
        ),
        return_result=True,
        max_iterations=250,
    )
    assert result.accepted, result.message
    final = ring.model.forward(result.solver.state)[0]
    assert abs(final[2] - start[2]) > 0.15
    _bonds_hold(ring.model, result.solver.state, ring.bond_lengths_A, tolerance=2e-3)
    assert not np.allclose(
        ring.model.forward(result.solver.state),
        ring.model.forward(reference),
        atol=1e-3,
    )


def test_cyclododecane_soft_contact_changes_a_transannular_approach():
    size = 12
    positions = _polygon(size, bond=1.5)
    atoms = Atoms(f"C{size}", positions=positions)
    ring = build_ring_model(atoms, RingPolicy(range(size)))
    ids = ring.atom_ids
    pair = AtomDistance(ids[0], ids[6])
    reference = GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    opened = _scalar(pair.value(reference))
    assert opened > 3.0
    pull = ObservableTarget(pair, [1.2], mode="soft", weight=8.0, tolerance=1.0)

    def solve(policy):
        problem = IKProblem(
            ring.model,
            ring.model.reference_state(),
            objectives=(pull,),
            active_dofs=ring.active_dofs(),
            max_iterations=40,
            contact_policy=policy,
        )
        return solve_kinematic_ik(problem)

    off = solve(None)
    on = solve(ContactPolicy())
    assert off.accepted, off.message
    assert on.accepted, on.message
    off_distance = _scalar(
        pair.value(GeometrySnapshot.from_state(ring.model, off.state))
    )
    on_distance = _scalar(pair.value(GeometrySnapshot.from_state(ring.model, on.state)))
    assert off_distance < opened - 0.3
    assert on_distance > off_distance + 0.05
    _bonds_hold(ring.model, on.state, ring.bond_lengths_A, tolerance=5e-3)
    _bonds_hold(ring.model, off.state, ring.bond_lengths_A, tolerance=5e-3)


def test_cp_is_not_required_and_a_degenerate_request_is_explicit():
    positions = _polygon(6)
    atoms = Atoms("C6", positions=positions)
    ring = build_ring_model(atoms, RingPolicy(range(6)))
    ids = ring.atom_ids
    dihedral = DihedralAngle(ids[0], ids[1], ids[2], ids[3])
    generic = set_ring_conformation(
        atoms,
        range(6),
        targets=(ObservableTarget(dihedral, [0.2], mode="hard", tolerance=1e-3),),
        return_result=True,
        max_iterations=120,
    )
    assert generic.accepted, generic.message
    reference = ring.model.reference_state()
    current_cp = np.asarray(
        ring.observable.value(GeometrySnapshot.from_state(ring.model, reference)),
        dtype=float,
    )
    requested = set_ring_conformation(
        atoms,
        range(6),
        target_cp=current_cp,
        return_result=True,
        max_iterations=40,
    )
    assert requested.accepted, requested.message
    collinear = np.column_stack((np.arange(6), np.zeros(6), np.zeros(6)))
    with pytest.raises(DegeneratePuckeringGeometryError):
        reference_plane(collinear)

    class _CollinearRing:
        atom_ids = tuple(f"a{index}" for index in range(6))

        def __init__(self):
            self.model = self

        def reference_state(self):
            return None

        def forward(self, _state):
            return collinear

        def global_index(self, atom_id):
            return int(str(atom_id)[1:])

    with pytest.raises(KinematicError, match="reference plane is undefined") as caught:
        _require_cp_plane(_CollinearRing())
    assert isinstance(caught.value.__cause__, DegeneratePuckeringGeometryError)


def _drive_system(structure, rings, kind):
    system = build_ring_system_model(
        structure, RingSystemPolicy((RingPolicy(rings[0]), RingPolicy(rings[1])), kind)
    )
    model = system.model
    edges = tuple(tuple(pair) for pair in model.provenance["ring_bond_edges"])
    reference = model.reference_state()
    anchor = model.view.index_of[model.atom_ids[-1]]
    start = model.forward(reference)[anchor]
    moved = start + np.array([0.0, 0.0, 0.15])
    problem = IKProblem(
        model,
        reference,
        tasks=(
            ObservableTarget(
                AtomPosition(model.atom_ids[-1]),
                moved,
                mode="hard",
                tolerance=1e-3,
            ),
        ),
        active_dofs=system.active_dofs(),
        max_iterations=400,
    )
    solved = solve_kinematic_ik(problem)
    assert solved.accepted, solved.message
    final = model.forward(solved.state)[anchor]
    assert abs(final[2] - start[2]) > 0.1
    lengths = []
    index = model.view.index_of
    positions = model.forward(solved.state)
    reference_positions = model.forward(reference)
    for source, target in edges:
        length = np.linalg.norm(positions[index[source]] - positions[index[target]])
        original = np.linalg.norm(
            reference_positions[index[source]] - reference_positions[index[target]]
        )
        lengths.append(abs(length - original))
    assert max(lengths) < 2e-3
    assert len(edges) == len(set(frozenset(pair) for pair in edges))
    assert not np.allclose(positions, reference_positions, atol=1e-3)


def test_fused_system_changes_conformation_with_unique_bonds():
    _drive_system(*fused_naphthalene(), "fused")


def test_spiro_system_changes_conformation_with_unique_bonds():
    bond = 1.5
    first = _polygon(5, bond)
    first = first - first[0]
    second_ring = _polygon(6, bond) - _polygon(6, bond)[0]
    turn = np.pi
    cosine, sine = np.cos(turn), np.sin(turn)
    about_z = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    tilt = 1.6
    cosine, sine = np.cos(tilt), np.sin(tilt)
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    second_ring = second_ring @ about_z.T @ about_x.T
    stacked = np.vstack((first, second_ring[1:]))
    atoms = Atoms(f"C{len(stacked)}", positions=stacked)
    ring_a = tuple(range(5))
    ring_b = (0,) + tuple(range(5, len(stacked)))
    _drive_system(atoms, (ring_a, ring_b), "spiro")
