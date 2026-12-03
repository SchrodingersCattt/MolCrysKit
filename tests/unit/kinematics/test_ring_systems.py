"""Supported fused, spiro, and bridged ring systems are geometric models."""

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.chemistry.models import ChemicalAtom, FiniteChemicalEntity
from molcrys_kit.kinematics import (
    DecompositionPolicy,
    apply_tangent,
    constraint_residuals,
    tangent_size,
)
from molcrys_kit.kinematics.constraints import DistanceConstraint
from molcrys_kit.kinematics.errors import KinematicError, UnsupportedStructureError
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from dataclasses import replace

from molcrys_kit.kinematics._task_contracts import (
    missing_scheduled_bond_tasks,
    ring_bond_edge_pairs,
    scheduled_ring_bonds,
)
from molcrys_kit.kinematics.inverse import _scheduled_bond_contract
from molcrys_kit.kinematics.observables import AtomDistance
from molcrys_kit.kinematics.ring_system import RingSystemPolicy, build_ring_system_model
from molcrys_kit.kinematics.tasks import ObservableTarget


def _polygon(n: int, bond: float) -> np.ndarray:
    radius = bond / (2.0 * np.sin(np.pi / n))
    angles = np.arange(n) * 2.0 * np.pi / n
    return np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), np.zeros(n))
    )


def fused_naphthalene(bond: float = 1.45):
    """Two hexagons sharing one edge. Ten carbons, eleven cycle bonds."""
    ring = _polygon(6, bond)
    start, stop = ring[0], ring[1]
    direction = stop - start
    direction = direction / np.linalg.norm(direction)

    def reflect(point):
        offset = point - start
        projection = start + direction * np.dot(offset, direction)
        return 2.0 * projection - point

    extra = np.vstack([reflect(ring[index]) for index in (2, 3, 4, 5)])
    points = np.vstack((ring, extra))
    return Atoms(f"C{len(points)}", positions=points), (
        tuple(range(6)),
        (0, 1, 6, 7, 8, 9),
    )


def spiro_pentagons(bond: float = 1.50, tilt: float = 1.6):
    """Two five-membered rings sharing one atom and four distinct neighbours."""
    first = _polygon(5, bond)
    first = first - first[0]
    second = first.copy()
    turn = np.pi
    cosine, sine = np.cos(turn), np.sin(turn)
    about_z = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    cosine, sine = np.cos(tilt), np.sin(tilt)
    about_x = np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    second = second @ about_z.T @ about_x.T
    points = np.vstack((first, second[1:]))
    return Atoms(f"C{len(points)}", positions=points), (
        tuple(range(5)),
        (0, 5, 6, 7, 8),
    )


def _arc(start, stop, direction, n_internal: int, bond: float) -> np.ndarray:
    """Equal bonds on a circular arc from ``start`` to ``stop``."""
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    chord = np.asarray(stop, dtype=float) - np.asarray(start, dtype=float)
    span = float(np.linalg.norm(chord))
    axis = chord / span
    n_bonds = n_internal + 1

    def ratio(theta: float) -> float:
        return float(np.sin(n_bonds * theta / 2.0) / np.sin(theta / 2.0))

    target = span / bond
    low, high = 1.0e-4, min(1.95 * np.pi / n_bonds, 2.8)
    samples = np.linspace(low, high, 400)
    values = np.array([ratio(float(theta)) for theta in samples])
    theta = None
    for left, right, left_value, right_value in zip(
        samples[:-1], samples[1:], values[:-1], values[1:]
    ):
        if (left_value - target) * (right_value - target) <= 0.0:
            theta = float(left)
            break
    if theta is None:
        raise RuntimeError(
            "bridge path does not span the bridgeheads at this bond length"
        )
    for _ in range(40):
        step = 1.0e-6
        current = ratio(theta)
        slope = (ratio(min(theta + step, high)) - current) / step
        if abs(slope) < 1.0e-10:
            break
        theta = float(np.clip(theta - (current - target) / slope, low, high))
    radius = bond / (2.0 * np.sin(theta / 2.0))
    half = n_bonds * theta / 2.0
    midpoint = 0.5 * (np.asarray(start, dtype=float) + np.asarray(stop, dtype=float))
    center = midpoint - direction * (radius * np.cos(half))
    placed = []
    for index in range(1, n_internal + 1):
        angle = -half + index * theta
        placed.append(
            center + radius * (np.sin(angle) * axis + np.cos(angle) * direction)
        )
    return np.vstack(placed)


def bridged_five_and_six(bond: float = 1.75, separation: float = 2.4):
    """Two rings, sizes 5 and 6, intersecting at two non-adjacent bridgeheads.

    Four internally disjoint paths join the bridgeheads, so the declared rings
    share only those two atoms. This is the two-ring bridged rule, not a
    three-path norbornane written as a single pair of rings.
    """
    head = np.zeros(3)
    other = np.array([separation, 0.0, 0.0])
    directions = (
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, -1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
    )
    counts = (2, 2, 2, 1)
    paths = [
        _arc(head, other, direction, count, bond)
        for direction, count in zip(directions, counts)
    ]
    points = np.vstack((head, other, *paths))
    ring6 = (0, 2, 3, 1, 5, 4)
    ring5 = (0, 6, 7, 1, 8)
    return Atoms(f"C{len(points)}", positions=points), (ring6, ring5)


def norbornane_like(bond: float = 1.75, separation: float = 2.6):
    """Three rings on two bridgeheads and three bridge paths."""
    head = np.zeros(3)
    other = np.array([separation, 0.0, 0.0])
    directions = []
    for angle in np.deg2rad((90.0, 210.0, 330.0)):
        directions.append(np.array([0.0, np.cos(angle), np.sin(angle)]))
    paths = [
        _arc(head, other, direction, count, bond)
        for direction, count in zip(directions, (1, 2, 2))
    ]
    points = np.vstack((head, other, *paths))
    rings = (
        (0, 2, 1, 4, 3),
        (0, 2, 1, 6, 5),
        (0, 3, 4, 1, 6, 5),
    )
    return Atoms(f"C{len(points)}", positions=points), rings


def _policy(rings, kind: str) -> RingSystemPolicy:
    return RingSystemPolicy(tuple(RingPolicy(ring) for ring in rings), kind)


def test_fused_system_matches_reference_and_monocycle_still_refuses():
    structure, rings = fused_naphthalene()
    system = build_ring_system_model(structure, _policy(rings, "fused"))
    model = system.model
    state = model.reference_state()
    assert np.allclose(model.forward(state), structure.positions, atol=1e-8)
    bonds = [item for item in model.invariants if isinstance(item, DistanceConstraint)]
    shared = frozenset(model.provenance["shared_atoms"])
    assert len(shared) == 2
    assert (
        sum(frozenset((item.atom_id_a, item.atom_id_b)) == shared for item in bonds)
        == 1
    )
    assert len(bonds) == 11
    assert all(
        not report.violated() for report in constraint_residuals(model, state, bonds)
    )
    assert model.provenance["ring_system_kind"] == "fused"
    assert model.provenance["chemical_scope"].startswith("geometric constraint model")
    assert (
        "not an energy, NEB, or transition-state prediction"
        in model.provenance["chemical_scope"]
    )
    assert model.provenance["stereochemistry_verified"] is False
    assert system.atom_ids == model.provenance["ring_atom_blocks"][0]
    assert len(system.active_dofs()) == 3 * len(model.body(system.body_id).atom_ids) - 6
    with pytest.raises(UnsupportedStructureError):
        build_ring_model(structure, RingPolicy(rings[0]))


def test_single_link_branch_is_transported_and_a_second_link_is_refused():
    structure, rings = fused_naphthalene()
    points = np.asarray(structure.positions, dtype=float)
    outward = points[3] - points.mean(axis=0)
    attached = points[3] + 1.5 * outward / np.linalg.norm(outward)
    substituted = Atoms(f"C{len(points) + 1}", positions=np.vstack((points, attached)))
    system = build_ring_system_model(substituted, _policy(rings, "fused"))
    model = system.model
    assert [body.body_id for body in model.bodies] == ["ring000", "branch000"]
    assert model.provenance["fixed_joint_ids"] == ("ring_joint000",)
    reference = model.reference_state()
    delta = np.zeros(tangent_size(model))
    delta[system.active_dofs()[0]] = 0.1
    moved = model.forward(apply_tangent(model, reference, delta))
    original = np.linalg.norm(substituted.positions[3] - substituted.positions[10])
    assert np.linalg.norm(moved[3] - moved[10]) == pytest.approx(original, abs=1e-10)
    assert not np.allclose(moved[10], substituted.positions[10])

    midpoint = 0.5 * (points[3] + points[4])
    bridging = np.vstack((points, midpoint + np.array([0.0, 0.0, 1.37])))
    with pytest.raises(UnsupportedStructureError, match="multiple links"):
        build_ring_system_model(
            Atoms(f"C{len(bridging)}", positions=bridging), _policy(rings, "fused")
        )


def test_spiro_provenance_names_the_single_shared_atom():
    structure, rings = spiro_pentagons()
    system = build_ring_system_model(structure, _policy(rings, "spiro"))
    provenance = system.model.provenance
    assert provenance["ring_system_kind"] == "spiro"
    assert len(provenance["shared_atoms"]) == 1
    state = system.model.reference_state()
    assert np.allclose(system.model.forward(state), structure.positions, atol=1e-8)


def test_bridged_pair_builds_and_fused_label_is_refused():
    structure, rings = bridged_five_and_six()
    system = build_ring_system_model(structure, _policy(rings, "bridged"))
    assert system.model.provenance["ring_system_kind"] == "bridged"
    assert system.model.provenance["ring_sizes"] == (6, 5)
    assert len(system.model.provenance["shared_atoms"]) == 2
    state = system.model.reference_state()
    assert np.allclose(system.model.forward(state), structure.positions, atol=1e-8)
    with pytest.raises(UnsupportedStructureError, match="fused"):
        build_ring_system_model(structure, _policy(rings, "fused"))


def test_three_ring_bridge_and_optional_cross_ring():
    structure, rings = norbornane_like()
    system = build_ring_system_model(structure, _policy(rings, "bridged"))
    assert system.model.provenance["ring_system_kind"] == "bridged"
    assert system.model.provenance["ring_sizes"] == (5, 5, 6)
    assert len(system.model.provenance["shared_atoms"]) == 2

    pair_structure, pair_rings = bridged_five_and_six()
    cross = (0, 2, 3, 1, 8)
    accepted = build_ring_system_model(
        pair_structure, _policy((*pair_rings, cross), "bridged")
    )
    assert accepted.model.provenance["ring_system_kind"] == "bridged"
    assert accepted.model.provenance["ring_sizes"] == (6, 5, 5)
    with pytest.raises(UnsupportedStructureError, match="bridged"):
        build_ring_system_model(
            pair_structure,
            _policy((*pair_rings, pair_rings[0]), "bridged"),
        )


def test_unbonded_four_membered_index_list_is_refused():
    structure, _rings = fused_naphthalene()
    with pytest.raises(KinematicError, match="bonded cyclic order"):
        build_ring_system_model(
            structure,
            RingSystemPolicy((RingPolicy(range(4)), RingPolicy(range(6))), "fused"),
        )


def test_polycycle_alias_classifies_a_fused_system():
    structure, rings = fused_naphthalene()
    system = build_ring_system_model(structure, _policy(rings, "polycycle"))
    assert system.model.provenance["ring_system_kind"] == "fused"
    assert system.model.provenance["ring_system_requested_kind"] == "polycycle"


def test_spiro_atom_with_conflicting_rs_labels_is_refused():
    structure, rings = spiro_pentagons()
    labels = np.array(["R"] + [""] * (len(structure) - 1))
    structure.set_array("cip_code", labels)
    structure.chemical_entity = FiniteChemicalEntity(
        entity_id="spiro",
        atoms=tuple(
            ChemicalAtom(
                f"m0:a{index}",
                "C",
                stereochemistry="S" if index == 0 else None,
            )
            for index in range(len(structure))
        ),
        bonds=(),
    )
    with pytest.raises(KinematicError, match="conflicting R/S declarations"):
        build_ring_system_model(structure, _policy(rings, "spiro"))


def test_policies_must_agree_and_unknown_kind_is_refused():
    structure, rings = fused_naphthalene()
    with pytest.raises(KinematicError, match="bond_policy"):
        build_ring_system_model(
            structure,
            RingSystemPolicy(
                (
                    RingPolicy(rings[0]),
                    RingPolicy(
                        rings[1],
                        bond_policy="bounded",
                        bond_bounds_A=[(1.2, 1.9)] * 6,
                    ),
                ),
                "fused",
            ),
        )
    with pytest.raises(UnsupportedStructureError, match="ladder"):
        RingSystemPolicy((RingPolicy(rings[0]), RingPolicy(rings[1])), "ladder")
    with pytest.raises(UnsupportedStructureError, match="reference_state"):
        build_ring_system_model(
            structure, _policy(rings, "fused"), reference_state=object()
        )
    with pytest.raises(UnsupportedStructureError, match="non-default decomposition"):
        build_ring_system_model(
            structure,
            _policy(rings, "fused"),
            decomposition=DecompositionPolicy(rotatable_policy="none"),
        )


def test_scheduled_fused_bonds_follow_unique_edges_not_the_atom_union():
    """Eleven real cycle bonds, including the shared edge, and no invented chord."""
    structure, rings = fused_naphthalene()
    bounds = tuple((1.2, 1.7) for _ in range(11))
    system = build_ring_system_model(
        structure,
        RingSystemPolicy(
            (
                RingPolicy(rings[0], bond_policy="scheduled", bond_bounds_A=bounds),
                RingPolicy(
                    rings[1],
                    bond_policy="scheduled",
                    bond_bounds_A=tuple((1.2, 1.7) for _ in range(6)),
                ),
            ),
            "fused",
        ),
    )
    model = system.model
    edges = tuple(tuple(pair) for pair in model.provenance["ring_bond_edges"])
    required = scheduled_ring_bonds(model)
    assert len(edges) == 11
    assert required == tuple(frozenset(pair) for pair in edges)
    union = tuple(model.provenance["ring_atoms"])
    walked = {
        frozenset((union[index], union[(index + 1) % len(union)]))
        for index in range(len(union))
    }
    assert set(required) - walked
    assert walked - set(required)
    tasks = tuple(
        ObservableTarget(AtomDistance(source, target), [1.45], mode="hard")
        for source, target in edges
    )
    assert missing_scheduled_bond_tasks(model, tasks) == ()
    missing = missing_scheduled_bond_tasks(model, tasks[:-1])
    assert missing == (frozenset(edges[-1]),)
    reference = model.reference_state()
    positions = model.forward(reference)
    scheduled, checks = _scheduled_bond_contract(model, reference, positions, 1e-6)
    produced = tuple(
        frozenset((task.observable.atom_id_a, task.observable.atom_id_b))
        for task in scheduled
    )
    assert produced == required
    assert len(checks) == 11
    assert all(check.target > 0.0 for check in checks)


def _scheduled_system(structure, rings, kind: str, n_edges: int):
    bounds = tuple((1.1, 1.9) for _ in range(n_edges))
    return build_ring_system_model(
        structure,
        RingSystemPolicy(
            (
                RingPolicy(rings[0], bond_policy="scheduled", bond_bounds_A=bounds),
                RingPolicy(
                    rings[1],
                    bond_policy="scheduled",
                    bond_bounds_A=tuple((1.1, 1.9) for _ in range(len(rings[1]))),
                ),
            ),
            kind,
        ),
    ).model


def _drop_edges(model, edges):
    provenance = dict(model.provenance)
    if edges is None:
        provenance.pop("ring_bond_edges", None)
    else:
        provenance["ring_bond_edges"] = edges
    return replace(model, provenance=provenance)


def test_multi_ring_scheduled_edges_fail_closed_and_monocycles_keep_the_cycle():
    fused = _scheduled_system(*fused_naphthalene(), "fused", 11)
    real = tuple(tuple(pair) for pair in fused.provenance["ring_bond_edges"])
    assert len(ring_bond_edge_pairs(fused)) == 11
    for empty in (None, (), []):
        broken = _drop_edges(fused, empty)
        with pytest.raises(ValueError, match="ring_bond_edges"):
            ring_bond_edge_pairs(broken)
    incomplete = real[:-1]
    with pytest.raises(ValueError, match="invariants"):
        ring_bond_edge_pairs(_drop_edges(fused, incomplete))
    union = tuple(fused.provenance["ring_atoms"])
    walked = {
        frozenset((union[index], union[(index + 1) % len(union)]))
        for index in range(len(union))
    }
    fictitious = next(iter(walked - {frozenset(pair) for pair in real}))
    replaced = real[:-1] + (tuple(fictitious),)
    with pytest.raises(ValueError, match="invariants"):
        ring_bond_edge_pairs(_drop_edges(fused, replaced))

    spiro = _scheduled_system(*spiro_pentagons(), "spiro", 10)
    with pytest.raises(ValueError, match="ring_bond_edges"):
        ring_bond_edge_pairs(_drop_edges(spiro, ()))

    angles = np.arange(6) * 2.0 * np.pi / 6.0
    radius = 1.5 / (2.0 * np.sin(np.pi / 6.0))
    xyz = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), np.zeros(6))
    )
    mono = build_ring_model(
        Atoms("C6", positions=xyz),
        RingPolicy(range(6), bond_policy="scheduled", bond_bounds_A=((1.2, 1.8),) * 6),
    ).model
    legacy = _drop_edges(mono, None)
    recovered = ring_bond_edge_pairs(legacy)
    atoms = tuple(legacy.provenance["ring_atoms"])
    assert len(recovered) == 6
    assert frozenset((atoms[-1], atoms[0])) in {frozenset(pair) for pair in recovered}
