"""Deterministic decomposition into bodies, joints and closure edges (M1)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import (
    DecompositionError,
    DecompositionPolicy,
    FlexibilityPolicy,
    UnsupportedStructureError,
    build_decomposition,
    structure_view,
)
from molcrys_kit.kinematics.decomposition import (
    CellPolicy,
    ComponentView,
    StructureView,
)
from molcrys_kit.structures.crystal import MolecularCrystal


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        step = length * np.array([np.cos(angle), np.sin(angle), 0.0])
        positions[index] = positions[index - 1] + step
    return positions


def ring_positions(n_atoms: int = 6, length: float = 1.5) -> np.ndarray:
    radius = length / (2.0 * np.sin(np.pi / n_atoms))
    angles = np.linspace(0.0, 2.0 * np.pi, n_atoms, endpoint=False)
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.zeros(n_atoms)]
    )


def branched_positions() -> np.ndarray:
    """Central carbon with three two-atom arms (three bridges, three bodies)."""
    apex = np.array([0.0, 0.0, 0.0])
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [-0.5, np.sqrt(3.0) / 2.0, 0.0],
            [-0.5, -np.sqrt(3.0) / 2.0, 0.0],
        ]
    )
    first = apex + 1.5 * directions
    second = first + 1.5 * directions
    return np.vstack([apex, first, second])


class _GraphSource:
    """Minimal component source exposing a pre-built graph."""

    def __init__(self, graph):
        self._graph = graph

    def get_graph(self):
        return self._graph


def view_from_graph(graph) -> StructureView:
    n_atoms = graph.number_of_nodes()
    symbols = tuple("C" for _ in range(n_atoms))
    positions = np.column_stack(
        [np.arange(n_atoms) * 1.5, np.zeros(n_atoms), np.zeros(n_atoms)]
    )
    atom_ids = tuple(f"a{index}" for index in range(n_atoms))
    component = ComponentView(
        index=0,
        source=_GraphSource(graph),
        atom_ids=atom_ids,
        symbols=symbols,
        positions=positions,
        global_indices=tuple(range(n_atoms)),
    )
    return StructureView(
        structure=None,
        atom_ids=atom_ids,
        symbols=symbols,
        positions=positions,
        lattice=None,
        pbc=(False, False, False),
        components=(component,),
        index_of={atom_id: index for index, atom_id in enumerate(atom_ids)},
    )


def _signature(result) -> tuple:
    bodies = tuple(
        (
            body.body_id,
            body.atom_ids,
            body.is_root,
            body.parent_id,
            body.joint_id,
        )
        for body in result.bodies
    )
    joints = tuple(
        (
            joint.joint_id,
            joint.parent_body_id,
            joint.child_body_id,
            joint.chemical_anchor,
            joint.provenance,
            joint.kind,
            tuple(np.round(joint.axis_parent, 12)),
        )
        for joint in result.joints
    )
    modes = tuple(
        (mode.mode_id, mode.body_id, mode.kind, mode.basis.shape)
        for mode in result.modes
    )
    return bodies, joints, modes, tuple(result.closure_edges)


# ── determinism and shape ───────────────────────────────────────────


def test_deterministic_rebuild_has_identical_ids_and_joints():
    view = structure_view(Atoms("C6", positions=zigzag(6)))
    first = build_decomposition(view)
    second = build_decomposition(view)
    assert _signature(first) == _signature(second)
    assert first.warnings == second.warnings


def test_two_body_chain_has_one_hinge():
    positions = zigzag(4)
    view = structure_view(Atoms("C4", positions=positions))
    result = build_decomposition(view)
    assert len(result.bodies) == 2
    assert len(result.joints) == 1
    root = [body for body in result.bodies if body.is_root]
    assert len(root) == 1
    assert root[0].size == 2
    joint = result.joints[0]
    assert joint.kind == "torsion"
    assert joint.period == pytest.approx(2.0 * np.pi)
    assert joint.provenance == "untyped-bridge"
    assert any("untyped" in warning for warning in result.warnings)
    # Centring leaves a round-off residual proportional to the coordinate
    # magnitude, not an absolute one.
    centring_atol = 8 * np.finfo(float).eps * max(1.0, float(np.abs(positions).max()))
    for body in result.bodies:
        np.testing.assert_allclose(
            body.local_positions.mean(axis=0), 0.0, rtol=0.0, atol=centring_atol
        )


def test_branched_fixture_produces_a_rooted_three_body_forest():
    view = structure_view(Atoms("C7", positions=branched_positions()))
    result = build_decomposition(view)
    assert len(result.bodies) == 4
    assert len(result.joints) == 3
    roots = [body for body in result.bodies if body.is_root]
    assert len(roots) == 1
    assert sum(body.size for body in result.bodies) == 7
    owned = [atom_id for body in result.bodies for atom_id in body.atom_ids]
    assert sorted(owned) == sorted(view.atom_ids)
    assert len(set(owned)) == len(owned)
    for body in result.bodies:
        if body.is_root:
            continue
        assert body.parent_id is not None
        assert body.joint_id is not None


# ── rings and terminal atoms ────────────────────────────────────────


def test_ring_bond_is_not_cut_by_default():
    view = structure_view(Atoms("C6", positions=ring_positions(6)))
    result = build_decomposition(view)
    assert len(result.bodies) == 1
    assert result.joints == ()
    assert result.closure_edges == ()


def test_terminal_atoms_get_no_joint():
    view = structure_view(Atoms("C5", positions=zigzag(5)))
    result = build_decomposition(view)
    terminal = {view.atom_ids[0], view.atom_ids[-1]}
    for joint in result.joints:
        assert terminal.isdisjoint(joint.chemical_anchor)
    # A five-atom chain has four bridges but only the two interior ones survive.
    assert len(result.joints) == 2


def test_forced_monocyclic_ring_cut_is_a_closure_edge():
    view = structure_view(Atoms("C6", positions=ring_positions(6)))
    pair = (view.atom_ids[0], view.atom_ids[1])
    result = build_decomposition(view, policy=DecompositionPolicy(force_joints=(pair,)))
    assert result.closure_edges == (pair,)
    assert any("closure" in warning for warning in result.warnings)
    assert len(result.bodies) == 1


def test_forced_non_ring_bond_becomes_a_forced_joint():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    middle = (view.atom_ids[1], view.atom_ids[2])
    result = build_decomposition(
        view,
        policy=DecompositionPolicy(rotatable_policy="none", force_joints=(middle,)),
    )
    assert len(result.joints) == 1
    assert result.joints[0].provenance == "forced"
    assert len(result.bodies) == 2


def test_unknown_force_joint_atom_id_raises():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    with pytest.raises(DecompositionError, match="unknown atom id"):
        build_decomposition(
            view,
            policy=DecompositionPolicy(force_joints=(("missing", view.atom_ids[1]),)),
        )


def test_forced_bond_outside_the_graph_raises():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    with pytest.raises(DecompositionError, match="not a bond"):
        build_decomposition(
            view,
            policy=DecompositionPolicy(
                force_joints=((view.atom_ids[0], view.atom_ids[3]),)
            ),
        )


def test_fused_ring_system_is_refused():
    graph = nx.Graph()
    for cycle in ([0, 1, 2, 3, 4, 5], [0, 1, 6, 7, 8, 9]):
        for index in range(6):
            graph.add_edge(cycle[index], cycle[(index + 1) % 6])
    view = view_from_graph(graph)
    with pytest.raises(UnsupportedStructureError, match="fused|spiro|bridged"):
        build_decomposition(
            view, policy=DecompositionPolicy(force_joints=(("a1", "a2"),))
        )


# ── untyped policy and caps ─────────────────────────────────────────


def test_typed_single_bonds_are_kept_and_typed_double_bonds_dropped():
    from molcrys_kit.chemistry.models import (
        BondKind,
        ChemicalAtom,
        ChemicalBond,
        FiniteChemicalEntity,
        InferenceStatus,
    )

    lattice = np.diag([20.0, 20.0, 20.0])
    crystal = MolecularCrystal(
        lattice, [Atoms("C5", positions=zigzag(5))], pbc=(False, False, False)
    )
    molecule = crystal.molecules[0]
    atom_ids = tuple(str(value) for value in molecule.get_array("mck_atom_id"))
    atoms = tuple(ChemicalAtom(atom_id=atom_id, element="C") for atom_id in atom_ids)
    bonds = (
        ChemicalBond(
            atom1_id=atom_ids[0],
            atom2_id=atom_ids[1],
            order=1.0,
            kind=BondKind.COVALENT,
        ),
        ChemicalBond(
            atom1_id=atom_ids[1],
            atom2_id=atom_ids[2],
            order=2.0,
            kind=BondKind.COVALENT,
        ),
        ChemicalBond(
            atom1_id=atom_ids[2],
            atom2_id=atom_ids[3],
            order=1.0,
            kind=BondKind.COVALENT,
        ),
        ChemicalBond(
            atom1_id=atom_ids[3],
            atom2_id=atom_ids[4],
            order=1.0,
            kind=BondKind.COVALENT,
        ),
    )
    molecule.chemical_entity = FiniteChemicalEntity(
        entity_id="molecule:0",
        atoms=atoms,
        bonds=bonds,
        status=InferenceStatus.INFERRED,
    )
    result = build_decomposition(structure_view(crystal))
    anchors = {joint.chemical_anchor for joint in result.joints}
    assert anchors == {(atom_ids[2], atom_ids[3])}
    assert all(joint.provenance == "single-bond" for joint in result.joints)
    assert not any("untyped" in warning for warning in result.warnings)
    assert result.provenance["components"][0]["typed_dropped"] == 1


def test_untyped_bridges_can_be_refused():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    result = build_decomposition(
        view, policy=DecompositionPolicy(allow_untyped_bridges=False)
    )
    assert result.joints == ()
    assert len(result.bodies) == 1
    assert any("dropped" in warning for warning in result.warnings)


def test_large_angle_paths_use_all_bridges_provenance():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    result = build_decomposition(
        view, policy=DecompositionPolicy(rotatable_policy="all_bridges")
    )
    assert len(result.joints) == 1
    assert result.joints[0].provenance == "all-bridges"


def test_max_rotatable_bonds_truncates_and_records_provenance():
    view = structure_view(Atoms("C6", positions=zigzag(6)))
    result = build_decomposition(
        view, policy=DecompositionPolicy(max_rotatable_bonds=1)
    )
    assert len(result.joints) == 1
    truncations = result.provenance["truncations"]
    assert truncations and truncations[0]["limit"] == 1
    assert truncations[0]["dropped"]
    assert any("truncated" in warning for warning in result.warnings)


def test_excluded_and_forbidden_pairs_are_not_cut():
    view = structure_view(Atoms("C6", positions=zigzag(6)))
    middle = (view.atom_ids[2], view.atom_ids[3])
    excluded = build_decomposition(
        view, policy=DecompositionPolicy(exclude_atom_pairs=(middle,))
    )
    forbidden = build_decomposition(
        view, policy=DecompositionPolicy(forbid_joints=(middle,))
    )
    assert middle not in [joint.chemical_anchor for joint in excluded.joints]
    assert middle not in [joint.chemical_anchor for joint in forbidden.joints]


# ── periodic views and cells ───────────────────────────────────────


def test_cell_chart_only_for_periodic_structures():
    non_periodic = structure_view(Atoms("C4", positions=zigzag(4)))
    assert build_decomposition(non_periodic, cell=CellPolicy()).cell_chart is None

    lattice = np.diag([12.0, 12.0, 12.0])
    crystal = MolecularCrystal(
        lattice, [Atoms("C4", positions=zigzag(4))], pbc=(True, False, False)
    )
    view = structure_view(crystal)
    assert view.connectivity_regime == "molecular"
    result = build_decomposition(view, cell=CellPolicy())
    assert result.cell_chart is not None
    assert np.allclose(result.cell_chart.reference_lattice, lattice)
    assert result.cell_chart.max_strain == pytest.approx(0.05)


def test_disabled_cell_policy_creates_no_chart():
    lattice = np.diag([12.0, 12.0, 12.0])
    crystal = MolecularCrystal(
        lattice, [Atoms("C4", positions=zigzag(4))], pbc=(True, True, True)
    )
    result = build_decomposition(
        structure_view(crystal), cell=CellPolicy(enabled=False)
    )
    assert result.cell_chart is None


def test_extended_connectivity_is_refused():
    from dataclasses import replace

    view = replace(
        structure_view(Atoms("C4", positions=zigzag(4))),
        connectivity_regime="extended",
    )
    with pytest.raises(UnsupportedStructureError, match="extended"):
        build_decomposition(view)
    permitted = build_decomposition(
        view, policy=DecompositionPolicy(require_finite_components=False)
    )
    assert len(permitted.bodies) >= 1


# ── pair workflow ───────────────────────────────────────────────────


def _pair_views():
    initial = Atoms("C4", positions=zigzag(4))
    target = Atoms("C4", positions=zigzag(4))
    positions = target.get_positions()
    positions[3] += np.array([0.0, 0.0, 0.01])
    target.set_positions(positions)
    return structure_view(initial), structure_view(target)


def test_pair_workflow_creates_a_pair_derived_mode_and_mapping():
    view, target = _pair_views()
    result = build_decomposition(view, pair=target, flexibility=FlexibilityPolicy())
    assert result.mapping == {atom_id: atom_id for atom_id in view.atom_ids}
    assert len(result.modes) == 1
    mode = result.modes[0]
    assert mode.kind == "bounded_shape"
    assert mode.provenance == "pair-derived"
    assert mode.bounds == (0.0, 1.0)
    body = next(body for body in result.bodies if body.body_id == mode.body_id)
    assert mode.basis.shape == (1, body.size, 3)


def test_pair_workflow_clips_displacement_and_warns():
    view, target = _pair_views()
    # Exercise clipping without breaking the target's independently inferred
    # covalent graph, which a complete structure endpoint must preserve.
    target_atoms = target.structure.copy()
    target_positions = target_atoms.get_positions()
    target_positions[3, 2] += 0.4
    target_atoms.set_positions(target_positions)
    target = structure_view(target_atoms)
    displacement_limit = 0.001
    result = build_decomposition(
        view,
        pair=target,
        flexibility=FlexibilityPolicy(max_local_displacement_A=displacement_limit),
    )
    assert result.modes
    maximum = np.linalg.norm(result.modes[0].basis[0], axis=1).max()
    assert maximum <= displacement_limit + 1e-12
    assert any("not exactly representable" in warning for warning in result.warnings)


def test_explicit_pair_mapping_wins():
    view, target = _pair_views()
    mapping = {atom_id: atom_id for atom_id in view.atom_ids}
    result = build_decomposition(view, pair=target, pair_mapping=mapping)
    assert result.mapping == mapping
    assert result.provenance["pair"]["method"] == "explicit"


def test_unknown_explicit_mapping_raises():
    view, target = _pair_views()
    with pytest.raises(DecompositionError, match="unknown atom id"):
        build_decomposition(view, pair=target, pair_mapping={"nope": "m0:a0"})


def test_free_basis_is_used_verbatim():
    view = structure_view(Atoms("C4", positions=zigzag(4)))
    basis = {view.atom_ids[3]: np.array([0.0, 0.0, 0.02])}
    result = build_decomposition(
        view,
        flexibility=FlexibilityPolicy(mode="free", free_basis=basis),
    )
    assert len(result.modes) == 1
    mode = result.modes[0]
    assert mode.kind == "free"
    assert mode.provenance == "caller-declared free basis"
    body = next(body for body in result.bodies if body.body_id == mode.body_id)
    index = body.atom_ids.index(view.atom_ids[3])
    assert np.allclose(mode.basis[0, index], [0.0, 0.0, 0.02])


def test_protected_group_rigid_component_is_projected_out():
    initial = Atoms("C6", positions=zigzag(6))
    view = structure_view(initial)
    # A four-atom child body keeps the protected group clear of the joint anchor
    # atom, which the joint-anchor projection freezes independently.
    policy = DecompositionPolicy(
        forbid_joints=(
            (view.atom_ids[2], view.atom_ids[3]),
            (view.atom_ids[3], view.atom_ids[4]),
        )
    )
    positions = initial.get_positions()
    positions[5] += np.array([0.0, 0.0, 0.02])
    target = structure_view(Atoms("C6", positions=positions))
    group = (view.atom_ids[3], view.atom_ids[4], view.atom_ids[5])
    result = build_decomposition(
        view,
        pair=target,
        policy=policy,
        flexibility=FlexibilityPolicy(protected_atom_groups=(group,)),
    )
    assert result.modes
    assert result.provenance["protected_projections"]
    mode = result.modes[0]
    body = next(body for body in result.bodies if body.body_id == mode.body_id)
    indices = [body.atom_ids.index(atom_id) for atom_id in group]
    group_basis = mode.basis[0][indices]
    points = body.local_positions[indices]
    centered = points - points.mean(axis=0)
    # The projected displacement is orthogonal to translations and rotations.
    for axis in np.eye(3):
        assert abs(float(np.dot(group_basis.sum(axis=0), axis))) <= 1e-12
        rotation = np.cross(axis, centered).reshape(-1)
        assert abs(float(np.dot(group_basis.reshape(-1), rotation))) <= 1e-12
