"""Declared topology changes and their exact edge-image conventions."""

from io import StringIO

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from molcrys_kit.analysis import validate_kinematic_path
from molcrys_kit.kinematics import (
    CellPolicy, ContactPolicy, DecompositionPolicy, FlexibilityPolicy, KinematicError, KinematicModel, SolverBudget,
)
from molcrys_kit.kinematics.optimize import SolverStatus
from molcrys_kit.operations import (
    ArcLengthSampling, IntervalContactOptions, interpolate_kinematic, optimize_kinematic_path,
)
from molcrys_kit.periodic import PeriodicEmbedding, adapt_caller_graph, apply_node_gauge, apply_unimodular_basis
from molcrys_kit.structures._chemistry_metadata import CHEMISTRY_INFO_KEY
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule


def _atoms(symbols, xyz, ids, cell=None):
    atoms = Atoms(symbols, positions=xyz, cell=cell, pbc=cell is not None)
    atoms.set_array("mck_atom_id", np.array(ids))
    return atoms


def _graph(atoms, edges, orders=None):
    attrs = None if orders is None else [{"order": order} for order in orders]
    return adapt_caller_graph(atoms.arrays["mck_atom_id"].tolist(), edges, pbc=tuple(map(bool, atoms.pbc)), edge_attributes=attrs)


def _transfer():
    left = _atoms("OOH", [[0, 0, 0], [2.8, 0, 0], [.9, 0, 0]],
                  ("donor", "acceptor", "h"), cell=[10, 10, 10])
    right = left.copy()
    right.positions[-1] = [1.9, 0, 0]
    return left, right, _graph(left, [("donor", "h", (0, 0, 0))], ["Single"]), _graph(
        right, [("acceptor", "h", (0, 0, 0))], ["Single"]
    )


def _model(left, right, first, last, mapping=None, **kwargs):
    ids = left.arrays["mck_atom_id"].tolist()
    mapping = mapping if mapping is not None else dict(zip(ids, ids))
    return KinematicModel.from_structure_pair(
        left, right, mapping=mapping, topology_mode="conserved_skeleton", endpoint_graphs=(first, last), **kwargs,
    )


def test_transfer_keeps_an_independent_proton_and_exports_one_reaction_contract():
    left, right, first, last = _transfer()
    model = _model(left, right, first, last)
    start, finish = model.paired_endpoint_states
    np.testing.assert_allclose(model.forward(start), left.positions, atol=1e-12)
    np.testing.assert_allclose(model.forward(finish), right.positions, atol=1e-12)
    assert ("h",) in {body.atom_ids for body in model.bodies if body.is_root}
    topology = model.reactive_topology
    assert not topology.E_keep
    assert topology.E_break[0].atom_ids == ("donor", "h")
    assert topology.E_form[0].atom_ids == ("acceptor", "h")
    assert _model(right, left, last, first).reactive_topology.E_break[0].atom_ids == topology.E_form[0].atom_ids
    assert topology.audit_observed_graph(last)["passed"]
    new_bond = _graph(left, [("donor", "acceptor",(0, 0, 0))])
    assert not topology.audit_observed_graph(new_bond)["passed"]

    path = interpolate_kinematic(model, start, finish, n_images=5)
    # Expected y and z are exactly 0: use the 1e-12 A endpoint bound above
    # instead of demanding bit-exact zeros from the interpolated proton.
    np.testing.assert_allclose(path.positions_at(.5)[2], [1.4, 0, 0], atol=1e-12)
    bound = path.contact_policy.bind(model)
    assert bound.policy.graph_distance_exclusion is None
    assert bound.excludes(0, 2, (0, 0, 0))
    assert not bound.excludes(0, 2, (1, 0, 0))
    buffer = StringIO()
    write(buffer, path.to_ase_images(sampling=ArcLengthSampling(5)), format="extxyz")
    buffer.seek(0)
    images = read(buffer, index=":", format="extxyz")
    key = "kinematic_reaction_topology"
    assert all(key not in frame.info for frame in images[:-1])
    assert images[-1].info[key] == topology.to_dict()


def test_conserved_skeleton_rejects_an_isotope_mismatch_and_partial_mapping():
    left, right, first, last = _transfer()
    with pytest.raises(KinematicError, match="complete bijection"):
        _model(left, right, first, last, mapping={"h":"h"})
    left.set_array("isotope", np.array([0, 0, 2]))
    with pytest.raises(KinematicError, match="isotope mismatch"):
        _model(left, right, first, last)


def test_reactive_export_keeps_fragment_ids_and_drops_endpoint_chemistry():
    left, right, first, last = _transfer()
    model = _model(left, right, first, last)
    template = left.copy()
    template.set_array("molecule_index", np.array([0, 1, 0]))
    template.set_array("formal_charge", np.array([0, -1, 0]))
    template.info[CHEMISTRY_INFO_KEY] = {"kind": "original partition"}
    path = interpolate_kinematic(model, *model.paired_endpoint_states)
    frames = path.to_ase_images(template=template)
    for image in frames:
        assert CHEMISTRY_INFO_KEY not in image.info
        assert "molecule_index" not in image.arrays
        assert "formal_charge" not in image.arrays
        np.testing.assert_array_equal(image.arrays["kinematic_fragment_index"], np.array([0, 1, 2]))
    assert CHEMISTRY_INFO_KEY in template.info and "molecule_index" in template.arrays


def test_reactive_crystal_export_refuses_even_a_matching_fragment_partition():
    left, right, first, last = _transfer()
    model = _model(left, right, first, last)
    template = MolecularCrystal(
        left.cell.array, [CrystalMolecule(left[[i]], check_pbc=False) for i in range(len(left))],
        pbc=tuple(map(bool, left.pbc)),
    )
    path = interpolate_kinematic(model, *model.paired_endpoint_states)
    assert len(template.molecules) == len(model.view.components)
    with pytest.raises(KinematicError, match="conserved skeleton paths require ASE frames"):
        path.to_crystal_frames(template=template)
    assert len(path.to_ase_images()) == path.n_frames


def test_formation_across_a_boundary_survives_reordering_wrapping_and_basis_change():
    lattice = np.diag([10., 9., 8.])
    atoms = ("a", "b", "c", "d")
    left = _atoms("CCCC", [[1.0, 0, 0], [2.3, 0, 0], [7.2, 0, 0], [5.9, 0, 0]], atoms, lattice)
    nominal_finish = [[1.0, 0, 0], [2.3, 0, 0], [9.5, 0, 0], [8.2, 0, 0]]
    names = {atom: f"target:{atom}" for atom in atoms}
    kept = [("a", "b", (0, 0, 0)), ("c", "d", (0, 0, 0))]
    first = _graph(left, kept, ["Single", "Single"])
    source_graph = adapt_caller_graph(
        list(names.values()),
        [(names[i], names[j], shift) for i, j, shift in (*kept, ("a", "c", (-1, 0, 0)))],
        edge_attributes=[{"order": "Single"}]*3,
    )
    embed = PeriodicEmbedding(tuple(zip(names.values(), map(tuple, nominal_finish))), tuple(map(tuple, lattice)))
    wrapped = apply_node_gauge(source_graph.graph, {names["c"]: (1, 0, 0)}, embed)
    transformed = apply_unimodular_basis(wrapped.graph, ((1, 1, 0), (0, 1, 0), (0, 0, 1)), wrapped.embedding)
    order = ("d", "b", "a", "c")
    target_ids = tuple(names[atom] for atom in order)
    right = _atoms("CCCC", [transformed.embedding.position(atom) for atom in target_ids],
                   target_ids, transformed.embedding.lattice_A)
    model = _model(
        left, right, first, transformed.graph, names,
        endpoint_gauges=(None, {names["c"]: (-1, 0, 0)}),
        endpoint_basis_changes=(None, ((1, -1, 0), (0, 1, 0), (0, 0, 1))),
    )
    topology = model.reactive_topology
    assert topology.E_form[0].atom_ids == ("a", "c")
    assert topology.E_form[0].image_of_second == (-1, 0, 0)
    assert topology.E_form[0].endpoint_distances_A == pytest.approx((3.8, 1.5))
    np.testing.assert_allclose(model.forward(model.paired_endpoint_states[1]), nominal_finish, atol=1e-12)
    policy = topology.contact_policy().bind(model)
    assert policy.excludes(0, 2, (1, 0, 0))
    assert not policy.excludes(0, 2, (0, 0, 0))
    assert not policy.excludes(0, 2, (-1, 0, 0))


def test_variable_cell_keeps_periodic_bond_lengths_and_shifted_contact_rules():
    ids = ("a", "b")
    left = _atoms("CC", [[.4, 0, 0], [9., 0, 0]], ids, [10, 10, 10])
    right = _atoms("CC", [[.4, 0, 0], [9.5, 0, 0]], ids, [10.5, 10, 10])
    edges = [("a", "b", (-1, 0, 0)), ("a", "a", (1, 0, 0))]
    model = _model(left, right, _graph(left, edges), _graph(right, edges), cell=CellPolicy(max_strain=.12))
    topology = model.reactive_topology
    assert topology.image_gauge["b"] == (-1, 0, 0)
    opts = ContactPolicy(default_min_separation_A=.3, image_pair_thresholds={("a", "b", (0, 0, 0)): 3.})
    policy = topology.contact_policy(opts)
    assert policy.image_pair_thresholds[("a", "b", (-1, 0, 0))] == 3.
    assert ("a", "b", (0, 0, 0)) in policy.excluded_atom_image_pairs
    assert ("a", "a", (1, 0, 0)) in policy.excluded_atom_image_pairs
    path = interpolate_kinematic(model, *model.paired_endpoint_states, n_images=5, contact_policy=policy)
    for s in (0., .25, .5, .75, 1.):
        positions = path.positions_at(s)
        assert np.linalg.norm(positions[1]-positions[0]) == pytest.approx(1.4)
    result = optimize_kinematic_path(path, interval_contacts=IntervalContactOptions(.2, feasibility_only=True))
    assert result.solver.converged
    report = result.solver.contact_report["interval_contacts"]
    assert report["sampled_distance_guards"]["checked"] == 2
    assert not report["sampled_distance_guards"]["failures"]


def test_existing_ring_retains_orders_and_supports_two_forming_bonds():
    ids = ("a", "b", "c", "d")
    left = _atoms("CCCC", [[0, 0, 0], [1.4, 0, 0], [.6, 1.3, 0], [.65, -3, 0]], ids)
    right = left.copy()
    right.positions[1, 0] = 1.46
    right.positions[3, 1] = -1.35
    edges = [("a", "b", (0, 0, 0)), ("a", "c", (0, 0, 0)), ("b", "c", (0, 0, 0))]
    first = _graph(left, edges, ["Double", "Aromatic", "Single"])
    last = _graph(right, [*edges, ("a", "d", (0, 0, 0)), ("b", "d", (0, 0, 0))],
                  ["Single", "ar", "Single", "Single", "Single"])
    model = _model(left, right, first, last)
    topology = model.reactive_topology
    assert len(topology.E_keep) == 3
    assert len(topology.E_form) == 2
    assert topology.E_order[0].atom_ids == ("a", "b")
    assert len(topology.E_order) == 1
    assert ("a", "b", "c") in {body.atom_ids for body in model.bodies}
    path = interpolate_kinematic(model, *model.paired_endpoint_states, n_images=11)
    report = validate_kinematic_path(path, checks=("fk_finite", "constraint_satisfaction"))
    assert report.check("constraint_satisfaction").passed
    for s in np.linspace(0, 1, 11):
        pos = path.positions_at(float(s))
        assert 1.35 <= np.linalg.norm(pos[1]-pos[0]) <= 1.51


def test_rejects_conflicting_periodic_orders_and_retains_budget_refusal():
    left, right, first, last = _transfer()
    duplicate = _graph(left, [("donor", "h", (0, 0, 0)), ("h", "donor", (0, 0, 0))], ["Single", "Double"])
    with pytest.raises(KinematicError, match="conflicting bond orders"):
        _model(left, right, duplicate, last)
    invalid = _graph(left, [("donor", "donor", (0, 0, 0))], ["Single"])
    with pytest.raises(KinematicError, match="zero image"):
        _model(left, right, invalid, last)
    model = _model(left, right, first, last)
    path = interpolate_kinematic(model, *model.paired_endpoint_states, n_images=5)
    result = optimize_kinematic_path(
        path, interval_contacts=IntervalContactOptions(.1, feasibility_only=True, max_evaluations=1),
        budget=SolverBudget(max_iterations=1),
    )
    assert result.solver.status.value == "budget_exhausted"
    assert result.path.states == path.states


def test_reaction_exemptions_keep_severe_overlap_check_active():
    ids = ("donor", "acceptor", "h")
    left = _atoms("OOH", [[0, 0, 0], [-2.8, 0, 0], [.9, 0, 0]], ids)
    right = left.copy()
    right.positions[-1, 0] = -1.9
    first = _graph(left, [("donor", "h", (0, 0, 0))], ["Single"])
    last = _graph(right, [("acceptor", "h", (0, 0, 0))], ["Single"])
    model = _model(left, right, first, last)
    path = interpolate_kinematic(model, *model.paired_endpoint_states, schedule=(0., .9/2.8, 1.))
    report = validate_kinematic_path(path, checks=("periodic_contact", "severe_overlap"))
    assert report.check("periodic_contact").passed
    assert not report.check("severe_overlap").passed
    assert report.provenance["sampled_reaction_geometry"]["frames_with_geometry"] == 3
    assert len(report.provenance["sampled_reaction_geometry"]["edges"]) == 2


def test_declared_stereocenter_can_only_flip_when_explicitly_allowed():
    ids = ("carbon", "n", "o", "s", "h")
    vertices = np.asarray([[0,0,0], [1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]])*.6
    left = _atoms("CNOSH", vertices, ids)
    left.set_array("stereochemistry", np.array(["R", "", "", "", ""]))
    right = left.copy()
    right.positions[:, 2] *= -1
    graph = _graph(left, [("carbon", atom, (0, 0, 0)) for atom in ids[1:]], ["Single"]*4)
    flexibility = FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=2.)
    with pytest.raises(KinematicError):
        _model(left, right, graph, graph, flexibility=flexibility)
    allowed = _model(left, right, graph, graph, flexibility=flexibility, reactive_stereocenters=("carbon",))
    assert allowed.reactive_topology.reactive_stereocenters == ("carbon",)
    np.testing.assert_allclose(allowed.forward(allowed.paired_endpoint_states[1]), right.positions, atol=1e-9)


def test_a_newly_close_periodic_image_is_not_exempted():
    ids = ("a", "b")
    left = _atoms("CC", [[.1, 0, 0], [3.6, 0, 0]], ids, [10, 10, 10])
    right = _atoms("CC", [[.1, 0, 0], [1.9, 0, 0]], ids, [3, 10, 10])
    first = _graph(left, [])
    last = _graph(right, [("a", "b", (-1, 0, 0))], ["Single"])
    model = _model(left, right, first, last, cell=CellPolicy(max_strain=1.3))
    path = interpolate_kinematic(
        model, *model.paired_endpoint_states, n_images=3,
        contact_policy=model.reactive_topology.contact_policy(ContactPolicy(2.)),
    )
    bound = path.contact_policy.bind(model)
    assert bound.excludes(0, 1, (1, 0, 0))
    assert not bound.excludes(0, 1, (0, 0, 0))
    report = validate_kinematic_path(path, checks=("periodic_contact",))
    assert not report.check("periodic_contact").passed


def test_explicit_equal_mode_preserves_the_default_pair_results():
    ids = ("a", "b")
    left = _atoms("CC", [[0, 0, 0], [1.45, 0, 0]], ids)
    right = left.copy()
    right.positions += np.array([.2, .4, .1])
    flexibility = FlexibilityPolicy(mode="bounded_exact")
    implicit = KinematicModel.from_structure_pair(left, right, flexibility=flexibility)
    explicit = KinematicModel.from_structure_pair(left, right, flexibility=flexibility, topology_mode="equal")
    assert implicit.reactive_topology is explicit.reactive_topology is None
    for old, new in zip(implicit.paired_endpoint_states, explicit.paired_endpoint_states, strict=True):
        np.testing.assert_array_equal(old.values, new.values)


def test_automatic_bridge_retry_preserves_the_endpoint_local_bound():
    ids = ("left", "a", "b", "right")
    first = _atoms("NCCN", [[-1.5, 1.6, 0], [0, 0, 0], [1.5, 0, 0], [3., 1.6, 0]], ids)
    final = first.copy()
    angle = 2.4
    final.positions[-1, 1:] = [1.6 * np.cos(angle), 1.6 * np.sin(angle)]
    edges = [("left", "a", (0, 0, 0)), ("a", "b", (0, 0, 0)), ("b", "right", (0, 0, 0))]
    source = _graph(first, edges, ["Single", "Double", "Single"])
    target = _graph(final, edges, ["Single", "Single", "Single"])
    flex = FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=.5)
    with pytest.raises(KinematicError, match="local displacement"):
        _model(first, final, source, target, flexibility=flex, reaction_joint_search_budget=0)

    model = _model(first, final, source, target, flexibility=flex)
    search = model.provenance["reaction_joint_search"]
    assert search["added_joints"] == [["a", "b"]]
    assert len(search["rejected_attempts"]) == 1
    assert len(model.joints) == 1
    np.testing.assert_allclose(model.forward(model.paired_endpoint_states[1]), final.positions, atol=1e-9)
    assert model.reactive_topology.E_order[0].endpoint_orders == (2., 1.)
    with pytest.raises(KinematicError, match="local displacement"):
        _model(first, final, source, target, flexibility=flex,
               decomposition=DecompositionPolicy(forbid_joints=(("a", "b"),)))


def test_conserved_bond_bounds_intersect_hard_length_cap_under_variable_cell():
    ids = ("a", "b")
    left = _atoms("CC", [[.2, 0, 0], [8.8, 0, 0]], ids, [10, 10, 10])
    right = _atoms("CC", [[.2, 0, 0], [8.8, 0, 0]], ids, [10.02, 10, 10])
    edges = [("a", "b", (-1, 0, 0))]
    flexibility = FlexibilityPolicy(
        mode="bounded_exact", max_local_displacement_A=.5, max_bond_length_change_A=.03,
    )
    model = _model(
        left, right, _graph(left, edges), _graph(right, edges),
        cell=CellPolicy(max_strain=.2), flexibility=flexibility, conserved_bond_tolerance_A=.05,
    )
    bond = model.reactive_topology.E_keep[0]
    assert bond.endpoint_distances_A == pytest.approx((1.4, 1.42))
    constraint = next(item for item in model.invariants if item.name.startswith("conserved_bond:"))
    # soft [1.35, 1.47] intersects hard [1.37, 1.43] about the initial length.
    assert constraint.bounds == pytest.approx((1.37, 1.43))
    path = interpolate_kinematic(model, *model.paired_endpoint_states, n_images=5)
    from molcrys_kit.kinematics.forward import current_lattice
    image = np.asarray(constraint.image_shift, dtype=int)
    for progress in np.linspace(0, 1, 9):
        state = path.evaluate(float(progress))
        positions = path.model.forward(state)
        cell = current_lattice(path.model, state)
        length = float(np.linalg.norm(positions[0] - positions[1] - image @ cell))
        assert constraint.bounds[0] - 1e-9 <= length <= constraint.bounds[1] + 1e-9
    report = validate_kinematic_path(path, checks=("constraint_satisfaction",))
    assert report.check("constraint_satisfaction").passed


def test_fixed_stereocenters_use_both_mapped_endpoints_and_refuse_changed_neighbors():
    ids = ("carbon", "n", "o", "s", "h")
    vertices = np.asarray([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) * .6
    left = _atoms("CNOSH", vertices, ids)
    right = left.copy()
    right.set_array("stereochemistry", np.array(["R", "", "", "", ""]))
    graph = _graph(left, [("carbon", atom, (0, 0, 0)) for atom in ids[1:]], ["Single"] * 4)
    flexibility = FlexibilityPolicy(mode="bounded_exact", max_local_displacement_A=2.)
    # Final-only mark must still protect the center when initial is unmarked.
    protected = _model(left, right, graph, graph, flexibility=flexibility)
    assert any(name.startswith("stereo_carbon") for name in (item.name for item in protected.invariants))
    # Changing coordination neighbors without declaring the center reactive is refused.
    reduced = _graph(right, [("carbon", atom, (0, 0, 0)) for atom in ids[1:4]], ["Single"] * 3)
    with pytest.raises(KinematicError, match="coordination neighbors|reactive_stereocenters"):
        _model(left, right, graph, reduced, flexibility=flexibility)


def test_reaction_severe_overlap_feeds_restoration_and_exported_chords():
    ids = ("donor", "acceptor", "h")
    left = _atoms("OOH", [[0, 0, 0], [-2.8, 0, 0], [.9, 0, 0]], ids)
    right = left.copy()
    right.positions[-1, 0] = -1.9
    first = _graph(left, [("donor", "h", (0, 0, 0))], ["Single"])
    last = _graph(right, [("acceptor", "h", (0, 0, 0))], ["Single"])
    model = _model(left, right, first, last)
    path = interpolate_kinematic(model, *model.paired_endpoint_states, schedule=(0., .9 / 2.8, 1.))
    bound = path.contact_policy.bind(model)
    assert bound.excludes(0, 2, (0, 0, 0))
    assert bound.threshold(0, 2, (0, 0, 0)) == pytest.approx(bound.severe_threshold(0, 2))
    restored = optimize_kinematic_path(
        path, interval_contacts=IntervalContactOptions(.1, feasibility_only=True, max_evaluations=200),
    )
    assert restored.solver.status is not SolverStatus.CONVERGED
    schedule = path.arc_length_schedule(ArcLengthSampling(5, chord_tolerance=.5, chord_contact_budget=40))
    assert schedule.chord_contact_status() == "violated"
    with pytest.raises(KinematicError, match="violated"):
        path.to_ase_images(sampling=schedule, strict=True)


def test_conserved_fit_refuses_unprepared_original_endpoints():
    left, right, first, last = _transfer()
    model = _model(left, right, first, last)
    expected = model.paired_endpoint_states[1]
    with pytest.raises(KinematicError, match="working-frame"):
        model.fit(right)
    prepared = model.fit((model.atom_ids, model.pair_targets["final"]))
    assert prepared.accepted
    np.testing.assert_allclose(prepared.state.values, expected.values, atol=1e-10)

