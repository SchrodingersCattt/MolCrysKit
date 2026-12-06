"""Declared topology changes and their exact edge-image conventions."""

from io import StringIO

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from molcrys_kit.kinematics import KinematicError, KinematicModel
from molcrys_kit.operations import ArcLengthSampling, interpolate_kinematic
from molcrys_kit.periodic import adapt_caller_graph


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

    path = interpolate_kinematic(model, start, finish, n_images=5)
    np.testing.assert_allclose(path.positions_at(.5)[2], [1.4, 0, 0])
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
