import numpy as np
import pytest
from ase import Atoms
from molcrys_kit.constants.config import KEY_ATOM_ID

from molcrys_kit.kinematics import DecompositionPolicy, TemplateKinematics, materialize_molecular_instances
from molcrys_kit.kinematics.errors import UnsupportedStructureError
from molcrys_kit.operations.forward import MolecularPose, MolecularTemplate
from molcrys_kit.structures import MolecularInstance, MolecularTemplate as CanonicalTemplate


def test_explicit_template_shares_reference_and_keeps_overlapping_instances_separate():
    atoms = Atoms("CCCC", [(0, 0, 0), (1.5, 0, 0), (2.2, 1.3, 0), (3.65, 1.3, .4)])
    atoms.info["crystal_symmetry"] = "stale"
    atoms.set_array("formal_charge", np.array([1, 0, 0, 0]))
    template = MolecularTemplate(atoms, connectivity=((0, 1, 1), (1, 2, 1), (2, 3, 1)))
    assert MolecularTemplate is CanonicalTemplate
    compiled = TemplateKinematics.compile(template, decomposition=DecompositionPolicy())
    assert len(compiled.model.joints) == 1
    lattice = np.array([[8., 0, 0], [1, 7., 0], [1, 1, 7.]])
    pose = MolecularPose(template, [0.4, .3, .2], np.diag([-1., -1., 1.]), anchor=2)
    left, right = MolecularInstance("left", template), MolecularInstance("right", template)
    first = compiled.state_for_pose(pose, lattice)
    second = compiled.state_for_pose(pose, lattice)
    assert first is not second
    np.testing.assert_allclose(compiled.model.forward(first), pose.cartesian_positions(lattice))

    crystal = materialize_molecular_instances(
        [(left, compiled, first), (right, compiled, second)], lattice=lattice, pbc=(True, False, True),
    )
    assert tuple(crystal.to_ase().arrays[KEY_ATOM_ID]) == left.atom_ids + right.atom_ids
    assert len(crystal.get_bond_records()) == 6
    assert [mol.chemical_entity.net_charge for mol in crystal.molecules] == [1, 1]
    assert "crystal_symmetry" not in crystal.molecules[0].info
    assert atoms.info["crystal_symmetry"] == "stale"


def test_compile_refuses_unknown_or_extended_template_topology():
    with pytest.raises(UnsupportedStructureError, match="connected declared"):
        TemplateKinematics.compile(MolecularTemplate(Atoms("CC", [(0, 0, 0), (1.5, 0, 0)])))
    with pytest.raises(UnsupportedStructureError, match="zero-image"):
        TemplateKinematics.compile(MolecularTemplate(Atoms("C"), connectivity=(
            (0, 0, {"image_shift": (1, 0, 0)}),
        )))
