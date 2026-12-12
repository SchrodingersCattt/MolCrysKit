"""Compile explicit finite molecular templates for independent instance states."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..chemistry.models import BondKind, ChemicalAtom, ChemicalBond, FiniteChemicalEntity, InferenceStatus
from ..constants.config import KEY_ATOM_ID
from ..structures.crystal import MolecularCrystal
from ..structures.molecular_template import (
    MolecularInstance,
    MolecularPose,
    MolecularTemplate,
    _template_bond_graph,
    _unknown_token,
)
from ..structures.molecule import CrystalMolecule
from .coordinates import KinematicState, replace_root_pose
from .decomposition import DecompositionPolicy
from .errors import UnsupportedStructureError
from .model import KinematicModel
from .ring import RingPolicy


def _entity(template, ids):
    source = template.atoms
    isotope = source.arrays.get("isotope", np.zeros(len(source), dtype=int))
    charge = source.arrays.get("formal_charge", np.zeros(len(source), dtype=int))
    known = source.arrays.get("formal_charge_known", np.zeros(len(source), dtype=bool))
    atoms = tuple(
        ChemicalAtom(
            atom_id, symbol, isotope=int(isotope[index]) or None,
            formal_charge=int(charge[index]) if known[index] else None,
            stereochemistry=(
                str(template.stereochemistry[index])
                if template.stereochemistry and not _unknown_token(template.stereochemistry[index])
                else None
            ),
        )
        for index, (atom_id, symbol) in enumerate(zip(ids, source.get_chemical_symbols()))
    )
    bonds = tuple(
        ChemicalBond(
            ids[bond.left], ids[bond.right], order=bond.order,
            kind=BondKind(bond.kind) if bond.kind is not None else BondKind.UNKNOWN,
            aromatic=bond.bond_type == "aromatic",
            stereochemistry=bond.bond_type.upper() if bond.bond_type in ("e", "z") else None,
        )
        for bond in template.bonds
    )
    return FiniteChemicalEntity(
        template.identifier, atoms, bonds,
        net_charge=int(charge.sum()) if np.all(known) else None,
        status=InferenceStatus.EXPLICIT,
    )


_INSTANCE_ARRAYS = frozenset({
    "numbers", "positions", "masses", "isotope", "formal_charge",
    "formal_charge_known", "stereochemistry", "stereo", "cip_code",
    "chemical_identity", "atom_identity", "initial_charges", "initial_magmoms", "tags",
})


@dataclass(frozen=True, eq=False)
class TemplateKinematics:
    """A reusable finite reference and its canonical single-molecule model."""

    template: MolecularTemplate
    model: KinematicModel
    _snapshot: MolecularTemplate
    reference_state: KinematicState

    @classmethod
    def compile(
        cls,
        template: MolecularTemplate,
        *,
        decomposition: DecompositionPolicy | None = None,
        ring: RingPolicy | None = None,
    ) -> TemplateKinematics:
        """Compile known topology and coordinates without geometric bond perception."""
        if any(any(record.image_shift) for record in template.bonds):
            raise UnsupportedStructureError("a finite template requires contiguous, zero-image bonds")
        source = template.atoms
        from ase import Atoms

        atoms = Atoms(numbers=source.numbers, positions=source.positions)
        for key in _INSTANCE_ARRAYS.intersection(source.arrays).difference(atoms.arrays):
            atoms.set_array(key, source.arrays[key].copy())
        ids = tuple(map(str, source.arrays.get(KEY_ATOM_ID, [f"a{i}" for i in range(len(source))])))
        if len(set(ids)) != len(source) or not all(ids):
            raise ValueError("template atom IDs must be unique and nonempty")
        atoms.set_array(KEY_ATOM_ID, np.asarray(ids, dtype=str))
        snapshot = replace(template, atoms=atoms, connectivity=())
        molecule = CrystalMolecule(
            snapshot.atoms, check_pbc=False, chemical_entity=_entity(snapshot, ids)
        )
        molecule._graph = _template_bond_graph(molecule.positions, snapshot.bonds)
        from networkx import is_connected

        if not is_connected(molecule._graph):
            raise UnsupportedStructureError("each finite template requires one connected declared bond graph")
        if ring is None and decomposition is None:
            decomposition = DecompositionPolicy(rotatable_policy="none")
        model = KinematicModel.from_structure(molecule, decomposition=decomposition, flexibility=ring)
        for array in snapshot.atoms.arrays.values():
            array.setflags(write=False)
        return cls(template, model, snapshot, model.reference_state())

    def state_for_pose(
        self, pose: MolecularPose, lattice: np.ndarray, *, state: KinematicState | None = None,
    ) -> KinematicState:
        """Apply the forward anchor convention to existing root charts."""
        if pose.template is not self.template:
            raise ValueError("pose must refer to the compiled template")
        target = pose.anchor_fractional @ np.asarray(lattice, dtype=float)
        anchor = self._snapshot.anchor(pose.anchor)
        state = self.reference_state if state is None else state
        if state.values.shape != (self.model.layout.size,):
            raise ValueError("instance state does not match the compiled template")
        from .coordinates import root_rotation, root_translation

        for root in self.model.layout.roots:
            body_id = root.body_id
            translation = root_translation(state, self.model.layout, body_id)
            rotation = root_rotation(state, self.model.layout, body_id)
            state = replace_root_pose(
                state, self.model.layout, body_id,
                rotation=pose.orientation @ rotation,
                translation=target + (translation - anchor) @ pose.orientation.T,
            )
        return state

    def materialize(
        self, instance: MolecularInstance, state: KinematicState, *,
        lattice: np.ndarray, pbc: Sequence[bool],
    ) -> CrystalMolecule:
        """Materialize an instance with its original topology and fresh geometry."""
        if instance.template is not self.template:
            raise ValueError("instance must refer to the compiled template")
        atom_ids = instance.atom_ids
        original = self.model.structure.chemical_entity
        remap = dict(zip(self.model.atom_ids, atom_ids))
        entity = replace(
            original, entity_id=instance.instance_id,
            atoms=tuple(replace(atom, atom_id=remap[atom.atom_id]) for atom in original.atoms),
            bonds=tuple(replace(
                bond, atom1_id=remap[bond.atom1_id], atom2_id=remap[bond.atom2_id]
            ) for bond in original.bonds),
        )
        molecule = CrystalMolecule(self._snapshot.atoms, check_pbc=False, chemical_entity=entity)
        molecule.set_cell(lattice)
        molecule.set_pbc(pbc)
        molecule.positions = self.model.forward(state)
        molecule.set_array(KEY_ATOM_ID, None)
        molecule.set_array(KEY_ATOM_ID, np.asarray(atom_ids, dtype=str))
        molecule.info = {
            "molecular_instance_id": instance.instance_id,
            "molecular_template_id": self.template.identifier,
            "molecular_template_atom_ids": self.model.atom_ids,
        }
        molecule._graph = _template_bond_graph(molecule.positions, self._snapshot.bonds)
        return molecule


def materialize_molecular_instances(
    states: Sequence[tuple[MolecularInstance, TemplateKinematics, KinematicState]],
    *,
    lattice: np.ndarray,
    pbc: Sequence[bool],
) -> MolecularCrystal:
    """Assemble known finite components without inferring cross-instance bonds."""
    identities = {instance.instance_id for instance, _, _ in states}
    if len(identities) != len(states):
        raise ValueError("molecular instance IDs must be unique")
    molecules = [
        compiled.materialize(instance, state, lattice=lattice, pbc=pbc)
        for instance, compiled, state in states
    ]
    return MolecularCrystal(lattice, molecules, pbc=tuple(pbc), _take_ownership=True)
