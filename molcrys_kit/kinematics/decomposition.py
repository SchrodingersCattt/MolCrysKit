"""Deterministic topology-aware decomposition into bodies and joints.

The chemical graph is authoritative for chemical identity; the decomposition
only *parameterises* motion. A bridge bond is a rotatable-bond candidate, not
an assertion: the policy decides which candidates become joints, every joint
records its rationale, and overrides are honoured explicitly.

Default policy highlights (see ``docs/kinematics.md``):

* rings stay rigid unless the caller cuts a ring bond explicitly (ring closure
  then needs an explicit closure constraint, and #118 owns ring-specific
  solvers);
* a terminal body (a single atom attached by one bond) never receives a
  rotation joint: the axis passes through the atom, so the coordinate would be
  null;
* typed bond information is preferred; when it is unavailable the builder
  records a warning in the provenance instead of silently rotating every
  bridge.

Infinite covalent or coordination networks are unsupported: the connectivity
report from :mod:`molcrys_kit.structures.connectivity` decides whether a
component is finite, and an extended component is refused with
:class:`~molcrys_kit.kinematics.errors.UnsupportedStructureError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_DEFAULT_MAX_STRAIN,
    KEY_ATOM_ID,
)
from .coordinates import CellChart
from .errors import DecompositionError, UnsupportedStructureError
from .model import BodySpec, JointSpec, LocalModeSpec


@dataclass(frozen=True, eq=False)
class ComponentView:
    """One finite molecular component of the reference structure."""

    index: int
    source: Any
    atom_ids: tuple[str, ...]
    symbols: tuple[str, ...]
    positions: np.ndarray
    global_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        positions = np.array(self.positions, dtype=float, copy=True)
        if positions.shape != (len(self.atom_ids), 3):
            raise DecompositionError(
                f"component {self.index} has inconsistent positions shape"
            )
        positions.setflags(write=False)
        object.__setattr__(self, "positions", positions)

    @property
    def n_atoms(self) -> int:
        return len(self.atom_ids)

    def local_index(self, atom_id: str) -> int:
        try:
            return self.atom_ids.index(atom_id)
        except ValueError:
            raise KeyError(
                f"atom {atom_id!r} is not in component {self.index}"
            ) from None


@dataclass(frozen=True, eq=False)
class StructureView:
    """Normalised read-only view of a molecule, crystal or ASE structure.

    The view owns the atom-id order used by every body, template and adapter:
    components in structure order, atoms in component-local order. Positions
    are the unwrapped, contiguous coordinates of the reference structure.
    """

    structure: Any
    atom_ids: tuple[str, ...]
    symbols: tuple[str, ...]
    positions: np.ndarray
    lattice: np.ndarray | None
    pbc: tuple[bool, bool, bool]
    components: tuple[ComponentView, ...]
    index_of: Mapping[str, int]
    connectivity_regime: str | None = None
    connectivity_report: Any = None

    def __post_init__(self) -> None:
        positions = np.array(self.positions, dtype=float, copy=True)
        positions.setflags(write=False)
        object.__setattr__(self, "positions", positions)
        if self.lattice is not None:
            lattice = np.array(self.lattice, dtype=float, copy=True)
            lattice.setflags(write=False)
            object.__setattr__(self, "lattice", lattice)

    @property
    def n_atoms(self) -> int:
        return len(self.atom_ids)

    @property
    def is_periodic(self) -> bool:
        """True when at least one axis is periodic and a lattice is available."""
        return bool(self.lattice is not None and any(self.pbc))

    def index(self, atom_id: str) -> int:
        """Return the flat atom index of a stable atom id."""
        try:
            return self.index_of[atom_id]
        except KeyError:
            raise KeyError(f"unknown atom id {atom_id!r}") from None

    def positions_of(self, atom_ids: Sequence[str]) -> np.ndarray:
        """Return positions of the supplied atom ids in the given order."""
        return np.array([self.positions[self.index(atom_id)] for atom_id in atom_ids])

    def centroid_of(self, global_indices: Sequence[int]) -> np.ndarray:
        """Centroid of the selected global indices."""
        indices = np.asarray(list(global_indices), dtype=int)
        if indices.size == 0:
            raise DecompositionError("cannot take the centroid of an empty selection")
        return self.positions[indices].mean(axis=0)

    def component_of_atom(self, atom_id: str) -> ComponentView:
        """Return the component owning an atom id."""
        for component in self.components:
            if atom_id in component.atom_ids:
                return component
        raise KeyError(f"unknown atom id {atom_id!r}")

    def component_graph(self, index: int):
        """Return the component connectivity graph (node = local index).

        The graph is the one MolCrysKit already maintains for a molecule; a
        bare ASE structure is screened with the shared bonding thresholds from
        :mod:`molcrys_kit.structures.connectivity`.
        """
        component = self.components[index]
        graph = getattr(component.source, "get_graph", None)
        if callable(graph):
            return graph()
        return _graph_from_geometry(component)

    def subview(self, atom_ids: Sequence[str]) -> "StructureView":
        """Return a view restricted to a subset of atom ids."""

        selected = set(atom_ids)
        components: list[ComponentView] = []
        for component in self.components:
            keep = tuple(a for a in component.atom_ids if a in selected)
            if not keep:
                continue
            globals_keep = tuple(
                component.global_indices[component.local_index(a)] for a in keep
            )
            components.append(
                ComponentView(
                    index=len(components),
                    source=component.source,
                    atom_ids=keep,
                    symbols=tuple(
                        component.symbols[component.local_index(a)] for a in keep
                    ),
                    positions=self.positions_of(keep),
                    global_indices=globals_keep,
                )
            )
        if not components:
            raise DecompositionError("subview selection is empty")
        kept_ids = tuple(a for component in components for a in component.atom_ids)
        kept_symbols = tuple(s for component in components for s in component.symbols)
        return StructureView(
            structure=self.structure,
            atom_ids=kept_ids,
            symbols=kept_symbols,
            positions=self.positions_of(kept_ids),
            lattice=self.lattice,
            pbc=self.pbc,
            components=tuple(components),
            index_of={atom_id: i for i, atom_id in enumerate(kept_ids)},
            connectivity_regime=self.connectivity_regime,
            connectivity_report=self.connectivity_report,
        )


def _atom_ids_of(atoms_obj: Any, component_index: int) -> tuple[str, ...]:
    arrays = getattr(atoms_obj, "arrays", {})
    values = arrays.get(KEY_ATOM_ID) if hasattr(arrays, "get") else None
    if values is not None and len(values) == len(atoms_obj):
        return tuple(str(value) for value in values)
    return tuple(f"m{component_index}:a{i}" for i in range(len(atoms_obj)))


def structure_view(structure: Any) -> StructureView:
    """Normalise a structure into a :class:`StructureView`.

    Accepts ``MolecularCrystal``, ``CrystalMolecule``/ASE ``Atoms`` and any
    object exposing the same two shapes. The connectivity regime is recorded
    when it can be derived cheaply; it is ``None`` for a bare molecule.
    """
    from ..structures.crystal import MolecularCrystal

    if isinstance(structure, MolecularCrystal):
        molecules = list(structure.molecules)
        atom_ids: list[str] = []
        symbols: list[str] = []
        positions: list[np.ndarray] = []
        components: list[ComponentView] = []
        lattice = np.asarray(structure.lattice, dtype=float)
        pbc = tuple(bool(value) for value in structure.pbc)  # type: ignore[assignment]
        cursor = 0
        for index, molecule in enumerate(molecules):
            mol_ids = _atom_ids_of(molecule, index)
            mol_positions = np.asarray(molecule.get_positions(), dtype=float)
            mol_symbols = tuple(molecule.get_chemical_symbols())
            global_indices = tuple(range(cursor, cursor + len(mol_ids)))
            cursor += len(mol_ids)
            atom_ids.extend(mol_ids)
            symbols.extend(mol_symbols)
            positions.append(mol_positions)
            components.append(
                ComponentView(
                    index=index,
                    source=molecule,
                    atom_ids=mol_ids,
                    symbols=mol_symbols,
                    positions=mol_positions,
                    global_indices=global_indices,
                )
            )
        regime = None
        report = None
        try:
            from ..structures.connectivity import build_connectivity_report

            report = build_connectivity_report(structure)
            regime = getattr(report, "regime", None)
        except Exception:  # pragma: no cover - diagnostics must never block a view
            regime = None
        all_positions = (
            np.concatenate(positions, axis=0) if positions else np.zeros((0, 3))
        )
        return StructureView(
            structure=structure,
            atom_ids=tuple(atom_ids),
            symbols=tuple(symbols),
            positions=all_positions,
            lattice=lattice,
            pbc=pbc,
            components=tuple(components),
            index_of={atom_id: i for i, atom_id in enumerate(atom_ids)},
            connectivity_regime=regime,
            connectivity_report=report,
        )

    atoms = structure
    if not hasattr(atoms, "get_positions"):
        raise UnsupportedStructureError(
            "kinematic models accept MolecularCrystal, CrystalMolecule or ASE Atoms"
        )
    if len(atoms) == 0:
        raise UnsupportedStructureError("the supplied structure has no atoms")
    atom_ids = _atom_ids_of(atoms, 0)
    symbols = tuple(atoms.get_chemical_symbols())
    positions = np.asarray(atoms.get_positions(), dtype=float)
    pbc_values = tuple(
        bool(value) for value in getattr(atoms, "pbc", (False, False, False))
    )
    cell = np.asarray(getattr(atoms, "cell", np.zeros((3, 3))), dtype=float)
    lattice = (
        cell if any(pbc_values) and abs(float(np.linalg.det(cell))) > 1e-12 else None
    )
    component = ComponentView(
        index=0,
        source=atoms,
        atom_ids=atom_ids,
        symbols=symbols,
        positions=positions,
        global_indices=tuple(range(len(atom_ids))),
    )
    return StructureView(
        structure=structure,
        atom_ids=atom_ids,
        symbols=symbols,
        positions=positions,
        lattice=lattice,
        pbc=pbc_values,  # type: ignore[arg-type]
        components=(component,),
        index_of={atom_id: i for i, atom_id in enumerate(atom_ids)},
    )


def _graph_from_geometry(component: ComponentView):
    """Build a component graph from covalent bonding thresholds."""
    import networkx as nx
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    from ..constants.config import DEFAULT_NEIGHBOR_CUTOFF
    from ..structures.connectivity import classify_bond_role

    graph = nx.Graph()
    for index, symbol in enumerate(component.symbols):
        graph.add_node(index, symbol=symbol)
    if component.n_atoms < 2:
        return graph
    atoms = Atoms(
        symbols=list(component.symbols), positions=component.positions, pbc=False
    )
    i_list, j_list, d_list = neighbor_list("ijd", atoms, cutoff=DEFAULT_NEIGHBOR_CUTOFF)
    for i, j, distance in zip(i_list, j_list, d_list):
        if i >= j:
            continue
        role = classify_bond_role(
            component.symbols[i], component.symbols[j], float(distance)
        )
        if role == "covalent":
            graph.add_edge(int(i), int(j), distance=float(distance), role=role)
    return graph


@dataclass(frozen=True)
class DecompositionPolicy:
    """Policy that turns bond topology into joint candidates.

    ``rotatable_policy``:

    * ``"single_bonds"`` (default) - typed single, non-ring bridges between
      non-terminal bodies become torsions. Requires typed bond information or
      falls back with a recorded warning when ``allow_untyped_bridges`` is set.
    * ``"all_bridges"`` - every bridge between non-terminal bodies becomes a
      torsion; the provenance marks the joints as untyped candidates.
    * ``"none"`` - no joint is created from topology; only ``force_joints``
      produce motion, and every component stays one body (or the ring closure
      edge stays explicit).
    """

    rotatable_policy: str = "single_bonds"
    allow_untyped_bridges: bool = True
    keep_rings_rigid: bool = True
    include_terminal_bodies: bool = False
    force_joints: tuple[tuple[str, str], ...] = ()
    forbid_joints: tuple[tuple[str, str], ...] = ()
    exclude_atom_pairs: tuple[tuple[str, str], ...] = ()
    max_rotatable_bonds: int | None = None
    require_finite_components: bool = True
    chemistry_source: str = "inferred"

    def __post_init__(self) -> None:
        if self.rotatable_policy not in {"single_bonds", "all_bridges", "none"}:
            raise DecompositionError(
                f"unknown rotatable policy {self.rotatable_policy!r}"
            )
        if self.max_rotatable_bonds is not None and self.max_rotatable_bonds < 0:
            raise DecompositionError("max_rotatable_bonds must be non-negative")


@dataclass(frozen=True)
class FlexibilityPolicy:
    """Declared bounded flexibility for pair-based endpoints.

    ``mode="bounded_shape"`` adds one pair-derived shape mode per body whose
    local template changes between the two mapped endpoints, with ``eta`` in
    ``eta_bounds``. ``mode="free"`` adds caller-declared local displacements
    from ``free_basis`` instead. ``protected_atom_groups`` lists atom-id groups
    whose internal geometry must be preserved: the component of the mode basis
    that would rigidly distort such a group is projected out before the mode is
    declared.
    """

    mode: str = "bounded_shape"
    eta_bounds: tuple[float, float] = (0.0, 1.0)
    max_local_displacement_A: float = 0.5
    protected_atom_groups: tuple[tuple[str, ...], ...] = ()
    free_basis: Mapping[str, np.ndarray] | None = None
    free_bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"bounded_shape", "free"}:
            raise DecompositionError(f"unknown flexibility mode {self.mode!r}")
        if self.eta_bounds[0] >= self.eta_bounds[1]:
            raise DecompositionError("eta_bounds must be non-empty")
        if self.max_local_displacement_A <= 0.0:
            raise DecompositionError("max_local_displacement_A must be positive")


@dataclass(frozen=True)
class CellPolicy:
    """Optional bounded variable-cell slot."""

    max_strain: float = KINEMATICS_DEFAULT_MAX_STRAIN
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.max_strain < 0.0:
            raise DecompositionError("max_strain must be non-negative")


@dataclass(frozen=True)
class DecompositionResult:
    """Validated decomposition handed to :class:`KinematicModel`."""

    bodies: tuple[BodySpec, ...]
    joints: tuple[JointSpec, ...]
    modes: tuple[LocalModeSpec, ...] = ()
    closure_edges: tuple[tuple[str, str], ...] = ()
    cell_chart: CellChart | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    mapping: Mapping[str, str] = field(default_factory=dict)


def build_decomposition(
    view: StructureView,
    *,
    policy: DecompositionPolicy | None = None,
    flexibility: FlexibilityPolicy | None = None,
    cell: CellPolicy | None = None,
    pair: StructureView | None = None,
    pair_mapping: Mapping[str, str] | None = None,
) -> DecompositionResult:
    """Decompose a structure view into bodies, joints and local modes.

    Contract:

    * every atom of ``view`` is owned by exactly one body, ownership is
      disjoint and total;
    * joints form a rooted forest, one root per component (periodic or not);
    * a ring bond is never cut unless the caller lists it in
      ``policy.force_joints``; a cut ring bond is recorded in
      ``closure_edges`` so M2 can attach an explicit closure constraint;
    * ``pair`` (with ``pair_mapping``) supplies the mapped target view used to
      derive bounded shape modes; without it the model is rigid;
    * the result is deterministic: same view and policy produce identical
      bodies, joints, ids and coordinate layout;
    * unsupported networks raise :class:`UnsupportedStructureError` and
      inconsistent overrides raise :class:`DecompositionError`.
    """
    raise NotImplementedError(
        "M1: decomposition builder is implemented in milestone M1"
    )


__all__ = [
    "CellPolicy",
    "ComponentView",
    "DecompositionPolicy",
    "DecompositionResult",
    "FlexibilityPolicy",
    "StructureView",
    "build_decomposition",
    "structure_view",
]
