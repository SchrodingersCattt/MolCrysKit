"""Deterministic topology-aware decomposition into bodies and joints.

The chemical graph is authoritative for chemical identity; the decomposition
only *parameterises* motion. A bridge bond is a rotatable-bond candidate, not
an assertion: the policy decides which candidates become joints, every joint
records its rationale, and overrides are honoured explicitly.

Default policy highlights (see ``docs/kinematics.md``):

* ordinary decomposition keeps rings rigid unless the caller cuts a ring bond
  and declares its closure constraint; ``RingPolicy`` instead builds supported
  flexible single rings with constraints on the complete cycle;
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
from itertools import combinations
from numbers import Integral
from typing import Any, Mapping, Sequence

import numpy as np

from ..constants.config import (
    KINEMATICS_DEFAULT_MAX_STRAIN,
    KEY_ATOM_ID,
)
from .coordinates import CellChart
from .errors import DecompositionError, EndpointRepresentationError, KinematicError, UnsupportedStructureError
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
    finite_graph_rank: int | None = None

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
    preserve_image_branches: bool = False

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
                    finite_graph_rank=component.finite_graph_rank,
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
            preserve_image_branches=self.preserve_image_branches,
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
            getter = getattr(structure, "get_connectivity_report", None)
            if callable(getter):
                report = getter()
            else:  # pragma: no cover - MolecularCrystal always exposes the getter
                from ..structures.connectivity import build_connectivity_report

                report = build_connectivity_report(
                    structure.get_bond_records(),
                    len(molecules),
                    tuple(bool(value) for value in structure.pbc),
                )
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
    from ..structures._chemistry_metadata import CHEMISTRY_INFO_KEY

    info = getattr(atoms, "info", {})
    if CHEMISTRY_INFO_KEY in info:
        components = _annotated_ase_components(
            atoms, atom_ids, symbols, positions, pbc_values
        )
    else:
        components = (
            ComponentView(
                index=0,
                source=atoms,
                atom_ids=atom_ids,
                symbols=symbols,
                positions=positions,
                global_indices=tuple(range(len(atom_ids))),
            ),
        )
    return StructureView(
        structure=structure,
        atom_ids=atom_ids,
        symbols=symbols,
        positions=positions,
        lattice=lattice,
        pbc=pbc_values,  # type: ignore[arg-type]
        components=components,
        index_of={atom_id: i for i, atom_id in enumerate(atom_ids)},
    )


def _annotated_ase_components(
    atoms: Any,
    atom_ids: tuple[str, ...],
    symbols: tuple[str, ...],
    positions: np.ndarray,
    pbc: tuple[bool, ...],
) -> tuple[ComponentView, ...]:
    """Decode explicit finite graphs without replacing the caller's ASE object.

    Each component owns a private slice with an explicitly supplied graph; no
    distance-based bond perception is used when chemistry metadata is present.
    Invalid envelopes and graph features this simple representation cannot
    preserve are refused rather than treated as an untyped ASE structure.
    """
    import networkx as nx
    from ase import Atoms

    from ..chemistry.models import BondKind
    from ..chemistry.topology import analyze_periodic_topology
    from ..structures._chemistry_metadata import (
        CHEMISTRY_INFO_KEY,
        decode_finite_chemistry,
    )
    from ..structures.molecule import CrystalMolecule

    if not isinstance(atoms, Atoms):
        raise KinematicError(
            "finite chemistry metadata requires an ASE Atoms structure"
        )
    try:
        decoded_ids, entities, _ = decode_finite_chemistry(
            atoms, atoms.info[CHEMISTRY_INFO_KEY]
        )
    except (ValueError, TypeError) as exc:
        raise KinematicError(f"invalid finite chemistry metadata: {exc}") from exc
    if tuple(atom_ids) != tuple(decoded_ids):
        raise KinematicError("finite chemistry atom IDs do not match the ASE structure")
    labels = np.asarray(atoms.arrays["molecule_index"])
    components = []
    for index, entity in enumerate(entities):
        global_indices = tuple(int(value) for value in np.flatnonzero(labels == index))
        local_ids = tuple(atom_ids[value] for value in global_indices)
        local_symbols = tuple(symbols[value] for value in global_indices)
        local_index = {atom_id: i for i, atom_id in enumerate(local_ids)}
        graph = nx.Graph()
        graph.add_nodes_from(range(len(local_ids)))
        for bond in entity.bonds:
            left, right = local_index[bond.atom1_id], local_index[bond.atom2_id]
            shift = tuple(bond.atom2_image_shift)
            if left == right or graph.has_edge(left, right):
                raise UnsupportedStructureError(
                    "finite chemistry graph has self or parallel bonds that cannot be represented"
                )
            if any(value and not periodic for value, periodic in zip(shift, pbc)):
                raise KinematicError(
                    "finite chemistry bond image uses a nonperiodic axis"
                )
            role = None if bond.kind is BondKind.UNKNOWN else bond.kind.value
            graph.add_edge(left, right, role=role, image_shift=shift)
        if not nx.is_connected(graph):
            raise KinematicError("finite chemistry graph does not connect its molecule")
        if analyze_periodic_topology(local_ids, entity.bonds, periodic_axes=pbc).rank:
            raise UnsupportedStructureError(
                "finite chemistry graph has periodic winding"
            )
        graph.graph["_molcrys_geometry_inferred"] = False
        molecule = CrystalMolecule(
            atoms[list(global_indices)], check_pbc=False, chemical_entity=entity
        )
        molecule._graph = graph
        components.append(
            ComponentView(
                index=index,
                source=molecule,
                atom_ids=local_ids,
                symbols=local_symbols,
                positions=positions[list(global_indices)],
                global_indices=global_indices,
                finite_graph_rank=0,
            )
        )
    return tuple(components)


def _graph_from_geometry(component: ComponentView):
    """Build a component graph from covalent bonding thresholds.

    The distance criteria mirror :meth:`CrystalMolecule.get_graph` so a bare
    ASE structure and a wrapped molecule see the same connectivity. The
    thresholds live in :mod:`molcrys_kit.constants`; importing the analysis
    helper here would reverse the documented module DAG.
    """
    import networkx as nx

    try:
        from ase import Atoms
        from ase.neighborlist import neighbor_list
    except ImportError:  # lightweight installation without the desktop stack
        from ..compat.atoms import Atoms, neighbor_list

    from ..constants import (
        DEFAULT_NEIGHBOR_CUTOFF,
        METAL_NON_METAL_THRESHOLD_FACTOR,
        METAL_THRESHOLD_FACTOR,
        NON_METAL_THRESHOLD_FACTOR,
        get_atomic_radius,
        has_atomic_radius,
        is_metal_element,
    )
    from ..structures.connectivity import classify_bond_role

    graph = nx.Graph()
    for index, symbol in enumerate(component.symbols):
        graph.add_node(index, symbol=symbol)
    if component.n_atoms < 2:
        return graph
    radii = [
        get_atomic_radius(symbol) if has_atomic_radius(symbol) else 0.5
        for symbol in component.symbols
    ]
    metal = [is_metal_element(symbol) for symbol in component.symbols]
    atoms = Atoms(
        symbols=list(component.symbols), positions=component.positions, pbc=False
    )
    i_list, j_list, d_list = neighbor_list("ijd", atoms, cutoff=DEFAULT_NEIGHBOR_CUTOFF)
    for i, j, distance in zip(i_list, j_list, d_list):
        i = int(i)
        j = int(j)
        if i >= j:
            continue
        if metal[i] and metal[j]:
            factor = METAL_THRESHOLD_FACTOR
        elif metal[i] or metal[j]:
            factor = METAL_NON_METAL_THRESHOLD_FACTOR
        else:
            factor = NON_METAL_THRESHOLD_FACTOR
        if float(distance) >= (radii[i] + radii[j]) * factor:
            continue
        role = classify_bond_role(
            component.symbols[i], component.symbols[j], float(distance)
        )
        if role == "covalent":
            graph.add_edge(i, j, distance=float(distance), role=role)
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
    from ``free_basis`` instead, with each mode coordinate constrained by
    ``free_bounds`` when provided. ``protected_atom_groups`` lists atom-id groups
    whose internal geometry must be preserved: the component of the mode basis
    that would rigidly distort such a group is projected out before the mode is
    declared.

    ``freeze_joint_anchors`` (default ``False``) selects how a declared mode
    that moves a joint attachment atom is handled. A joint frame is only valid
    while its attachment atoms keep the reference geometry. By default the
    model reconstructs the joint frame from the *deformed* attachment atoms
    (state-dependent attachment, ``docs/kinematics.md`` section 3), so the mode
    carries an anchor-bond change and only the displacement magnitudes are
    recorded in the provenance for auditability. Set it to ``True`` to freeze
    the frame at the reference instead: the attachment displacement is projected
    out of the mode basis of the owning body, every removal is recorded, a
    removal above a documented numerical floor warns, and a declared mode whose
    whole content was that displacement is refused with
    :class:`~molcrys_kit.kinematics.errors.DecompositionError`.
    """

    mode: str = "bounded_shape"
    eta_bounds: tuple[float, float] = (0.0, 1.0)
    max_local_displacement_A: float = 0.5
    protected_atom_groups: tuple[tuple[str, ...], ...] = ()
    free_basis: Mapping[str, np.ndarray] | None = None
    free_bounds: tuple[float, float] | None = None
    freeze_joint_anchors: bool = False
    max_bond_length_change_A: float | None = None
    ring_atoms: tuple[str | int, ...] = ()
    joint_subset_budget: int = 0

    def __post_init__(self) -> None:
        if self.mode not in {"bounded_shape", "bounded_exact", "free"}:
            raise DecompositionError(f"unknown flexibility mode {self.mode!r}")
        if self.eta_bounds[0] >= self.eta_bounds[1]:
            raise DecompositionError("eta_bounds must be non-empty")
        if self.free_bounds is not None:
            try:
                bounds = np.asarray(self.free_bounds, dtype=float)
            except (TypeError, ValueError) as error:
                raise DecompositionError(
                    "free_bounds must contain two finite, ordered numbers"
                ) from error
            if (
                bounds.shape != (2,)
                or not np.isfinite(bounds).all()
                or bounds[0] >= bounds[1]
            ):
                raise DecompositionError(
                    "free_bounds must contain two finite, ordered numbers"
                )
            object.__setattr__(self, "free_bounds", tuple(float(x) for x in bounds))
        if not np.isfinite(self.max_local_displacement_A) or self.max_local_displacement_A <= 0.0:
            raise DecompositionError("max_local_displacement_A must be positive")
        limit = self.max_bond_length_change_A
        if limit is not None and (not np.isfinite(limit) or limit <= 0.0):
            raise DecompositionError("max_bond_length_change_A must be finite and positive")
        if self.mode == "bounded_exact" and tuple(self.eta_bounds) != (0.0, 1.0):
            raise DecompositionError("bounded_exact requires eta_bounds=(0, 1)")
        object.__setattr__(self, "ring_atoms", tuple(self.ring_atoms))
        if self.ring_atoms and self.mode != "bounded_exact":
            raise DecompositionError("ring_atoms requires bounded_exact endpoint pairs")
        if (not isinstance(self.joint_subset_budget, Integral) or isinstance(self.joint_subset_budget, bool)
                or self.joint_subset_budget < 0):
            raise DecompositionError("joint_subset_budget must be a nonnegative integer")
        if self.joint_subset_budget and (self.mode != "bounded_exact" or self.ring_atoms):
            raise DecompositionError("joint_subset_budget requires a non-ring bounded_exact pair")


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
    policy = policy or DecompositionPolicy()
    if flexibility is not None and not isinstance(flexibility, FlexibilityPolicy):
        raise DecompositionError("flexibility must be a FlexibilityPolicy")
    if flexibility is not None and flexibility.ring_atoms:
        raise DecompositionError("paired ring geometry requires KinematicModel.from_structure_pair")
    if cell is not None and not isinstance(cell, CellPolicy):
        raise DecompositionError("cell must be a CellPolicy")
    if not isinstance(view, StructureView):
        view = structure_view(view)
    if pair is not None and not isinstance(pair, StructureView):
        pair = structure_view(pair)

    warnings: list[str] = []
    if view.n_atoms == 0:
        raise UnsupportedStructureError("the structure has no atoms")
    if len(set(view.atom_ids)) != len(view.atom_ids):
        raise DecompositionError("duplicate atom ids in the structure view")

    symmetric_components = _reject_non_finite(view, policy)
    owner_component = _component_of_atom(view)

    forced = _override_keys(view, policy.force_joints, "force_joints")
    forbidden = _override_keys(view, policy.forbid_joints, "forbid_joints")
    excluded = _override_keys(view, policy.exclude_atom_pairs, "exclude_atom_pairs")
    for key in forced:
        first, second = sorted(key, key=view.index_of.__getitem__)
        if owner_component[first] != owner_component[second]:
            raise DecompositionError(
                f"force_joints pair {first!r}-{second!r} spans two components"
            )
    forced_ordered = [
        tuple(sorted(key, key=view.index_of.__getitem__))
        for key in sorted(forced, key=lambda k: _pair_sort_key(k, view))
    ]

    typed_bonds = {} if policy.chemistry_source == "none" else _typed_bond_lookup(view)
    provenance: dict[str, Any] = {
        "policy": {
            "rotatable_policy": policy.rotatable_policy,
            "allow_untyped_bridges": policy.allow_untyped_bridges,
            "keep_rings_rigid": policy.keep_rings_rigid,
            "include_terminal_bodies": policy.include_terminal_bodies,
            "max_rotatable_bonds": policy.max_rotatable_bonds,
            "require_finite_components": policy.require_finite_components,
            "chemistry_source": policy.chemistry_source,
        },
        "typed_bonds": len(typed_bonds),
    }

    component_records: list[dict[str, Any]] = []
    closure_edges: list[tuple[str, str]] = []
    truncations: list[dict[str, Any]] = []
    component_reports: list[dict[str, Any]] = []
    mapping: dict[str, str] = {}
    pair_info: dict[str, Any] = {}
    search = bool(flexibility is not None and flexibility.joint_subset_budget)
    if search:
        if pair is None:
            raise DecompositionError("joint subset search requires two mapped endpoints")
        if flexibility.protected_atom_groups or flexibility.freeze_joint_anchors:
            raise DecompositionError("joint subset search requires unprotected, moving local frames")
        mapping, pair_info = _resolve_pair_mapping(view, pair, pair_mapping, warnings=warnings)

    for component in view.components:
        record = _build_component(
            view,
            component,
            policy=policy,
            forced_pairs=[
                pair
                for pair in forced_ordered
                if owner_component[pair[0]] == component.index
            ],
            forbidden=forbidden,
            excluded=excluded,
            typed_bonds=typed_bonds,
            warnings=warnings,
            truncations=truncations,
            symmetric_components=symmetric_components,
        )
        if search:
            record = _select_exact_joint_subset(view, pair, mapping, flexibility, record)
        component_records.append(record)
        closure_edges.extend(record["closure_edges"])
        component_reports.append(record["report"])
    if symmetric_components:
        for index in sorted(symmetric_components):
            record = symmetric_components[index]
            warnings.append(
                f"kinematics: molecule {index} repeats by a whole-lattice "
                f"translation of itself (rank {record['rank']}, basis "
                f"{record['translation_basis']}); it is treated as a finite "
                "component with a periodic root"
            )

    body_records: list[dict[str, Any]] = []
    for record in component_records:
        _assign_body_ids(record, body_records)
    body_by_id = {record["body_id"]: record for record in body_records}

    joints: list[JointSpec] = []
    for record in component_records:
        _attach_joint_forest(
            view,
            record,
            body_by_id=body_by_id,
            joints=joints,
            closure_edges=closure_edges,
            warnings=warnings,
        )

    bodies = [_body_spec(view, record) for record in body_records]

    modes: list[LocalModeSpec] = []
    protected_notes: list[dict[str, Any]] = []
    attachment_notes: list[str] = []
    closure_seed: dict[str, Any] = {}
    joint_anchor_report: dict[str, Any] | None = None
    if pair is not None and not search:
        mapping, pair_info = _resolve_pair_mapping(
            view, pair, pair_mapping, warnings=warnings
        )
    if flexibility is not None:
        if flexibility.mode == "free":
            modes = _free_modes(flexibility, bodies, warnings=warnings)
        elif pair is not None:
            modes = _pair_shape_modes(
                view,
                pair,
                mapping,
                flexibility,
                bodies,
                joints=joints,
                warnings=warnings,
                protected_notes=protected_notes,
                pair_notes=attachment_notes,
                closure_seed=closure_seed if flexibility.mode == "bounded_exact" else None,
            )
        else:
            warnings.append(
                "kinematics: flexibility requested without a pair; no bounded "
                "shape mode can be derived"
            )
    if flexibility is not None:
        # Attachment handling runs last: the frozen-frame projection must not be
        # undone by an earlier projection, and the audit record covers
        # pair-derived and free modes alike.
        modes, joint_anchor_report = _freeze_joint_anchor_modes(
            joints,
            bodies,
            modes,
            freeze=flexibility.freeze_joint_anchors,
            warnings=warnings,
        )

    cell_chart = None
    if closure_seed:
        provenance["bounded_exact_seed"] = closure_seed
    if cell is not None and cell.enabled:
        if view.is_periodic and view.lattice is not None:
            cell_chart = CellChart(
                reference_lattice=view.lattice, max_strain=cell.max_strain
            )
            provenance["cell"] = {
                "enabled": True,
                "max_strain": float(cell.max_strain),
            }
        else:
            warnings.append(
                "kinematics: a variable cell was requested for a non-periodic "
                "structure; no cell slot was created"
            )
            provenance["cell"] = {"enabled": False, "max_strain": None}
    elif cell is not None:
        provenance["cell"] = {"enabled": False, "max_strain": float(cell.max_strain)}

    provenance.update(
        {
            "components": component_reports,
            "bodies": len(bodies),
            "joints": len(joints),
            "modes": len(modes),
            "truncations": truncations,
            "closure_edges": [list(pair) for pair in closure_edges],
            "pair": pair_info,
            "protected_projections": protected_notes,
        }
    )
    if joint_anchor_report is not None:
        provenance["joint_anchors"] = joint_anchor_report
    if pair_info and attachment_notes:
        pair_info["attachment_aware_bodies"] = list(attachment_notes)
    if symmetric_components:
        provenance["symmetric_components"] = [
            symmetric_components[index] for index in sorted(symmetric_components)
        ]

    return DecompositionResult(
        bodies=tuple(bodies),
        joints=tuple(joints),
        modes=tuple(modes),
        closure_edges=tuple(closure_edges),
        cell_chart=cell_chart,
        provenance=provenance,
        warnings=tuple(dict.fromkeys(warnings)),
        mapping=dict(mapping),
    )


# ---------------------------------------------------------------------------
# Documented thresholds and graph helpers
# ---------------------------------------------------------------------------

#: Below this local-template residual a pair-derived body is treated as rigid.
_PAIR_LOCAL_DISPLACEMENT_TOL_A = 1e-8

#: Attachment-atom displacement below this magnitude counts as zero. It is a
#: numerical floor, not a chemical acceptance bound: anchor projection removes
#: every component above it, and a mode that loses all of its content to the
#: projection is refused (see ``_freeze_joint_anchor_modes``).
_JOINT_ANCHOR_DISPLACEMENT_TOL_A = 1e-8

#: Bond orders within this tolerance of 1.0 count as typed single bonds.
_SINGLE_BOND_ORDER_TOLERANCE = 1e-3


def _component_of_atom(view: StructureView) -> dict[str, int]:
    owners: dict[str, int] = {}
    for component in view.components:
        for atom_id in component.atom_ids:
            if atom_id in owners:
                raise DecompositionError(f"atom id {atom_id!r} appears twice")
            owners[atom_id] = component.index
    return owners


def _pair_sort_key(
    pair: frozenset[str] | tuple[str, str], view: StructureView
) -> tuple[int, int]:
    indices = sorted(view.index_of[atom_id] for atom_id in pair)
    return indices[0], indices[-1]


def _override_keys(
    view: StructureView,
    pairs: Sequence[tuple[str, str]],
    label: str,
) -> set[frozenset[str]]:
    keys: set[frozenset[str]] = set()
    for pair in pairs:
        if len(tuple(pair)) != 2:
            raise DecompositionError(f"{label} entries must be atom-id pairs")
        first, second = (str(value) for value in pair)
        if first == second:
            raise DecompositionError(f"{label} contains the self pair {first!r}")
        for atom_id in (first, second):
            if atom_id not in view.index_of:
                raise DecompositionError(
                    f"{label} references unknown atom id {atom_id!r}"
                )
        keys.add(frozenset((first, second)))
    return keys


def _translation_symmetric_components(
    view: StructureView, policy: DecompositionPolicy
) -> tuple[dict[int, dict[str, Any]], list[str]]:
    """Components that repeat by a whole-lattice translation of themselves.

    A molecule can be *wrapped*: its bond graph closes only through the periodic
    image, so the connectivity report gives the component translational rank
    ``>= 1`` although the molecule itself is finite (the "simple ring in a
    one-molecule crystal" case). Such a component is accepted as a finite
    component with a periodic root when **both** hold:

    * the winding does not span every periodic direction (``rank`` is smaller
      than the number of periodic axes). A component that repeats along *all*
      periodic directions is a full-dimensional covalent or coordination net and
      stays refused;
    * the component graph has no bond from an atom to *its own* image. That is
      the degenerate repeat unit of an infinite chain (one atom bonded to its
      own neighbour image) and cannot be represented as a finite body cluster.

    The accepted record carries the integer (Hermite) basis of the component's
    translation subgroup, so the periodicity is auditable. Anything else is
    reported through the second return value as a refusal message.

    Failure modes are deliberate: a wrapped ring and the repeat unit of a 1D
    polymer are graph-theoretically identical, so the rule accepts both; the
    difference shows up only in the caller's declared chemistry. Only a
    component that repeats along every periodic direction, or that bonds an atom
    to its own image, is refused.
    """
    from ..periodic._translation import integer_translation_basis

    if not policy.require_finite_components:
        return {}, []
    report = view.connectivity_report
    components = tuple(getattr(report, "components", ()) or ())
    periodic_axes = max(sum(1 for flag in view.pbc if flag), 1)
    accepted: dict[int, dict[str, Any]] = {}
    refusals: list[str] = []
    for index, component in enumerate(components):
        rank = int(getattr(component, "rank", 0) or 0)
        if rank <= 0:
            continue
        generators = tuple(
            tuple(int(value) for value in vector)
            for vector in getattr(component, "translation_generators", ()) or ()
        )
        if rank >= periodic_axes:
            refusals.append(
                f"molecule {index} winds along every periodic direction "
                f"(translational rank {rank}); infinite covalent or coordination "
                "networks are not representable"
            )
            continue
        if _has_self_image_bond(view, index):
            refusals.append(
                f"molecule {index} has a bond to its own periodic image; the "
                "component is a repeat unit, not a finite component"
            )
            continue
        accepted[index] = {
            "component": index,
            "rank": rank,
            "translation_generators": [list(vector) for vector in generators],
            "translation_basis": [
                list(vector) for vector in integer_translation_basis(generators)
            ],
            "treatment": "finite component with a periodic root",
        }
    return accepted, refusals


def _has_self_image_bond(view: StructureView, index: int) -> bool:
    """True when the component graph bonds an atom to its own periodic image."""
    try:
        raw = view.component_graph(index)
    except Exception:  # pragma: no cover - diagnostics must never block a view
        return False
    for left, right in raw.edges():
        if int(left) == int(right):
            return True
    return False


def _reject_non_finite(
    view: StructureView, policy: DecompositionPolicy
) -> dict[int, dict[str, Any]]:
    """Refuse genuinely infinite components; return the accepted symmetric ones."""
    if not policy.require_finite_components:
        return {}
    report = view.connectivity_report
    components = tuple(getattr(report, "components", ()) or ())
    if not components and view.connectivity_regime == "extended":
        raise UnsupportedStructureError(
            "the connectivity report classifies this structure as extended; "
            "infinite covalent or coordination networks are not representable"
        )
    accepted, refusals = _translation_symmetric_components(view, policy)
    if refusals:
        raise UnsupportedStructureError(refusals[0])
    return accepted


def _component_graph(
    view: StructureView,
    component: ComponentView,
    *,
    require_finite: bool,
    allow_image_shifts: bool = False,
) -> Any:
    """Return the covalent subgraph of one component as a simple graph.

    ``allow_image_shifts`` keeps bonds that cross a cell face. A component
    decoded from a validated finite chemistry envelope may also retain such
    bonds after its exact periodic rank has been checked to be zero.
    """
    import networkx as nx

    from ..structures.records import BOND_ROLE_COVALENT

    from ..structures.connectivity import classify_bond_role

    raw = view.component_graph(component.index)
    graph = nx.Graph()
    for node in range(component.n_atoms):
        graph.add_node(node)
    for left, right, data in raw.edges(data=True):
        node_u = int(left)
        node_v = int(right)
        if node_u == node_v:
            if require_finite:
                raise UnsupportedStructureError(
                    f"molecule {component.index} has a bond to its own image; "
                    "the component is not finite"
                )
            continue
        data = data or {}
        role = data.get("role")
        if role is None and data.get("distance") is not None:
            role = classify_bond_role(
                component.symbols[node_u],
                component.symbols[node_v],
                float(data["distance"]),
            )
        if role is not None and role != BOND_ROLE_COVALENT:
            continue
        shift = data.get("image_shift")
        if (
            shift is not None
            and any(int(value) != 0 for value in shift)
            and not allow_image_shifts
            and component.finite_graph_rank != 0
        ):
            if require_finite:
                raise UnsupportedStructureError(
                    f"molecule {component.index} has a bond with a non-zero "
                    "lattice image shift; the component is not finite"
                )
            continue
        graph.add_edge(node_u, node_v)
    return graph


def _cycle_basis(graph: Any) -> tuple[tuple[int, ...], ...]:
    import networkx as nx

    return tuple(tuple(int(node) for node in cycle) for cycle in nx.cycle_basis(graph))


def _cycle_edge_keys(cycles: Sequence[Sequence[int]]) -> set[frozenset[int]]:
    keys: set[frozenset[int]] = set()
    for cycle in cycles:
        length = len(cycle)
        for index, node in enumerate(cycle):
            keys.add(frozenset((int(node), int(cycle[(index + 1) % length]))))
    return keys


def _cycles_touching_edge(
    cycles: Sequence[Sequence[int]], edge: tuple[int, int]
) -> list[tuple[int, ...]]:
    key = frozenset((int(edge[0]), int(edge[1])))
    touching: list[tuple[int, ...]] = []
    for cycle in cycles:
        length = len(cycle)
        for index in range(length):
            if frozenset((cycle[index], cycle[(index + 1) % length])) == key:
                touching.append(tuple(cycle))
                break
    return touching


def _ring_is_isolated(
    graph: Any, cycle: Sequence[int], cycles: Sequence[Sequence[int]]
) -> bool:
    """True when ``cycle`` is a simple ring not fused, spiro or bridged.

    The test is deliberately conservative: a chord inside the ring, or any
    other fundamental cycle sharing a node with it, marks a ring system that a
    single closure constraint cannot represent.
    """
    nodes = {int(node) for node in cycle}
    length = len(cycle)
    ring_edges = {
        frozenset((int(cycle[index]), int(cycle[(index + 1) % length])))
        for index in range(length)
    }
    induced = {
        frozenset((int(left), int(right)))
        for left, right in graph.subgraph(nodes).edges()
    }
    if induced != ring_edges:
        return False
    for other in cycles:
        if tuple(other) == tuple(cycle):
            continue
        if nodes & {int(node) for node in other}:
            return False
    return True


def _both_sides_nontrivial(graph: Any, node_u: int, node_v: int) -> bool:
    """True when deleting the edge leaves at least one atom on each side."""
    import networkx as nx

    component_nodes = nx.node_connected_component(graph, node_u)
    seen = {node_u}
    stack = [node_u]
    while stack:
        node = stack.pop()
        for neighbour in graph.neighbors(node):
            if node == node_u and neighbour == node_v:
                continue
            if neighbour in seen:
                continue
            seen.add(neighbour)
            stack.append(neighbour)
    size_u = len(seen)
    size_v = len(component_nodes) - size_u
    return size_u >= 2 and size_v >= 2


def _typed_bond_lookup(view: StructureView) -> dict[frozenset[str], Any]:
    """Collect attached typed chemistry edges keyed by unordered atom-id pair."""
    lookup: dict[frozenset[str], Any] = {}
    entities: list[Any] = []
    chemistry = getattr(view.structure, "chemistry", None)
    if chemistry is not None:
        entities.extend(getattr(chemistry, "components", ()) or ())
    for component in view.components:
        entity = getattr(component.source, "chemical_entity", None)
        if entity is not None and not any(entity is existing for existing in entities):
            entities.append(entity)
    for entity in entities:
        for bond in getattr(entity, "bonds", ()) or ():
            try:
                key = frozenset((str(bond.atom1_id), str(bond.atom2_id)))
            except AttributeError:  # pragma: no cover - foreign bond objects
                continue
            if len(key) != 2:
                continue
            lookup.setdefault(key, bond)
    return lookup


def _typed_is_single(bond: Any) -> bool | None:
    """Classify one typed bond.

    ``True``/``False`` mean the chemistry graph assigned an order (single or
    not); ``None`` means an edge exists but carries no bond-order information,
    which is the "untyped" case the policy can accept with a warning.
    """
    if bond is None:
        return None
    if bool(getattr(bond, "aromatic", False)):
        return False
    kind = getattr(bond, "kind", None)
    kind_value = getattr(kind, "value", kind)
    if kind_value in {"coordination", "ionic", "metallic"}:
        return False
    order = getattr(bond, "order", None)
    if order is None:
        return None
    return abs(float(order) - 1.0) <= _SINGLE_BOND_ORDER_TOLERANCE


# ---------------------------------------------------------------------------
# Per-component topology
# ---------------------------------------------------------------------------


def _build_component(
    view: StructureView,
    component: ComponentView,
    *,
    policy: DecompositionPolicy,
    forced_pairs: Sequence[tuple[str, str]],
    forbidden: set[frozenset[str]],
    excluded: set[frozenset[str]],
    typed_bonds: Mapping[frozenset[str], Any],
    warnings: list[str],
    truncations: list[dict[str, Any]],
    symmetric_components: Mapping[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Decide cut bonds for one component and return its fragment record."""
    import networkx as nx

    require_finite = policy.require_finite_components
    symmetric = policy.require_finite_components and component.index in (
        symmetric_components or {}
    )
    graph = _component_graph(
        view,
        component,
        require_finite=require_finite and not symmetric,
        allow_image_shifts=symmetric,
    )
    cycles = _cycle_basis(graph)
    ring_edges = _cycle_edge_keys(cycles)
    global_index = {
        local: component.global_indices[local] for local in range(component.n_atoms)
    }

    closure_local: set[frozenset[int]] = set()
    closed_pairs: list[tuple[str, str]] = []
    forced_local: set[frozenset[int]] = set()
    for first, second in forced_pairs:
        node_u = component.local_index(first)
        node_v = component.local_index(second)
        key = frozenset((node_u, node_v))
        if not graph.has_edge(node_u, node_v):
            raise DecompositionError(
                f"force_joints pair {first!r}-{second!r} is not a bond of component "
                f"{component.index}"
            )
        touching = _cycles_touching_edge(cycles, (node_u, node_v))
        if len(touching) > 1 or (
            len(touching) == 1 and not _ring_is_isolated(graph, touching[0], cycles)
        ):
            raise UnsupportedStructureError(
                f"forced ring cut {first!r}-{second!r} belongs to a fused, spiro "
                "or bridged ring system; a single closure constraint cannot "
                "represent it"
            )
        if touching:
            closure_local.add(key)
            closed_pairs.append((first, second))
            warnings.append(
                f"kinematics: forced ring cut {first}-{second} is recorded as a "
                "closure edge; ring closure is the caller's responsibility"
            )
        else:
            forced_local.add(key)

    working = graph.copy()
    working.remove_edges_from(tuple(tuple(key) for key in closure_local))
    cut_records: dict[frozenset[int], dict[str, Any]] = {}
    for key in forced_local:
        cut_records[key] = {
            "provenance": "forced",
            "rationale": "caller-declared forced joint (overrides policy)",
            "kind": "joint",
        }
    for key in closure_local:
        cut_records[key] = {
            "provenance": "forced-ring",
            "rationale": "opened ring bond recorded as a closure edge",
            "kind": "closure",
        }

    bridge_pairs: list[tuple[int, int]] = []
    if policy.rotatable_policy != "none":
        for left, right in nx.bridges(working):
            node_u = int(left)
            node_v = int(right)
            key = frozenset((node_u, node_v))
            if key in forced_local:
                continue
            if working.degree(node_u) < 2 or working.degree(node_v) < 2:
                continue
            if not policy.include_terminal_bodies and not _both_sides_nontrivial(
                working, node_u, node_v
            ):
                continue
            if policy.keep_rings_rigid and key in ring_edges:
                continue
            bridge_pairs.append((min(node_u, node_v), max(node_u, node_v)))
    bridge_pairs.sort(key=lambda pair: (global_index[pair[0]], global_index[pair[1]]))

    untyped_allowed = 0
    untyped_dropped = 0
    typed_dropped = 0
    for node_u, node_v in bridge_pairs:
        atom_u = component.atom_ids[node_u]
        atom_v = component.atom_ids[node_v]
        key = frozenset((atom_u, atom_v))
        if key in forbidden or key in excluded:
            continue
        record: dict[str, Any] = {"kind": "joint"}
        if policy.rotatable_policy == "all_bridges":
            record["provenance"] = "all-bridges"
            record["rationale"] = "policy requested every bridge bond"
        else:
            single = _typed_is_single(typed_bonds.get(key))
            if single is True:
                record["provenance"] = "single-bond"
                record["rationale"] = "bridge bond typed as a single covalent bond"
            elif single is False:
                typed_dropped += 1
                continue
            elif policy.allow_untyped_bridges:
                record["provenance"] = "untyped-bridge"
                record["rationale"] = "no typed bond information"
                untyped_allowed += 1
            else:
                untyped_dropped += 1
                continue
        cut_records[frozenset((node_u, node_v))] = record

    if untyped_allowed:
        warnings.append(
            f"kinematics: component {component.index} created {untyped_allowed} "
            "untyped bridge joints; no typed bond information was available"
        )
    if untyped_dropped:
        warnings.append(
            f"kinematics: component {component.index} dropped {untyped_dropped} "
            "untyped bridge candidates because allow_untyped_bridges=False"
        )

    # ``max_rotatable_bonds`` caps policy-derived joints, never forced overrides.
    derived = [
        key
        for key, record in cut_records.items()
        if record["kind"] == "joint" and record["provenance"] != "forced"
    ]
    derived.sort(key=lambda key: tuple(sorted(global_index[node] for node in key)))
    cap = policy.max_rotatable_bonds
    if cap is not None and len(derived) > cap:
        dropped = derived[cap:]
        for key in dropped:
            cut_records.pop(key, None)
        truncations.append(
            {
                "component": component.index,
                "limit": int(cap),
                "dropped": [
                    [
                        component.atom_ids[node]
                        for node in sorted(key, key=global_index.get)
                    ]
                    for key in dropped
                ],
            }
        )
        warnings.append(
            f"kinematics: max_rotatable_bonds={cap} truncated "
            f"{len(dropped)} joint candidates in component {component.index}"
        )

    ordered_fragments, roots = _ordered_fragments(graph, cut_records, global_index)

    report = {
        "index": component.index,
        "atoms": component.n_atoms,
        "bridges": len(bridge_pairs),
        "cuts": len(cut_records),
        "fragments": len(ordered_fragments),
        "forced": len(forced_local),
        "closure": len(closure_local),
        "typed_dropped": typed_dropped,
        "untyped_allowed": untyped_allowed,
        "untyped_dropped": untyped_dropped,
    }
    return {
        "component": component,
        "graph": graph,
        "cut_records": cut_records,
        "closure_edges": closed_pairs,
        "ordered_fragments": ordered_fragments,
        "roots": roots,
        "global_index": global_index,
        "report": report,
    }


def _ordered_fragments(graph, cuts, global_index):
    """Partition the graph at the chosen cuts, retaining deterministic roots."""
    import networkx as nx

    fragment_graph = graph.copy()
    fragment_graph.remove_edges_from(tuple(tuple(key) for key in cuts))
    fragments = [
        tuple(sorted(int(node) for node in block))
        for block in nx.connected_components(fragment_graph)
    ]
    fragments.sort(key=lambda block: global_index[block[0]])

    group_of_node: dict[int, int] = {}
    for group_index, block in enumerate(nx.connected_components(graph)):
        for node in block:
            group_of_node[int(node)] = group_index
    groups: dict[int, list[tuple[int, ...]]] = {}
    for fragment in fragments:
        groups.setdefault(group_of_node[fragment[0]], []).append(fragment)

    ordered_fragments: list[tuple[int, ...]] = []
    roots: list[tuple[int, ...]] = []
    for group_index in sorted(
        groups, key=lambda value: min(global_index[node] for node in groups[value][0])
    ):
        members = sorted(groups[group_index], key=lambda block: global_index[block[0]])
        root = max(members, key=lambda block: (len(block), -global_index[block[0]]))
        roots.append(root)
        ordered_fragments.append(root)
        ordered_fragments.extend(block for block in members if block is not root)
    return ordered_fragments, roots


def _candidate_cut_subsets(optional):
    """Try the original partition, the declared cuts alone, then intermediate subsets."""
    yield ()
    if optional:
        yield tuple(optional)
    for count in range(1, len(optional)):
        yield from combinations(optional, count)


def _select_exact_joint_subset(view, target, mapping, policy, record):
    """Find a bounded template representation by dropping optional topology cuts."""
    optional = sorted(
        (key for key, detail in record["cut_records"].items()
         if detail["kind"] == "joint" and detail["provenance"] != "forced"),
        key=lambda pair: tuple(sorted(record["global_index"][index] for index in pair)),
    )
    component = record["component"]
    attempts = 0
    initial_failure = None
    deferred = []

    def finalize(trial, dropped, refined_attempts):
        trial["report"] = {
            **record["report"], "cuts": len(trial["cut_records"]), "fragments": len(trial["ordered_fragments"]),
            "joint_subset_search": {"attempts": attempts, "budget": int(policy.joint_subset_budget),
                                    "refined_attempts": refined_attempts,
                                    "dropped": [tuple(component.atom_ids[index] for index in sorted(pair))
                                                for pair in dropped]},
        }
        return trial

    for dropped in _candidate_cut_subsets(optional):
        if attempts == policy.joint_subset_budget:
            break
        attempts += 1
        cuts = {key: value for key, value in record["cut_records"].items() if key not in dropped}
        fragments, roots = _ordered_fragments(record["graph"], cuts, record["global_index"])
        trial = {**record, "cut_records": cuts, "ordered_fragments": fragments, "roots": roots}
        body_records: list[dict[str, Any]] = []
        _assign_body_ids(trial, body_records)
        joints: list[JointSpec] = []
        _attach_joint_forest(view, trial, body_by_id={body["body_id"]: body for body in body_records},
                             joints=joints, closure_edges=list(record["closure_edges"]), warnings=[])
        bodies = [_body_spec(view, body) for body in body_records]
        try:
            _pair_shape_modes(view, target, mapping, policy, bodies, joints=joints,
                              warnings=[], closure_seed={}, _refine_exact_poses=False)
        except EndpointRepresentationError as error:
            if initial_failure is None:
                initial_failure = error
            deferred.append((trial, dropped, bodies, joints))
            continue
        return finalize(trial, dropped, refined_attempts=0)
    # A cheap pose need not establish infeasibility. When that pass finds no
    # viable partition, revisit the same bounded list with coupled pose fits.
    for refined_attempts, (trial, dropped, bodies, joints) in enumerate(deferred, start=1):
        try:
            _pair_shape_modes(view, target, mapping, policy, bodies, joints=joints,
                              warnings=[], closure_seed={})
        except EndpointRepresentationError as error:
            if refined_attempts == 1:
                initial_failure = error
            continue
        return finalize(trial, dropped, refined_attempts)
    raise EndpointRepresentationError(message=(
        f"component {component.index}: no bounded joint partition in {attempts} attempt(s); "
        f"original partition: {initial_failure}"
    ))


def _assign_body_ids(
    record: dict[str, Any],
    body_records: list[dict[str, Any]],
) -> None:
    component: ComponentView = record["component"]
    global_index = record["global_index"]
    record["bodies"] = []
    for fragment in record["ordered_fragments"]:
        is_root = fragment in record["roots"]
        global_indices = tuple(sorted(global_index[node] for node in fragment))
        body = {
            "body_id": f"body{len(body_records):03d}",
            "component": component,
            "local_indices": fragment,
            "global_indices": global_indices,
            "atom_ids": tuple(
                component.atom_ids[node]
                for node in sorted(fragment, key=global_index.__getitem__)
            ),
            "is_root": is_root,
            "parent_body_id": None,
            "joint_id": None,
            "provenance": "decomposition",
        }
        record["bodies"].append(body)
        body_records.append(body)


def _attach_joint_forest(
    view: StructureView,
    record: dict[str, Any],
    *,
    body_by_id: Mapping[str, dict[str, Any]],
    joints: list[JointSpec],
    closure_edges: list[tuple[str, str]],
    warnings: list[str],
) -> None:
    """Orient the fragment adjacency forest and create the joints."""
    component: ComponentView = record["component"]
    global_index = record["global_index"]
    bodies = record["bodies"]
    body_of_node = {node: body for body in bodies for node in body["local_indices"]}

    edges: list[dict[str, Any]] = []
    for key, cut in record["cut_records"].items():
        node_u, node_v = sorted(int(node) for node in key)
        body_u = body_of_node[node_u]
        body_v = body_of_node[node_v]
        if body_u is body_v:
            continue
        edges.append(
            {
                "cut": cut,
                "node_u": node_u,
                "node_v": node_v,
                "body_u": body_u,
                "body_v": body_v,
                "sort_key": tuple(sorted((global_index[node_u], global_index[node_v]))),
            }
        )
    edges.sort(key=lambda edge: edge["sort_key"])

    # Spanning forest over the physical bodies; extra cut edges close a cycle.
    parent: dict[str, str] = {}

    def find(body_id: str) -> str:
        root = body_id
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(body_id, body_id) != body_id:
            parent[body_id], body_id = root, parent[body_id]
        return root

    tree_edges: list[dict[str, Any]] = []
    for edge in edges:
        if edge["cut"].get("kind") == "closure":
            atom_pair = tuple(
                sorted(
                    (
                        component.atom_ids[edge["node_u"]],
                        component.atom_ids[edge["node_v"]],
                    ),
                    key=view.index_of.__getitem__,
                )
            )
            if atom_pair not in closure_edges:
                closure_edges.append(atom_pair)
            continue
        root_u = find(edge["body_u"]["body_id"])
        root_v = find(edge["body_v"]["body_id"])
        if root_u == root_v:
            atom_pair = tuple(
                sorted(
                    (
                        component.atom_ids[edge["node_u"]],
                        component.atom_ids[edge["node_v"]],
                    ),
                    key=view.index_of.__getitem__,
                )
            )
            if atom_pair not in closure_edges:
                closure_edges.append(atom_pair)
            warnings.append(
                f"kinematics: cut bond {atom_pair[0]}-{atom_pair[1]} closes a "
                "cycle in the body graph and is recorded as a closure edge"
            )
            continue
        parent[root_u] = root_v
        tree_edges.append(edge)

    adjacency: dict[str, list[dict[str, Any]]] = {}
    for edge in tree_edges:
        adjacency.setdefault(edge["body_u"]["body_id"], []).append(edge)
        adjacency.setdefault(edge["body_v"]["body_id"], []).append(edge)
    for entries in adjacency.values():
        entries.sort(key=lambda edge: edge["sort_key"])

    visited: set[str] = set()
    for root_body in bodies:
        if not root_body["is_root"]:
            continue
        visited.add(root_body["body_id"])
        queue = [root_body["body_id"]]
        cursor = 0
        while cursor < len(queue):
            current_id = queue[cursor]
            cursor += 1
            for edge in adjacency.get(current_id, ()):
                if edge["body_u"]["body_id"] == current_id:
                    child = edge["body_v"]
                    parent_node = edge["node_u"]
                    child_node = edge["node_v"]
                else:
                    child = edge["body_u"]
                    parent_node = edge["node_v"]
                    child_node = edge["node_u"]
                if child["body_id"] in visited:
                    continue
                visited.add(child["body_id"])
                queue.append(child["body_id"])
                _create_joint(
                    view,
                    record,
                    parent_body=body_by_id[current_id],
                    child_body=child,
                    parent_node=parent_node,
                    child_node=child_node,
                    cut=edge["cut"],
                    joints=joints,
                )
    unattached = [
        body
        for body in bodies
        if body["body_id"] not in visited and not body["is_root"]
    ]
    if unattached:
        raise DecompositionError(
            f"component {component.index} produced bodies without a parent "
            f"joint: {[body['body_id'] for body in unattached]}"
        )


def _create_joint(
    view: StructureView,
    record: dict[str, Any],
    *,
    parent_body: dict[str, Any],
    child_body: dict[str, Any],
    parent_node: int,
    child_node: int,
    cut: Mapping[str, Any],
    joints: list[JointSpec],
) -> None:
    component: ComponentView = record["component"]
    parent_atom_id = component.atom_ids[parent_node]
    child_atom_id = component.atom_ids[child_node]
    parent_position = view.positions[view.index(parent_atom_id)]
    child_position = view.positions[view.index(child_atom_id)]
    axis = np.asarray(child_position, dtype=float) - np.asarray(
        parent_position, dtype=float
    )
    norm = float(np.linalg.norm(axis))
    if norm <= 0.0:  # pragma: no cover - coincident atoms are a broken structure
        raise DecompositionError(
            f"cut bond {parent_atom_id!r}-{child_atom_id!r} has zero length"
        )
    centroid = view.centroid_of(parent_body["global_indices"])
    pivot = np.asarray(parent_position, dtype=float) - centroid

    provenance_label = str(cut.get("provenance", "decomposition"))
    joint_id = f"joint{len(joints):03d}"
    joints.append(
        JointSpec(
            joint_id=joint_id,
            kind="torsion",
            parent_body_id=parent_body["body_id"],
            child_body_id=child_body["body_id"],
            axis_parent=axis / norm,
            pivot_parent=pivot,
            period=float(2.0 * np.pi),
            bounds=None,
            provenance=provenance_label,
            chemical_anchor=(parent_atom_id, child_atom_id),
            rationale=str(cut.get("rationale", "")),
        )
    )
    child_body["parent_body_id"] = parent_body["body_id"]
    child_body["joint_id"] = joint_id
    child_body["joint_provenance"] = provenance_label


def _body_spec(view: StructureView, record: Mapping[str, Any]) -> BodySpec:
    global_indices = tuple(int(index) for index in record["global_indices"])
    centroid = view.centroid_of(global_indices)
    template = np.asarray(view.positions, dtype=float)[list(global_indices)] - centroid
    atom_ids = tuple(view.atom_ids[index] for index in global_indices)
    return BodySpec(
        body_id=record["body_id"],
        atom_ids=atom_ids,
        global_indices=global_indices,
        parent_id=record["parent_body_id"],
        joint_id=record["joint_id"],
        local_positions=template,
        is_root=bool(record["is_root"]),
        provenance="decomposition",
    )


# ---------------------------------------------------------------------------
# Pair mapping, bounded shape modes and free modes
# ---------------------------------------------------------------------------


def _resolve_pair_mapping(
    view: StructureView,
    pair: StructureView,
    explicit: Mapping[str, str] | None,
    *,
    warnings: list[str],
) -> tuple[dict[str, str], dict[str, Any]]:
    if tuple(view.pbc) != tuple(pair.pbc):
        raise DecompositionError("the second endpoint has incompatible PBC")
    if not np.isfinite(pair.positions).all():
        raise DecompositionError("the second endpoint has nonfinite coordinates")
    if any(pair.pbc) and (
        pair.lattice is None
        or not np.isfinite(pair.lattice).all()
        or abs(np.linalg.det(pair.lattice)) < 1e-12
    ):
        raise DecompositionError("the second endpoint has an invalid periodic lattice")
    mapping: dict[str, str] = {}
    used_targets: set[str] = set()
    target_ids = set(pair.atom_ids)
    if explicit is not None:
        for source, target in explicit.items():
            if source not in view.index_of:
                raise DecompositionError(
                    f"pair_mapping references unknown atom id {source!r}"
                )
            target = str(target)
            if target not in target_ids:
                raise DecompositionError(
                    f"pair_mapping target {target!r} is not in the second endpoint"
                )
            if target in used_targets:
                raise DecompositionError(f"pair_mapping maps two atoms onto {target!r}")
            mapping[str(source)] = target
            used_targets.add(target)

    methods: list[str] = ["explicit"] if explicit else []
    for component in view.components:
        missing = [atom_id for atom_id in component.atom_ids if atom_id not in mapping]
        if not missing:
            continue
        # A complete ASE/ExtXYZ target may be one flat StructureView component
        # while its stable IDs and molecule_index retain the original partition.
        # Resolve stable identity globally before assuming component-list order;
        # the shared validator verifies the complete declared partition later.
        by_id = [
            atom_id
            for atom_id in missing
            if atom_id in target_ids and atom_id not in used_targets
        ]
        if len(by_id) == len(missing):
            for atom_id in missing:
                mapping[atom_id] = atom_id
                used_targets.add(atom_id)
            methods.append("atom-id")
            continue
        if component.index >= len(pair.components):
            raise DecompositionError(
                f"the second endpoint has no component {component.index}"
            )
        target_component = pair.components[component.index]
        remaining = [
            atom_id
            for atom_id in target_component.atom_ids
            if atom_id not in used_targets
        ]
        if len(remaining) != len(missing):
            raise DecompositionError(
                f"cannot resolve a one-to-one mapping for component {component.index}: "
                f"{len(missing)} reference atoms against {len(remaining)} available "
                "target atoms"
            )
        symbols = dict(zip(component.atom_ids, component.symbols))
        target_symbols = dict(zip(target_component.atom_ids, target_component.symbols))
        for atom_id, target_id in zip(missing, remaining):
            if symbols[atom_id] != target_symbols[target_id]:
                raise DecompositionError(
                    f"order-based mapping of component {component.index} would pair "
                    f"{symbols[atom_id]}{atom_id} with {target_symbols[target_id]}"
                    f"{target_id}; element symbols must agree"
                )
        for atom_id, target_id in zip(missing, remaining):
            mapping[atom_id] = target_id
            used_targets.add(target_id)
        methods.append("order")
        warnings.append(
            f"kinematics: component {component.index} was mapped by atom order "
            "(stable ids did not match); element symbols agree"
        )

    missing_after = [atom_id for atom_id in view.atom_ids if atom_id not in mapping]
    if missing_after:
        raise DecompositionError(
            "the pair mapping does not cover atoms: "
            f"{missing_after[:3]}{'...' if len(missing_after) > 3 else ''}"
        )
    from ._mapping import validate_endpoint_mapping

    try:
        validate_endpoint_mapping(
            view.atom_ids,
            pair.atom_ids,
            view.symbols,
            pair.symbols,
            mapping,
            source_view=view,
            target_view=pair,
        )
    except KinematicError as error:
        raise DecompositionError(str(error)) from error
    info = {
        "method": "+".join(dict.fromkeys(methods)) or "none",
        "size": len(mapping),
        "explicit_entries": len(explicit) if explicit else 0,
    }
    return mapping, info


def _endpoint_rotation(local: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation carrying a body's reference orientation onto its endpoint.

    :func:`~molcrys_kit.utils.geometry.kabsch_align` is unique only when the
    template spans two directions. A collinear template (a dimer) leaves the
    spin about its own axis free, and the SVD may return the 180 degree flip that
    swaps the two ends, which would reverse the attachment direction for every
    descendant of the body. For such a template the shortest-arc rotation of the
    long axis is used instead: it is deterministic, continuous in the endpoint,
    and never flips the body.
    """
    from ..utils.geometry import get_rotation_matrix, kabsch_align

    local = np.asarray(local, dtype=float)
    target = np.asarray(target, dtype=float)
    if len(local) < 2 or not np.any(local):
        return np.eye(3)
    singular = np.linalg.svd(local, compute_uv=False)
    collinear = len(singular) < 2 or singular[1] <= 1e-8 * max(singular[0], 1e-300)
    if not collinear:
        rotation, _ = kabsch_align(local, target)
        return rotation
    norms = np.linalg.norm(local, axis=1)
    index = int(np.argmax(norms))
    reference = local[index]
    direction = target[index]
    if norms[index] <= 0.0:
        return np.eye(3)
    start = reference / norms[index]
    length = float(np.linalg.norm(direction))
    if length <= 0.0:  # pragma: no cover - degenerate target position
        return np.eye(3)
    end = direction / length
    cross = np.cross(start, end)
    sine = float(np.linalg.norm(cross))
    cosine = float(start @ end)
    if sine <= 1e-12:
        if cosine > 0.0:
            return np.eye(3)
        rotation, _ = kabsch_align(local, target)
        return rotation
    return get_rotation_matrix(cross / sine, float(np.arctan2(sine, cosine)))


def _parent_first_order(bodies: Sequence[BodySpec]) -> list[str]:
    """Body ids ordered so every parent precedes its children (deterministic)."""
    order: list[str] = []
    queue = [body.body_id for body in bodies if body.is_root]
    seen = set(queue)
    cursor = 0
    while cursor < len(queue):
        body_id = queue[cursor]
        cursor += 1
        order.append(body_id)
        for body in bodies:
            if body.parent_id == body_id and body.body_id not in seen:
                seen.add(body.body_id)
                queue.append(body.body_id)
    # A body without a resolvable root keeps its declaration order at the end.
    order.extend(body.body_id for body in bodies if body.body_id not in seen)
    return order


def _attachment_pair_displacement(
    body: BodySpec,
    joint: JointSpec,
    body_by_id: Mapping[str, BodySpec],
    reference_centroids: Mapping[str, np.ndarray],
    endpoint_frames: Mapping[str, tuple[np.ndarray, np.ndarray]],
    parent_phi: Mapping[str, np.ndarray],
    target_positions: np.ndarray,
    *,
    transported_frames: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    joint_angles: dict[str, float] | None = None,
    prescribed_angle: float | None = None,
    degenerate_joints: set[str] | None = None,
) -> np.ndarray | None:
    """Pair-derived displacement that keeps the joint attachment consistent.

    The child body is expressed in its parent's endpoint frame, and the only
    rigid motion removed from it is a rotation about the *target attachment
    axis*. The joint reconstructs its frame from the deformed attachment atoms
    (state-dependent attachment), so the anchor lies on the rotation axis by
    construction: the displacement of the anchor atom therefore has to be the
    target displacement itself, and the remaining atoms keep the shape part
    after the one-parameter rotation is removed. That makes the declared endpoint
    exactly representable at ``eta = 1`` with the joint at the removed angle,
    which is what the pair workflow promises; the full 3-parameter Kabsch
    rotation cannot be used here because the joint only supplies one.

    Returns ``None`` when the joint or its attachment pair cannot be resolved,
    and raises :class:`DecompositionError` when the target collapses the anchor
    bond (the reconstructed axis would be undefined).
    """
    from ..utils.geometry import get_rotation_matrix

    parent = body_by_id.get(joint.parent_body_id)
    anchor = joint.chemical_anchor
    if parent is None or anchor is None or len(anchor) != 2:
        return None
    pivot_atom, anchor_atom = anchor
    if pivot_atom not in parent.atom_ids or anchor_atom not in body.atom_ids:
        return None
    pivot_index = parent.atom_ids.index(pivot_atom)
    anchor_index = body.atom_ids.index(anchor_atom)
    parent_rotation, parent_translation = endpoint_frames[parent.body_id]
    offset = reference_centroids[body.body_id] - reference_centroids[parent.body_id]
    pivot_reference = np.asarray(parent.local_positions, dtype=float)[pivot_index]
    pivot_shift = np.asarray(parent_phi[parent.body_id], dtype=float)[pivot_index]
    pivot_deformed = pivot_reference + pivot_shift
    in_parent_frame = (target_positions - parent_translation) @ parent_rotation
    target_from_pivot = in_parent_frame - pivot_deformed
    reference_from_pivot = (
        np.asarray(body.local_positions, dtype=float) + offset - pivot_reference
    )
    distance = float(np.linalg.norm(target_from_pivot[anchor_index]))
    if distance <= _PAIR_LOCAL_DISPLACEMENT_TOL_A:
        raise DecompositionError(
            f"pair endpoint collapses the attachment bond of joint "
            f"{joint.joint_id!r} ({pivot_atom!r}-{anchor_atom!r}, {distance:.3e} A); "
            "the reconstructed joint axis would be undefined"
        )
    axis = target_from_pivot[anchor_index] / distance
    if prescribed_angle is None:
        products = target_from_pivot.T @ reference_from_pivot
        # Maximize sum_i (U_i M) . V_i over the one-parameter rotation M about
        # the target axis; the projected part is already removed by `axis`.
        cosine_term = float(np.trace(products) - axis @ products @ axis)
        skew = products - products.T
        sine_term = float(axis @ np.array([skew[2, 1], skew[0, 2], skew[1, 0]]))
        degenerate = joint_angles is not None and np.hypot(sine_term, cosine_term) <= (
            _PAIR_LOCAL_DISPLACEMENT_TOL_A * float(np.linalg.norm(products))
        )
        if degenerate and degenerate_joints is not None:
            degenerate_joints.add(joint.joint_id)
        angle = 0.0 if degenerate else float(np.arctan2(sine_term, cosine_term))
    else:
        angle = prescribed_angle
    rotation = get_rotation_matrix(axis, angle)
    if transported_frames is not None:
        origin = pivot_deformed + (offset - pivot_deformed) @ rotation.T
        transported_frames[body.body_id] = (
            parent_rotation @ rotation,
            parent_translation + origin @ parent_rotation.T,
        )
    if joint_angles is not None:
        joint_angles[joint.joint_id] = angle
    # The model measures the body from the *deformed* pivot atom, so the mode also
    # has to carry the parent-side pivot displacement; otherwise the reconstructed
    # axis would be measured from the wrong origin.
    return target_from_pivot @ rotation - reference_from_pivot + pivot_shift


def _pair_shape_modes(
    view: StructureView,
    pair: StructureView,
    mapping: Mapping[str, str],
    flexibility: FlexibilityPolicy,
    bodies: Sequence[BodySpec],
    *,
    joints: Sequence[JointSpec] = (),
    warnings: list[str],
    protected_notes: list[dict[str, Any]] | None = None,
    pair_notes: list[str] | None = None,
    closure_seed: dict[str, Any] | None = None,
    _refine_exact_poses: bool = True,
) -> list[LocalModeSpec]:
    """Derive one bounded shape mode per body whose mapped template changed.

    ``JointSpec`` is used for the bodies that hang from a joint: their template
    change is expressed in the parent's endpoint frame with only the attachment
    rotation removed, so the frozen-joint coordinates stay meaningful and the
    endpoint is exactly representable (see
    :func:`_attachment_pair_displacement`). A root body has a free pose, so its
    best rigid fit is removed instead and the root pose carries it; that is the
    degenerate case of the same construction without a joint.
    """
    body_by_id = {body.body_id: body for body in bodies}
    joint_of_body = {joint.child_body_id: joint for joint in joints}
    reference_centroids = {
        body.body_id: view.centroid_of(body.global_indices) for body in bodies
    }
    target_positions: dict[str, np.ndarray] = {}
    endpoint_frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for body in bodies:
        local = np.asarray(body.local_positions, dtype=float)
        target_positions[body.body_id] = np.asarray(
            [
                pair.positions[pair.index_of[mapping[atom_id]]]
                for atom_id in body.atom_ids
            ],
            dtype=float,
        )
        target_centroid = (
            target_positions[body.body_id].mean(axis=0)
            if len(target_positions[body.body_id])
            else 0.0
        )
        rotation = _endpoint_rotation(
            local, target_positions[body.body_id] - target_centroid
        )
        endpoint_frames[body.body_id] = (rotation, target_centroid)

    modes: list[LocalModeSpec] = []
    clipped_bodies: list[str] = []
    collected_notes: list[dict[str, Any]] = []
    attachment_bodies: list[str] = []
    joint_angles: dict[str, float] = {}
    exact_displacements = None
    if flexibility.mode == "bounded_exact" and not (
        flexibility.protected_atom_groups or flexibility.freeze_joint_anchors
    ):
        from ._exact_closure import fit_transported_pair_frames

        endpoint_frames, joint_angles, exact_displacements, fit_summary = fit_transported_pair_frames(
            view, bodies, joints, target_positions, endpoint_frames, reference_centroids,
            flexibility.max_local_displacement_A, refine=_refine_exact_poses,
        )
        if closure_seed is not None:
            closure_seed["skeleton_fit"] = fit_summary
    delivered: dict[str, np.ndarray] = {
        body.body_id: np.zeros_like(body.local_positions, dtype=float)
        for body in bodies
    }
    for body_id in _parent_first_order(bodies):
        body = body_by_id[body_id]
        local = np.asarray(body.local_positions, dtype=float)
        displacement = None if exact_displacements is None else exact_displacements[body_id]
        joint = joint_of_body.get(body_id)
        if joint is not None and displacement is None:
            displacement = _attachment_pair_displacement(
                body,
                joint,
                body_by_id,
                reference_centroids,
                endpoint_frames,
                delivered,
                target_positions[body_id],
                transported_frames=endpoint_frames if flexibility.mode == "bounded_exact" else None,
                joint_angles=joint_angles if closure_seed is not None else None,
            )
            if displacement is not None:
                attachment_bodies.append(body_id)
        elif joint is not None and exact_displacements is not None:
            attachment_bodies.append(body_id)
        if displacement is None:
            target_centroid = endpoint_frames[body_id][1]
            rotation = endpoint_frames[body_id][0]
            displacement = (
                target_positions[body_id] - target_centroid
            ) @ rotation - local
        norms = np.linalg.norm(displacement, axis=1)
        maximum = float(norms.max()) if norms.size else 0.0
        if maximum <= _PAIR_LOCAL_DISPLACEMENT_TOL_A:
            continue
        if maximum > flexibility.max_local_displacement_A:
            if flexibility.mode == "bounded_exact":
                raise EndpointRepresentationError(message=(
                    f"body {body.body_id!r} still has a local displacement of {maximum:.6g} A "
                    "in the candidate frames; "
                    f"limit is {flexibility.max_local_displacement_A:.6g} A"
                ))
            scale = float(flexibility.max_local_displacement_A) / maximum
            displacement = displacement * scale
            clipped_bodies.append(body.body_id)

        displacement, notes = _project_protected_groups(
            displacement, local, body, flexibility.protected_atom_groups
        )
        collected_notes.extend(notes)
        delivered[body_id] = displacement
        modes.append(
            LocalModeSpec(
                mode_id=f"mode{len(modes):03d}",
                body_id=body.body_id,
                basis=displacement[None, :, :],
                kind="bounded_shape",
                bounds=tuple(flexibility.eta_bounds),
                provenance="pair-derived-exact" if flexibility.mode == "bounded_exact" else "pair-derived",
                interpolation="smoothstep" if flexibility.mode == "bounded_exact" else "linear",
            )
        )
    if pair_notes is not None and attachment_bodies:
        pair_notes.extend(attachment_bodies)
    if closure_seed is not None:
        closure_seed["root_poses"] = {
            body.body_id: [array.tolist() for array in endpoint_frames[body.body_id]]
            for body in bodies if body.is_root
        }
        closure_seed["joint_angles"] = joint_angles
    if clipped_bodies:
        warnings.append(
            "kinematics: local deformation of bodies "
            f"{', '.join(clipped_bodies)} was clipped to "
            f"{flexibility.max_local_displacement_A:.3f} A per atom; the endpoint "
            "is not exactly representable"
        )
    if collected_notes:
        warnings.append(
            "kinematics: rigid-motion components were projected out of the "
            "mode basis for protected atom groups "
            f"({len(collected_notes)} group(s))"
        )
        if protected_notes is not None:
            protected_notes.extend(collected_notes)
    return modes


def _project_protected_groups(
    displacement: np.ndarray,
    local: np.ndarray,
    body: BodySpec,
    groups: Sequence[Sequence[str]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Project the rigid-motion component out of each protected group's mode.

    A rigid displacement of a group is a translation plus a rotation about the
    group centroid. Removing that component leaves the internal (strain) part of
    the mode, which is the part that changes internal geometry; the group no
    longer receives an additional rigid motion from the mode. The removed
    magnitude is reported so the projection is auditable. A protected group is
    projected per owning body, so a group split across bodies is protected
    inside each body.
    """
    result = np.array(displacement, dtype=float, copy=True)
    notes: list[dict[str, Any]] = []
    if not groups or len(local) == 0:
        return result, notes
    atom_index = {atom_id: index for index, atom_id in enumerate(body.atom_ids)}
    for group in groups:
        indices = [atom_index[atom_id] for atom_id in group if atom_id in atom_index]
        if len(indices) < 2:
            if indices:
                result[indices[0]] = 0.0
            continue
        points = local[indices]
        centroid = points.mean(axis=0)
        centered = points - centroid
        columns = []
        basis_vectors = np.eye(3)
        for axis in basis_vectors:
            block = np.zeros((len(indices), 3), dtype=float)
            block[:, :] = axis
            columns.append(block.reshape(-1))
        for axis in basis_vectors:
            block = np.cross(axis, centered)
            columns.append(block.reshape(-1))
        design = np.column_stack(columns)
        values = result[indices].reshape(-1)
        coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        rigid = (design @ coefficients).reshape(len(indices), 3)
        result[indices] = result[indices] - rigid
        notes.append(
            {
                "body": body.body_id,
                "group_size": len(indices),
                "removed_rigid_norm": float(np.linalg.norm(rigid)),
                "remaining_norm": float(np.linalg.norm(result[indices])),
            }
        )
    return result, notes


def _free_modes(
    flexibility: FlexibilityPolicy,
    bodies: Sequence[BodySpec],
    *,
    warnings: list[str],
) -> list[LocalModeSpec]:
    free_basis = flexibility.free_basis
    if not free_basis:
        warnings.append(
            "kinematics: flexibility mode 'free' was requested without a "
            "free_basis; no mode was created"
        )
        return []
    atom_index: dict[str, tuple[BodySpec, int]] = {}
    for body in bodies:
        for index, atom_id in enumerate(body.atom_ids):
            atom_index[atom_id] = (body, index)
    for atom_id, value in free_basis.items():
        if atom_id not in atom_index:
            raise DecompositionError(
                f"free_basis references unknown atom id {atom_id!r}"
            )
        array = np.asarray(value, dtype=float)
        if array.ndim not in (1, 2) or array.shape[-1] != 3:
            raise DecompositionError(f"free_basis[{atom_id!r}] must be (3,) or (k, 3)")
        if not np.isfinite(array).all():
            raise DecompositionError(f"free_basis[{atom_id!r}] must be finite")

    modes: list[LocalModeSpec] = []
    for body in bodies:
        entries = [
            (atom_index[atom_id][1], np.asarray(free_basis[atom_id], dtype=float))
            for atom_id in body.atom_ids
            if atom_id in free_basis
        ]
        if not entries:
            continue
        width = max(1 if array.ndim == 1 else array.shape[0] for _, array in entries)
        basis = np.zeros((width, len(body.atom_ids), 3), dtype=float)
        for index, array in entries:
            if array.ndim == 1:
                basis[0, index, :] = array
            else:
                if array.shape[0] != width:
                    raise DecompositionError(
                        f"free_basis entries on body {body.body_id!r} disagree on "
                        "the number of mode coordinates"
                    )
                basis[:, index, :] = array
        modes.append(
            LocalModeSpec(
                mode_id=f"mode{len(modes):03d}",
                body_id=body.body_id,
                basis=basis,
                kind="free",
                bounds=flexibility.free_bounds,
                provenance="caller-declared free basis",
            )
        )
    return modes


def _joint_anchor_sites(
    joints: Sequence[JointSpec],
    bodies: Sequence[BodySpec],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the attachment atoms that define every joint frame.

    ``JointSpec.chemical_anchor`` records ``(parent_atom_id, child_atom_id)``
    for decomposition joints and for ``force_joints`` overrides alike, because
    both are created by the same joint builder. Only a hand-built joint without
    an anchor pair has none; such a joint is reported as skipped instead of
    being guessed at, and so is an anchor atom that is not owned by the body the
    joint names. One site is returned per (joint, side) in joint order, so the
    report is deterministic.
    """
    templated = {
        body.body_id: {atom_id: index for index, atom_id in enumerate(body.atom_ids)}
        for body in bodies
    }
    sites: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for joint in joints:
        anchor = joint.chemical_anchor
        if anchor is None or len(anchor) != 2:
            skipped.append(
                {
                    "joint": joint.joint_id,
                    "reason": "no chemical anchor pair; nothing to freeze",
                }
            )
            continue
        parent_atom, child_atom = anchor
        for role, atom_id, body_id in (
            ("parent", parent_atom, joint.parent_body_id),
            ("child", child_atom, joint.child_body_id),
        ):
            index = templated.get(body_id, {}).get(atom_id)
            if index is None:
                skipped.append(
                    {
                        "joint": joint.joint_id,
                        "role": role,
                        "atom": str(atom_id),
                        "reason": (
                            f"anchor atom is not owned by body {body_id!r}; the "
                            "attachment geometry cannot be projected"
                        ),
                    }
                )
                continue
            sites.append(
                {
                    "joint": joint.joint_id,
                    "role": role,
                    "atom": str(atom_id),
                    "body": body_id,
                    "index": index,
                }
            )
    return sites, skipped


def _freeze_joint_anchor_modes(
    joints: Sequence[JointSpec],
    bodies: Sequence[BodySpec],
    modes: Sequence[LocalModeSpec],
    *,
    freeze: bool,
    warnings: list[str],
) -> tuple[list[LocalModeSpec], dict[str, Any]]:
    """Couple the declared mode bases to the joint attachment geometry.

    The default model reconstructs a joint frame from the *deformed* attachment
    atoms (state-dependent attachment, ``docs/kinematics.md`` section 3). A
    caller can instead freeze every joint frame at the reference geometry, which
    is the explicit opt-out handled here: the frame is then composed from the
    reference pivot and axis, the child's anchor atom has to stay on the joint's
    rotation circle, and an internal displacement of an attachment atom is not
    representable. Freezing therefore projects that displacement out of the mode
    and reports the removed magnitude so the resulting endpoint residual is
    handled honestly by the fit.

    Every attachment atom (the parent-side pivot atom and the child-side anchor
    atom of each joint) owned by a body is projected out of that body's mode
    bases when freezing is requested. A lone atom has no internal geometry, so
    the projected subspace is its full three-dimensional displacement and the
    numerical approach is the one :func:`_project_protected_groups` uses for a
    one-atom group.

    The projection runs after the protected-group projection, so a protected
    group that contains an attachment atom cannot reintroduce the anchor
    displacement.

    Refusal rule (``freeze=True`` only): a mode whose whole content is
    attachment displacement has no usable coordinate once the anchor is frozen.
    Such a mode is structurally inconsistent rather than merely imprecise, so it
    raises :class:`DecompositionError`; there is deliberately no magnitude
    threshold for "acceptable" anchor motion. A mode that keeps content away
    from the anchors is accepted and its larger endpoint residual is reported by
    the fit.

    With ``freeze=False`` (the default) nothing is removed and no warning is
    raised: the model reconstructs the joint frame from the deformed attachment
    atoms, so it represents the anchor displacement instead of contradicting it.
    The magnitudes are still recorded in the provenance for auditability, with
    ``removed_norm_A`` zero and ``frozen`` false.
    """
    sites, skipped = _joint_anchor_sites(joints, bodies)
    sites_by_body: dict[str, list[dict[str, Any]]] = {}
    for site in sites:
        sites_by_body.setdefault(site["body"], []).append(site)

    projections: list[dict[str, Any]] = []
    projected: list[LocalModeSpec] = []
    for mode in modes:
        body_sites = sites_by_body.get(mode.body_id, ())
        if not body_sites:
            projected.append(mode)
            continue
        basis = np.array(mode.basis, dtype=float, copy=True)
        before = float(np.abs(basis).max()) if basis.size else 0.0
        entries: list[dict[str, Any]] = []
        for site in body_sites:
            index = site["index"]
            per_coordinate = np.linalg.norm(basis[:, index, :], axis=1)
            magnitude = float(per_coordinate.max()) if per_coordinate.size else 0.0
            entries.append(
                {
                    "mode": mode.mode_id,
                    "body": mode.body_id,
                    "joint": site["joint"],
                    "role": site["role"],
                    "atom": site["atom"],
                    "anchor_displacement_A": magnitude,
                    "displacement_per_coordinate_A": [
                        float(value) for value in per_coordinate
                    ],
                    "removed_norm_A": magnitude if freeze else 0.0,
                    "frozen": bool(freeze),
                }
            )
            projections.append(entries[-1])
            if freeze and magnitude > _JOINT_ANCHOR_DISPLACEMENT_TOL_A:
                warnings.append(
                    f"kinematics: mode {mode.mode_id!r} on body "
                    f"{mode.body_id!r} moves joint {site['joint']!r} "
                    f"{site['role']} anchor atom {site['atom']!r} by "
                    f"{magnitude:.3e} A; the displacement was projected out so "
                    "the frozen joint frame keeps its reference attachment "
                    "geometry"
                )
            if freeze:
                basis[:, index, :] = 0.0
        after = float(np.abs(basis).max()) if basis.size else 0.0
        if (
            freeze
            and before > _JOINT_ANCHOR_DISPLACEMENT_TOL_A
            and after <= _JOINT_ANCHOR_DISPLACEMENT_TOL_A
        ):
            worst = entries[
                int(np.argmax([e["anchor_displacement_A"] for e in entries]))
            ]
            raise DecompositionError(
                f"mode {mode.mode_id!r} on body {mode.body_id!r} consists only "
                f"of the displacement of joint {worst['joint']!r} "
                f"{worst['role']} anchor atom {worst['atom']!r} "
                f"({worst['anchor_displacement_A']:.6g} A); projecting the "
                "frozen attachment geometry leaves no usable mode content, so "
                "the joint frame cannot stay consistent with the deformed body. "
                "Declare a flexible coordinate that leaves the anchor atom "
                "fixed, or set FlexibilityPolicy.freeze_joint_anchors=False to "
                "keep the unprojected mode explicitly."
            )
        if freeze:
            projected.append(
                LocalModeSpec(
                    mode_id=mode.mode_id,
                    body_id=mode.body_id,
                    basis=basis,
                    kind=mode.kind,
                    bounds=mode.bounds,
                    provenance=mode.provenance,
                )
            )
        else:
            projected.append(mode)

    report = {
        "freeze": bool(freeze),
        "tolerance_A": _JOINT_ANCHOR_DISPLACEMENT_TOL_A,
        "sites": sites,
        "skipped": skipped,
        "projections": projections,
    }
    return projected, report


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
