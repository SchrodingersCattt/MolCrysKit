"""Adapters between kinematic paths and MolCrysKit structures or ASE frames.

Adapters are the only place where ASE objects appear: the kinematic core stays
free of ASE, calculators and workflow-specific imports. Every adapter preserves
stable atom ids, element order, source mapping and explicit image/branch
provenance, and invalidates coordinate-dependent caches instead of attaching
stale endpoint chemistry to an intermediate configuration.

Every exported frame carries the *cell of its own state*: positions are
evaluated on the state lattice (forward kinematics, including a bounded
cell-strain slot), so the frame cell, its ``pbc`` and the cell of every
molecule are taken from the same state (``current_lattice``) rather than from
the template. A model without a lattice (a molecule) keeps the template cell,
and a fixed-cell model reports its reference cell at every sample.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

from ..constants.config import (
    KEY_ATOM_ID,
    KEY_FORMAL_CHARGE,
    KEY_FORMAL_CHARGE_KNOWN,
    KEY_FRAC_X,
    KEY_FRAC_Y,
    KEY_FRAC_Z,
    KEY_IMAGE_SHIFT,
    KINEMATICS_FRAME_CHORD_CONTACT_EVALUATIONS as _FRAME_INFO_CHORD_CONTACT_EVALUATIONS,
    KINEMATICS_FRAME_CHORD_CONTACT_LOSS as _FRAME_INFO_CHORD_CONTACT_LOSS,
    KINEMATICS_FRAME_CHORD_CONTACT_STATUS as _FRAME_INFO_CHORD_CONTACT_STATUS,
    KINEMATICS_FRAME_CHORD_CV as _FRAME_INFO_CHORD_CV,
    KINEMATICS_FRAME_CONTACT_POLICY as _FRAME_INFO_CONTACT_POLICY,
    KINEMATICS_FRAME_CONTACT_POLICY_ORIGIN as _FRAME_INFO_CONTACT_POLICY_ORIGIN,
    KINEMATICS_FRAME_CONTACT_POLICY_SCOPE as _FRAME_INFO_CONTACT_POLICY_SCOPE,
)
from ..kinematics.errors import EndpointRepresentationError, KinematicError
from ..kinematics.forward import current_lattice
from ..kinematics.inverse import fit_state
from ._path_core import (
    copy_crystal_with_molecule_positions,
    materialize_atoms_frame,
)
from .kinematic_arc import ArcLengthSampling, ArcLengthSchedule
from .path_sampling import PathSampling, UniformIndexSampling, _resolve_export_progress, sample_path_frames

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase import Atoms

    from ..kinematics.coordinates import KinematicState
    from ..kinematics.inverse import FitResult
    from ..kinematics.model import KinematicModel
    from ..structures.crystal import MolecularCrystal
    from .kinematic_path import KinematicPath

#: Per-frame provenance recorded in ``Atoms.info`` and crystal ``metadata``.
_FRAME_INFO_INDEX = "kinematic_frame_index"
_FRAME_INFO_LAMBDA = "kinematic_lambda"
_FRAME_INFO_SOURCE = "kinematic_path_source"
_FRAME_INFO_BRANCH = "kinematic_branch_policy"
_FRAME_INFO_APPROXIMATE = "kinematic_approximate"
_FRAME_INFO_REACTIVE_TOPOLOGY = "kinematic_reaction_topology"

#: Coordinate-dependent arrays that must never reach an intermediate frame.
_STALE_FRAME_ARRAYS = (
    KEY_FRAC_X,
    KEY_FRAC_Y,
    KEY_FRAC_Z,
    KEY_IMAGE_SHIFT,
)
_REACTIVE_FRAME_ARRAYS = (
    "molecule_index", "mck_molecule_id", KEY_FORMAL_CHARGE, KEY_FORMAL_CHARGE_KNOWN,
    "stereochemistry", "cip_code", "stereo",
)

#: Largest tolerated deviation of an exported frame cell from the state
#: lattice the model reports for that frame. Angstrom, entrywise.
FRAME_CELL_TOLERANCE_A = 1e-10

#: Position tolerance of the exported-frame consistency check. Angstrom.
FRAME_POSITION_TOLERANCE_A = 1e-8


def _model_of(path: "KinematicPath") -> "KinematicModel":
    """Return the model of a path-like object, or raise a typed error."""
    model = getattr(path, "model", None)
    if model is None or getattr(model, "layout", None) is None:
        raise KinematicError("a path adapter expects an object with a model and layout")
    states = getattr(path, "states", None)
    if states is None:
        raise KinematicError("a path adapter expects an object with states")
    return model


def _resolve_template_atoms(
    model: "KinematicModel",
    template: "Atoms | None",
) -> "Atoms":
    """Return a private ASE template whose rows follow the model atom order."""
    from ase import Atoms

    from ..structures.crystal import MolecularCrystal

    if template is None:
        structure = model.structure
        if isinstance(structure, MolecularCrystal):
            resolved = structure.to_ase()
        elif isinstance(structure, Atoms):
            resolved = structure.copy()
            # A copied CrystalMolecule keeps a bond graph derived from the
            # reference coordinates; that payload is stale for every frame.
            resolved.calc = None
            if hasattr(resolved, "_graph"):
                resolved._graph = None
        else:
            raise KinematicError(
                "path_to_ase_images cannot derive a template from "
                f"{type(structure).__name__}; supply one explicitly"
            )
    else:
        if not isinstance(template, Atoms):
            raise KinematicError("the ASE template must be an ase.Atoms instance")
        resolved = template.copy()
        resolved.calc = None
        if hasattr(resolved, "_graph"):
            resolved._graph = None

    if len(resolved) != model.view.n_atoms:
        raise KinematicError(
            f"template has {len(resolved)} atoms; the model owns {model.view.n_atoms}"
        )
    return _aligned_to_model_order(model, resolved)


def _aligned_to_model_order(model: "KinematicModel", template: "Atoms") -> "Atoms":
    """Reorder a template onto the model atom order when it carries ids.

    ``MolecularCrystal.to_ase`` may restore a stored flat order that differs
    from the model's component order. Identity is stable, so the template is
    permuted by ``atom_id``; without ids the row order is trusted.
    """
    identifiers = template.arrays.get(KEY_ATOM_ID)
    if identifiers is None or len(identifiers) != len(template):
        return template
    template_ids = tuple(str(value) for value in identifiers)
    model_ids = tuple(model.view.atom_ids)
    if template_ids == model_ids:
        return template
    missing = [atom_id for atom_id in model_ids if atom_id not in set(template_ids)]
    if missing:
        raise KinematicError(
            f"template atom ids do not cover the model atom ids; missing {missing[:3]}"
        )
    order = np.asarray([template_ids.index(atom_id) for atom_id in model_ids], int)
    aligned = template[order]
    aligned.info = copy.deepcopy(template.info)
    return aligned


def _frame_cell(
    model: "KinematicModel",
    state: "KinematicState",
    *,
    template_cell: np.ndarray | None = None,
    template_pbc: Sequence[bool] = (False, False, False),
) -> tuple[np.ndarray | None, tuple[bool, bool, bool]]:
    """Cell and pbc of one materialised frame.

    The cell of a frame is the **state** lattice
    (:func:`~molcrys_kit.kinematics.forward.current_lattice`) together with the
    model's pbc, so a frame whose coordinates were evaluated on a strained cell
    also carries that cell and the exported structure stays internally
    consistent. A model without a lattice (a molecule) has no state lattice and
    falls back to the template cell and pbc - the non-periodic box of the input
    structure. The returned cell is always a fresh array; mutating it never
    touches the model.
    """
    lattice = current_lattice(model, state)
    if lattice is None:
        cell = (
            None
            if template_cell is None
            else np.array(
                np.asarray(template_cell, dtype=float), dtype=float, copy=True
            )
        )
        return cell, tuple(bool(value) for value in template_pbc)
    return lattice, tuple(bool(value) for value in model.pbc)


def _refresh_entity_embedding(
    entity: Any,
    coordinates: Mapping[str, np.ndarray],
    lattice: np.ndarray | None,
    *,
    strict: bool = False,
) -> tuple[Any, str]:
    """Rebuild a typed entity's coordinate snapshot without changing its graph."""
    from dataclasses import is_dataclass, replace
    from ..chemistry.models import (
        Embedding,
        MulticomponentEntity,
        PolymerChemicalEntity,
    )

    if isinstance(entity, MulticomponentEntity):
        parts = [
            (
                _refresh_entity_embedding(item, coordinates, lattice, strict=strict),
                count,
            )
            for item, count in entity.components
        ]
        return replace(
            entity, components=tuple((updated, count) for (updated, _), count in parts)
        ), "updated"
    if isinstance(entity, PolymerChemicalEntity):
        parts = [
            _refresh_entity_embedding(item, coordinates, lattice, strict=strict)
            for item in entity.repeat_units
        ]
        return replace(entity, repeat_units=tuple(item for item, _ in parts)), "updated"
    ids = tuple(str(atom.atom_id) for atom in getattr(entity, "atoms", ()))
    if not ids or any(atom_id not in coordinates for atom_id in ids):
        if strict:
            raise KinematicError(
                "typed chemistry atom ids do not match the exported frame"
            )
        return (
            replace(entity, embedding=None)
            if getattr(entity, "embedding", None) is not None
            else entity
        ), "cleared_missing_identity"
    old = getattr(entity, "embedding", None)
    if old is None:
        return entity, "absent"
    if not is_dataclass(entity):
        raise KinematicError(
            "cannot safely refresh a non-dataclass chemistry embedding"
        )
    cell = (
        None
        if lattice is None or np.linalg.matrix_rank(lattice) < 3
        else tuple(tuple(float(x) for x in row) for row in lattice)
    )
    embedding = Embedding(
        coordinates_A=tuple(
            (atom_id, tuple(float(x) for x in coordinates[atom_id])) for atom_id in ids
        ),
        coordinate_system="cartesian",
        cell_A=cell,
    )
    return replace(entity, embedding=embedding), "updated"


def _refresh_atom_entity(
    atoms: Any, lattice: np.ndarray | None, fallback_ids: Sequence[str] | None = None
) -> None:
    identifiers = atoms.arrays.get(KEY_ATOM_ID)
    if identifiers is None and fallback_ids is not None:
        identifiers = np.asarray(tuple(fallback_ids), dtype=str)
        atoms.set_array(KEY_ATOM_ID, identifiers)
    entity = getattr(atoms, "chemical_entity", None)
    if entity is None:
        return
    if identifiers is None or len(set(map(str, identifiers))) != len(atoms):
        raise KinematicError(
            "typed chemistry requires unique atom ids for frame export"
        )
    coordinates = {
        str(atom_id): np.asarray(position, dtype=float)
        for atom_id, position in zip(identifiers, atoms.positions)
    }
    if {str(atom.atom_id) for atom in getattr(entity, "atoms", ())} != set(coordinates):
        raise KinematicError(
            "typed molecule chemistry does not cover exactly its exported atoms"
        )
    atoms.chemical_entity, status = _refresh_entity_embedding(
        entity, coordinates, lattice, strict=True
    )
    atoms.info["kinematic_chemical_embedding"] = status
    atoms.info["kinematic_stereochemistry_verified"] = False


def _chord_contact_frame_info(schedule: "ArcLengthSchedule") -> dict[str, Any]:
    """Schedule diagnostics exposed on exported trajectory frames."""
    info = {
        _FRAME_INFO_CHORD_CONTACT_STATUS: schedule.chord_contact_status(),
        _FRAME_INFO_CHORD_CONTACT_EVALUATIONS: int(schedule.chord_contact_evaluations),
        _FRAME_INFO_CHORD_CV: float(schedule.chord_cv),
    }
    if schedule.chord_contact_loss_A2 is not None:
        info[_FRAME_INFO_CHORD_CONTACT_LOSS] = float(schedule.chord_contact_loss_A2)
    return info


def _enforce_chord_contact_strict(schedule: "ArcLengthSchedule", *, strict: bool) -> None:
    if not strict:
        return
    status = schedule.chord_contact_status()
    if status in {"incomplete", "violated"}:
        raise KinematicError(f"export chord contacts are {status}")


def _match_stored_progress(
    lambdas: np.ndarray, lam: float, *, atol: float = 1e-12,
) -> tuple[int | None, float]:
    """Map a schedule progress value onto a stored waypoint index when close enough.

    Exact ``float`` identity is too brittle for progress grids (for example a
    stored ``0.1 + 0.2`` versus a grid value of ``0.3``), so matching uses an
    absolute tolerance instead of a float-keyed dictionary.
    """
    matches = np.flatnonzero(np.isclose(lambdas, float(lam), rtol=0.0, atol=atol))
    if matches.size == 0:
        return None, float(lam)
    return int(matches[0]), float(lam)


def _export_records(
    path: "KinematicPath",
    nodes: str,
    sampling: PathSampling | ArcLengthSchedule | None,
    require_waypoints: bool,
    *,
    strict: bool = False,
) -> tuple[
    list[tuple[int | None, Any, float, dict[str, Any] | None]],
    "ArcLengthSchedule | None",
]:
    """Resolve export states, retaining their original indices when available.

    ``output`` keeps requested samples, waypoints, and resampled knots.
    Waypoints are additional output nodes: they are not folded into
    ``n_images``. Internal correction nodes stay on the path for sampled
    validation and are omitted here. ``stored`` exports every node. A path
    without role labels exports every state for either choice. When arc
    sampling is supplied, the resolved schedule is returned alongside the
    records so adapters can publish chord-contact diagnostics.
    """
    if nodes not in {"output", "stored"}:
        raise KinematicError("export nodes must be 'output' or 'stored'")
    states = tuple(path.states)
    lambdas = np.asarray(getattr(path, "lambdas", None), dtype=float)
    if lambdas.shape != (len(states),):
        raise KinematicError(
            "the path lambda array must match the stored number of states"
        )
    roles = getattr(path, "node_roles", None)
    eligible = [
        index for index in range(len(states))
        if nodes == "stored" or roles is None or roles[index] != "internal"
    ]
    if not eligible:
        raise KinematicError("the path has no samples in the requested export")
    if sampling is None:
        return [
            (index, states[index], float(lambdas[index]), None) for index in eligible
        ], None

    index_sampling = isinstance(sampling, UniformIndexSampling)
    schedule = None
    if index_sampling:
        selected = sample_path_frames(eligible, sampling=sampling)
        samples = [(index, float(lambdas[index])) for index in selected]
        strategy, settings = "uniform-index", {}
    else:
        if nodes == "stored":
            name = (
                "arc"
                if isinstance(sampling, (ArcLengthSampling, ArcLengthSchedule))
                else "progress"
            )
            raise KinematicError(
                f"{name} sampling and stored-node export are mutually exclusive"
            )
        grid, strategy, settings, schedule = _resolve_export_progress(
            path, lambdas, sampling
        )
        if schedule is not None:
            _enforce_chord_contact_strict(schedule, strict=strict)
        samples = [_match_stored_progress(lambdas, float(lam)) for lam in grid]

    if require_waypoints and roles is not None:
        retained = {index for index, _ in samples}
        if any(
            role == "waypoint" and index not in retained
            for index, role in enumerate(roles)
        ):
            raise KinematicError("the export schedule omits required waypoints")

    provenance = getattr(path, "provenance", {}) or {}
    requested = provenance.get(
        "requested_progress_count",
        provenance.get("requested_frame_count", provenance.get("n_images", len(states))),
    )
    summary = {
        "strategy": strategy,
        "requested_frame_count": int(requested),
        "stored_frame_count": len(states),
        "eligible_frame_count": len(eligible),
        "export_frame_count": len(samples),
        "nodes": nodes,
        "require_waypoints": require_waypoints,
        **settings,
    }
    records = [
        (
            index,
            states[index] if index_sampling else path.evaluate(lam),
            lam,
            {**summary, "export_index": ordinal, "source_index": index, "progress": lam},
        )
        for ordinal, (index, lam) in enumerate(samples)
    ]
    return records, schedule


def _frame_info(
    path: "KinematicPath", source_index: int | None, lam: float,
    sampling_info: dict[str, Any] | None, *, include_contact_policy: bool = True,
) -> dict[str, Any]:
    """Provenance recorded on every materialised frame."""
    from ..kinematics.model import _path_is_approximate

    approximate = _path_is_approximate(path.model, getattr(path, "approximate", False))
    frame_index = source_index
    if sampling_info is not None and sampling_info["strategy"] != "uniform-index":
        frame_index = sampling_info["export_index"]
    info = {
        _FRAME_INFO_INDEX: frame_index,
        _FRAME_INFO_LAMBDA: float(lam),
        _FRAME_INFO_SOURCE: str(getattr(path, "source", "unknown")),
        _FRAME_INFO_BRANCH: str(getattr(path, "branch_policy", "unknown")),
        _FRAME_INFO_APPROXIMATE: approximate,
    }
    scope = (getattr(path, "provenance", {}) or {}).get("endpoint_scope")
    if scope:
        info["kinematic_endpoint_scope"] = str(scope)
    contact_policy = getattr(path, "contact_policy", None)
    if include_contact_policy and contact_policy is not None:
        from ..kinematics.contact_policy import ContactPolicy

        if not isinstance(contact_policy, ContactPolicy):
            raise KinematicError("path contact_policy must be a ContactPolicy")
        contact_policy.bind(path.model)
        info[_FRAME_INFO_CONTACT_POLICY] = contact_policy.to_dict()
        info[_FRAME_INFO_CONTACT_POLICY_ORIGIN] = "path"
    topology = getattr(path.model, "reactive_topology", None)
    if include_contact_policy and topology is not None:
        info[_FRAME_INFO_REACTIVE_TOPOLOGY] = topology.to_dict()
    model_provenance = getattr(path.model, "provenance", {}) or {}
    for field in (
        "stereochemistry_verified",
        "reference_atom_cip_checks",
        "reference_bond_cip_checks",
    ):
        if field in model_provenance:
            info[f"kinematic_{field}"] = copy.deepcopy(model_provenance[field])
    if "ring_unsaturation_bonds" in model_provenance:
        for field in (
            "ring_unsaturated_torsion_policy",
            "ring_unsaturated_torsion_max_deviation_rad",
            "ring_unsaturation_bonds",
            "ring_unsaturation_reference_assessment",
            "ring_periodic_reference_contract",
        ):
            info[f"kinematic_{field}"] = copy.deepcopy(model_provenance[field])
        # Frame materialisation is not validation, and a reference-torsion
        # guard is not a complete electronic-chemistry assessment.
        info["kinematic_ring_unsaturation_verified"] = False
    schedule = getattr(path, "schedule", None)
    problem = getattr(path, "problem", None)
    selected = getattr(path, "task_index", None)
    if schedule is not None and problem is not None and selected is not None:
        from ..kinematics._feasibility import merge_model_constraints

        tasks = []
        for task_index, task in enumerate(problem.tasks):
            if task.mode != "hard":
                continue
            target = schedule.value(lam) if task_index == selected else task.target
            tasks.append(
                {
                    "name": task.name or type(task.observable).__name__,
                    "observable_type": type(task.observable).__name__,
                    "target": np.asarray(target, dtype=float).reshape(-1).tolist(),
                    "tolerance": np.asarray(task.tolerance, dtype=float)
                    .reshape(-1)
                    .tolist(),
                    "units": list(getattr(task.observable, "units", ())),
                    "scheduled": task_index == selected,
                }
            )
        info["kinematic_hard_tasks"] = tasks
        info["kinematic_constraint_summary"] = [
            {
                "name": getattr(item, "name", type(item).__name__),
                "type": type(item).__name__,
            }
            for item in merge_model_constraints(
                path.model, getattr(path, "constraints", ()), problem.constraints
            )
        ]
        info["kinematic_certificate"] = "sampled"
        info["kinematic_revalidation_requires_model"] = True
    roles = getattr(path, "node_roles", None)
    if roles is not None and source_index is not None:
        info["kinematic_node_role"] = str(roles[source_index])
    if sampling_info is not None:
        info["path_sampling"] = copy.deepcopy(sampling_info)
    provenance = getattr(path, "provenance", {}) or {}
    certificate = provenance.get("certificate")
    if certificate is not None:
        info["kinematic_clearance_certificate"] = str(certificate)
    if "continuous_certificate" in provenance:
        info["kinematic_continuous_certificate"] = bool(
            provenance["continuous_certificate"]
        )
    if approximate:
        info["kinematic_endpoint_residuals"] = dict(
            getattr(path, "endpoint_residuals", {}) or {}
        )
        info["kinematic_actual_endpoints"] = {
            key: np.asarray(value, dtype=float).tolist()
            for key, value in (getattr(path, "actual_endpoints", {}) or {}).items()
        }
    return info


def path_to_ase_images(
    path: "KinematicPath",
    *,
    template: "Atoms | None" = None,
    nodes: str = "output",
    sampling: PathSampling | ArcLengthSchedule | None = None,
    require_waypoints: bool = False,
    contact_policy_storage: Literal["frame", "trajectory"] | None = None,
    strict: bool = False,
) -> list["Atoms"]:
    """Materialise stored or sampled path states as ASE frames.

    Pass ``require_waypoints=True`` to reject any schedule omitting a stored
    waypoint. Explicit sampling records source and export indices separately.

    The template defaults to the model's reference structure (via
    ``MolecularCrystal.to_ase`` or the molecule itself) and is reordered onto
    the model atom order by stable ``atom_id`` when it carries ids. Every
    frame carries the model's stable atom IDs even when the input was an ASE
    structure without a typed chemical entity.
    sample is rebuilt through the shared frame materialisation helper, so
    coordinate-dependent arrays (``frac_*``, ``image_shift``), cached
    calculator results and coordinate-derived bond records are dropped instead
    of being attached to an intermediate configuration.

    Each frame carries the **cell and pbc of its own state**
    (:func:`~molcrys_kit.kinematics.forward.current_lattice`), not the template
    cell: a frame evaluated on a strained cell must not be exported with the
    reference cell. For a model without a lattice (a molecule) the template
    cell and pbc are preserved, and a fixed-cell model reports exactly the
    reference cell at every sample. Each frame records
    ``kinematic_frame_index``, ``kinematic_lambda``, ``kinematic_path_source``,
    ``kinematic_branch_policy`` and ``kinematic_approximate`` in ``info``.
    Approximate paths also carry ``kinematic_endpoint_residuals`` and
    ``kinematic_actual_endpoints`` as serialization-friendly metadata.
    A path-declared policy is stored under ``kinematic_contact_policy``. By
    default, stored-node exports retain it on each frame. Arc-sampled exports
    store it only on the final frame, which is also ASE's default read index.
    Explicitly select ``"frame"`` for independently usable frames or
    ``"trajectory"`` for one policy payload. Trajectory frames carry
    ``kinematic_contact_policy_scope="trajectory"``. The payload records input
    rules; reconstructing a path still requires explicit policy application.
    Arc sampling also writes chord-contact diagnostics on every frame:
    ``kinematic_chord_contact_status`` is one of ``not_checked``,
    ``incomplete``, ``violated`` or ``clear``, with the matching evaluation
    count, chord CV and residual loss when available. ``strict=True`` keeps
    refinement best-effort until export, then refuses ``incomplete`` or
    ``violated`` schedules.
    """
    model = _model_of(path)
    resolved = _resolve_template_atoms(model, template)
    topology = getattr(model, "reactive_topology", None)
    policy_keys = (
        _FRAME_INFO_CONTACT_POLICY,
        _FRAME_INFO_CONTACT_POLICY_ORIGIN,
        _FRAME_INFO_CONTACT_POLICY_SCOPE,
        _FRAME_INFO_REACTIVE_TOPOLOGY,
    )
    drop_arrays = _STALE_FRAME_ARRAYS
    if topology is not None:
        from ..structures._chemistry_metadata import CHEMISTRY_INFO_KEY

        policy_keys = (*policy_keys, CHEMISTRY_INFO_KEY)
        drop_arrays = (*drop_arrays, *_REACTIVE_FRAME_ARRAYS)
    if any(key in resolved.info for key in policy_keys):
        resolved = resolved.copy()
        for key in policy_keys:
            resolved.info.pop(key, None)
    if contact_policy_storage is None:
        contact_policy_storage = (
            "trajectory" if isinstance(sampling, (ArcLengthSampling, ArcLengthSchedule)) else "frame"
        )
    if contact_policy_storage not in ("frame", "trajectory"):
        raise KinematicError("contact_policy_storage must be 'frame' or 'trajectory'")
    trajectory_policy = (contact_policy_storage == "trajectory"
                         and getattr(path, "contact_policy", None) is not None)
    records, schedule = _export_records(
        path, nodes, sampling, require_waypoints, strict=strict,
    )
    chord_info = _chord_contact_frame_info(schedule) if schedule is not None else None
    images: list[Atoms] = []
    fragments = np.empty(len(model.atom_ids), dtype=int) if topology is not None else None
    if fragments is not None:
        for component in model.view.components:
            fragments[list(component.global_indices)] = component.index
    for ordinal, (index, state, lam, sampling_info) in enumerate(records):
        positions = np.asarray(model.forward(state), dtype=float)
        info = _frame_info(
            path, index, lam, sampling_info,
            include_contact_policy=not trajectory_policy or ordinal == len(records) - 1,
        )
        if trajectory_policy:
            info[_FRAME_INFO_CONTACT_POLICY_SCOPE] = "trajectory"
        if chord_info is not None:
            info.update(chord_info)
        frame = materialize_atoms_frame(
            resolved,
            positions,
            info_updates=info,
            drop_arrays=drop_arrays,
        )
        if sampling_info is not None and "kinematic_node_role" not in info:
            frame.info.pop("kinematic_node_role", None)
        cell, pbc = _frame_cell(
            model, state, template_cell=resolved.cell, template_pbc=resolved.pbc
        )
        if cell is not None:
            frame.cell = cell
        frame.pbc = pbc
        if fragments is not None:
            frame.set_array("kinematic_fragment_index", fragments.copy())
            if getattr(frame, "chemical_entity", None) is not None:
                frame.chemical_entity = None
        _refresh_atom_entity(frame, cell, model.atom_ids)
        images.append(frame)
    return images


def _molecule_index_map(
    template: "MolecularCrystal",
    model: "KinematicModel",
) -> list[np.ndarray]:
    """Return the model index of every atom of every template molecule."""
    if len(template.molecules) != len(model.view.components):
        raise KinematicError(
            f"crystal template has {len(template.molecules)} molecules; the model "
            f"has {len(model.view.components)} components"
        )
    index_of = dict(model.view.index_of)
    mapping: list[np.ndarray] = []
    seen: list[str] = []
    for molecule_index, molecule in enumerate(template.molecules):
        identifiers = molecule.arrays.get(KEY_ATOM_ID)
        if identifiers is None or len(identifiers) != len(molecule):
            raise KinematicError(
                f"crystal template molecule {molecule_index} carries no atom ids; "
                "identity cannot be verified"
            )
        order: list[int] = []
        order_ids: list[str] = []
        for atom_id in (str(value) for value in identifiers):
            if atom_id not in index_of:
                raise KinematicError(
                    f"crystal template atom id {atom_id!r} is not owned by the model"
                )
            order.append(index_of[atom_id])
            order_ids.append(atom_id)
            seen.append(atom_id)
        mapping.append(np.asarray(order, dtype=int))
        component = model.view.components[molecule_index]
        if set(order_ids) != set(component.atom_ids):
            raise KinematicError(
                f"crystal template molecule {molecule_index} does not match the "
                "model component ownership; the molecule partition would change"
            )
    if len(set(seen)) != len(seen) or set(seen) != set(model.view.atom_ids):
        raise KinematicError(
            "crystal template atom ids are not a partition of the model atom ids"
        )
    return mapping


def _verify_crystal_frame(
    frame: "MolecularCrystal",
    template: "MolecularCrystal",
    model: "KinematicModel",
    state: "KinematicState",
    positions: np.ndarray,
    mapping: Sequence[np.ndarray],
) -> None:
    """Check one rebuilt frame against what the model reports for its state.

    Verified: the molecule partition, stable atom ids, the forward-kinematics
    positions in model atom order, the model pbc, and ``frame.lattice`` (and
    the cell of every molecule) equal to the **state** lattice
    (:func:`~molcrys_kit.kinematics.forward.current_lattice`, entrywise within
    :data:`FRAME_CELL_TOLERANCE_A`). The template cell is therefore never
    accepted as the cell of a strained frame, and a tampered or stale cell is
    refused instead of being exported.
    """
    if len(frame.molecules) != len(model.view.components):
        raise KinematicError(
            f"rebuilt crystal frame has {len(frame.molecules)} molecules; the "
            f"model owns {len(model.view.components)} components"
        )
    expected_lattice = current_lattice(model, state)
    cell = np.asarray(frame.lattice, dtype=float)
    if expected_lattice is not None:
        deviation = (
            float(np.abs(cell - expected_lattice).max())
            if cell.shape == (3, 3)
            else float("inf")
        )
        if deviation > FRAME_CELL_TOLERANCE_A:
            raise KinematicError(
                "rebuilt crystal frame cell does not match the state lattice: max "
                f"entry deviation {deviation:.3e} A (tolerance "
                f"{FRAME_CELL_TOLERANCE_A:.1e} A)"
            )
    expected_pbc = tuple(bool(value) for value in model.pbc)
    if tuple(bool(value) for value in frame.pbc) != expected_pbc:
        raise KinematicError(
            "rebuilt crystal frame changed the pbc: "
            f"{tuple(bool(value) for value in frame.pbc)} != {expected_pbc}"
        )
    for molecule_index, indices in enumerate(mapping):
        molecule = frame.molecules[molecule_index]
        source = template.molecules[molecule_index]
        identifiers = np.asarray(molecule.arrays[KEY_ATOM_ID])
        if not np.array_equal(identifiers, np.asarray(source.arrays[KEY_ATOM_ID])):
            raise KinematicError(
                f"rebuilt crystal frame molecule {molecule_index} changed its atom ids"
            )
        component = model.view.components[molecule_index]
        if {str(value) for value in identifiers} != set(component.atom_ids):
            raise KinematicError(
                f"rebuilt crystal frame molecule {molecule_index} no longer holds the "
                "atom ids of its model component"
            )
        if not np.allclose(
            molecule.get_positions(),
            positions[indices],
            atol=FRAME_POSITION_TOLERANCE_A,
        ):
            raise KinematicError(
                f"rebuilt crystal frame molecule {molecule_index} does not reproduce "
                "the forward-kinematics positions"
            )
        if expected_lattice is not None:
            molecule_cell = np.asarray(molecule.cell, dtype=float)
            molecule_deviation = (
                float(np.abs(molecule_cell - expected_lattice).max())
                if molecule_cell.shape == (3, 3)
                else float("inf")
            )
            if molecule_deviation > FRAME_CELL_TOLERANCE_A:
                raise KinematicError(
                    f"rebuilt crystal frame molecule {molecule_index} carries a "
                    "different cell than its frame: max entry deviation "
                    f"{molecule_deviation:.3e} A"
                )


def _invalidate_molecule_payloads(frame: "MolecularCrystal") -> None:
    """Clear payloads that describe another geometry or another cell.

    The molecule partition and atom ids stay; bond records, cached graphs, CIF
    fractional arrays and per-atom lattice-image shifts are all derived from a
    geometry *and* a cell, so an intermediate frame rebuilds them from its own
    positions and its own cell instead of carrying endpoint distances and
    template-cell images into the path.
    """
    for molecule in frame.molecules:
        molecule.info.pop("bond_records", None)
        if getattr(molecule, "_graph", None) is not None:
            molecule._graph = None
        for key in _STALE_FRAME_ARRAYS:
            if key in molecule.arrays:
                del molecule.arrays[key]
        _refresh_atom_entity(molecule, np.asarray(frame.lattice, dtype=float))
    for key in _STALE_FRAME_ARRAYS:
        frame.extra_arrays.pop(key, None)
    chemistry = frame.chemistry
    if chemistry is not None:
        from dataclasses import replace

        coordinates = {
            str(atom_id): np.asarray(position, dtype=float)
            for molecule in frame.molecules
            for atom_id, position in zip(
                molecule.arrays[KEY_ATOM_ID], molecule.positions
            )
        }
        lattice = np.asarray(frame.lattice, dtype=float)
        components = tuple(
            _refresh_entity_embedding(item, coordinates, lattice, strict=True)[0]
            for item in chemistry.components
        )
        alternatives = tuple(
            tuple(
                _refresh_entity_embedding(item, coordinates, lattice)[0]
                for item in group
            )
            for group in chemistry.alternatives
        )
        frame._set_chemistry(
            replace(chemistry, components=components, alternatives=alternatives)
        )
    frame.metadata["kinematic_stereochemistry_verified"] = False


def crystal_frames_from_path(
    path: "KinematicPath",
    *,
    template: "MolecularCrystal | None" = None,
    nodes: str = "output",
    sampling: PathSampling | ArcLengthSchedule | None = None,
    require_waypoints: bool = False,
    strict: bool = False,
) -> list["MolecularCrystal"]:
    """Materialise stored or sampled states as crystal frames.

    Sampling and waypoint requirements have the same semantics as ASE export.

    A ``MolecularCrystal`` template is required (default:
    ``path.model.structure``). Flat forward-kinematics positions are split per
    molecule by stable ``atom_id`` and rebuilt through the shared crystal copy
    helper, so molecule partition, atom ids, pbc and metadata are preserved
    while stale fractional arrays and cached results are invalidated.
    Per-molecule bond records, cached bond graphs and per-atom lattice-image
    shifts are cleared as well: they were built at the reference geometry and
    cell and would describe the endpoints, not the intermediate frame.

    Each frame is then given the **cell of its own state**
    (:func:`~molcrys_kit.kinematics.forward.current_lattice`): ``frame.lattice``
    and the cell of every molecule are set from the state lattice, so a frame
    evaluated on a strained cell is exported with that cell and never with the
    template cell. A model without a lattice keeps the template cell. Each
    frame is verified against the state expectation - atom ids, molecule
    partition, positions, pbc and cell - before it is returned, and records its
    provenance in ``metadata``. Arc sampling records the same chord-contact
    diagnostics as :func:`path_to_ase_images`, and ``strict=True`` refuses an
    ``incomplete`` or ``violated`` schedule.

    Export conserved skeleton paths as ASE images so the evolving path can
    carry a fragment index together with its two declared endpoint graphs.
    """
    from ..structures.crystal import MolecularCrystal

    model = _model_of(path)
    if getattr(model, "reactive_topology", None) is not None:
        raise KinematicError("conserved skeleton paths require ASE frames from path_to_ase_images")
    if template is None:
        template = model.structure
    if not isinstance(template, MolecularCrystal):
        raise KinematicError(
            "crystal_frames_from_path requires a MolecularCrystal template, got "
            f"{type(template).__name__}"
        )
    mapping = _molecule_index_map(template, model)
    frames: list[MolecularCrystal] = []
    records, schedule = _export_records(
        path, nodes, sampling, require_waypoints, strict=strict,
    )
    chord_info = _chord_contact_frame_info(schedule) if schedule is not None else None
    for index, state, lam, sampling_info in records:
        positions = np.asarray(model.forward(state), dtype=float)
        positions_by_molecule = {
            molecule_index: positions[indices]
            for molecule_index, indices in enumerate(mapping)
        }
        frame = copy_crystal_with_molecule_positions(template, positions_by_molecule)
        cell, pbc = _frame_cell(
            model, state, template_cell=template.lattice, template_pbc=template.pbc
        )
        if cell is not None:
            frame.lattice = cell
            frame.pbc = pbc
            for molecule in frame.molecules:
                molecule.set_cell(np.array(cell, dtype=float, copy=True))
                molecule.set_pbc(pbc)
        _invalidate_molecule_payloads(frame)
        frame.metadata.pop(_FRAME_INFO_CONTACT_POLICY, None)
        frame.metadata.pop(_FRAME_INFO_CONTACT_POLICY_ORIGIN, None)
        frame.metadata.pop(_FRAME_INFO_CONTACT_POLICY_SCOPE, None)
        frame.metadata.pop(_FRAME_INFO_REACTIVE_TOPOLOGY, None)
        info = _frame_info(path, index, lam, sampling_info)
        if chord_info is not None:
            info.update(chord_info)
        if sampling_info is not None and "kinematic_node_role" not in info:
            frame.metadata.pop("kinematic_node_role", None)
        frame.metadata.update(info)
        _verify_crystal_frame(frame, template, model, state, positions, mapping)
        frames.append(frame)
    return frames


def states_from_crystal_frames(
    model: "KinematicModel",
    frames: Sequence[Any],
    *,
    mapping: Mapping[str, str] | None = None,
    strict: bool = False,
    tolerance: float | None = None,
) -> list["FitResult"]:
    """Fit a trajectory of structures into an existing kinematic model.

    This is the supported way to *describe* an existing structural trajectory
    in chemically meaningful coordinates: the same model, the same ownership
    and the same charts are used for every frame, and each frame reports its
    own fit residual. ``strict=True`` raises
    :class:`~molcrys_kit.kinematics.errors.EndpointRepresentationError` on the
    first frame the model refuses; it never downgrades a refused frame
    silently.
    """
    if getattr(model, "layout", None) is None:
        raise KinematicError("states_from_crystal_frames requires a kinematic model")
    results: list[FitResult] = []
    for frame in frames:
        result = fit_state(
            model,
            frame,
            mapping=mapping,
            strict=bool(strict),
            tolerance=tolerance,
        )
        if strict and not result.accepted:
            raise EndpointRepresentationError(result)
        results.append(result)
    return results


def positions_for_state(model: "KinematicModel", state: Any) -> np.ndarray:
    """Return the flat Cartesian positions of one state in model atom order."""
    positions = np.asarray(model.forward(state), dtype=float)
    if positions.shape != (model.view.n_atoms, 3):
        raise KinematicError(
            f"forward kinematics returned shape {positions.shape}, expected "
            f"{(model.view.n_atoms, 3)}"
        )
    return positions


__all__ = [
    "crystal_frames_from_path",
    "path_to_ase_images",
    "positions_for_state",
    "states_from_crystal_frames",
]
