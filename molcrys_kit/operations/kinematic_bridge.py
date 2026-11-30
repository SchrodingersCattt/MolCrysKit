"""Adapters between kinematic paths and MolCrysKit structures or ASE frames.

Adapters are the only place where ASE objects appear: the kinematic core stays
free of ASE, calculators and workflow-specific imports. Every adapter preserves
stable atom ids, element order, cell/pbc, source mapping and explicit
image/branch provenance, and invalidates coordinate-dependent caches instead of
attaching stale endpoint chemistry to an intermediate configuration.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..constants.config import (
    KEY_ATOM_ID,
    KEY_FRAC_X,
    KEY_FRAC_Y,
    KEY_FRAC_Z,
    KEY_IMAGE_SHIFT,
)
from ..kinematics.errors import EndpointRepresentationError, KinematicError
from ..kinematics.inverse import fit_state
from ._path_core import (
    copy_crystal_with_molecule_positions,
    materialize_atoms_frame,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase import Atoms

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

#: Coordinate-dependent arrays that must never reach an intermediate frame.
_STALE_FRAME_ARRAYS = (
    KEY_FRAC_X,
    KEY_FRAC_Y,
    KEY_FRAC_Z,
    KEY_IMAGE_SHIFT,
)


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


def _frame_info(path: "KinematicPath", index: int, lam: float) -> dict[str, Any]:
    """Provenance recorded on every materialised frame."""
    return {
        _FRAME_INFO_INDEX: int(index),
        _FRAME_INFO_LAMBDA: float(lam),
        _FRAME_INFO_SOURCE: str(getattr(path, "source", "unknown")),
        _FRAME_INFO_BRANCH: str(getattr(path, "branch_policy", "unknown")),
        _FRAME_INFO_APPROXIMATE: bool(getattr(path, "approximate", False)),
    }


def path_to_ase_images(
    path: "KinematicPath",
    *,
    template: "Atoms | None" = None,
) -> list["Atoms"]:
    """Materialise path samples as ASE frames.

    The template defaults to the model's reference structure (via
    ``MolecularCrystal.to_ase`` or the molecule itself) and is reordered onto
    the model atom order by stable ``atom_id`` when it carries ids. Every
    sample is rebuilt through the shared frame materialisation helper, so
    coordinate-dependent arrays (``frac_*``, ``image_shift``), cached
    calculator results and coordinate-derived bond records are dropped instead
    of being attached to an intermediate configuration. Each frame records
    ``kinematic_frame_index``, ``kinematic_lambda``, ``kinematic_path_source``,
    ``kinematic_branch_policy`` and ``kinematic_approximate`` in ``info``.
    """
    model = _model_of(path)
    resolved = _resolve_template_atoms(model, template)
    lambdas = np.asarray(getattr(path, "lambdas", None), dtype=float)
    states = tuple(path.states)
    if lambdas.shape != (len(states),):
        raise KinematicError(
            "the path lambda array must match the stored number of states"
        )
    images: list[Atoms] = []
    for index, (state, lam) in enumerate(zip(states, lambdas)):
        positions = np.asarray(model.forward(state), dtype=float)
        images.append(
            materialize_atoms_frame(
                resolved,
                positions,
                info_updates=_frame_info(path, index, float(lam)),
                drop_arrays=_STALE_FRAME_ARRAYS,
            )
        )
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
    positions: np.ndarray,
    mapping: Sequence[np.ndarray],
) -> None:
    """Check that one rebuilt frame kept identity, cell, pbc and geometry."""
    if len(frame.molecules) != len(template.molecules):
        raise KinematicError("rebuilt crystal frame lost a molecule")
    if not np.array_equal(
        np.asarray(frame.lattice, dtype=float),
        np.asarray(template.lattice, dtype=float),
    ):
        raise KinematicError("rebuilt crystal frame changed the cell")
    if tuple(bool(value) for value in frame.pbc) != tuple(
        bool(value) for value in template.pbc
    ):
        raise KinematicError("rebuilt crystal frame changed the pbc")
    for molecule_index, indices in enumerate(mapping):
        molecule = frame.molecules[molecule_index]
        source = template.molecules[molecule_index]
        if not np.array_equal(
            np.asarray(molecule.arrays[KEY_ATOM_ID]),
            np.asarray(source.arrays[KEY_ATOM_ID]),
        ):
            raise KinematicError(
                f"rebuilt crystal frame molecule {molecule_index} changed its atom ids"
            )
        if not np.allclose(molecule.get_positions(), positions[indices], atol=1e-8):
            raise KinematicError(
                f"rebuilt crystal frame molecule {molecule_index} does not reproduce "
                "the forward-kinematics positions"
            )


def _invalidate_molecule_payloads(frame: "MolecularCrystal") -> None:
    """Clear per-molecule bond payloads built at the reference geometry.

    The molecule partition and atom ids stay; bond records and cached graphs
    are coordinate-derived, so an intermediate frame rebuilds them from its own
    positions instead of carrying endpoint distances into the path.
    """
    for molecule in frame.molecules:
        molecule.info.pop("bond_records", None)
        if getattr(molecule, "_graph", None) is not None:
            molecule._graph = None


def crystal_frames_from_path(
    path: "KinematicPath",
    *,
    template: "MolecularCrystal | None" = None,
) -> list["MolecularCrystal"]:
    """Materialise path samples as ``MolecularCrystal`` frames.

    A ``MolecularCrystal`` template is required (default:
    ``path.model.structure``). Flat forward-kinematics positions are split per
    molecule by stable ``atom_id`` and rebuilt through the shared crystal copy
    helper, so molecule partition, atom ids, cell, pbc and metadata are
    preserved while stale fractional arrays and cached results are invalidated.
    Per-molecule bond records and cached bond graphs are cleared as well: they
    were built at the reference geometry and would describe the endpoints, not
    the intermediate frame. Each frame is verified against the template and the
    model before it is returned and records its provenance in ``metadata``.
    """
    from ..structures.crystal import MolecularCrystal

    model = _model_of(path)
    if template is None:
        template = model.structure
    if not isinstance(template, MolecularCrystal):
        raise KinematicError(
            "crystal_frames_from_path requires a MolecularCrystal template, got "
            f"{type(template).__name__}"
        )
    mapping = _molecule_index_map(template, model)
    lambdas = np.asarray(getattr(path, "lambdas", None), dtype=float)
    states = tuple(path.states)
    if lambdas.shape != (len(states),):
        raise KinematicError(
            "the path lambda array must match the stored number of states"
        )
    frames: list[MolecularCrystal] = []
    for index, (state, lam) in enumerate(zip(states, lambdas)):
        positions = np.asarray(model.forward(state), dtype=float)
        positions_by_molecule = {
            molecule_index: positions[indices]
            for molecule_index, indices in enumerate(mapping)
        }
        frame = copy_crystal_with_molecule_positions(template, positions_by_molecule)
        _invalidate_molecule_payloads(frame)
        frame.metadata.update(_frame_info(path, index, float(lam)))
        _verify_crystal_frame(frame, template, positions, mapping)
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
