"""Adapters between kinematic paths and MolCrysKit structures or ASE frames.

Adapters are the only place where ASE objects appear: the kinematic core stays
free of ASE, calculators and workflow-specific imports. Every adapter preserves
stable atom ids, element order, cell/pbc, source mapping and explicit
image/branch provenance, and invalidates coordinate-dependent caches instead of
attaching stale endpoint chemistry to an intermediate configuration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..kinematics.errors import KinematicError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ase import Atoms

    from ..kinematics.inverse import FitResult
    from ..kinematics.model import KinematicModel
    from ..structures.crystal import MolecularCrystal
    from .kinematic_path import KinematicPath


def path_to_ase_images(
    path: "KinematicPath",
    *,
    template: "Atoms | None" = None,
) -> list["Atoms"]:
    """Materialise path samples as ASE frames.

    The template defaults to the model's reference structure (via
    ``MolecularCrystal.to_ase`` or the molecule itself). Coordinate-dependent
    arrays and calculator results are dropped by the shared frame
    materialisation helper in ``operations._path_core``.
    """
    raise NotImplementedError("M5: adapters are implemented in milestone M5")


def crystal_frames_from_path(
    path: "KinematicPath",
    *,
    template: "MolecularCrystal | None" = None,
) -> list["MolecularCrystal"]:
    """Materialise path samples as ``MolecularCrystal`` frames.

    Molecule partition, atom ids, occupancy/disorder metadata, cell and pbc are
    preserved; stale fractional arrays and cached results are invalidated by
    the shared copy helper.
    """
    raise NotImplementedError("M5: adapters are implemented in milestone M5")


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
    own fit residual.
    """
    raise NotImplementedError("M5: adapters are implemented in milestone M5")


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
