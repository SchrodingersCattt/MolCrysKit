"""CoFrame: co-rotating molecular-frame path initialization.

CoFrame (Co-rotating Molecular-Frame Interpolation) is the name of the
molecule-wise geometric path initializer built from three shared pieces:

* a molecule and atom correspondence between two crystal endpoints,
* a rigid pose path for every matched molecule (centre-of-mass motion plus a
  rotation path), and
* an optional internal shape path expressed in the frame that co-rotates with
  that pose.

VC-CoFrame is the variable-cell specialization: the lattice follows the
deformation-gradient log/exp path and molecular centres are interpolated in
fractional coordinates.

``mode="rigid"`` delegates to :func:`~molcrys_kit.operations.interpolation.interpolate_crystal`
and :func:`~molcrys_kit.operations.interpolation.interpolate_crystal_vc`
without altering their geometry. ``mode="conformational"`` adds the mapped
endpoint residual in the co-rotating frame, so the last frame reproduces the
mapped end structure. The mode is never switched implicitly.

This module owns no matching, quaternion, lattice, or minimum-image code. It
validates inputs, selects a residual policy, and records provenance. CoFrame
is a geometric initializer: it evaluates no energy, does not optimize a path,
and is separate from the articulated kinematics framework. A conformational
residual is a Cartesian blend in a molecular frame, not an internal-coordinate
constraint; bond lengths, angles, and clearances between sampled frames are
not certified.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Mapping, Optional, Sequence, Union

import numpy as np

from ..constants.coframe import (
    COFRAME_ALGORITHM_NAME,
    COFRAME_DEFAULT_MAX_ISOMORPHISMS,
    COFRAME_ENDPOINT_TOLERANCE_A,
    COFRAME_FIXED_CELL_LATTICE_TOLERANCE_A,
    COFRAME_MAPPING_DEGENERACY_RMSD_A,
    COFRAME_METADATA_KEY,
    COFRAME_METADATA_SCHEMA_VERSION,
    COFRAME_MIN_CELL_VOLUME_A3,
    COFRAME_RESIDUAL_SHAPE_TOLERANCE_A,
    COFRAME_ROTATION_NEAR_PI_TOLERANCE_RAD,
    COFRAME_STEREO_CENTER_DEGREE,
    COFRAME_STEREO_MIN_NORMALIZED_VOLUME,
    COFRAME_VC_ALGORITHM_NAME,
)
from ..structures.crystal import MolecularCrystal
from ..structures.molecule import (
    CrystalMolecule,
    _embedded_image_shifts,
    _refresh_contiguous_bond_geometry,
)
from ..utils.geometry import cart_to_frac, frac_to_cart, lattice_deformation_logm
from ..utils.lattice_mic import fractional_minimum_image
from ._path_core import (
    InterpolationMethod,
    coerce_interpolation_method,
    invalidate_path_geometry_caches,
    path_lambda_values,
)
from .interpolation import (
    InternalShape,
    MoleculeMatch,
    VCMoleculeMatch,
    _build_molecule_match,
    _build_vc_molecule_match,
    _interpolate_crystal_frames,
    _interpolate_crystal_vc_frames,
    _iter_isomorphism_rmsds,
    interpolate_crystal,
    interpolate_crystal_vc,
    match_molecules,
    match_molecules_vc,
)
from .path_constraints import SignedVolumeCoordinate

__all__ = [
    "CoFrameAmbiguousMappingError",
    "CoFrameCellError",
    "CoFrameConnectivityError",
    "CoFrameCorrespondenceError",
    "CoFrameEndpointError",
    "CoFrameError",
    "CoFrameMode",
    "CoFrameResidualContext",
    "CoFrameResidualPolicy",
    "CoFrameResidualPolicyError",
    "CoFrameStereoError",
    "CoFrameStereoPolicy",
    "interpolate_coframe",
]


class CoFrameMode(str, Enum):
    """How the internal geometry of a matched molecule is carried."""

    RIGID = "rigid"
    CONFORMATIONAL = "conformational"


class CoFrameResidualPolicy(str, Enum):
    """Built-in schedules for the conformational residual."""

    LINEAR = "linear"


class CoFrameStereoPolicy(str, Enum):
    """What to do when a signed-volume centre inverts between endpoints."""

    REFUSE = "refuse"
    REPORT = "report"


class CoFrameError(ValueError):
    """Base class for refusals raised by the CoFrame entry point."""


class CoFrameCellError(CoFrameError):
    """The endpoint cells cannot be used with the requested cell treatment."""


class CoFrameCorrespondenceError(CoFrameError):
    """The molecule or atom correspondence is missing, malformed, or unusable."""


class CoFrameAmbiguousMappingError(CoFrameCorrespondenceError):
    """Several atom mappings fit equally well, or the search was truncated."""


class CoFrameConnectivityError(CoFrameError):
    """The mapped endpoints do not share one bond graph."""


class CoFrameStereoError(CoFrameError):
    """A mapped signed-volume centre has opposite handedness at the endpoints."""


class CoFrameEndpointError(CoFrameError):
    """A generated endpoint frame does not reproduce the mapped input."""


class CoFrameResidualPolicyError(CoFrameError):
    """A residual policy returned a shape that breaks its contract."""


@dataclass(frozen=True)
class CoFrameResidualContext:
    """Inputs handed to a residual policy for one selected molecule.

    Attributes
    ----------
    molecule_index : int
        Index of the molecule in the start crystal.
    molecule : CrystalMolecule
        The start-crystal molecule, including its bond graph. Treat it as
        read-only.
    reference : np.ndarray
        ``(n_atoms, 3)`` start coordinates relative to the centre of mass.
    target : np.ndarray
        ``(n_atoms, 3)`` mapped end coordinates relative to the end centre of
        mass, rotated back into the start molecular frame and listed in start
        atom order.
    atom_mapping : np.ndarray
        Index of the end-molecule atom that corresponds to each start atom.
    rotation_matrix : np.ndarray
        Fitted proper rotation of the rigid pose (row-vector convention:
        ``reference @ rotation_matrix.T`` approximates the end orientation).
    """

    molecule_index: int
    molecule: CrystalMolecule
    reference: np.ndarray
    target: np.ndarray
    atom_mapping: np.ndarray
    rotation_matrix: np.ndarray


ResidualPolicy = Callable[[CoFrameResidualContext], InternalShape]
"""A residual policy returns the internal shape as a function of the path
parameter: centre-of-mass-relative coordinates in the start molecular frame.
It must return ``context.reference`` at 0 and ``context.target`` at 1, finite
values of the reference shape at every path parameter, and a mass-weighted
centre at the origin. Every evaluation is checked."""

_Match = Union[MoleculeMatch, VCMoleculeMatch]

_SOURCE_MATCHER = "matcher"
_SOURCE_CALLER = "caller"
_NONPERIODIC_CELL = np.eye(3)
_NONPERIODIC = np.zeros(3, dtype=bool)


def _linear_residual(context: CoFrameResidualContext) -> InternalShape:
    """Blend the start and mapped end shapes linearly in the molecular frame."""
    reference = context.reference
    residual = context.target - reference

    def shape(lam: float) -> np.ndarray:
        return reference + float(lam) * residual

    return shape


_RESIDUAL_POLICIES: dict[CoFrameResidualPolicy, ResidualPolicy] = {
    CoFrameResidualPolicy.LINEAR: _linear_residual,
}


def _coerce_enum(enum_type, value, label: str):
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(str(value))
    except ValueError:
        options = ", ".join(repr(member.value) for member in enum_type)
        raise CoFrameError(f"Unknown {label} {value!r}; expected one of {options}") from None


def _resolve_residual_policy(policy) -> tuple[ResidualPolicy, str]:
    if policy is None:
        policy = CoFrameResidualPolicy.LINEAR
    if callable(policy) and not isinstance(policy, (str, Enum)):
        name = getattr(policy, "__qualname__", None) or type(policy).__qualname__
        return policy, f"callable:{name}"
    resolved = _coerce_enum(CoFrameResidualPolicy, policy, "residual policy")
    return _RESIDUAL_POLICIES[resolved], resolved.value


def _resolve_method(method, variable_cell: bool) -> InterpolationMethod:
    """Return the rigid-motion metric; the variable-cell path is SLERP only."""
    if method is None:
        return InterpolationMethod.SLERP if variable_cell else InterpolationMethod.SE3_SCREW
    try:
        resolved = coerce_interpolation_method(method)
    except ValueError as exc:
        raise CoFrameError(str(exc)) from exc
    if variable_cell and resolved is not InterpolationMethod.SLERP:
        raise CoFrameError(
            "VC-CoFrame interpolates orientations by quaternion SLERP only; "
            f"method={resolved.value!r} is available for fixed cells"
        )
    return resolved


def _validated_lattice(crystal: MolecularCrystal, label: str) -> np.ndarray:
    lattice = np.asarray(crystal.lattice, dtype=float)
    if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
        raise CoFrameCellError(f"{label} lattice must be a finite 3 by 3 matrix")
    if abs(float(np.linalg.det(lattice))) <= COFRAME_MIN_CELL_VOLUME_A3:
        raise CoFrameCellError(f"{label} lattice is singular")
    return lattice


def _validate_cells(
    start: MolecularCrystal, end: MolecularCrystal, variable_cell: bool
) -> None:
    lattice_a = _validated_lattice(start, "start")
    lattice_b = _validated_lattice(end, "end")
    if not np.array_equal(
        np.asarray(start.pbc, dtype=bool), np.asarray(end.pbc, dtype=bool)
    ):
        raise CoFrameCellError("start and end must have the same periodic directions")
    if variable_cell:
        try:
            lattice_deformation_logm(lattice_a, lattice_b)
        except ValueError as exc:
            raise CoFrameCellError(str(exc)) from exc
        return
    if not np.allclose(
        lattice_a, lattice_b, atol=COFRAME_FIXED_CELL_LATTICE_TOLERANCE_A, rtol=0.0
    ):
        raise CoFrameCellError(
            "fixed-cell CoFrame requires identical lattices; pass "
            "variable_cell=True to interpolate the cell (VC-CoFrame)"
        )


def _validated_atom_order(
    order, mol_a: CrystalMolecule, mol_b: CrystalMolecule, idx_a: int
) -> np.ndarray:
    """Check that ``order`` maps every start atom to one end atom of its element."""
    try:
        array = np.asarray(order)
    except (TypeError, ValueError) as exc:
        raise CoFrameCorrespondenceError(
            f"atom mapping of molecule {idx_a} is not an index sequence"
        ) from exc
    count = len(mol_a)
    if (
        len(mol_b) != count
        or array.shape != (count,)
        or not np.issubdtype(array.dtype, np.integer)
        or sorted(array.tolist()) != list(range(count))
    ):
        raise CoFrameCorrespondenceError(
            f"atom mapping of molecule {idx_a} must be a permutation of "
            f"{count} end-molecule atom indices"
        )
    array = array.astype(int)
    symbols_a = mol_a.get_chemical_symbols()
    symbols_b = mol_b.get_chemical_symbols()
    if any(symbols_a[i] != symbols_b[int(j)] for i, j in enumerate(array)):
        raise CoFrameCorrespondenceError(
            f"atom mapping of molecule {idx_a} pairs atoms of different elements"
        )
    return array


def _resolve_correspondence(
    start: MolecularCrystal,
    end: MolecularCrystal,
    *,
    variable_cell: bool,
    matches: Optional[Sequence[_Match]],
    atom_mappings: Optional[Mapping[int, Sequence[int]]],
    max_isomorphisms: int,
) -> tuple[list[_Match], dict[int, str]]:
    """Return one match per start molecule and the origin of each mapping."""
    match_type = VCMoleculeMatch if variable_cell else MoleculeMatch
    if matches is None:
        matcher = match_molecules_vc if variable_cell else match_molecules
        try:
            resolved = list(matcher(start, end, max_isomorphisms=max_isomorphisms))
        except ValueError as exc:
            raise CoFrameCorrespondenceError(str(exc)) from exc
        source = _SOURCE_MATCHER
    else:
        resolved = list(matches)
        if any(not isinstance(match, match_type) for match in resolved):
            raise CoFrameCorrespondenceError(
                f"matches must be {match_type.__name__} objects when "
                f"variable_cell={variable_cell}"
            )
        source = _SOURCE_CALLER
        if not resolved:
            raise CoFrameCorrespondenceError(
                "matches is empty; pass None to match molecules automatically"
            )

    seen_a: set[int] = set()
    seen_b: set[int] = set()
    for match in resolved:
        idx_a, idx_b = int(match.idx_a), int(match.idx_b)
        if not 0 <= idx_a < len(start.molecules) or not 0 <= idx_b < len(end.molecules):
            raise CoFrameCorrespondenceError(
                f"match {idx_a}->{idx_b} refers to a molecule outside the crystals"
            )
        if idx_a in seen_a or idx_b in seen_b:
            raise CoFrameCorrespondenceError("matches must pair each molecule at most once")
        seen_a.add(idx_a)
        seen_b.add(idx_b)
    sources = {int(match.idx_a): source for match in resolved}
    overridden = {int(key) for key in atom_mappings} if atom_mappings else set()
    for match in resolved:
        # Supplying a correspondence skips the ambiguity search only. Every
        # atom order that will be used must still be a legal element-preserving
        # permutation, in both modes.
        idx_a = int(match.idx_a)
        if idx_a not in overridden:
            _validated_atom_order(
                match.atom_mapping,
                start.molecules[idx_a],
                end.molecules[int(match.idx_b)],
                idx_a,
            )

    if atom_mappings:
        builder = _build_vc_molecule_match if variable_cell else _build_molecule_match
        by_index = {int(match.idx_a): position for position, match in enumerate(resolved)}
        for key, order in atom_mappings.items():
            idx_a = int(key)
            if idx_a not in by_index:
                raise CoFrameCorrespondenceError(
                    f"atom_mappings names molecule {idx_a}, which has no match"
                )
            idx_b = int(resolved[by_index[idx_a]].idx_b)
            validated = _validated_atom_order(
                order, start.molecules[idx_a], end.molecules[idx_b], idx_a
            )
            resolved[by_index[idx_a]] = builder(
                start,
                end,
                idx_a,
                idx_b,
                max_isomorphisms=max_isomorphisms,
                atom_mapping=validated,
            )
            sources[idx_a] = _SOURCE_CALLER
    return resolved, sources


def _selected_indices(
    molecule_indices: Optional[Sequence[int]],
    match_by_idx: Mapping[int, _Match],
    molecule_count: int,
    end_molecule_count: int,
) -> list[int]:
    """Return the moving molecules; a full path needs a molecule bijection."""
    if molecule_indices is None:
        missing = set(range(molecule_count)) - set(match_by_idx)
        if missing:
            raise CoFrameCorrespondenceError(
                f"matches do not cover molecules {sorted(missing)}; cover every "
                "molecule or name the moving ones in molecule_indices"
            )
        uncovered_end = set(range(end_molecule_count)) - {
            int(match.idx_b) for match in match_by_idx.values()
        }
        if uncovered_end:
            raise CoFrameCorrespondenceError(
                f"matches do not cover end molecules {sorted(uncovered_end)}; a "
                "full path needs a one-to-one correspondence between all start "
                "and end molecules. Name the moving molecules in "
                "molecule_indices to interpolate a subset"
            )
        return sorted(match_by_idx)
    selected = {int(index) for index in molecule_indices}
    missing = selected - set(match_by_idx)
    if missing:
        raise CoFrameCorrespondenceError(
            f"Unknown molecule indices requested: {sorted(missing)} "
            "(not in the crystal or not covered by the correspondence)"
        )
    return sorted(selected)


def _require_shared_connectivity(
    mol_a: CrystalMolecule, mol_b: CrystalMolecule, order_b: np.ndarray, idx_a: int
) -> None:
    """Refuse a mapping under which the two bond graphs differ."""
    inverse = np.empty(len(order_b), dtype=int)
    inverse[order_b] = np.arange(len(order_b))
    edges_a = {frozenset((int(i), int(j))) for i, j in mol_a.get_graph().edges()}
    edges_b = {
        frozenset((int(inverse[i]), int(inverse[j]))) for i, j in mol_b.get_graph().edges()
    }
    if edges_a != edges_b:
        raise CoFrameConnectivityError(
            f"molecule {idx_a}: the mapped endpoints have different bond graphs "
            f"({len(edges_a - edges_b)} bond(s) only at the start, "
            f"{len(edges_b - edges_a)} only at the end); a conformational "
            "residual does not describe bond rearrangement"
        )


def _require_unambiguous_mapping(
    mol_a: CrystalMolecule,
    mol_b: CrystalMolecule,
    order_b: np.ndarray,
    idx_a: int,
    max_isomorphisms: int,
) -> None:
    """Refuse a matcher-derived mapping that is not the unique best fit."""
    candidates = list(
        _iter_isomorphism_rmsds(mol_a, mol_b, max_isomorphisms=max_isomorphisms + 1)
    )
    if len(candidates) > max_isomorphisms:
        raise CoFrameAmbiguousMappingError(
            f"molecule {idx_a}: the atom-mapping search stopped at "
            f"max_isomorphisms={max_isomorphisms} before all candidates were "
            "compared; raise max_isomorphisms or supply atom_mappings"
        )
    if not candidates:
        return
    best = min(rmsd for _, rmsd in candidates)
    rivals = sum(
        1
        for order, rmsd in candidates
        if rmsd <= best + COFRAME_MAPPING_DEGENERACY_RMSD_A
        and not np.array_equal(order, order_b)
    )
    if rivals:
        raise CoFrameAmbiguousMappingError(
            f"molecule {idx_a}: {rivals} other atom mapping(s) fit within "
            f"{COFRAME_MAPPING_DEGENERACY_RMSD_A:g} A RMSD of the best one; "
            "supply atom_mappings (or precomputed matches) to choose"
        )


def _normalized_signed_volume(positions: np.ndarray, center: int, triple) -> float:
    coordinate = SignedVolumeCoordinate(center, *triple)
    volume = coordinate.value_and_gradient(positions, _NONPERIODIC_CELL, _NONPERIODIC)[0]
    scale = float(
        np.prod([np.linalg.norm(positions[atom] - positions[center]) for atom in triple])
    )
    return 0.0 if scale <= 0.0 else float(volume) / scale


def _signed_volume_centers(molecule: CrystalMolecule) -> list[tuple[int, tuple[int, ...]]]:
    """Return each four-coordinate atom with its three lowest-index neighbours."""
    graph = molecule.get_graph()
    centers = []
    for atom in sorted(graph.nodes()):
        neighbors = sorted(int(index) for index in graph.neighbors(atom))
        if len(neighbors) == COFRAME_STEREO_CENTER_DEGREE:
            centers.append((int(atom), tuple(neighbors[:3])))
    return centers


def _stereo_summary(context: CoFrameResidualContext) -> tuple[int, int, list[int]]:
    """Compare signed volumes of the mapped endpoints for one molecule."""
    checked = indeterminate = 0
    flipped: list[int] = []
    for center, triple in _signed_volume_centers(context.molecule):
        start_value = _normalized_signed_volume(context.reference, center, triple)
        end_value = _normalized_signed_volume(context.target, center, triple)
        if (
            min(abs(start_value), abs(end_value))
            < COFRAME_STEREO_MIN_NORMALIZED_VOLUME
        ):
            indeterminate += 1
            continue
        checked += 1
        if start_value * end_value < 0.0:
            flipped.append(center)
    return checked, indeterminate, flipped


def _residual_context(
    start: MolecularCrystal, end: MolecularCrystal, match: _Match
) -> CoFrameResidualContext:
    mol_a = start.molecules[int(match.idx_a)]
    mol_b = end.molecules[int(match.idx_b)]
    order_b = np.asarray(match.atom_mapping, dtype=int)
    rotation = np.asarray(match.rotation_matrix, dtype=float)
    reference = np.asarray(mol_a.get_positions(), dtype=float) - np.asarray(
        mol_a.get_center_of_mass(), dtype=float
    )
    centered_b = np.asarray(mol_b.get_positions(), dtype=float)[order_b] - np.asarray(
        mol_b.get_center_of_mass(), dtype=float
    )
    # Row-vector convention: ``x @ rotation.T`` rotates, ``x @ rotation`` undoes it.
    return CoFrameResidualContext(
        molecule_index=int(match.idx_a),
        molecule=mol_a,
        reference=reference,
        target=centered_b @ rotation,
        atom_mapping=order_b,
        rotation_matrix=rotation,
    )


def _checked_shape(
    policy: ResidualPolicy, context: CoFrameResidualContext
) -> InternalShape:
    """Wrap a policy result so that every evaluation is checked.

    The wrapped function is the one the frame builders call, so the checks
    run at every sampled path parameter. Both ends are also evaluated here,
    whether or not endpoint frames are requested.
    """
    shape = policy(context)
    index = context.molecule_index
    if not callable(shape):
        raise CoFrameResidualPolicyError(
            f"molecule {index}: a residual policy must return a function of "
            "the path parameter"
        )
    # The pose path is centred with these weights (the centre of mass).
    masses = np.asarray(context.molecule.get_masses(), dtype=float)

    def checked(lam: float) -> np.ndarray:
        where = f"molecule {index} at path parameter {float(lam):g}"
        try:
            value = np.asarray(shape(float(lam)), dtype=float)
        except (TypeError, ValueError) as exc:
            raise CoFrameResidualPolicyError(
                f"residual policy returned an invalid shape for {where}: {exc}"
            ) from exc
        if value.shape != context.reference.shape or not np.all(np.isfinite(value)):
            raise CoFrameResidualPolicyError(
                f"residual policy returned an invalid shape for {where}: expected "
                f"finite values of shape {context.reference.shape}"
            )
        drift = float(np.linalg.norm(np.average(value, axis=0, weights=masses)))
        if drift > COFRAME_RESIDUAL_SHAPE_TOLERANCE_A:
            raise CoFrameResidualPolicyError(
                f"residual policy moved the mass-weighted centre by {drift:.3e} A "
                f"for {where}; the centre belongs to the pose path"
            )
        return value

    for lam, expected, label in (
        (0.0, context.reference, "start"),
        (1.0, context.target, "mapped end"),
    ):
        error = float(np.max(np.linalg.norm(checked(lam) - expected, axis=1)))
        if error > COFRAME_RESIDUAL_SHAPE_TOLERANCE_A:
            raise CoFrameResidualPolicyError(
                f"residual policy misses the {label} shape by {error:.3e} A for "
                f"molecule {index} at path parameter {lam:g}"
            )
    return checked


def _end_frame_error(
    frame: MolecularCrystal,
    end: MolecularCrystal,
    matches: Sequence[_Match],
) -> float:
    """Largest end-frame deviation, modulo one lattice translation per molecule."""
    lattice = np.asarray(end.lattice, dtype=float)
    periodic = np.asarray(end.pbc, dtype=bool)
    worst = 0.0
    for match in matches:
        target = np.asarray(end.molecules[int(match.idx_b)].get_positions(), dtype=float)[
            np.asarray(match.atom_mapping, dtype=int)
        ]
        delta = np.asarray(frame.molecules[int(match.idx_a)].get_positions(), dtype=float) - target
        common = delta.mean(axis=0)
        fractional = cart_to_frac(common, lattice)
        remainder = fractional_minimum_image(fractional, lattice, periodic)
        worst = max(
            worst,
            float(np.max(np.linalg.norm(delta - common, axis=1))),
            float(np.linalg.norm(frac_to_cart(remainder, lattice))),
        )
    return worst


def _start_frame_error(
    frame: MolecularCrystal, start: MolecularCrystal, indices: Sequence[int]
) -> float:
    worst = 0.0
    for index in indices:
        delta = np.asarray(frame.molecules[index].get_positions(), dtype=float) - np.asarray(
            start.molecules[index].get_positions(), dtype=float
        )
        worst = max(worst, float(np.max(np.linalg.norm(delta, axis=1))))
    return worst


def _refresh_frame_bond_geometry(
    frames: Sequence[MolecularCrystal],
    start: MolecularCrystal,
    indices: Sequence[int],
    variable_cell: bool,
) -> None:
    """Bring cached bond geometry of moved molecules in line with coordinates.

    Frame molecules are copies of the start molecules, so a copied bond graph
    and explicit bond records still describe the start geometry. The existing
    refresh helper recomputes edge vectors and distances and record vectors
    from the new coordinates. Connectivity, record endpoints, and signed
    record image shifts are kept; bonds are not perceived again. Per-atom
    lattice images are taken from the start molecule, so a molecule that
    crosses a cell face keeps the images its records refer to.

    Only attributes the start molecule already stores are written: an edge
    gains no new keys, and ``bond_records`` is not created. In a variable
    cell a molecule that carries a cell receives the frame lattice first, so
    periodic record vectors use the current lattice.
    """
    for index in indices:
        source = start.molecules[index]
        image_shifts = _embedded_image_shifts(source)
        had_records = "bond_records" in source.info
        edge_keys = (
            {}
            if source._graph is None
            else {
                frozenset((u, v)): set(data)
                for u, v, data in source._graph.edges(data=True)
            }
        )
        has_cell = abs(float(np.linalg.det(np.asarray(source.get_cell(), dtype=float)))) > 0.0
        for frame in frames:
            molecule = frame.molecules[index]
            if variable_cell and has_cell:
                molecule.set_cell(np.asarray(frame.lattice, dtype=float), scale_atoms=False)
            invalidate_path_geometry_caches(molecule)
            molecule._calc_results = None
            _refresh_contiguous_bond_geometry(molecule, image_shifts=image_shifts)
            if not had_records:
                molecule.info.pop("bond_records", None)
            if molecule._graph is not None:
                for u, v, data in molecule._graph.edges(data=True):
                    kept = edge_keys.get(frozenset((u, v)), set())
                    for key in [key for key in data if key not in kept]:
                        del data[key]


def _correspondence_record(
    matches: Sequence[_Match], sources: Mapping[int, str], selected: Sequence[int]
) -> list[dict]:
    chosen = set(selected)
    records = []
    for match in sorted(matches, key=lambda item: int(item.idx_a)):
        idx_a = int(match.idx_a)
        angle = float(match.angle_rad)
        records.append(
            {
                "molecule_start": idx_a,
                "molecule_end": int(match.idx_b),
                "atom_mapping": [int(value) for value in match.atom_mapping],
                "source": sources[idx_a],
                "selected": idx_a in chosen,
                "rotation_angle_deg": float(np.degrees(angle)),
                "rotation_near_pi": bool(
                    np.pi - angle <= COFRAME_ROTATION_NEAR_PI_TOLERANCE_RAD
                ),
                "fit_rmsd": float(match.fit_rmsd),
            }
        )
    return records


def interpolate_coframe(
    start: MolecularCrystal,
    end: MolecularCrystal,
    *,
    mode: CoFrameMode | str = CoFrameMode.RIGID,
    variable_cell: bool = False,
    method: InterpolationMethod | str | None = None,
    n_images: int = 11,
    include_endpoints: bool = True,
    molecule_indices: Optional[Sequence[int]] = None,
    matches: Optional[Sequence[_Match]] = None,
    atom_mappings: Optional[Mapping[int, Sequence[int]]] = None,
    max_isomorphisms: int = COFRAME_DEFAULT_MAX_ISOMORPHISMS,
    residual_policy: CoFrameResidualPolicy | str | ResidualPolicy | None = None,
    stereo_policy: CoFrameStereoPolicy | str | None = None,
) -> List[MolecularCrystal]:
    """Generate a CoFrame (or VC-CoFrame) path between two crystal endpoints.

    Parameters
    ----------
    start, end : MolecularCrystal
        Endpoints with the same molecular composition and periodic directions.
    mode : CoFrameMode or str
        ``"rigid"`` carries each matched molecule's start geometry rigidly and
        returns exactly the geometry of ``interpolate_crystal`` (fixed cell)
        or ``interpolate_crystal_vc`` (variable cell). ``"conformational"``
        additionally interpolates the mapped endpoint residual in the
        co-rotating molecular frame, so the last frame reproduces the mapped
        end structure for the selected molecules. The mode is never changed
        automatically.
    variable_cell : bool
        ``False`` requires identical lattices. ``True`` selects VC-CoFrame.
        Differing lattices are never switched to the variable-cell path
        implicitly.
    method : InterpolationMethod or str, optional
        Rigid-motion metric. Fixed cell: ``"se3_screw"`` (default),
        ``"com_so3"``, or ``"slerp"``. Variable cell: ``"slerp"`` only.
    n_images, include_endpoints
        Frame-count convention of the existing interpolators.
    molecule_indices : sequence of int, optional
        Start-crystal molecules that move. The others keep their start
        geometry: Cartesian positions in a fixed cell, fractional centre and
        Cartesian shape in a variable cell. They are not moved to the end
        structure in either mode.
    matches : sequence of MoleculeMatch or VCMoleculeMatch, optional
        Caller-supplied correspondence from ``match_molecules`` (fixed cell)
        or ``match_molecules_vc`` (variable cell). It skips the ambiguity
        search only: an empty sequence, a duplicate or out-of-range molecule,
        and an atom order that is not an element-preserving permutation are
        refused in both modes. Without ``molecule_indices`` it must pair
        every start molecule and every end molecule exactly once. With
        ``molecule_indices`` only the named molecules must be covered; an end
        molecule is still never paired twice.
    atom_mappings : mapping of int to sequence of int, optional
        Explicit atom order for individual molecules: for start molecule
        ``i``, ``atom_mappings[i][k]`` is the index, in the matched end
        molecule, of the atom that corresponds to start atom ``k``. The pose
        is refitted for that order.
    max_isomorphisms : int
        Bound on the graph-isomorphism search of the matchers.
    residual_policy : CoFrameResidualPolicy, str, or callable, optional
        Conformational mode only. ``"linear"`` (default) blends the start and
        mapped end shapes linearly in the molecular frame. A callable receives
        a :class:`CoFrameResidualContext` and returns the internal shape as a
        function of the path parameter.
    stereo_policy : CoFrameStereoPolicy or str, optional
        Conformational mode only. ``"refuse"`` (default) raises
        :class:`CoFrameStereoError` when a four-coordinate centre has opposite
        signed volume at the mapped endpoints; ``"report"`` records it.

    Returns
    -------
    list of MolecularCrystal
        Frames in start-crystal molecule and atom order. Each frame carries a
        ``metadata["coframe"]`` record with the algorithm name, mode, rigid
        metric, path parameter, selected molecules, and correspondence.

    Raises
    ------
    CoFrameCellError
        Non-finite or singular cells, different periodic directions,
        different lattices without ``variable_cell=True``, or lattices of
        opposite handedness.
    CoFrameCorrespondenceError
        No molecule assignment, malformed ``matches`` or ``atom_mappings``, or
        an unknown molecule index.
    CoFrameAmbiguousMappingError
        Conformational mode with a matcher-derived atom mapping that is not
        the unique best fit, or whose search was truncated.
    CoFrameConnectivityError
        Conformational mode with different bond graphs under the mapping.
    CoFrameStereoError
        Conformational mode with an inverted signed-volume centre.
    CoFrameEndpointError
        A generated endpoint frame misses the mapped input by more than
        ``COFRAME_ENDPOINT_TOLERANCE_A``.
    CoFrameResidualPolicyError
        A residual policy returned a shape that is not finite, has the wrong
        array shape, misses the start or mapped end shape, or moves the
        mass-weighted centre, at any evaluated path parameter.

    Notes
    -----
    Molecule assignment uses the existing nearest-centre matchers and is not
    screened for ambiguity; supply ``matches`` to fix it. The stereo check
    covers signed volumes of four-coordinate centres only. Clearances, bond
    lengths, and handedness are not checked between the returned frames.
    """
    resolved_mode = _coerce_enum(CoFrameMode, mode, "CoFrame mode")
    if not isinstance(variable_cell, (bool, np.bool_)):
        raise CoFrameError("variable_cell must be True or False")
    variable_cell = bool(variable_cell)
    rigid_method = _resolve_method(method, variable_cell)
    conformational = resolved_mode is CoFrameMode.CONFORMATIONAL
    if not conformational and (residual_policy is not None or stereo_policy is not None):
        raise CoFrameError(
            "residual_policy and stereo_policy apply to mode='conformational'; "
            "the rigid mode is not switched implicitly"
        )
    lambdas = path_lambda_values(n_images, include_endpoints)
    _validate_cells(start, end, variable_cell)

    resolved_matches, sources = _resolve_correspondence(
        start,
        end,
        variable_cell=variable_cell,
        matches=matches,
        atom_mappings=atom_mappings,
        max_isomorphisms=max_isomorphisms,
    )
    match_by_idx = {int(match.idx_a): match for match in resolved_matches}
    selected = _selected_indices(
        molecule_indices, match_by_idx, len(start.molecules), len(end.molecules)
    )

    record: dict = {
        "schema_version": COFRAME_METADATA_SCHEMA_VERSION,
        "algorithm": COFRAME_VC_ALGORITHM_NAME if variable_cell else COFRAME_ALGORITHM_NAME,
        "mode": resolved_mode.value,
        "variable_cell": variable_cell,
        "rigid_method": rigid_method.value,
        "residual_policy": None,
        "n_images": int(n_images),
        "include_endpoints": bool(include_endpoints),
        "selected_molecules": [int(index) for index in selected],
        "correspondence": _correspondence_record(resolved_matches, sources, selected),
    }

    if not conformational:
        if variable_cell:
            frames = interpolate_crystal_vc(
                start,
                end,
                n_images=n_images,
                include_endpoints=include_endpoints,
                molecule_indices=molecule_indices,
                matches=resolved_matches,
            )
        else:
            frames = interpolate_crystal(
                start,
                end,
                method=rigid_method,
                n_images=n_images,
                include_endpoints=include_endpoints,
                molecule_indices=molecule_indices,
                matches=resolved_matches,
            )
    else:
        policy, policy_name = _resolve_residual_policy(residual_policy)
        stereo = _coerce_enum(
            CoFrameStereoPolicy,
            CoFrameStereoPolicy.REFUSE if stereo_policy is None else stereo_policy,
            "stereo policy",
        )
        shapes: dict[int, InternalShape] = {}
        checked = indeterminate = 0
        flipped: list[list[int]] = []
        for index in selected:
            match = match_by_idx[index]
            mol_a = start.molecules[index]
            mol_b = end.molecules[int(match.idx_b)]
            order_b = _validated_atom_order(match.atom_mapping, mol_a, mol_b, index)
            _require_shared_connectivity(mol_a, mol_b, order_b, index)
            if sources[index] == _SOURCE_MATCHER:
                _require_unambiguous_mapping(
                    mol_a, mol_b, order_b, index, int(max_isomorphisms)
                )
            context = _residual_context(start, end, match)
            n_checked, n_indeterminate, centers = _stereo_summary(context)
            checked += n_checked
            indeterminate += n_indeterminate
            flipped.extend([index, center] for center in centers)
            shapes[index] = _checked_shape(policy, context)
        if flipped and stereo is CoFrameStereoPolicy.REFUSE:
            raise CoFrameStereoError(
                "mapped endpoints have opposite signed volume at "
                f"[molecule, atom] centres {flipped}; a co-rotating residual "
                "would pass through a planar centre. Pass "
                "stereo_policy='report' to generate the path anyway"
            )
        builder = _interpolate_crystal_vc_frames if variable_cell else _interpolate_crystal_frames
        options = {} if variable_cell else {"method": rigid_method}
        frames = builder(
            start,
            end,
            n_images=n_images,
            include_endpoints=include_endpoints,
            molecule_indices=selected,
            matches=resolved_matches,
            internal_shapes=shapes,
            **options,
        )
        record["residual_policy"] = policy_name
        record["stereo"] = {
            "policy": stereo.value,
            "checked_centers": checked,
            "indeterminate_centers": indeterminate,
            "flipped_centers": flipped,
        }
        endpoint_error = None
        if include_endpoints and len(frames) >= 1:
            endpoint_error = _start_frame_error(frames[0], start, selected)
            if len(frames) >= 2:
                endpoint_error = max(
                    endpoint_error,
                    _end_frame_error(
                        frames[-1], end, [match_by_idx[index] for index in selected]
                    ),
                )
            if endpoint_error > COFRAME_ENDPOINT_TOLERANCE_A:
                raise CoFrameEndpointError(
                    f"generated endpoints deviate from the mapped inputs by "
                    f"{endpoint_error:.3e} A (tolerance "
                    f"{COFRAME_ENDPOINT_TOLERANCE_A:g} A)"
                )
        record["endpoint_max_error_A"] = endpoint_error

    _refresh_frame_bond_geometry(
        frames,
        start,
        range(len(start.molecules)) if variable_cell else selected,
        variable_cell,
    )
    for frame_index, (frame, lam) in enumerate(zip(frames, lambdas, strict=True)):
        frame.metadata[COFRAME_METADATA_KEY] = {
            **copy.deepcopy(record),
            "frame_index": frame_index,
            "path_parameter": float(lam),
        }
    return frames
