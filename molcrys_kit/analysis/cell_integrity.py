"""Periodic-cell integrity checks for transformed molecular crystals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import networkx as nx
from ase.neighborlist import neighbor_list

from ..structures._rigid_com import finite_embedding
from ..utils.lattice_mic import fractional_minimum_image
from ..structures.connectivity import resolve_bond_role
from ..structures.crystal import _structure_hash
from ..constants.config import (
    CELL_TRANSFORM_RIGID_TOLERANCE_A,
    KEY_ATOM_ID,
    KEY_FRAC_X,
    KEY_FRAC_Y,
    KEY_FRAC_Z,
)

_DERIVED_FRACTIONAL_KEYS = {KEY_FRAC_X, KEY_FRAC_Y, KEY_FRAC_Z}

__all__ = ["CellIntegrityReport", "check_cell_integrity"]


@dataclass
class CellIntegrityReport:
    """Machine-readable result of a periodic-cell audit."""

    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "checks": {key: bool(value) for key, value in self.checks.items()},
            "details": self.details,
        }


def _inventory(crystal) -> list[tuple[str, int]]:
    return sorted(
        (str(molecule.get_chemical_formula()), len(molecule))
        for molecule in crystal.molecules
    )


def _topology_matches(before, after) -> bool:
    """Compare molecular graphs exactly, including element labels.

    ``graph_invariant`` is only a pre-filter: non-isomorphic graphs can share
    the same degree and element inventory.  Integrity validation is a
    correctness gate, so use a full isomorphism check and consume each target
    molecule at most once when identical molecules are present.
    """
    if len(before.molecules) != len(after.molecules):
        return False

    def node_match(left, right):
        return left.get("symbol") == right.get("symbol")

    remaining = list(after.molecules)
    for source in before.molecules:
        match_index = None
        for index, target in enumerate(remaining):
            if len(source) != len(target):
                continue
            if nx.is_isomorphic(
                source.graph,
                target.graph,
                node_match=node_match,
            ):
                match_index = index
                break
        if match_index is None:
            return False
        remaining.pop(match_index)
    return not remaining


def _identity_topology(crystal) -> dict:
    """Return each molecule's bonds and roles, keyed by stable atom identity.

    The bonds come from the same records and graph that the rigid transform
    walks, not from a graph perceived from the coordinates.
    """
    lattice = np.asarray(crystal.lattice, dtype=float)
    topology = {}
    for molecule in crystal.molecules:
        working = molecule.copy()
        positions, bonds = finite_embedding(working, lattice, crystal.pbc)
        ids = [str(value) for value in working.arrays[KEY_ATOM_ID]]
        symbols = working.get_chemical_symbols()
        topology[frozenset(ids)] = {
            (
                frozenset((ids[left], ids[right])),
                resolve_bond_role(
                    None if record is None else record.get("role"),
                    symbols[left],
                    symbols[right],
                    float(np.linalg.norm(positions[right] - positions[left])),
                ),
            )
            for left, right, record in bonds
        }
    return topology


def _identity_topology_matches(before, after) -> bool:
    if len(before.molecules) != len(after.molecules):
        return False
    try:
        return _identity_topology(before) == _identity_topology(after)
    except ValueError:
        return False


def _metadata_array_equal(before, after) -> bool:
    """Compare metadata arrays, preserving NaN missing-value semantics.

    CIF readers use NaN for missing numeric values (for example, an absent
    atomic displacement parameter).  ``np.array_equal`` treats NaNs at the
    same position as different by default, which would make an identity cell
    transform look like it changed metadata.  Limit ``equal_nan`` to arrays
    with numeric dtypes; string and object metadata must retain ordinary
    equality semantics.
    """
    left = np.asarray(before)
    right = np.asarray(after)
    if left.shape != right.shape:
        return False
    numeric = np.issubdtype(left.dtype, np.number) and np.issubdtype(
        right.dtype, np.number
    )
    if numeric:
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def _metadata_arrays_match(before, after) -> bool:
    if len(before.molecules) != len(after.molecules):
        return False
    for old, new in zip(before.molecules, after.molecules):
        ignored = {"positions", "numbers", "image_shift"} | _DERIVED_FRACTIONAL_KEYS
        old_keys = set(old.arrays) - ignored
        new_keys = set(new.arrays) - ignored
        if old_keys != new_keys:
            return False
        for key in old_keys:
            if key in {"positions", "numbers", "image_shift"}:
                continue
            if not _metadata_array_equal(old.arrays[key], new.arrays[key]):
                return False
    if set(before.extra_arrays) != set(after.extra_arrays):
        return False
    return all(
        _metadata_array_equal(before.extra_arrays[key], after.extra_arrays[key])
        for key in before.extra_arrays
    )


def _rigid_com_drift(reference, crystal, *, wrapped: bool) -> dict[str, float] | None:
    """Measure fractional-COM drift and intramolecular change against a source.

    Molecules and atoms are paired by stable atom identity, and the target is
    read from its coordinates alone.  Returns ``None`` when they cannot be
    paired.
    """

    def by_identity(molecule):
        return {str(value): i for i, value in enumerate(molecule.arrays[KEY_ATOM_ID])}

    targets = {frozenset(by_identity(m)): m for m in crystal.molecules}
    if len(targets) != len(reference.molecules) or len(crystal.molecules) != len(targets):
        return None

    source_lattice = np.asarray(reference.lattice, dtype=float)
    target_lattice = np.asarray(crystal.lattice, dtype=float)
    periodic = np.asarray(crystal.pbc, dtype=bool)
    fractional_residual = cartesian_residual = vector_change = 0.0
    for source in reference.molecules:
        source_ids = by_identity(source)
        target = targets.get(frozenset(source_ids))
        if target is None or len(target) != len(source):
            return None
        if not len(source):
            continue
        target_ids = by_identity(target)
        order = [target_ids[atom_id] for atom_id in source_ids]
        try:
            before, _ = finite_embedding(source.copy(), source_lattice, reference.pbc)
        except ValueError:
            return None
        after = np.asarray(target.get_positions(), dtype=float)[order]
        masses = np.asarray(source.get_masses(), dtype=float)

        delta = np.average(after, axis=0, weights=masses) @ np.linalg.inv(
            target_lattice
        ) - np.average(before, axis=0, weights=masses) @ np.linalg.inv(source_lattice)
        if wrapped:
            delta = fractional_minimum_image(delta, target_lattice, periodic)
        fractional_residual = max(fractional_residual, float(np.abs(delta).max()))
        cartesian_residual = max(
            cartesian_residual, float(np.linalg.norm(delta @ target_lattice))
        )

        # Every pairwise vector change is a difference of two displacements.
        moved = after - before
        for row in moved:
            vector_change = max(
                vector_change, float(np.linalg.norm(moved - row, axis=1).max())
            )
    return {
        "max_fractional_com_residual": fractional_residual,
        "max_com_residual_A": cartesian_residual,
        "max_intramolecular_vector_change_A": vector_change,
    }


def _contact_report(crystal) -> dict[str, Any]:
    """Report periodic contacts inside summed covalent radii, without repair."""
    from ..operations.chemical_edit import periodic_clash_diagnostics

    try:
        contacts = periodic_clash_diagnostics(crystal)
    except ValueError as error:
        return {"available": False, "reason": str(error)}
    return {
        "available": True,
        "count": len(contacts),
        "min_distance_A": min((item["distance_A"] for item in contacts), default=None),
        "pairs": list(contacts),
    }


def check_cell_integrity(crystal, reference=None, *, centroid_tolerance: float = 1e-8) -> CellIntegrityReport:
    """Audit a crystal's lattice, molecular images, topology, and provenance.

    If ``reference`` is supplied, inventory, topology, and arbitrary per-atom
    arrays are compared against it.  This is the recommended postcondition
    check for :meth:`MolecularCrystal.transform_cell`.

    For a ``rigid_fractional_com`` transform, ``details["contacts"]`` lists
    atom pairs closer than their summed covalent radii, including periodic
    self-images.  They describe packing feasibility and do not fail the audit.
    With ``reference``, the audit also checks the mass-weighted fractional
    centres of mass and every intramolecular vector against the source.
    """
    lattice = np.asarray(crystal.lattice, dtype=float)
    shape_ok = bool(lattice.shape == (3, 3) and np.all(np.isfinite(lattice)))
    determinant = float(np.linalg.det(lattice)) if shape_ok else 0.0
    nonsingular = abs(determinant) > 1e-10
    right_handed = determinant > 0
    pbc = tuple(bool(value) for value in crystal.pbc)
    pbc_ok = bool(len(pbc) == 3)

    centroid_rows: list[list[float]] = []
    centroids_inside = True
    if shape_ok and nonsingular:
        inverse = np.linalg.inv(lattice)
        periodic = np.asarray(pbc, dtype=bool)
        for molecule in crystal.molecules:
            centroid = molecule.get_positions().mean(axis=0) if len(molecule) else np.zeros(3)
            fractional = centroid @ inverse
            centroid_rows.append([float(value) for value in fractional])
            if np.any(fractional[periodic] < -centroid_tolerance) or np.any(
                fractional[periodic] >= 1.0 + centroid_tolerance
            ):
                centroids_inside = False
    else:
        centroids_inside = False

    seam_contact_count = 0
    try:
        atoms = crystal.to_ase()
        if len(atoms) and shape_ok and nonsingular and any(pbc):
            _, _, _, shifts = neighbor_list("ijdS", atoms, cutoff=3.0)
            seam_contact_count = int(np.count_nonzero(np.any(np.asarray(shifts) != 0, axis=1)))
    except Exception:
        # Contact reporting is diagnostic; lattice and inventory checks remain
        # authoritative when a third-party Atoms implementation is incomplete.
        seam_contact_count = 0

    # ``wrap_mode='none'`` deliberately preserves an unwrapped molecular
    # embedding.  A centroid outside the primary cell is then valid output,
    # so the in-cell check must be informational rather than a failure gate.
    transform = getattr(crystal, "metadata", {}).get("cell_transform")
    allows_unwrapped = (
        isinstance(transform, dict) and transform.get("wrap_mode") == "none"
    )
    checks = {
        "lattice_shape": shape_ok,
        "lattice_nonsingular": nonsingular,
        "lattice_right_handed": right_handed,
        "pbc_flags": pbc_ok,
        "molecule_centroids_in_cell": (
            True if allows_unwrapped else centroids_inside
        ),
    }
    details: dict[str, Any] = {
        "determinant_A3": determinant,
        "pbc": list(pbc),
        "centroids_fractional": centroid_rows,
        "centroids_wrapping_required": not allows_unwrapped,
        "molecule_inventory": _inventory(crystal),
        "seam_contact_count": seam_contact_count,
        "output_hash": _structure_hash(crystal),
    }

    if isinstance(transform, dict):
        expected_hash = transform.get("output_hash")
        checks["transform_provenance"] = expected_hash in {None, details["output_hash"]}
        if reference is not None and transform.get("source_hash") is not None:
            checks["input_provenance"] = transform["source_hash"] == _structure_hash(reference)
        details["cell_transform"] = transform

    rigid_com = (
        isinstance(transform, dict)
        and transform.get("position_mode") == "rigid_fractional_com"
        and nonsingular
    )
    if reference is not None:
        checks["molecular_inventory"] = _inventory(reference) == details["molecule_inventory"]
        matches = _identity_topology_matches if rigid_com else _topology_matches
        checks["topology"] = matches(reference, crystal)
        checks["per_atom_metadata"] = _metadata_arrays_match(reference, crystal)
        details["input_hash"] = _structure_hash(reference)

    if rigid_com:
        details["contacts"] = _contact_report(crystal)
        if reference is not None:
            drift = _rigid_com_drift(
                reference, crystal, wrapped=transform.get("wrap_mode") != "none"
            )
            checks["fractional_com"] = drift is not None and (
                drift["max_com_residual_A"] <= CELL_TRANSFORM_RIGID_TOLERANCE_A
            )
            checks["intramolecular_vectors"] = drift is not None and (
                drift["max_intramolecular_vector_change_A"]
                <= CELL_TRANSFORM_RIGID_TOLERANCE_A
            )
            details["rigid_fractional_com"] = drift

    return CellIntegrityReport(passed=all(checks.values()), checks=checks, details=details)
