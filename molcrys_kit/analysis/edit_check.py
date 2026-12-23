"""Compare a written structure with the structure it was made from.

The report says what the edit was supposed to leave alone (atoms, whole
components) and what it was asked to reach (vacuum, thickness, full
occupancy), and lists what it does not decide. It uses the same molecule
perception and ``sanity_check`` as the rest of the package and adds no
chemical threshold of its own.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from molcrys_kit.analysis.sanity_check import sanity_check
from molcrys_kit.constants.config import KEY_OCCUPANCY

EDITS = ("disorder", "add-h", "desolvate", "slab")
# CIF writers round fractional coordinates; 0.01 Angstrom is far above that
# rounding and far below any deliberate displacement.
UNMOVED_TOLERANCE = 0.01
# Requested gaps and thicknesses are lower bounds; allow the same rounding.
LENGTH_TOLERANCE = 0.01
_OPEN = {
    "disorder": "whether this ordered model is the dominant state",
    "add-h": "protonation state, tautomer and total charge",
    "desolvate": "whether the selected species are the ones you meant, and residual charge",
    "slab": "termination, surface energy and which depth to expose",
}


@dataclass
class EditReport:
    """Outcome of :func:`check_edit`."""

    edit: str
    checks: list[dict[str, str]] = field(default_factory=list)
    measured: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """True when no check failed. Warnings do not fail the report."""
        return all(check["status"] != "failed" for check in self.checks)

    def add(self, name: str, ok: bool, message: str, *, warn: bool = False) -> None:
        status = "passed" if ok else "warning" if warn else "failed"
        self.checks.append({"name": name, "status": status, "message": message})

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""
        return {
            "schema": "mck.edit_check/v1",
            "edit": self.edit,
            "passed": self.passed,
            "checks": self.checks,
            "measured": self.measured,
            "not_checked": _OPEN[self.edit],
        }

    def summary(self) -> str:
        """Return one line per check, then the measured values."""
        icon = {"passed": "ok  ", "warning": "warn", "failed": "FAIL"}
        lines = [f"Edit check ({self.edit}): {'passed' if self.passed else 'FAILED'}"]
        lines += [f"  {icon[c['status']]} {c['name']}: {c['message']}" for c in self.checks]
        lines += [f"  {key} = {value}" for key, value in self.measured.items()]
        lines.append(f"  not checked: {_OPEN[self.edit]}")
        return "\n".join(lines)


def _atoms(crystal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    symbols, positions, occupancies = [], [], []
    for molecule in crystal.molecules:
        symbols.extend(molecule.get_chemical_symbols())
        positions.append(molecule.get_positions())
        occupancies.extend(molecule.arrays.get(KEY_OCCUPANCY, np.ones(len(molecule))))
    return (
        np.array(symbols),
        np.concatenate(positions) if positions else np.empty((0, 3)),
        np.array(occupancies, dtype=float),
    )


def _component_key(molecule) -> tuple[str, str]:
    graph = nx.Graph()
    graph.add_nodes_from((n, {"symbol": d["symbol"]}) for n, d in molecule.graph.nodes(data=True))
    graph.add_edges_from(molecule.graph.edges())
    digest = nx.weisfeiler_lehman_graph_hash(graph, node_attr="symbol")
    return molecule.get_chemical_formula(mode="hill"), digest


def _components(crystal) -> Counter:
    return Counter(_component_key(molecule) for molecule in crystal.molecules)


def _by_formula(components: Counter) -> dict[str, int]:
    totals: Counter = Counter()
    for (formula, _), count in components.items():
        totals[formula] += count
    return dict(sorted(totals.items()))


def _match(source, target, lattice) -> tuple[int, int]:
    """Count source atoms without a target partner, and target atoms used twice."""
    symbols, positions = source
    other_symbols, other_positions = target
    inverse = np.linalg.inv(lattice)
    missing = 0
    used: Counter = Counter()
    for symbol in set(symbols):
        pool = np.flatnonzero(other_symbols == symbol)
        for position in positions[symbols == symbol]:
            if not len(pool):
                missing += 1
                continue
            delta = (other_positions[pool] - position) @ inverse
            # Rounding finds the nearest image for displacements this small.
            distance = np.linalg.norm((delta - np.round(delta)) @ lattice, axis=1)
            nearest = int(np.argmin(distance))
            if distance[nearest] > UNMOVED_TOLERANCE:
                missing += 1
            else:
                used[int(pool[nearest])] += 1
    return missing, sum(count - 1 for count in used.values())


def _check_unmoved(report: EditReport, name: str, source, target, lattice) -> None:
    missing, doubled = _match(source, target, lattice)
    if missing or doubled:
        message = f"{missing} atom(s) moved or missing, {doubled} written twice"
    else:
        message = f"all {len(source[0])} atoms coincide within {UNMOVED_TOLERANCE} A"
    report.add(name, not missing and not doubled, message)


def _slab_extent(crystal, positions) -> tuple[float, float]:
    """Occupied span and empty gap along the normal of the a-b plane."""
    lattice = np.asarray(crystal.lattice, dtype=float)
    normal = np.cross(lattice[0], lattice[1])
    height = abs(float(np.dot(normal, lattice[2]))) / float(np.linalg.norm(normal))
    depth = np.sort((positions @ np.linalg.inv(lattice))[:, 2] % 1.0)
    gaps = np.diff(np.append(depth, depth[0] + 1.0)) * height
    gap = float(gaps.max())
    return height - gap, gap


def _same_plane(bulk_lattice, slab_lattice, miller) -> tuple[bool, float]:
    """Whether the slab a and b are lattice vectors of the requested bulk plane."""
    from molcrys_kit.operations.surface import get_surface_basis

    basis = (np.asarray(get_surface_basis(*miller, bulk_lattice), dtype=float).T @ bulk_lattice)[:2]
    metric = basis @ basis.T
    pair = np.asarray(slab_lattice, dtype=float)[:2]
    wanted = pair @ pair.T
    ratio = float(np.sqrt(np.linalg.det(wanted) / np.linalg.det(metric)))
    # Each coefficient of a vector of length L is at most L / (spacing of the plane lattice).
    reach = np.sqrt(np.diag(np.linalg.inv(metric)) * wanted.diagonal().max())
    axes = [np.arange(-int(np.ceil(r)), int(np.ceil(r)) + 1) for r in reach]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    lengths = np.sqrt(np.einsum("ij,jk,ik->i", grid, metric, grid))
    target = np.sqrt(wanted.diagonal())
    first = grid[np.abs(lengths - target[0]) < LENGTH_TOLERANCE]
    second = grid[np.abs(lengths - target[1]) < LENGTH_TOLERANCE]
    if not len(first) or not len(second):
        return False, ratio
    products = first @ metric @ second.T
    allowed = LENGTH_TOLERANCE * (target[0] + target[1])
    return bool((np.abs(products - wanted[0, 1]) < allowed).any()), ratio


def check_edit(
    before,
    after,
    edit: str,
    *,
    miller: tuple[int, int, int] | None = None,
    vacuum: float | None = None,
    min_thickness: float | None = None,
) -> EditReport:
    """Check an edited crystal against the crystal it was made from.

    Parameters
    ----------
    before, after : MolecularCrystal
        The input and the written result. Read ``after`` back from its file, so
        that the report covers what was actually written.
    edit : {"disorder", "add-h", "desolvate", "slab"}
        What was done. It decides which atoms and components must be unchanged.
    miller : tuple of int, optional
        Requested plane of a slab, in the axes of ``before``.
    vacuum, min_thickness : float, optional
        Requested lower bounds of a slab in Angstrom.

    Returns
    -------
    EditReport
        Checks, measured values and the decisions left to the caller.
    """
    if edit not in EDITS:
        raise ValueError(f"Unknown edit {edit!r}; choose from {', '.join(EDITS)}")
    report = EditReport(edit)
    symbols, positions, occupancy = _atoms(after)
    old_symbols, old_positions, old_occupancy = _atoms(before)
    partial = int((occupancy < 1.0).sum())
    report.add("full_occupancy", partial == 0, f"{partial} partially occupied site(s) written")

    components = _components(after)
    ordered_input = bool((old_occupancy >= 1.0).all())
    known = _components(before) if ordered_input else None
    report.measured["atoms"] = len(symbols)
    report.measured["components"] = _by_formula(components)

    if edit != "slab":
        same_cell = np.allclose(before.lattice, after.lattice, atol=1e-3)
        report.add("same_cell", same_cell, "cell unchanged" if same_cell else "cell differs from the input")
        lattice = np.asarray(before.lattice, dtype=float)
        if not same_cell:
            pass
        elif edit == "add-h":
            _check_unmoved(report, "input_atoms_kept", (old_symbols, old_positions), (symbols, positions), lattice)
            heavy = lambda s: int((s != "H").sum())  # noqa: E731
            report.add("no_heavy_atom_added", heavy(symbols) == heavy(old_symbols),
                       f"{heavy(old_symbols)} -> {heavy(symbols)} non-hydrogen atoms")
            report.measured["hydrogens_added"] = int((symbols == "H").sum() - (old_symbols == "H").sum())
            report.add("components_not_joined", len(after.molecules) == len(before.molecules),
                       f"{len(before.molecules)} -> {len(after.molecules)} components")
        else:
            _check_unmoved(report, "atoms_from_input", (symbols, positions), (old_symbols, old_positions), lattice)
        if edit == "disorder":
            always = old_occupancy >= 1.0
            _check_unmoved(report, "ordered_atoms_kept", (old_symbols[always], old_positions[always]),
                           (symbols, positions), lattice)
        if edit == "desolvate" and known is not None:
            foreign = components - known
            report.add("whole_components_kept", not foreign,
                       f"not in the input: {_by_formula(foreign)}" if foreign else "every kept component is intact")
            removed = known - components
            report.measured["removed"] = _by_formula(removed)
            report.add("something_removed", bool(removed), f"removed {_by_formula(removed)}")
    else:
        if known is not None:
            foreign = {key: n for key, n in components.items() if key not in known}
            report.add("whole_components_kept", not foreign,
                       f"cut or joined: {_by_formula(Counter(foreign))}" if foreign else "every component is intact")
        thickness, gap = _slab_extent(after, positions)
        report.measured["thickness_A"] = round(thickness, 3)
        report.measured["vacuum_A"] = round(gap, 3)
        if vacuum is not None:
            report.add("vacuum", gap >= vacuum - LENGTH_TOLERANCE, f"{gap:.2f} A empty, {vacuum:g} A requested")
        if min_thickness is not None:
            report.add("thickness", thickness >= min_thickness - LENGTH_TOLERANCE,
                       f"{thickness:.2f} A occupied, {min_thickness:g} A requested")
        if miller is not None:
            ok, ratio = _same_plane(np.asarray(before.lattice, dtype=float), after.lattice, miller)
            report.measured["in_plane_area_ratio"] = round(ratio, 3)
            report.add("plane", ok, f"a and b {'span' if ok else 'do not fit'} the {tuple(miller)} plane of the input")

    # A complaint the ordered input already had is not caused by the edit.
    inherited = set()
    if ordered_input:
        inherited = {result.name for result in sanity_check(before).failed()}
    for result in sanity_check(after).results:
        if result.status == "failed":
            old = result.name in inherited
            report.add(f"sanity:{result.name}", False,
                       result.message + (" (the input has this too)" if old else ""), warn=old)
    if not any(check["name"].startswith("sanity:") for check in report.checks):
        report.add("sanity", True, "clashes, contacts, bonds and valence pass")
    return report


__all__ = ["EDITS", "EditReport", "check_edit"]
