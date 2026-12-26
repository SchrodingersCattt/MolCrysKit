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
from molcrys_kit.constants.config import KEY_LABEL, KEY_OCCUPANCY

EDITS = ("disorder", "add-h", "desolvate", "slab")
# CIF writers round fractional coordinates; 0.01 Angstrom is far above that
# rounding and far below any deliberate displacement.
UNMOVED_TOLERANCE = 0.01
# Requested gaps and thicknesses are lower bounds; allow the same rounding.
LENGTH_TOLERANCE = 0.01
# Atoms named in a message; the report's ``items`` hold all of them.
_SHOWN = 5
_REPEAT = (
    "running the same command again will not change this result; "
    "change the input or the options"
)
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
    checks: list[dict[str, Any]] = field(default_factory=list)
    measured: dict[str, Any] = field(default_factory=dict)
    # What another run of the command would do; shown when a check failed.
    repeat: str = _REPEAT

    @property
    def passed(self) -> bool:
        """True when no check failed. Warnings do not fail the report."""
        return all(check["status"] != "failed" for check in self.checks)

    def add(
        self, name: str, ok: bool, message: str, *, warn: bool = False, items=()
    ) -> None:
        """Record one check; ``items`` name the atoms concerned, one line each."""
        status = "passed" if ok else "warning" if warn else "failed"
        check: dict[str, Any] = {"name": name, "status": status, "message": message}
        if items:
            check["items"] = list(items)
        self.checks.append(check)

    def skip(self, name: str, message: str) -> None:
        self.checks.append({"name": name, "status": "skipped", "message": message})

    def _names(self, *statuses: str) -> list[str]:
        return [c["name"] for c in self.checks if c["status"] in statuses]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""
        return {
            "schema": "mck.edit_check/v1",
            "edit": self.edit,
            "passed": self.passed,
            "checked": self._names("passed", "warning", "failed"),
            "checks": self.checks,
            "measured": self.measured,
            "not_checked": _OPEN[self.edit],
            **({} if self.passed else {"repeat": self.repeat}),
        }

    def summary(self) -> str:
        """Return the outcome, one line per check, then the measured values."""
        icon = {"passed": "ok  ", "warning": "warn", "failed": "FAIL", "skipped": "skip"}
        done = self._names("passed", "warning", "failed")
        failed, warned = self._names("failed"), self._names("warning")
        if failed:
            outcome = f"FAILED {len(failed)} of {len(done)} checks: {', '.join(failed)}"
        elif warned:
            outcome = f"passed, {len(warned)} of {len(done)} checks with a warning"
        else:
            outcome = f"passed all {len(done)} checks"
        lines = [f"Edit check ({self.edit}): {outcome}"]
        for check in self.checks:
            lines.append(f"  {icon[check['status']]} {check['name']}: {check['message']}")
            items = check.get("items", [])
            if check["status"] != "passed":
                lines += [f"         {item}" for item in items[:_SHOWN]]
                if len(items) > _SHOWN:
                    lines.append(f"         ... and {len(items) - _SHOWN} more")
        lines += [f"  {key} = {value}" for key, value in self.measured.items()]
        lines.append(f"  not checked: {_OPEN[self.edit]}")
        if failed:
            lines.append(f"  {self.repeat}")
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


def _names(symbols, labels, positions, lattice) -> list[str]:
    """Label, element and fractional position of every atom."""
    places = (np.asarray(positions).reshape(-1, 3) @ np.linalg.inv(lattice)) % 1.0
    names = []
    for symbol, label, (x, y, z) in zip(symbols, map(str, labels), places):
        name = label if label.startswith(symbol) else f"{symbol} {label}".strip()
        names.append(f"{name} at ({x:.3f}, {y:.3f}, {z:.3f})")
    return names


def _site_names(crystal) -> list[str]:
    """Names in the order of :func:`_atoms`."""
    symbols, labels, positions = [], [], []
    for molecule in crystal.molecules:
        symbols.extend(molecule.get_chemical_symbols())
        labels.extend(molecule.arrays.get(KEY_LABEL, [""] * len(molecule)))
        positions.extend(molecule.get_positions())
    return _names(symbols, labels, positions, np.asarray(crystal.lattice, dtype=float))


def _sanity_names(crystal) -> list[str]:
    """Names in the atom order of ``to_ase()``, which ``sanity_check`` uses."""
    atoms = crystal.to_ase()
    labels = atoms.arrays.get(KEY_LABEL, [""] * len(atoms))
    return _names(
        atoms.get_chemical_symbols(), labels, atoms.get_positions(), atoms.cell.array
    )


def _occupancy_items(names, positions, occupancy, lattice, undecided) -> list[str]:
    """One line per partly occupied atom, with the reason where it is known."""
    known = [
        (np.asarray(place, dtype=float), entry["reason"])
        for entry in undecided
        for place in entry["positions"]
    ]
    inverse = np.linalg.inv(lattice)
    items = []
    for n in np.flatnonzero(occupancy < 1.0):
        reason = "the file does not say what takes its place"
        for place, why in known:
            delta = positions[n] @ inverse - place
            distance = np.linalg.norm((delta - np.round(delta)) @ lattice)
            if distance <= UNMOVED_TOLERANCE:
                reason = why
                break
        items.append(f"{names[n]}, occupancy {occupancy[n]:.4g}: {reason}")
    return items


def _sanity_items(result, names) -> list[str]:
    """The atoms a failed sanity check is about."""
    details = result.details
    items = []
    for i, j, distance in details.get("pairs", ()):
        items.append(f"{names[i]} - {names[j]}: {distance:.2f} A apart")
    for contact in details.get("contacts", ()):
        i, j = contact["pair"][:2]
        least = contact.get("floor_A", contact.get("cutoff_A"))
        items.append(
            f"{names[i]} - {names[j]}: {contact['distance_A']:.2f} A apart, "
            f"at least {least:.2f} A expected"
        )
    for index in details.get("isolated_indices", ()):
        items.append(f"{names[index]}: bonded to nothing")
    for bad in details.get("violations", ()):
        expected = bad["expected"]
        most = "at most " if expected["mode"] == "max" else ""
        items.append(
            f"{names[bad['atom']]}: {bad['degree']} bonds, {most}{expected['value']} expected"
        )
    for bond in details.get("out_of_range", ()):
        i, j = bond["pair"]
        items.append(
            f"{names[i]} - {names[j]}: bond of {bond['distance']:.2f} A, "
            f"about {bond['expected']:.2f} A expected"
        )
    return items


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


def _match(source, target, lattice) -> tuple[list[int], list[int]]:
    """Source atoms without a target partner, and target atoms used twice."""
    symbols, positions = source
    other_symbols, other_positions = target
    inverse = np.linalg.inv(lattice)
    missing: list[int] = []
    used: Counter = Counter()
    for symbol in set(symbols):
        pool = np.flatnonzero(other_symbols == symbol)
        for atom in np.flatnonzero(symbols == symbol):
            if not len(pool):
                missing.append(int(atom))
                continue
            delta = (other_positions[pool] - positions[atom]) @ inverse
            # Rounding finds the nearest image for displacements this small.
            distance = np.linalg.norm((delta - np.round(delta)) @ lattice, axis=1)
            nearest = int(np.argmin(distance))
            if distance[nearest] > UNMOVED_TOLERANCE:
                missing.append(int(atom))
            else:
                used[int(pool[nearest])] += 1
    doubled = [atom for atom, count in used.items() for _ in range(count - 1)]
    return sorted(missing), sorted(doubled)


def _check_unmoved(
    report: EditReport, name: str, source, target, lattice, names, other_names, lost: str
) -> None:
    missing, doubled = _match(source, target, lattice)
    if missing or doubled:
        message = f"{len(missing)} atom(s) moved or missing, {len(doubled)} written twice"
    else:
        message = f"all {len(source[0])} atoms coincide within {UNMOVED_TOLERANCE} A"
    items = [f"{names[i]}: {lost}" for i in missing]
    items += [f"{other_names[i]}: written twice" for i in doubled]
    report.add(name, not missing and not doubled, message, items=items)


# What the resolver's findings are about, by their ``check``.
_ANGLES = ("geometry", "narrow_angle", "unlisted_bond", "mixed_occupancy")


def _check_disorder(report, before, after, crystal, names, findings) -> None:
    """Cell content, whole molecules, geometry and one H per hydrogen bond."""
    from molcrys_kit.analysis.disorder.composition_check import describe
    from molcrys_kit.analysis.disorder.replica_checks import shared_hydrogen_bonds

    wrong, open_ended = [], []
    for symbol in sorted(set(before[0])):
        listed = float(before[1][before[0] == symbol].sum())
        written = float(after[1][after[0] == symbol].sum())
        if abs(listed - written) >= 1.0 - 1e-6:
            line = f"{symbol}: {written:.4g} per cell, the occupancies of the input add up to {listed:.4g}"
            # Solvent of 1.4 molecules per cell comes out as one or as two.
            whole = abs(listed - round(listed)) <= 0.05
            (wrong if whole else open_ended).append(line)
    report.add(
        "cell_content",
        not wrong and not open_ended,
        "element counts differ from the input"
        if wrong
        else "the occupancies give no whole number of some elements"
        if open_ended
        else "every element adds up to the occupancies of the input",
        items=wrong + open_ended,
        warn=not wrong,
    )

    lone = []
    start = 0
    for molecule in crystal.molecules:
        if len(molecule) == 1 and molecule.get_chemical_symbols()[0] in ("H", "D"):
            lone.append(f"{names[start]}: an H without a molecule")
        start += len(molecule)
    known = findings is not None
    ours = [f for f in findings or () if f.get("cause") == "resolver"]
    broken = [
        describe(f)
        for f in ours
        if f["check"] in ("molecule", "hydrogen", "centre", "fragment", "lost")
    ]
    if known or lone:
        report.add(
            "whole_molecules",
            not lone and not broken,
            "incomplete or unexpected molecules" if lone or broken else "no atom is missing or left over",
            items=lone + broken,
        )
    else:
        report.skip("whole_molecules", "only the command that resolves the disorder can compare with the CIF")
    if known:
        bent = [describe(f) for f in ours if f["check"] in _ANGLES]
        report.add(
            "bonds_and_angles",
            not bent,
            "atoms joined or placed unlike the CIF says" if bent else "as the CIF lists them",
            items=bent,
        )
    else:
        report.skip("bonds_and_angles", "only the command that resolves the disorder can compare with the CIF")

    atoms = crystal.to_ase()
    in_order = _sanity_names(crystal)
    pairs = shared_hydrogen_bonds(
        atoms.get_positions(), atoms.get_chemical_symbols(), atoms.cell.array, crystal.pbc
    )
    report.add(
        "one_h_per_hydrogen_bond",
        not pairs,
        f"{len(pairs)} hydrogen bond(s) hold two H" if pairs else "no O, N, F contact holds two H",
        items=[f"{in_order[i]} - {in_order[j]}: {d:.2f} A apart" for i, j, d in pairs],
    )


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
    undecided=(),
    findings=None,
    repeat: str | None = None,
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
    undecided : sequence of dict, optional
        ``disorder_provenance.partial_sites`` of the replica that was written.
        It gives the reason for each occupancy below one.
    findings : sequence of dict, optional
        ``composition_findings`` and ``geometry_findings`` of the replica, for
        what only the resolver can judge (molecules and angles against the CIF).
    repeat : str, optional
        What another run would do, when it is not the same result again.

    Returns
    -------
    EditReport
        Checks, measured values and the decisions left to the caller.
    """
    if edit not in EDITS:
        raise ValueError(f"Unknown edit {edit!r}; choose from {', '.join(EDITS)}")
    report = EditReport(edit, repeat=repeat or _REPEAT)
    symbols, positions, occupancy = _atoms(after)
    old_symbols, old_positions, old_occupancy = _atoms(before)
    partial = int((occupancy < 1.0).sum())
    names, old_names = _site_names(after), _site_names(before)
    report.add(
        "full_occupancy",
        partial == 0,
        f"{partial} of {len(symbols)} sites partly occupied"
        if partial
        else f"all {len(symbols)} sites have occupancy 1",
        items=_occupancy_items(
            names, positions, occupancy, np.asarray(after.lattice, dtype=float), undecided
        ),
    )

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
            _check_unmoved(report, "input_atoms_kept", (old_symbols, old_positions), (symbols, positions), lattice,
                           old_names, names, "moved or missing in the result")
            heavy = lambda s: int((s != "H").sum())  # noqa: E731
            report.add("no_heavy_atom_added", heavy(symbols) == heavy(old_symbols),
                       f"{heavy(old_symbols)} -> {heavy(symbols)} non-hydrogen atoms")
            report.measured["hydrogens_added"] = int((symbols == "H").sum() - (old_symbols == "H").sum())
            report.add("components_not_joined", len(after.molecules) == len(before.molecules),
                       f"{len(before.molecules)} -> {len(after.molecules)} components")
        else:
            _check_unmoved(report, "atoms_from_input", (symbols, positions), (old_symbols, old_positions), lattice,
                           names, old_names, "not at a position of the input")
        if edit == "disorder":
            always = old_occupancy >= 1.0
            _check_unmoved(report, "ordered_atoms_kept", (old_symbols[always], old_positions[always]),
                           (symbols, positions), lattice,
                           [n for n, full in zip(old_names, always) if full], names,
                           "fully occupied in the input, moved or missing in the result")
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

    if edit == "disorder":
        _check_disorder(
            report, (old_symbols, old_occupancy), (symbols, occupancy), after, names, findings
        )

    # A complaint the ordered input already had is not caused by the edit.
    inherited = set()
    if ordered_input:
        inherited = {result.name for result in sanity_check(before).failed()}
    # Neither can an edit add hydrogen that the input does not list.
    if edit != "add-h" and "H" not in old_symbols:
        inherited.add("hydrogen_presence")
    sanity_names = _sanity_names(after)
    for result in sanity_check(after).results:
        name = f"sanity:{result.name}"
        if result.status == "skipped":
            report.skip(name, result.message)
            continue
        ok = result.status != "failed"
        old = result.name in inherited
        report.add(
            name,
            ok,
            result.message + (" (the input has this too)" if old and not ok else ""),
            warn=old,
            items=() if ok else _sanity_items(result, sanity_names),
        )
    return report


__all__ = ["EDITS", "EditReport", "check_edit"]
