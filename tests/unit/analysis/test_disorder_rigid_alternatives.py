"""The resolver chooses whole alternatives and never part of one.

The oracle is independent of the solver: every anion of a resolved cell is
complete, its ligands come from one configuration, and their angles are those
of the polyhedron.
"""

from __future__ import annotations

import logging
import os
from collections import Counter

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites as order,
)
from molcrys_kit.analysis.disorder import graph as graph_module
from molcrys_kit.analysis.disorder import process as process_module
from molcrys_kit.analysis.disorder import group_disorder
from molcrys_kit.analysis.disorder import solver as solver_module
from molcrys_kit.analysis.disorder._grouping_geometry import _CellList
from molcrys_kit.analysis.disorder.diagnostics import UnresolvedDisorderWarning

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")

# COD id, anion, count per cell: one entry per way the graph broke molecules.
COD_CASES = {
    "blank-valence-ClO4": (8100368, "ClO4", 4),
    "blank-special-position-BF4": (4327772, "BF4", 2),
    "blank-forced-tetrahedra-PF6": (4314166, "F6P", 4),
    "part-symmetry-clash-BF4": (4328024, "BF4", 6),
    "part-two-orientations-PF6": (2006788, "F6P", 4),
    "part-minor-on-mirror-BF4": (2226089, "BF4", 4),
    "conservation-half-half-PF6": (2205045, "F6P", 4),
    "coexisting-metal-disorder-BF4": (2205272, "BF4", 8),
}


def _cod(number: int) -> str:
    return os.path.join(DATA, f"cod_{number}_disorder.cif")


def _angles(molecule, lattice, centre: str) -> list[np.ndarray]:
    symbols = molecule.get_chemical_symbols()
    positions = molecule.get_positions()
    k = symbols.index(centre)
    arms = np.delete(positions, k, axis=0) - positions[k]
    frac = arms @ np.linalg.inv(lattice)
    arms = (frac - np.round(frac)) @ lattice
    arms /= np.linalg.norm(arms, axis=1)[:, None]
    cosines = np.clip(arms @ arms.T, -1.0, 1.0)
    return np.degrees(np.arccos(cosines[np.triu_indices(len(arms), 1)]))


def _assert_anions(crystal, formula: str, count: int) -> None:
    found = [m for m in crystal.molecules if m.get_chemical_formula() == formula]
    assert len(found) == count, Counter(
        m.get_chemical_formula() for m in crystal.molecules
    )
    centre = next(e for e in ("Cl", "P", "B") if e in formula)
    for molecule in found:
        angles = _angles(molecule, np.asarray(crystal.lattice), centre)
        if formula == "F6P":  # twelve right and three straight angles
            assert np.sum(angles < 110) == 12 and np.sum(angles > 150) == 3
        else:
            assert np.all((angles > 85) & (angles < 135)), angles


@pytest.mark.parametrize("name", COD_CASES)
def test_cod_anions_are_complete(name):
    number, formula, count = COD_CASES[name]
    _assert_anions(order(_cod(number))[0], formula, count)


@pytest.mark.parametrize(
    "name", ["blank-valence-ClO4", "blank-special-position-BF4"]
)
def test_negative_control_without_units(name, monkeypatch):
    """Without the units and the ligand count the same files lose ligands."""
    monkeypatch.setattr(graph_module, "apply_units", lambda *a, **k: None)
    # So does keeping the graph to what the occupancies allow: with a tolerance
    # this wide no pair of sites is released and no centre counts as crowded.
    monkeypatch.setitem(graph_module.DISORDER_CONFIG, "OCCUPANCY_SUM_TOLERANCE", 100.0)
    # The count of ligands per centre repairs these two files by itself.
    monkeypatch.setattr(solver_module, "complete_ligands", lambda _solver, kept: kept)
    # And so does listing whole orientations of an ion on a symmetry element.
    monkeypatch.setattr(process_module, "find_places", lambda *a: [])
    number, formula, count = COD_CASES[name]
    with pytest.raises(AssertionError):
        _assert_anions(order(_cod(number))[0], formula, count)


# ---------------------------------------------------------------------------
# Constructed models
# ---------------------------------------------------------------------------

_TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3**0.5
_OCTAHEDRON = np.vstack([np.eye(3), -np.eye(3)])


def _rotation(axis, degrees):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = np.radians(degrees)
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * (k @ k)


def _model(name):
    """``(centre element, ligand element, A, B, fixed atoms)`` in angstrom."""
    turn = _rotation([0.3, 0.5, 0.8], 50)
    if name in ("ClO4", "BF4", "SO4", "NH4"):
        centre, ligand, length = {
            "ClO4": ("Cl", "O", 1.43),
            "BF4": ("B", "F", 1.38),
            "SO4": ("S", "O", 1.47),
            "NH4": ("N", "H", 0.89),
        }[name]
        a = _TETRAHEDRON * length
        return centre, ligand, a, a @ turn.T, []
    if name == "PF6":
        a = _OCTAHEDRON * 1.60
        return "P", "F", a, a @ _rotation([1, 2, 3], 45).T, []
    # CF3: a rotor on an ordered C-C bond along z, two staggered settings.
    def ring(start):
        angles = np.radians(start + np.array([0, 120, 240]))
        return np.c_[
            1.26 * np.cos(angles), 1.26 * np.sin(angles), np.full(3, 0.45)
        ]

    return "C", "F", ring(0), ring(60), [("C", np.array([0.0, 0.0, -1.52]))]


def _write(path, name, weight, tagged):
    centre, ligand, a, b, fixed = _model(name)
    origin, edge = np.array([3.1, 3.4, 3.7]), 12.0
    rows = [("X1", centre, origin, 1.0, ".")]
    for n, (element, offset) in enumerate(fixed):
        rows.append((f"Y{n}", element, origin + offset, 1.0, "."))
    for letter, part, occupancy, group in (("A", a, weight, 1), ("B", b, 1 - weight, 2)):
        for n, offset in enumerate(part):
            rows.append(
                (
                    f"{ligand}{n}{letter}",
                    ligand,
                    origin + offset,
                    occupancy,
                    group if tagged else ".",
                )
            )
    text = ["data_model"]
    text += [f"_cell_length_{axis} {edge}" for axis in "abc"]
    text += [f"_cell_angle_{angle} 90" for angle in ("alpha", "beta", "gamma")]
    text += ["_symmetry_space_group_name_H-M 'P 1'", "loop_"]
    text += [
        f"_atom_site_{key}"
        for key in (
            "label",
            "type_symbol",
            "fract_x",
            "fract_y",
            "fract_z",
            "occupancy",
            "disorder_group",
        )
    ]
    for label, element, position, occupancy, group in rows:
        x, y, z = position / edge
        text.append(
            f"{label} {element} {x:.6f} {y:.6f} {z:.6f} {occupancy:.2f} {group}"
        )
    path.write_text("\n".join(text) + "\n")
    return [row[0] for row in rows]


@pytest.mark.parametrize("name", ["ClO4", "BF4", "PF6", "SO4", "CF3", "NH4"])
@pytest.mark.parametrize("weight", [0.5, 0.6])
@pytest.mark.parametrize("tagged", [False, True], ids=["blank", "part"])
def test_constructed_two_orientations(tmp_path, name, weight, tagged):
    labels = _write(tmp_path / "m.cif", name, weight, tagged)
    [(_crystal, kept)] = order(str(tmp_path / "m.cif"), return_kept_indices=True)
    kept_labels = {labels[i] for i in kept}
    _centre, ligand, a, _b, fixed = _model(name)
    chosen = {x for x in kept_labels if x[0] == ligand and x[-1] in "AB"}
    sets = [{f"{ligand}{n}{letter}" for n in range(len(a))} for letter in "AB"]
    if name == "NH4" and not tagged:
        # Hydrogen-only disorder keeps the resolver's own rotor rules.
        assert len(chosen) == 4
        return
    assert chosen in (sets if weight == 0.5 else sets[:1]), chosen
    assert len(kept_labels) == 1 + len(fixed) + len(a)


@pytest.mark.parametrize("name", ["ClO4", "BF4", "PF6", "SO4", "CF3"])
@pytest.mark.parametrize("weight", [0.5, 0.6])
def test_conservation_recovers_hidden_groups(tmp_path, name, weight):
    labels = _write(tmp_path / "m.cif", name, weight, tagged=False)
    grouping = group_disorder(tmp_path / "m.cif")
    found: dict = {}
    for site in grouping.sites:
        if site.alternative_id is not None:
            key = (site.assembly_id, site.alternative_id)
            found.setdefault(key, set()).add(labels[site.site_index][-1])
    assert sorted(map(sorted, found.values())) == [["A"], ["B"]]
    assert grouping.incomplete == ()


def test_occupancies_without_a_complete_set_are_reported(tmp_path):
    path = tmp_path / "m.cif"
    _write(path, "ClO4", 0.5, tagged=False)
    path.write_text(path.read_text().replace("0.50 .", "0.45 ."))
    assert [round(total, 2) for _site, total in group_disorder(path).incomplete] == [3.6]
    with pytest.warns(UnresolvedDisorderWarning, match="does not contain a complete set"):
        [crystal] = order(str(path))
    assert any("3.6" in note for note in crystal.disorder_provenance.notes)


def test_formula_contradiction_is_a_python_warning_and_a_note(tmp_path, caplog):
    path = tmp_path / "m.cif"
    _write(path, "ClO4", 0.6, tagged=True)
    path.write_text(
        path.read_text()
        + "_chemical_formula_moiety 'Cl O3'\n_cell_formula_units_Z 1\n"
    )
    with caplog.at_level(logging.WARNING):
        with pytest.warns(UnresolvedDisorderWarning, match="formula x Z gives 3, the occupancies give 4"):
            [crystal] = order(str(path))
    [finding] = crystal.disorder_provenance.composition_findings
    assert finding["cause"] == "input_disagreement"
    assert any("disagrees with itself for O" in n for n in crystal.disorder_provenance.notes)


def test_cell_list_matches_kdtree():
    cKDTree = pytest.importorskip("scipy.spatial").cKDTree
    rng = np.random.default_rng(7)
    points = rng.uniform(-9.0, 21.0, size=(800, 3))
    queries = rng.uniform(-9.0, 21.0, size=(60, 3))
    for radius in (1.0, 3.2, 3.5):
        expected = cKDTree(points).query_ball_point(queries, radius)
        found = _CellList(points).query_ball_point(queries, radius)
        assert [sorted(row) for row in expected] == found
