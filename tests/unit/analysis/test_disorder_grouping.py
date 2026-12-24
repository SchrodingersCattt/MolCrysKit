"""``group_disorder``: which sites form which alternative, and who bonds whom.

The oracle is bond membership, never a bond count. A constructed case is two
copies of a fragment plus ordered atoms, so the right bonds are those of each
copy taken alone with the ordered atoms: none missing, none joining the copies.
Real cases (Crystallography Open Database) compare the label sets of the
alternatives.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from molcrys_kit.analysis.disorder import DisorderGrouping, group_disorder
from molcrys_kit.io.cif import (
    identify_molecules,
    read_mol_crystal,
    scan_cif_disorder,
)

_COD = Path(__file__).resolve().parents[2] / "data" / "cif" / "grouping"
_CELL = 16.0

_TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
_OCTAHEDRON = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
)


def _rotation(axis, degrees):
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    angle = np.radians(degrees)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def _ring(radius, height):
    return [
        (radius * np.cos(t), radius * np.sin(t), height)
        for t in np.radians((0, 120, 240))
    ]


def _build(ordered, first, second, occupancies, *, cell=_CELL, center=0.4):
    """``(atoms, copy)``; ``copy`` is ``None`` for ordered atoms, else 0 or 1."""
    rows = [(e, p, 1.0, None) for e, p in ordered]
    rows += [(e, p, occupancies[0], 0) for e, p in first]
    rows += [(e, p, occupancies[1], 1) for e, p in second]
    positions = np.array([p for _, p, _, _ in rows], dtype=float) + center * cell
    atoms = Atoms([e for e, *_ in rows], positions=positions, cell=[cell] * 3, pbc=True)
    atoms.set_array("occupancy", np.array([o for _, _, o, _ in rows]))
    atoms.wrap()
    return atoms, [copy for *_, copy in rows]


def _rotated(ordered, fragment, axis, degrees, occupancies, shift=(0, 0, 0), **kw):
    turn = _rotation(axis, degrees)
    moved = [(e, turn @ np.asarray(p) + shift) for e, p in fragment]
    return _build(ordered, fragment, moved, occupancies, **kw)


def _bonds_of_each_copy(atoms, copy):
    expected = set()
    for k in (0, 1):
        keep = [i for i, c in enumerate(copy) if c is None or c == k]
        alone = atoms[keep]
        del alone.arrays["occupancy"]
        for mol in identify_molecules(alone):
            for record in mol.info["bond_records"]:
                expected.add(
                    tuple(sorted((keep[record["left"]], keep[record["right"]])))
                )
    return expected


def _assert_membership(grouping: DisorderGrouping, atoms, copy):
    found: dict = {}
    for site in grouping.sites:
        if site.alternative_id is None:
            assert copy[site.site_index] is None, site
        else:
            found.setdefault((site.assembly_id, site.alternative_id), set()).add(
                site.site_index
            )
    truth = [{i for i, c in enumerate(copy) if c == k} for k in (0, 1)]
    assert sorted(map(sorted, found.values())) == sorted(map(sorted, truth))
    bonds = {(b.left, b.right) for b in grouping.bonds}
    assert bonds == _bonds_of_each_copy(atoms, copy)


def _oxoanion(centre, distance):
    return [(centre, (0, 0, 0))], [("O", distance * v) for v in _TETRAHEDRON]


_METHYL_CARBONS = [("C", (0, 0, 0)), ("C", (0, 0, 1.5))]
_BACK_HYDROGENS = [("H", p) for p in _ring(1.03, -0.36)]


def _fragment(name):
    """``(ordered, fragment, rotation axis)``."""
    if name == "ClO4":
        return (*_oxoanion("Cl", 1.43), (1, 2, 3))
    if name == "SO4":
        return (*_oxoanion("S", 1.47), (1, 1, 1))
    if name == "PF6":
        return (
            [("P", (0, 0, 0))],
            [("F", 1.58 * v) for v in _OCTAHEDRON],
            (1, 2, 3),
        )
    element, radius, height = {
        "CF3": ("F", 1.25, 1.95),
        "CH3": ("H", 1.03, 1.86),
    }[name]
    return (
        _METHYL_CARBONS + _BACK_HYDROGENS,
        [(element, p) for p in _ring(radius, height)],
        (0, 0, 1),
    )


def _tert_butyl():
    centre = np.array([0, 0, 1.53])
    tilt = np.radians(70.5)
    atoms = []
    for turn in np.radians((0, 120, 240)):
        out = np.array(
            [
                np.sin(tilt) * np.cos(turn),
                np.sin(tilt) * np.sin(turn),
                np.cos(tilt),
            ]
        )
        carbon = centre + 1.53 * out
        atoms.append(("C", carbon))
        u = np.cross(out, (0, 0, 1))
        u /= np.linalg.norm(u)
        v = np.cross(out, u)
        for t in np.radians((30, 150, 270)):
            atoms.append(
                (
                    "H",
                    carbon
                    + np.cos(tilt) * out
                    + np.sin(tilt) * (u * np.cos(t) + v * np.sin(t)),
                )
            )
    return [("O", (0, 0, 0)), ("C", centre)], atoms


_OCCUPANCIES = [(0.5, 0.5), (0.6, 0.4)]


@pytest.mark.parametrize("occupancies", _OCCUPANCIES)
@pytest.mark.parametrize(
    "name, degrees",
    [
        (name, degrees)
        for name, angles in (
            ("ClO4", (10, 20, 40, 60)),
            ("SO4", (10, 30, 50)),
            ("PF6", (20, 40, 70)),
            ("CF3", (10, 20, 30, 60, 90)),
            ("CH3", (20, 30, 60, 90)),
        )
        for degrees in angles
    ],
)
def test_rotational_disorder_membership(name, degrees, occupancies):
    ordered, fragment, axis = _fragment(name)
    atoms, copy = _rotated(ordered, fragment, axis, degrees, occupancies)
    _assert_membership(group_disorder(atoms), atoms, copy)


@pytest.mark.parametrize("occupancies", _OCCUPANCIES)
@pytest.mark.parametrize("degrees", (30, 50, 90))
def test_tert_butyl_with_hydrogen(degrees, occupancies):
    ordered, fragment = _tert_butyl()
    atoms, copy = _rotated(ordered, fragment, (0, 0, 1), degrees, occupancies)
    _assert_membership(group_disorder(atoms), atoms, copy)


@pytest.mark.parametrize("occupancies", _OCCUPANCIES)
def test_benzene_in_two_positions(occupancies):
    ring = molecule("C6H6")
    fragment = list(zip(ring.get_chemical_symbols(), ring.positions))
    atoms, copy = _rotated(
        [], fragment, (1, 1, 0), 50, occupancies, shift=(0.4, 0.4, 0.4)
    )
    grouping = group_disorder(atoms)
    _assert_membership(grouping, atoms, copy)
    assert {a.source for a in grouping.assemblies} == {"inferred"}
    molecules = grouping.identify_molecules(atoms)
    assert sorted(m.get_chemical_formula() for m in molecules) == ["C6H6"] * 2


def test_bonds_across_a_cell_boundary_carry_their_image():
    ordered, fragment, axis = _fragment("ClO4")
    atoms, copy = _rotated(ordered, fragment, axis, 40, (0.6, 0.4), center=0.0)
    grouping = group_disorder(atoms)
    _assert_membership(grouping, atoms, copy)
    assert any(any(b.right_image_shift) for b in grouping.bonds)
    cell = atoms.cell.array
    for bond in grouping.bonds:
        vector = (
            atoms.positions[bond.right]
            + np.array(bond.right_image_shift) @ cell
            - atoms.positions[bond.left]
        )
        assert np.linalg.norm(vector) == pytest.approx(1.43, abs=1e-6)  # A
    molecules = grouping.identify_molecules(atoms)
    assert sorted(m.get_chemical_formula() for m in molecules) == ["ClO8"]
    for mol in molecules:
        span = np.linalg.norm(mol.positions - mol.positions[0], axis=1)
        assert span.max() < 1.5  # A: unwrapped around the centre


def test_written_groups_are_used_not_inferred():
    ordered, fragment, axis = _fragment("CF3")
    atoms, copy = _rotated(ordered, fragment, axis, 40, (0.6, 0.4))
    atoms.set_array(
        "disorder_group", np.array([0 if c is None else c + 1 for c in copy])
    )
    grouping = group_disorder(atoms)
    _assert_membership(grouping, atoms, copy)
    assert [(a.assembly_id, a.source, a.ambiguous) for a in grouping.assemblies] == [
        ("", "part", False)
    ]
    assert {s.alternative_id for s in grouping.sites} == {None, "1", "2"}
    # Molecules keep the groups as written.
    mol = grouping.identify_molecules(atoms)[0]
    assert set(mol.arrays["disorder_group"]) == {0, 1, 2}


def test_negative_group_does_not_bond_to_its_symmetry_image():
    ordered, fragment, axis = _fragment("ClO4")
    atoms, copy = _rotated(ordered, fragment, axis, 60, (0.5, 0.5))
    atoms.set_array("disorder_group", np.array([0 if c is None else -1 for c in copy]))
    atoms.set_array("sym_op_index", np.array([c or 0 for c in copy]))
    grouping = group_disorder(atoms)
    _assert_membership(grouping, atoms, copy)
    assert [a.source for a in grouping.assemblies] == ["symmetry"]


def test_partial_site_on_a_special_position_without_rival_stays_ordered():
    atoms = Atoms(
        "OOH", positions=[(1, 1, 1), (5, 5, 5), (5.9, 5, 5)], cell=[10] * 3, pbc=True
    )
    atoms.set_array("occupancy", np.array([0.5, 1.0, 1.0]))
    atoms.set_array("site_symmetry_order", np.array([2, 1, 1]))
    grouping = group_disorder(atoms)
    assert grouping.assemblies == ()
    assert grouping.sites[0].alternative_id is None
    assert grouping.sites[0].occupancy == 0.5


def test_two_assemblies_are_split_independently():
    ordered, fragment, axis = _fragment("ClO4")
    first, copy_a = _rotated(ordered, fragment, axis, 40, (0.6, 0.4), center=0.2)
    second, copy_b = _rotated(ordered, fragment, axis, 60, (0.5, 0.5), center=0.7)
    atoms = first + second
    grouping = group_disorder(atoms)
    assert len(grouping.assemblies) == 2
    offset = len(first)
    for assembly in grouping.assemblies:
        members = {
            s.site_index
            for s in grouping.sites
            if s.assembly_id == assembly.assembly_id
        }
        half = copy_a if max(members) < offset else copy_b
        start = 0 if max(members) < offset else offset
        for k in (0, 1):
            alternative = {start + i for i, c in enumerate(half) if c == k}
            ids = {grouping.sites[i].alternative_id for i in alternative}
            assert len(ids) == 1 and alternative <= members
    for bond in grouping.bonds:
        assert (bond.left < offset) == (bond.right < offset)
        assert grouping.may_bond(bond.left, bond.right)


def test_solid_solution_is_not_reported_as_ambiguous():
    atoms = Atoms(
        "FeNiO", positions=[(1, 1, 1), (1, 1, 1), (3, 1, 1)], cell=[4, 4, 4], pbc=True
    )
    atoms.set_array("occupancy", np.array([0.5, 0.5, 1.0]))
    grouping = group_disorder(atoms)
    iron, nickel, oxygen = grouping.sites
    assert iron.assembly_id == nickel.assembly_id is not None
    assert iron.alternative_id != nickel.alternative_id
    assert oxygen.alternative_id is None
    assert [a.ambiguous for a in grouping.assemblies] == [False]
    assert all(a.shared_site for a in grouping.assemblies)


def test_without_a_lattice_only_written_groups_apply():
    ordered, fragment, axis = _fragment("ClO4")
    atoms, copy = _rotated(ordered, fragment, axis, 40, (0.6, 0.4))
    atoms.pbc = False
    atoms.cell = None
    blank = group_disorder(atoms)
    assert blank.assemblies == () and blank.bonds
    atoms.set_array(
        "disorder_group", np.array([0 if c is None else c + 1 for c in copy])
    )
    _assert_membership(group_disorder(atoms), atoms, copy)


def test_two_pairings_that_score_alike_are_flagged():
    """Two sites on each of two split positions: straight or crossed bonds."""
    atoms = Atoms(
        "C4",
        positions=[(2, 2, 2), (2, 2.5, 2), (3.45, 2, 2), (3.45, 2.5, 2)],
        cell=[10] * 3,
        pbc=True,
    )
    atoms.set_array("occupancy", np.full(4, 0.5))
    grouping = group_disorder(atoms)
    (assembly,) = grouping.assemblies
    assert assembly.ambiguous and assembly.reason


def test_thresholds_shape_bonds_but_not_the_grouping():
    ordered, fragment, axis = _fragment("ClO4")
    atoms, copy = _rotated(ordered, fragment, axis, 40, (0.6, 0.4))
    default = group_disorder(atoms)
    shrunk = group_disorder(atoms, bond_scale=0.5)
    assert shrunk.sites == default.sites and shrunk.bonds == ()
    cut = group_disorder(atoms, bond_thresholds={("Cl", "O"): 1.0})
    assert not any(
        {atoms[b.left].symbol, atoms[b.right].symbol} == {"Cl", "O"} for b in cut.bonds
    )
    first, second = copy.index(0), copy.index(1)
    forced = group_disorder(atoms, explicit_bonds=[(first, second)])
    assert (first, second) not in {(b.left, b.right) for b in forced.bonds}
    assert (first, second) in {(c.left, c.right) for c in forced.conflicts}


@pytest.mark.parametrize("seed", range(4))
def test_coinciding_sites_follow_the_input_order(seed):
    """ClO4 turned about one Cl-O bond: the axial O of both copies coincide.

    Swapping them changes nothing physical, so noise must not decide it.
    """
    noise = np.random.default_rng(seed).normal(0.0, 0.01, (8, 3))
    turned = _TETRAHEDRON @ _rotation((1, 1, 1), 40).T
    sites = 1.43 * np.vstack([_TETRAHEDRON, turned]) + noise
    atoms, copy = _build(
        [("Cl", (0, 0, 0))],
        [("O", p) for p in sites[:4]],
        [("O", p) for p in sites[4:]],
        (0.5, 0.5),
    )
    found = group_disorder(atoms).sites
    names = [{found[i].alternative_id for i, c in enumerate(copy) if c == k} for k in (0, 1)]
    assert [len(n) for n in names] == [1, 1]
    assert names[0] != names[1]


def test_input_is_not_modified():
    ordered, fragment, axis = _fragment("CF3")
    atoms, _ = _rotated(ordered, fragment, axis, 40, (0.6, 0.4))
    atoms.set_array("disorder_group", np.zeros(len(atoms), dtype=int))
    before = atoms.copy()
    group_disorder(atoms).identify_molecules(atoms)
    assert set(atoms.arrays) == set(before.arrays)
    for key, value in before.arrays.items():
        np.testing.assert_array_equal(atoms.arrays[key], value)


def test_other_input_types_are_rejected():
    with pytest.raises(TypeError):
        group_disorder(3)


# Alternatives as sets of CIF labels. 4314166 and 4326915 have true F-P-F
# angles below 78 degrees; 2015813 follows geometry, not its label suffixes.
_REAL = {
    "4314166": [[{f"F{i}{s}" for i in range(1, 7)} for s in "AB"]],
    "4326915": [[{f"F{i}{s}" for i in range(1, 7)} for s in "AB"]],
    "2015813": [
        [
            {"F1", "F2", "F3A", "F4", "F5A", "F6A"},
            {"F1A", "F2A", "F3", "F4A", "F5", "F6"},
        ]
    ],
    "2212642": [
        [{f"F{i}" for i in range(1, 7)}, {f"F{i}'" for i in range(1, 7)}],
        [{f"H21{s}" for s in "ABC"}, {f"H21{s}" for s in "DEF"}],
        [{f"H31{s}" for s in "ABC"}, {f"H31{s}" for s in "DEF"}],
    ],
    "7227011": [[{f"F{i}{s}" for i in (1, 2, 3)} for s in "AB"]],
    "8101355": [[{f"O{i}{s}" for i in (3, 4, 5, 6)} for s in "AB"]],
}
_DISTORTED = {"4314166", "4326915"}


def _label_sets(grouping, labels):
    found: dict = {}
    for site in grouping.sites:
        if site.alternative_id is not None:
            found.setdefault(site.assembly_id, {}).setdefault(
                site.alternative_id, set()
            ).add(labels[site.site_index])
    return {
        tuple(sorted(tuple(sorted(s)) for s in alternatives.values()))
        for alternatives in found.values()
    }


@pytest.mark.numerical_stability
@pytest.mark.parametrize("entry", sorted(_REAL))
def test_real_structure_alternatives(entry):
    info = scan_cif_disorder(str(_COD / f"cod_{entry}.cif"))
    expected = {tuple(sorted(tuple(sorted(s)) for s in pair)) for pair in _REAL[entry]}
    grouping = group_disorder(info)
    assert _label_sets(grouping, info.labels) == expected
    flagged = [a for a in grouping.assemblies if a.ambiguous]
    assert bool(flagged) == (entry in _DISTORTED)
    # Membership must not hinge on round-off.
    rng = np.random.default_rng(0)
    info.frac_coords = info.frac_coords + rng.normal(0, 1e-13, info.frac_coords.shape)
    assert _label_sets(group_disorder(info), info.labels) == expected


def test_path_and_crystal_inputs_agree():
    path = str(_COD / "cod_7227011.cif")
    from_path = group_disorder(path)
    crystal = read_mol_crystal(path)
    assert group_disorder(crystal).sites == from_path.sites
    molecules = from_path.identify_molecules(crystal)
    assert sum(len(m) for m in molecules) == len(from_path.sites)


def test_membership_oracle_rejects_a_swapped_atom():
    """Negative control: one atom assigned to the wrong copy must fail."""
    ordered, fragment, axis = _fragment("ClO4")
    atoms, copy = _rotated(ordered, fragment, axis, 40, (0.6, 0.4))
    grouping = group_disorder(atoms)
    a, b = copy.index(0), copy.index(1)
    copy[a], copy[b] = copy[b], copy[a]
    with pytest.raises(AssertionError):
        _assert_membership(grouping, atoms, copy)


# ---------------------------------------------------------------------------
# Disorder groups of different assemblies
# ---------------------------------------------------------------------------


def _neighbours(grouping, labels):
    """Label of each atom -> labels it is bonded to, over all copies."""
    found: dict[str, set] = {}
    for bond in grouping.bonds:
        found.setdefault(labels[bond.left], set()).add(labels[bond.right])
        found.setdefault(labels[bond.right], set()).add(labels[bond.left])
    return found


def _cod(entry):
    info = scan_cif_disorder(str(_COD / f"cod_{entry}.cif"))
    return list(info.labels), group_disorder(info)


def _ids_decide(grouping):
    for bond in grouping.bonds:
        left, right = grouping.sites[bond.left], grouping.sites[bond.right]
        assert (
            left.alternative_id is None
            or right.alternative_id is None
            or left.assembly_id != right.assembly_id
            or left.alternative_id == right.alternative_id
        )
        assert grouping.may_bond(bond.left, bond.right)


@pytest.mark.parametrize(
    "entry, copies",
    [
        # Two BF4 orientations written as assembly A part 1 and B part 2.
        ("7128430", {"B47A": "F48A F49A F50A F51A", "B47B": "F48B F49B F50B F51B"}),
        # BF4 and ClO4 sharing one site: boron and chlorine coincide.
        ("7005249", {"B34": "F35 F36 F37 F38", "Cl34": "O35 O36 O37 O38"}),
    ],
)
def test_superimposed_assemblies_exclude_each_other(entry, copies):
    labels, grouping = _cod(entry)
    found = _neighbours(grouping, labels)
    for centre, ligands in copies.items():
        assert found[centre] == set(ligands.split())
    _ids_decide(grouping)
    merged = [a for a in grouping.assemblies if a.assembly_id == "A+B"]
    assert [(a.source, a.ambiguous) for a in merged] == [("part", False)]
    assert "too close to coexist" in merged[0].reason
    assert {c.kind for c in grouping.conflicts} >= {"overlap"}


def test_full_occupancy_centre_in_a_group_keeps_both_orientations():
    labels, grouping = _cod("2204055")
    # B2 is written in part 1 although it is fully occupied.
    assert _neighbours(grouping, labels)["B2"] == {
        f"F2{i}{s}" for i in (1, 2, 3, 4) for s in ("", "A")
    }
    for label, site in zip(labels, grouping.sites):
        if label == "B2":
            assert site.alternative_id is None
    _ids_decide(grouping)


def test_nested_assemblies_that_never_overlap_still_bond():
    labels, grouping = _cod("2224887")
    assert {a.assembly_id for a in grouping.assemblies} == {"A", "B", "C"}
    assert _neighbours(grouping, labels)["B1"] >= {"F1A", "F1B", "F2A", "F2B"}
    assert all(a.reason is None for a in grouping.assemblies)


def test_tetrahedron_written_as_one_assembly_per_hydrogen():
    """DAP-O4: assemblies B to E are the four H of one ammonium orientation."""
    info = scan_cif_disorder(str(_COD.parent / "DAP-O4.cif"))
    grouping = group_disorder(info)
    symbols = info.symbols
    around: dict[tuple, int] = {}
    for bond in grouping.bonds:
        for n, h in ((bond.left, bond.right), (bond.right, bond.left)):
            site = grouping.sites[h]
            if (
                symbols[n] == "N"
                and symbols[h] == "H"
                and site.assembly_id == "B+C+D+E"
            ):
                key = (n, site.alternative_id)
                around[key] = around.get(key, 0) + 1
    assert set(around.values()) == {4}
    assert len(around) == 8 * 24
    _ids_decide(grouping)


def test_bond_filter_applies_identifiers_in_one_pass():
    """A consumer that stored the identifiers needs no second bond search."""
    info = scan_cif_disorder(str(_COD / "cod_7005249.cif"))
    grouping = group_disorder(info)
    crystal = read_mol_crystal(str(_COD / "cod_7005249.cif")).to_ase()
    del crystal.arrays["disorder_group"]
    molecules = identify_molecules(crystal, bond_filter=grouping.may_bond)
    expected = grouping.identify_molecules(crystal)
    assert sorted(m.info["atom_indices"] for m in molecules) == sorted(
        m.info["atom_indices"] for m in expected
    )
    assert len(identify_molecules(crystal)) < len(molecules)
    assert not identify_molecules(crystal, bond_filter=lambda i, j: False)[0].info[
        "bond_records"
    ]
