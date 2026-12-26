"""Ice-rule ordering of proton-disordered hydrogen-bond networks.

Oracles: published or analytic configuration counts for one cell (90 for the
8-water cubic ice Ic cell, 18 for ice Ih COD 1538173, 576 for ice VI COD
1567346) with exhaustive enumeration, and an independent validator that
rebuilds H counts per donor and bond filling from the returned geometry.
"""

import itertools
import os
import warnings
from collections import Counter

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    IceRuleError,
    UnresolvedDisorderWarning,
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.analysis.disorder import ice_rules
from molcrys_kit.analysis.disorder.ice_rules import (
    HydrogenBondNetwork,
    find_hydrogen_bond_networks,
    solve_networks,
)
from molcrys_kit.geometry.neighbors import iter_neighbor_images
from molcrys_kit.io.cif import scan_cif_disorder

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")
ICE_IH = os.path.join(DATA, "cod_1538173_ice_ih.cif")
ICE_VI = os.path.join(DATA, "cod_1567346_ice_vi.cif")


def _write_p1(path, cell_length, sites):
    """Write a cubic P1 CIF from ``(label, element, xyz, occupancy, group)``."""
    lines = ["data_synthetic"]
    lines += [f"_cell_length_{axis} {cell_length}" for axis in "abc"]
    lines += [f"_cell_angle_{angle} 90" for angle in ("alpha", "beta", "gamma")]
    lines += [
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_disorder_group",
    ]
    for label, element, xyz, occupancy, group in sites:
        x, y, z = (np.asarray(xyz, float) / cell_length) % 1.0
        lines.append(
            f"{label} {element} {x:.6f} {y:.6f} {z:.6f} {occupancy} {group or '.'}"
        )
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _ice_ic_sites():
    a = 6.358
    fcc = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    first = fcc * a
    sites = [("O", "O", p, 1.0, 0) for p in np.vstack([first, first + a / 4])]
    for p in first:
        for direction in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
            bond = np.array(direction) * a / 4
            unit = bond / np.linalg.norm(bond)
            sites.append(("H", "H", p + 0.98 * unit, 0.5, 0))
            sites.append(("H", "H", p + bond - 0.98 * unit, 0.5, 0))
    return a, sites


def _ring_sites(length=12.0, size=4):
    """Square ring of hydroxyls (C-O-H), each H split over its two O...O edges."""
    oxygens = np.array([[0, 0, 0], [2.75, 0, 0], [2.75, 2.75, 0], [0, 2.75, 0]])
    oxygens = oxygens + 1.0
    centre = oxygens.mean(axis=0)
    sites = []
    for k, oxygen in enumerate(oxygens):
        outward = (oxygen - centre) / np.linalg.norm(oxygen - centre)
        sites.append((f"O{k}", "O", oxygen, 1.0, 0))
        sites.append((f"C{k}", "C", oxygen + 1.43 * outward, 1.0, 0))
        for other in (oxygens[(k + 1) % size], oxygens[(k - 1) % size]):
            unit = (other - oxygen) / np.linalg.norm(other - oxygen)
            sites.append((f"H{k}", "H", oxygen + 0.9 * unit, 0.5, 0))
    return length, sites


@pytest.fixture
def ice_ic(tmp_path):
    return _write_p1(tmp_path / "ice_ic.cif", *_ice_ic_sites())


def _hydrogens_per_oxygen(crystal):
    atoms = crystal.to_ase()
    symbols = atoms.get_chemical_symbols()
    held = Counter({i: 0 for i, s in enumerate(symbols) if s == "O"})
    for image in iter_neighbor_images(atoms.positions, crystal.lattice, atoms.pbc, 1.2):
        for h, o in ((image.first, image.second), (image.second, image.first)):
            if symbols[h] == "H" and symbols[o] == "O":
                held[o] += 1
    return sorted(held.values())


def _doubly_filled(cif, kept):
    """Count O-O contacts carrying two chosen H, from the input geometry only."""
    info = scan_cif_disorder(cif)
    oxygen = [i for i, s in enumerate(info.symbols) if s == "O"]
    chosen = [i for i in kept if info.symbols[i] == "H" and info.occupancies[i] < 1]
    donor = {}
    for h in chosen:
        delta = info.frac_coords[oxygen] - info.frac_coords[h]
        delta -= np.rint(delta)  # enough for the short O-H bond in these cells
        lengths = np.linalg.norm(delta @ info.lattice_matrix, axis=1)
        donor[h] = oxygen[int(np.argmin(lengths))]
    positions = info.frac_coords[chosen] @ info.lattice_matrix
    return sum(
        1
        for image in iter_neighbor_images(
            positions, info.lattice_matrix, info.pbc, 1.5
        )
        if donor[chosen[image.first]] != donor[chosen[image.second]]
    )


@pytest.mark.parametrize(
    "name,waters,configurations",
    [("ic", 8, 90), ("ih", 4, 18), ("vi", 10, 576)],
)
def test_exhaustive_enumeration_of_ice(name, waters, configurations, ice_ic):
    cif = {"ic": ice_ic, "ih": ICE_IH, "vi": ICE_VI}[name]
    replicas = generate(
        cif,
        generate_count=0,
        method="enumerate",
        return_kept_indices=True,
        symmetry_audit=False,
    )
    assert len(replicas) == configurations
    assert len({tuple(kept) for _, kept in replicas}) == configurations
    for crystal, kept in replicas:
        assert _doubly_filled(cif, kept) == 0
    for crystal, _ in replicas[:: max(1, configurations // 20)]:
        assert _hydrogens_per_oxygen(crystal) == [2] * waters
        assert {m.get_chemical_formula() for m in crystal.molecules} == {"H2O"}


@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
def test_default_outputs_are_valid_with_full_occupancy(method):
    crystal, kept = generate(ICE_IH, method=method, return_kept_indices=True)[0]
    assert _hydrogens_per_oxygen(crystal) == [2] * 4
    assert _doubly_filled(ICE_IH, kept) == 0
    assert np.all(np.concatenate([m.arrays["occupancy"] for m in crystal.molecules]) == 1.0)
    provenance = crystal.disorder_provenance
    assert sorted(provenance.kept_indices) == kept
    assert len(provenance.dropped_indices) == 8
    assert any("ice rules" in note for note in provenance.notes)


def test_random_replicas_are_distinct_and_seeded(ice_ic):
    def draw(seed, count=12):
        return [
            tuple(kept)
            for _, kept in generate(
                ice_ic,
                generate_count=count,
                method="random",
                random_seed=seed,
                return_kept_indices=True,
                symmetry_audit=False,
            )
        ]

    first = draw(7)
    assert len(set(first)) == 12
    assert draw(7) == first
    assert draw(8) != first
    assert all(_doubly_filled(ice_ic, kept) == 0 for kept in first)
    # More than exist: every configuration once.
    everything = draw(7, count=200)
    assert len(everything) == len(set(everything)) == 90


def test_in_memory_crystal_input(ice_ic):
    from molcrys_kit.io.cif import read_mol_crystal

    crystal = generate(crystal=read_mol_crystal(ice_ic))[0]
    assert _hydrogens_per_oxygen(crystal) == [2] * 8


def test_large_network(ice_ic):
    """A 64-water, 128-bond supercell of ice Ic is one network."""
    info = scan_cif_disorder(ice_ic)
    shifts = np.array(list(itertools.product(range(2), repeat=3)))
    lattice = 2 * info.lattice_matrix
    n = len(info.labels)
    big = ice_rules._subset(info, list(range(n)) * len(shifts))
    big.frac_coords = np.vstack([(info.frac_coords + s) / 2 for s in shifts])
    networks, skipped = find_hydrogen_bond_networks(big, lattice)
    assert not skipped
    assert [(len(net.counts), len(net.bonds)) for net in networks] == [(64, 128)]
    for method in ("optimal", "random"):
        solutions = solve_networks(networks, method, 5, random_seed=1)
        assert len(solutions) == (1 if method == "optimal" else 5)
        assert all(networks[0].is_valid(s) for s in solutions)


def test_homodromic_hydroxyl_ring(tmp_path):
    cif = _write_p1(tmp_path / "ring.cif", *_ring_sites())
    replicas = generate(cif, generate_count=0, method="enumerate")
    assert len(replicas) == 2  # clockwise and anticlockwise
    for crystal in replicas:
        assert _hydrogens_per_oxygen(crystal) == [1] * 4


def test_infeasible_network_raises(tmp_path):
    """Two donors that each need one H but only share a single bond."""
    sites = [
        ("O1", "O", [1.0, 1.0, 1.0], 1.0, 0),
        ("O2", "O", [3.75, 1.0, 1.0], 1.0, 0),
        ("H1", "H", [1.9, 1.0, 1.0], 0.9, 0),
        ("H2", "H", [2.85, 1.0, 1.0], 0.9, 0),
    ]
    cif = _write_p1(tmp_path / "bad.cif", 10.0, sites)
    with pytest.raises(IceRuleError, match="satisfies the ice rules"):
        generate(cif)


def _chain_network():
    """Two forced sites joined through a third; the flow relaxation passes.

    Donors 10 and 11 each have one site (1 and 2).  Exclusions (0, 1) and
    (1, 2) form a chain, and the relaxation keeps only one of them.
    """
    return HydrogenBondNetwork(
        sites=(0, 1, 2, 3),
        donors=(12, 10, 11, 12),
        occupancies=(0.5,) * 4,
        counts=((10, 1), (11, 1), (12, 1)),
        bonds=((0, 1),),
        exclusions=((0, 1), (1, 2)),
    )


def test_search_proves_infeasibility_beyond_the_relaxation():
    network = _chain_network()
    assert ice_rules._flow_feasible(network)
    for method in ("optimal", "random"):
        with pytest.raises(IceRuleError, match="satisfies the ice rules"):
            solve_networks([network], method, 1, random_seed=0)


def test_search_budget_is_reported(ice_ic):
    info = scan_cif_disorder(ice_ic)
    networks, _ = find_hydrogen_bond_networks(info, info.lattice_matrix)
    for method in ("optimal", "random"):
        with pytest.raises(IceRuleError, match="undetermined"):
            solve_networks(networks, method, 1, random_seed=0, max_steps=1)


def test_part_disordered_guest_keeps_general_solver(tmp_path):
    length, sites = _ring_sites()
    sites += [
        ("C9", "C", [8.0, 8.0, 8.0], 1.0, 0),
        ("CL1", "Cl", [9.75, 8.0, 8.0], 0.6, 1),
        ("CL2", "Cl", [9.25, 9.25, 8.0], 0.4, 2),
    ]
    cif = _write_p1(tmp_path / "mixed.cif", length, sites)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnresolvedDisorderWarning)
        replicas = generate(
            cif, generate_count=4, method="random", random_seed=3,
            return_kept_indices=True,
        )
    assert len({tuple(kept) for _, kept in replicas}) == 4  # 2 ring x 2 guest
    for crystal, _ in replicas:
        assert _hydrogens_per_oxygen(crystal) == [1] * 4
        assert crystal.to_ase().get_chemical_symbols().count("Cl") == 1
    best = generate(cif)[0]
    labels = np.concatenate([m.arrays["label"] for m in best.molecules])
    assert "CL1" in labels and "CL2" not in labels


def test_coupled_disorder_warns(tmp_path):
    length, sites = _ring_sites()
    # A half-occupied chloride 1.3 A from a ring H site.
    sites += [("CL1", "Cl", [1.9, 1.0, 2.3], 0.5, 0)]
    cif = _write_p1(tmp_path / "coupled.cif", length, sites)
    with pytest.warns(UnresolvedDisorderWarning, match="contact distance"):
        generate(cif)


def test_network_with_one_numbered_h_is_ordered(tmp_path):
    """Each O of the ring has two H sites of 0.5, numbered or not."""
    length, sites = _ring_sites()
    sites = [
        (label, element, xyz, occupancy, 1 if label == "H0" else 0)
        for label, element, xyz, occupancy, _ in sites
    ]
    cif = _write_p1(tmp_path / "labelled.cif", length, sites)
    replicas = generate(cif, generate_count=0, method="enumerate")
    assert len(replicas) == 2
    for crystal in replicas:
        assert _hydrogens_per_oxygen(crystal) == [1] * 4


@pytest.mark.parametrize(
    "name",
    ["DAP-4.cif", "PAP-M5.cif", "MAF-4.cif", "issue226_bonded_partial_water.cif",
     "synthetic_water_orientation.cif", "TILPEN.cif"],
)
def test_other_disorder_is_not_intercepted(name):
    """No network means the ice-rule step returns before the pipeline changes."""
    info = scan_cif_disorder(os.path.join(DATA, name))
    networks, skipped = find_hydrogen_bond_networks(info, info.lattice_matrix)
    assert networks == [] and skipped == []


def test_validators_reject_rule_breaking_fillings():
    """Negative control for both validators used above."""
    info = scan_cif_disorder(ICE_IH)
    networks, _ = find_hydrogen_bond_networks(info, info.lattice_matrix)
    assert len(networks) == 1
    assert not networks[0].is_valid(networks[0].sites)  # every bond twice
    assert not networks[0].is_valid(())  # no donor has its H
    assert _doubly_filled(ICE_IH, range(len(info.labels))) > 0


@pytest.mark.parametrize("assembly", [True, False])
def test_part_only_ice(tmp_path, assembly):
    path = os.path.join(DATA, "synthetic_ice_part.cif")
    if not assembly:
        length, sites = _ice_ic_sites()
        path = _write_p1(tmp_path / "local.cif", length, [
            (s + str(i), s, xyz, occ, 1 + i % 2 if s == "H" else 0)
            for i, (_, s, xyz, occ, _) in enumerate(sites)
        ])
    kwargs = dict(method="random", random_seed=42, generate_count=4,
                  return_kept_indices=True)
    results = generate(path, **kwargs)
    assert [k for _, k in results] == [k for _, k in generate(path, **kwargs)]
    assert len(results) == 4
    for crystal, kept in results:
        assert _hydrogens_per_oxygen(crystal) == [2] * 8
        assert _doubly_filled(path, kept) == 0
        assert set(range(8)) <= set(kept)
        assert any("ice rules" in n for n in crystal.disorder_provenance.notes)


@pytest.mark.parametrize("kind", ["heavy", "coupled", "single", "one_group"])
def test_numbering_of_the_h_does_not_matter(kind):
    """Every O of this ice has H sites that add up to two, whatever the PARTs."""
    path = os.path.join(DATA, "synthetic_ice_part.cif")
    info = scan_cif_disorder(path)
    if kind == "heavy":  # a fully occupied O carries a PART
        info.assemblies[0] = "A0"
        info.disorder_groups[0] = 1
    elif kind == "coupled":
        info.assemblies[10:12] = ["A0", "A0"]
    elif kind == "single":
        info.disorder_groups[9] = 1
    else:
        info.assemblies = ["A"] * len(info.labels)
        info.disorder_groups = [int(s == "H") for s in info.symbols]
    networks, skipped = find_hydrogen_bond_networks(info, info.lattice_matrix)
    assert not skipped
    assert sorted(len(n.counts) for n in networks) == [8]
    [filled] = solve_networks(networks)
    assert len(filled) == 16
    assert _doubly_filled(path, filled) == 0


@pytest.mark.parametrize("kind,reason", [
    ("tied", "heavy atoms"), ("fractional", "whole number"),
])
def test_network_that_cannot_be_ordered_warns(kind, reason):
    info = scan_cif_disorder(os.path.join(DATA, "synthetic_ice_part.cif"))
    if kind == "tied":  # a half C on a donor, in the PART of that donor's H
        donor = np.asarray(info.frac_coords[0])
        near = [
            i for i, s in enumerate(info.symbols)
            if s == "H" and np.linalg.norm(
                (lambda d: (d - np.round(d)) @ info.lattice_matrix)(info.frac_coords[i] - donor)
            ) < 1.2
        ]
        extra = donor + np.array([1.4, 0, 0]) @ np.linalg.inv(info.lattice_matrix)
        info = ice_rules._subset(info, [*range(len(info.labels)), near[0]])
        info.frac_coords = np.array(info.frac_coords)
        info.frac_coords[-1] = extra
        info.symbols[-1] = "C"
        info.labels[-1] = "C1"
    else:
        info.occupancies[9] = 0.1
    with pytest.warns(UnresolvedDisorderWarning, match=reason):
        assert ice_rules.order_hydrogen_bond_networks(
            info, info.lattice_matrix, num_structures=1, method="optimal",
            random_seed=None, return_kept_indices=False, coupled=False,
            independent_assemblies=False, strict_formula=False,
            symmetry_audit=False, symmetry_consistent=False,
        ) is None
