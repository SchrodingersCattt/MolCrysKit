"""Special-position completion uses listed positions and their images only."""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import networkx as nx
import numpy as np

from molcrys_kit.analysis.disorder.process import (
    generate_ordered_replicas_from_disordered_sites,
)
from molcrys_kit.io.cif import scan_cif_disorder

CIF_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cif"

CELL = (12.0, 9.0, 7.0)
# Half of 4-fluorophenylacetylene, straddling the mirror y = 0.  The atoms of
# the long axis sit 0.015 A off it; C2, C3 and their H are on one side.
SITES = [
    ("C1", "C", 3.000, 0.015),
    ("C2", "C", 3.695, 1.204),
    ("C3", "C", 5.085, 1.204),
    ("C4", "C", 5.780, 0.015),
    ("F4", "F", 7.130, 0.015),
    ("C7", "C", 1.570, 0.015),
    ("C8", "C", 0.370, 0.015),
    ("H8", "H", -0.580, 0.015),
    ("H2", "H", 3.175, 2.104),
    ("H3", "H", 5.605, 2.104),
]


def _write(path: Path) -> Path:
    lines = [
        "data_ring",
        *(f"_cell_length_{axis} {value}" for axis, value in zip("abc", CELL)),
        "_cell_angle_alpha 90",
        "_cell_angle_beta 90",
        "_cell_angle_gamma 90",
        "_cell_formula_units_Z 1",
        "_chemical_formula_moiety 'C8 H5 F'",
        "loop_",
        "_space_group_symop_operation_xyz",
        "'x, y, z'",
        "'x, -y, z'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_disorder_group",
    ]
    lines += [
        f"{label} {element} {x / CELL[0]:.6f} {y / CELL[1]:.6f} 0.500000 0.5 -1"
        for label, element, x, y in SITES
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _resolve(path: Path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        [(crystal, kept)] = generate_ordered_replicas_from_disordered_sites(
            str(path), return_kept_indices=True
        )
    return crystal, kept


def _off_listed_images(path: Path, crystal) -> float:
    """Largest distance of an output atom from every image the CIF describes."""
    info = scan_cif_disorder(str(path))
    delta = crystal.to_ase().get_scaled_positions()[:, None] - info.frac_coords[None]
    delta -= np.round(delta)
    lengths = np.linalg.norm(delta @ np.asarray(info.lattice_matrix), axis=2)
    return float(lengths.min(axis=1).max())


def test_completed_ring_keeps_listed_positions_and_shape(tmp_path):
    path = _write(tmp_path / "ring.cif")
    crystal, _kept = _resolve(path)

    assert _off_listed_images(path, crystal) < 1e-4
    assert not crystal.disorder_provenance.geometry_findings
    [molecule] = crystal.molecules
    assert molecule.get_chemical_formula() == "C8H5F"

    symbols = molecule.get_chemical_symbols()
    distance = molecule.get_all_distances()
    carbon = [i for i, s in enumerate(symbols) if s == "C"]
    graph = nx.Graph(
        (i, j)
        for i, j in itertools.combinations(carbon, 2)
        if distance[i, j] < 1.6
    )
    [ring] = nx.cycle_basis(graph)
    assert len(ring) == 6
    for left, i, right in zip(ring[-1:] + ring, ring, ring[1:] + ring[:1]):
        assert 1.33 < distance[i, right] < 1.45
        assert 115 < molecule.get_angle(left, i, right) < 125
    centred = molecule.positions[ring] - molecule.positions[ring].mean(axis=0)
    assert np.linalg.svd(centred)[1][-1] < 0.05


def test_a_cif_that_cannot_give_a_ring_moves_only_the_bridging_atoms():
    path = CIF_DATA_DIR / "phenethylammonium_sp_p21m.cif"
    crystal, kept = _resolve(path)

    [finding] = crystal.disorder_provenance.geometry_findings
    assert finding["cause"] == "input_disagreement"

    # Across the mirror the listed ring sites are too close for any benzene
    # ring (meta carbons are 2.4 A apart) ...
    info = scan_cif_disorder(str(path))
    lattice = np.asarray(info.lattice_matrix)
    for label in ("C11", "C12"):
        sites = [i for i in kept if info.labels[i] == label]
        widths = []
        for i, j in itertools.combinations(sites, 2):
            delta = info.frac_coords[i] - info.frac_coords[j]
            widths.append(np.linalg.norm((delta - np.round(delta)) @ lattice))
        assert min(widths) < 2.1

    # ... so only the two carbons joining them leave their listed positions.
    atoms = crystal.to_ase()
    delta = atoms.get_scaled_positions()[:, None] - info.frac_coords[None]
    delta -= np.round(delta)
    off = np.linalg.norm(delta @ lattice, axis=2).min(axis=1)
    assert np.count_nonzero(off > 1e-4) == 8  # C2 and C5 of four cations
    assert off.max() < 0.3
