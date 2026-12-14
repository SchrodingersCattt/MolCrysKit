"""P1 CIF export and re-import work with SciPy, ASE, pymatgen and spglib absent."""

import json
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
DAP4 = ROOT / "tests" / "data" / "cif" / "DAP-4.cif"

_SCRIPT = textwrap.dedent(
    """
    import json, sys, warnings
    warnings.simplefilter("ignore")

    class _Blocker:
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] in ("scipy", "ase", "pymatgen", "spglib"):
                raise ImportError(name)

    sys.meta_path.insert(0, _Blocker())

    import numpy as np
    from molcrys_kit.io import read_mol_crystal, write_cif

    def snapshot(crystal):
        symbols, positions, occupancies, groups = [], [], [], []
        for molecule in crystal.molecules:
            cart = molecule.get_positions()
            occ = molecule.arrays.get("occupancy")
            grp = molecule.arrays.get("disorder_group")
            for i, symbol in enumerate(molecule.get_chemical_symbols()):
                symbols.append(symbol)
                positions.append(list(map(float, cart[i])))
                occupancies.append(1.0 if occ is None else float(occ[i]))
                groups.append(0 if grp is None else int(grp[i]))
        return {{
            "lattice": np.asarray(crystal.lattice).tolist(),
            "symbols": symbols,
            "positions": positions,
            "occupancies": occupancies,
            "groups": groups,
        }}

    original = read_mol_crystal({path!r})
    before = snapshot(original)
    out = {out!r}
    write_cif(original, out, representation="p1")
    reread = read_mol_crystal(out)
    after = snapshot(reread)
    blocked = [m for m in ("ase", "scipy", "pymatgen", "spglib") if m in sys.modules]
    print("RESULT" + json.dumps({{"before": before, "after": after, "loaded": blocked}}))
    """
)


# P1 writer contract (molcrys_kit.io.output.write_cif, representation="p1"):
# _cell_length_* and _cell_angle_* are printed with "%.6f", fractional
# coordinates with "%10.6f", occupancies with "%8.5f" and disorder groups as
# integers.  Each printed number is within half a unit of its last decimal.
P1_CELL_HALF_QUANTUM_A = 0.5e-6
P1_ANGLE_HALF_QUANTUM_RAD = np.radians(0.5e-6)
P1_FRAC_HALF_QUANTUM = 0.5e-6
P1_OCCUPANCY_DECIMALS = 5
# Floating-point budget of cell construction and frac <-> Cartesian products
# for coordinates of tens of angstrom (ulp(30 A) ~ 4e-15 A).
ROUNDOFF_A = 1e-12


def _lattice_row_bounds(lattice):
    """Per-row bound on how far a lattice vector moves when rebuilt from
    cell parameters printed to the P1 quantum (first order in the quanta).
    """
    lengths = np.linalg.norm(lattice, axis=1)
    a, b = lattice[0], lattice[1]
    sin_gamma = np.linalg.norm(np.cross(a, b)) / (lengths[0] * lengths[1])
    return (
        P1_CELL_HALF_QUANTUM_A
        + 3.0 * lengths * P1_ANGLE_HALF_QUANTUM_RAD / sin_gamma
        + ROUNDOFF_A
    )


def _class_keys(snap):
    # Occupancy compared as the writer's printed token: exact identity of
    # what was written, no tolerance.
    return [
        (symbol, f"{occupancy:.{P1_OCCUPANCY_DECIMALS}f}", group)
        for symbol, occupancy, group in zip(
            snap["symbols"], snap["occupancies"], snap["groups"]
        )
    ]


def _max_matched_distance(before, after, lattice):
    """Per-class minimum-cost matching on minimum-image Cartesian distance."""
    from scipy.optimize import linear_sum_assignment

    inverse = np.linalg.inv(lattice)
    keys_before, keys_after = _class_keys(before), _class_keys(after)
    pos_before = np.asarray(before["positions"], dtype=float)
    pos_after = np.asarray(after["positions"], dtype=float)
    worst = 0.0
    for key in set(keys_before):
        want = pos_before[[i for i, k in enumerate(keys_before) if k == key]]
        got = pos_after[[i for i, k in enumerate(keys_after) if k == key]]
        frac = (got[:, None, :] - want[None, :, :]) @ inverse
        frac -= np.round(frac)
        cost = np.linalg.norm(frac @ lattice, axis=-1)
        rows, cols = linear_sum_assignment(cost)
        worst = max(worst, float(cost[rows, cols].max()))
    return worst


def test_p1_cif_roundtrip_without_desktop_stack(tmp_path):
    out = tmp_path / "roundtrip_p1.cif"
    completed = subprocess.run(
        [sys.executable, "-c", _SCRIPT.format(path=str(DAP4), out=str(out))],
        capture_output=True,
        text=True,
        timeout=170,
        cwd=ROOT,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    line = next(x for x in completed.stdout.splitlines() if x.startswith("RESULT"))
    payload = json.loads(line[len("RESULT") :])
    assert payload["loaded"] == []
    assert out.exists()

    before, after = payload["before"], payload["after"]
    lattice = np.asarray(before["lattice"], dtype=float)
    lattice_after = np.asarray(after["lattice"], dtype=float)
    row_bounds = _lattice_row_bounds(lattice)
    assert np.all(np.abs(lattice_after - lattice) <= row_bounds[:, None])

    # Same atoms of the same kind: species, printed occupancy and disorder
    # group as an exact multiset.  The export re-orders atoms, so positions
    # are matched by assignment within each class, not by list order.
    assert len(after["symbols"]) == len(before["symbols"])
    assert Counter(_class_keys(after)) == Counter(_class_keys(before))

    # Re-read positions are frac' @ L' (+ n L' for unwrapped molecules):
    # the coordinate quantum maps to sum_i h |a_i|, and the rebuilt cell
    # adds sum_i |f'_i| |delta a_i|.
    frac_after = np.asarray(after["positions"], dtype=float) @ np.linalg.inv(lattice_after)
    max_abs_frac = np.abs(frac_after).max(axis=0)
    position_bound_A = float(
        P1_FRAC_HALF_QUANTUM * np.linalg.norm(lattice, axis=1).sum()
        + (max_abs_frac * row_bounds).sum()
        + ROUNDOFF_A
    )
    worst = _max_matched_distance(before, after, lattice)
    assert worst <= position_bound_A, (
        f"matched atoms moved by {worst:.3e} A; P1 CIF precision allows "
        f"{position_bound_A:.3e} A"
    )
    # DAP-4 is disordered: the check is only meaningful with partial occupancies.
    assert min(before["occupancies"]) < 1.0


def test_poscar_and_xyz_writers_still_work_with_ase(tmp_path):
    pytest.importorskip("ase")
    from ase import Atoms

    import molcrys_kit as mck
    from molcrys_kit.io import write_poscar, write_trajectory

    atoms = Atoms(
        "OH2",
        positions=[[1, 1, 1], [1.8, 1, 1], [0.7, 1.6, 1]],
        cell=[8, 8, 8],
        pbc=True,
    )
    crystal = mck.MolecularCrystal.from_ase(atoms)
    text = write_poscar(crystal)
    assert "O" in text and "Direct" in text
    path = write_trajectory([crystal], str(tmp_path / "t.xyz"), format="xyz")
    assert Path(path).exists()
