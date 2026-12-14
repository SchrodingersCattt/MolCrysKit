"""CIF results stay the same when pymatgen, ASE, SciPy, and spglib are absent."""

import json
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
# (fixture, coarsest number of decimals printed in its _atom_site_fract_x/y/z
# columns).  Both readers parse the same digits, so a disagreement as large
# as half a unit in that last decimal would already describe a different
# structure.
CASES = [
    (ROOT / "tests" / "data" / "test_full_coords.cif", 3),  # e.g. 0.250
    (ROOT / "tests" / "data" / "cif" / "synthetic_two_assemblies.cif", 4),  # 0.5797
    (ROOT / "tests" / "data" / "cif" / "DAP-4.cif", 4),  # 0.0732(1)
]

# Raw per-atom rows, without rounding: JSON carries floats with repr
# precision, so the subprocess result is transferred exactly.
_SNAPSHOT_SOURCE = textwrap.dedent(
    """
    def snapshot(path):
        import numpy as np
        from molcrys_kit.io.cif import read_mol_crystal

        crystal = read_mol_crystal(path, attach_chemistry=False)
        rows = []
        for molecule in crystal.molecules:
            occupancy = molecule.arrays.get("occupancy")
            groups = molecule.arrays.get("disorder_group")
            positions = molecule.get_positions()
            for index, symbol in enumerate(molecule.get_chemical_symbols()):
                rows.append({
                    "symbol": symbol,
                    "occ": None if occupancy is None else float(occupancy[index]),
                    "group": None if groups is None else int(groups[index]),
                    "cart": [float(value) for value in positions[index]],
                })
        return {"lattice": np.asarray(crystal.lattice, dtype=float).tolist(), "rows": rows}
    """
)


def _snapshot(path: Path):
    namespace: dict = {}
    exec(_SNAPSHOT_SOURCE, namespace)
    return namespace["snapshot"](str(path))


def _class_key(row):
    # Species, occupancy and disorder group are parsed from identical text by
    # both readers: compared exactly.
    return (row["symbol"], row["occ"], row["group"])


def _max_matched_distance(got_rows, want_rows, lattice):
    """Largest minimum-image distance after per-class minimum-cost matching."""
    from scipy.optimize import linear_sum_assignment

    inverse = np.linalg.inv(lattice)
    worst = 0.0
    for key in sorted({_class_key(row) for row in want_rows}, key=repr):
        want = np.array([row["cart"] for row in want_rows if _class_key(row) == key])
        got = np.array([row["cart"] for row in got_rows if _class_key(row) == key])
        frac = (got[:, None, :] - want[None, :, :]) @ inverse
        frac -= np.round(frac)
        cost = np.linalg.norm(frac @ lattice, axis=-1)
        rows, cols = linear_sum_assignment(cost)
        worst = max(worst, float(cost[rows, cols].max()))
    return worst


@pytest.mark.parametrize("path,decimals", CASES, ids=lambda value: getattr(value, "name", str(value)))
def test_cif_snapshot_matches_without_desktop_dependencies(path: Path, decimals: int):
    expected = _snapshot(path)
    script = textwrap.dedent(
        """
        import json
        import sys

        class _Blocker:
            _prefixes = ("pymatgen", "ase", "scipy", "spglib")

            def find_spec(self, name, path, target=None):
                if name in ("numpy", "networkx") or name.startswith(("numpy.", "networkx.")):
                    return None
                if name in self._prefixes or any(name.startswith(prefix + ".") for prefix in self._prefixes):
                    raise ImportError(name)
                return None

        sys.meta_path.insert(0, _Blocker())
        """
    ) + _SNAPSHOT_SOURCE + f"\nprint(json.dumps(snapshot({str(path)!r})))\n"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    actual = json.loads(completed.stdout)

    lattice = np.asarray(expected["lattice"], dtype=float)
    # Half a unit in the last printed decimal of the CIF fractional
    # coordinates, mapped to angstrom through the cell edges.
    frac_half_quantum = 0.5 * 10.0 ** -decimals
    position_bound_A = frac_half_quantum * float(np.linalg.norm(lattice, axis=1).sum())

    got_rows, want_rows = actual["rows"], expected["rows"]
    assert len(got_rows) == len(want_rows)
    assert Counter(map(_class_key, got_rows)) == Counter(map(_class_key, want_rows))
    worst = _max_matched_distance(got_rows, want_rows, lattice)
    assert worst <= position_bound_A, (
        f"{path.name}: matched atoms differ by {worst:.3e} A; CIF precision "
        f"({decimals} decimals) allows {position_bound_A:.3e} A"
    )


def test_explicit_bonds_use_carrier_minimum_image_without_ase():
    """``identify_molecules(..., explicit_bonds=[(0, 1)])`` must not need ASE.

    The two sites are the same contact after a two-cell translation. The
    carrier has to expose ``get_distance`` and report image shift (-2, 0, 0).
    """
    script = textwrap.dedent(
        """
        import json
        import sys

        class _Blocker:
            _prefixes = ("pymatgen", "ase", "scipy", "spglib")

            def find_spec(self, name, path, target=None):
                if name in ("numpy", "networkx") or name.startswith(("numpy.", "networkx.")):
                    return None
                if name in self._prefixes or any(name.startswith(prefix + ".") for prefix in self._prefixes):
                    raise ImportError(name)
                return None

        sys.meta_path.insert(0, _Blocker())
        import numpy as np
        from molcrys_kit.compat.atoms import Atoms
        from molcrys_kit.io.cif import identify_molecules

        atoms = Atoms(
            symbols=["C", "C"],
            positions=[[0.0, 0.0, 0.0], [20.5, 0.0, 0.0]],
            cell=np.diag([10.0, 10.0, 10.0]),
            pbc=True,
        )
        molecules = identify_molecules(atoms, explicit_bonds=[(0, 1)])
        assert len(molecules) == 1, len(molecules)
        records = molecules[0].info["bond_records"]
        assert len(records) == 1
        record = records[0]
        print(json.dumps({
            "shift": [int(value) for value in record["right_image_shift"]],
            "length": float(np.linalg.norm(record["vector"])),
        }))
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["shift"] == [-2, 0, 0]
    assert payload["length"] == pytest.approx(0.5)
