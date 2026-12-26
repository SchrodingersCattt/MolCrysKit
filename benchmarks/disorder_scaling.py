"""Single-thread, same-interpreter benchmark across independent git worktrees.

Run this script with PYTHONPATH set to each checkout in turn. Supply public
CIF paths as arguments. Examples and interpretation in disorder-integrity.md.
No external downloads or absolute timing assertions.
"""

# ruff: noqa: E402  # Set thread counts before importing numerical libraries.
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from ase.neighborlist import neighbor_list
from click.testing import CliRunner

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites,
)
from molcrys_kit.cli import main
from molcrys_kit.io.cif import scan_cif_disorder


def controls(folder):
    """Identical fractional sites with dense and sparse Cartesian contacts."""
    from pymatgen.symmetry.groups import SpaceGroup

    operations = sorted(o.as_xyz_str() for o in SpaceGroup("Fm-3m").symmetry_ops)
    sites = np.random.default_rng(42).uniform(0.01, 0.49, (6, 3))
    for name, length in (("dense", 15), ("sparse", 65)):
        path = folder / f"{name}.cif"
        with path.open("w") as f:
            print("data_control", file=f)
            for axis in "abc":
                print(f"_cell_length_{axis} {length}", file=f)
            for angle in ("alpha", "beta", "gamma"):
                print(f"_cell_angle_{angle} 90", file=f)
            print("_symmetry_space_group_name_H-M 'F m -3 m'", file=f)
            print("loop_\n_symmetry_equiv_pos_as_xyz", file=f)
            for op in operations:
                print(f"'{op}'", file=f)
            print(
                "loop_\n_atom_site_label\n_atom_site_type_symbol\n"
                "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
                "_atom_site_occupancy",
                file=f,
            )
            for i, point in enumerate(sites):
                print(f"C{i}", "C", *point, 0.04, file=f)
        yield path


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def audit(path, method, repeat):
    source = scan_cif_disorder(str(path))
    full = {i for i, occ in enumerate(source.occupancies) if occ >= 1.0}
    samples = []
    for _ in range(repeat):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = generate_ordered_replicas_from_disordered_sites(
                str(path),
                method=method,
                random_seed=42,
                return_kept_indices=True,
            )
        crystal, kept = results[0]
        atoms = crystal.to_ase()
        assert len(set(kept)) == len(kept) == len(atoms)
        assert Counter(atoms.get_chemical_symbols()) == Counter(
            source.symbols[i] for i in kept
        )
        samples.append(
            dict(
                sites=len(source.labels),
                retained=len(kept),
                full=len(full),
                missing_full=len(full.difference(kept)),
                selection=signature([int(i) for i in kept]),
                topology=sorted(m.get_chemical_formula() for m in crystal.molecules),
                overlaps=len(neighbor_list("d", atoms, 0.65)) // 2,
                warnings=dict(Counter(w.category.__name__ for w in caught)),
            )
        )
    return dict(samples[0], deterministic=all(s == samples[0] for s in samples))


def benchmark(path, folder, repeats, methods, cold):
    runner = CliRunner()
    output = folder / "ordered.cif"
    for args in (
        ["io", "info"],
        ["io", "molecules"] if cold else ["io", "molecules", "--json"],
        ["operate", "disorder", "-o", str(output)],
    ):
        times, hashes = [], []
        for _ in range(repeats):
            start = perf_counter()
            if cold:
                stdout = subprocess.run(
                    ["mck", *args, str(path)],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            else:
                result = runner.invoke(main, [*args, str(path)], catch_exceptions=False)
                if result.exit_code:
                    raise RuntimeError(result.output)
                stdout = result.stdout
            times.append(perf_counter() - start)
            if "--json" in args:
                json.loads(stdout)
            payload = output.read_text() if args[0] == "operate" else stdout
            hashes.append(signature(payload))
        yield dict(
            case=path.name,
            command=args[1],
            seconds=times,
            median=median(times),
            deterministic=len(set(hashes)) == 1,
            output=hashes[0],
        )
    for method in methods:
        yield dict(case=path.name, method=method, **audit(path, method, repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Launch mck for each sample, including startup and text inventory",
    )
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--audit", action="append", choices=["optimal", "random"], default=[]
    )
    options = parser.parse_args()
    if options.repeats < 2 or not (options.paths or options.synthetic):
        parser.error("supply inputs or --synthetic, and at least two repetitions")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if options.synthetic:
            options.paths.extend(controls(directory))
        for cif in options.paths:
            for record in benchmark(
                cif, directory, options.repeats, options.audit, options.cold
            ):
                print(json.dumps(record), flush=True)
