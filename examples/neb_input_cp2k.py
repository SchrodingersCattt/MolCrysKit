"""Example engine writer: a CP2K ``BAND`` deck from reactive handoff images.

This file is an example, not part of the ``molcrys_kit`` package. It shows how
to add an input writer for one external code behind the engine-neutral
interface of :mod:`molcrys_kit.io.neb_input`:

    writer(handoff, directory, **options) -> list[pathlib.Path]

Call :func:`register_cp2k_writer` once, then use
``molcrys_kit.io.write_neb_input(images, directory, engine="cp2k")``. The
writer needs no CP2K installation and starts no calculation.

The deck is deliberately small: the cell, the declared charge and
multiplicity, one ``&REPLICA`` per image and a GPW ``&DFT`` block whose
numerical settings are starting values. It has not been run through CP2K;
check the keywords against your CP2K version before relying on it.

Replica coordinates are written to plain XYZ files next to the deck and are
referenced by ``COORD_FILE_NAME``. Images are written as they are: they share
one cell and are continuous along the path, so nothing is wrapped. ``BAND``
keeps the cell fixed, and ``ALIGN_FRAMES`` and ``ROTATE_FRAMES`` are switched
off because rotating a periodic image is not a symmetry of the crystal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from molcrys_kit.io import register_neb_input_writer
from molcrys_kit.operations import (
    ReactiveHandoff,
    ReactiveHandoffFormatError,
    check_reactive_neb_band,
)

ENGINE_NAME = "cp2k"
# Starting values only. Convergence with respect to them is the caller's task.
CP2K_BAND_DEFAULT_CUTOFF_RY = 400.0
CP2K_BAND_DEFAULT_REL_CUTOFF_RY = 60.0
CP2K_BAND_DEFAULT_BASIS_SET = "DZVP-MOLOPT-SR-GTH"
CP2K_BAND_DEFAULT_POTENTIAL = "GTH-PBE"
# Data files of the CP2K distribution that hold the defaults above. The MOLOPT
# basis sets are not in CP2K's default ``BASIS_SET`` file, so the deck names
# the file explicitly.
CP2K_BAND_DEFAULT_BASIS_SET_FILE = "BASIS_MOLOPT"
CP2K_BAND_DEFAULT_POTENTIAL_FILE = "GTH_POTENTIALS"
CP2K_BAND_DEFAULT_XC_FUNCTIONAL = "PBE"
CP2K_BAND_COORDINATE_DECIMALS = 10

_BAND_TYPES = ("CI-NEB", "IT-NEB", "B-NEB", "D-NEB", "SM", "EB")


def _row(values: Any) -> str:
    width = CP2K_BAND_COORDINATE_DECIMALS
    return " ".join(f"{float(value):.{width}f}" for value in values)


def _write_xyz(path: Path, symbols: list[str], positions: np.ndarray, comment: str) -> None:
    lines = [str(len(symbols)), comment]
    lines += [f"{symbol} {_row(row)}" for symbol, row in zip(symbols, positions)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _cp2k_unrestricted(handoff: ReactiveHandoff, override: bool | None) -> bool:
    """Check that the deck can represent the declared electronic state."""
    state = handoff.electronic_state
    open_shell = handoff.multiplicity != 1
    unrestricted = state.get("unrestricted", open_shell)
    if not isinstance(unrestricted, bool) or (open_shell and not unrestricted):
        raise ValueError("CP2K cannot represent this electronic_state.unrestricted declaration")
    if override is not None and override != unrestricted:
        raise ValueError("CP2K unrestricted option conflicts with the declared electronic state")
    for side in ("reactant", "product"):
        record = state.get(side) or {}
        if (
            record.get("formal_charges")
            or record.get("radical_sites")
            or any(record.get("fragment_charges", ()))
            or record.get("radical_count")
        ):
            raise ValueError(
                f"CP2K example cannot represent electronic_state.{side} "
                "site-specific charges or radical sites"
            )
    if any(
        image.get_initial_charges().any() or image.get_initial_magnetic_moments().any()
        for image in handoff.images
    ):
        raise ValueError("CP2K example cannot represent initial atomic charges or magnetic moments")
    return unrestricted


def write_cp2k_band_input(
    handoff: ReactiveHandoff,
    directory: str | Path,
    *,
    project: str = "reactive_band",
    band_type: str = "CI-NEB",
    basis_sets: Mapping[str, str] | None = None,
    potentials: Mapping[str, str] | None = None,
    basis_set_file: str = CP2K_BAND_DEFAULT_BASIS_SET_FILE,
    potential_file: str = CP2K_BAND_DEFAULT_POTENTIAL_FILE,
    xc_functional: str = CP2K_BAND_DEFAULT_XC_FUNCTIONAL,
    cutoff_Ry: float = CP2K_BAND_DEFAULT_CUTOFF_RY,
    rel_cutoff_Ry: float = CP2K_BAND_DEFAULT_REL_CUTOFF_RY,
    k_spring: float | None = None,
    unrestricted: bool | None = None,
) -> list[Path]:
    """Write ``<project>.inp`` and one XYZ file per image; return their paths.

    ``handoff`` is a ``molcrys_kit.operations.ReactiveHandoff``. Its
    charge and multiplicity are written as ``CHARGE`` and ``MULTIPLICITY``.
    ``UKS`` follows the declared spin treatment. If given, ``unrestricted``
    must agree with it. Site-specific electronic states and ASE image
    constraints are refused because this example does not encode them.
    ``basis_sets`` and ``potentials`` map element symbols to names; missing
    elements use one default basis and potential family. ``basis_set_file``
    and ``potential_file`` are written as ``BASIS_SET_FILE_NAME`` and
    ``POTENTIAL_FILE_NAME``; change them together with the names. ``k_spring`` is
    written only when given. Only fully periodic cells are supported.
    """
    invariant = check_reactive_neb_band(handoff)
    if invariant["endpoint_violations"]:
        raise ReactiveHandoffFormatError(
            "input band: " + "; ".join(invariant["endpoint_violations"])
        )
    images = handoff.images
    if not all(images[0].pbc):
        raise ValueError("the CP2K example writer supports fully periodic cells only")
    if any(image.constraints for image in images):
        raise ValueError("the CP2K example writer does not support ASE image constraints")
    unrestricted = _cp2k_unrestricted(handoff, unrestricted)
    if band_type not in _BAND_TYPES:
        raise ValueError(f"band_type must be one of {_BAND_TYPES}")
    if not str(project) or any(character.isspace() for character in str(project)):
        raise ValueError("project must be a non-empty name without whitespace")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    symbols = images[0].get_chemical_symbols()
    cell = np.asarray(images[0].cell, dtype=float)
    charge = int(handoff.charge)
    multiplicity = int(handoff.multiplicity)

    replica_files: list[Path] = []
    width = max(2, len(str(len(images) - 1)))
    for index, image in enumerate(images):
        name = f"{project}-replica-{index:0{width}d}.xyz"
        lam = float(image.info["path_lambda"])
        _write_xyz(
            target / name,
            symbols,
            np.asarray(image.positions, dtype=float),
            f"image {index} path_lambda {lam:.12f}",
        )
        replica_files.append(target / name)

    lines = [
        "&GLOBAL",
        f"  PROJECT {project}",
        "  RUN_TYPE BAND",
        "&END GLOBAL",
        "&MOTION",
        "  &BAND",
        f"    BAND_TYPE {band_type}",
        f"    NUMBER_OF_REPLICA {len(images)}",
        "    ALIGN_FRAMES .FALSE.",
        "    ROTATE_FRAMES .FALSE.",
    ]
    if k_spring is not None:
        lines.append(f"    K_SPRING {float(k_spring):.8f}")
    for path in replica_files:
        lines += ["    &REPLICA", f"      COORD_FILE_NAME {path.name}", "    &END REPLICA"]
    lines += [
        "  &END BAND",
        "&END MOTION",
        "&FORCE_EVAL",
        "  METHOD QS",
        "  &DFT",
        f"    BASIS_SET_FILE_NAME {basis_set_file}",
        f"    POTENTIAL_FILE_NAME {potential_file}",
        f"    CHARGE {charge}",
        f"    MULTIPLICITY {multiplicity}",
        f"    UKS {'.TRUE.' if unrestricted else '.FALSE.'}",
        "    &QS",
        "      METHOD GPW",
        "    &END QS",
        "    &MGRID",
        f"      CUTOFF {float(cutoff_Ry):.1f}",
        f"      REL_CUTOFF {float(rel_cutoff_Ry):.1f}",
        "    &END MGRID",
        "    &XC",
        f"      &XC_FUNCTIONAL {xc_functional}",
        "      &END XC_FUNCTIONAL",
        "    &END XC",
        "  &END DFT",
        "  &SUBSYS",
        "    &CELL",
        f"      A {_row(cell[0])}",
        f"      B {_row(cell[1])}",
        f"      C {_row(cell[2])}",
        "      PERIODIC XYZ",
        "    &END CELL",
        "    &COORD",
    ]
    lines += [
        f"      {symbol} {_row(row)}" for symbol, row in zip(symbols, images[0].positions)
    ]
    lines.append("    &END COORD")
    for symbol in sorted(set(symbols)):
        lines += [
            f"    &KIND {symbol}",
            f"      BASIS_SET {dict(basis_sets or {}).get(symbol, CP2K_BAND_DEFAULT_BASIS_SET)}",
            f"      POTENTIAL {dict(potentials or {}).get(symbol, CP2K_BAND_DEFAULT_POTENTIAL)}",
            "    &END KIND",
        ]
    lines += ["  &END SUBSYS", "&END FORCE_EVAL"]
    deck = target / f"{project}.inp"
    deck.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [deck, *replica_files]


def _read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    rows = path.read_text(encoding="utf-8").splitlines()
    count = int(rows[0].split()[0])
    body = [row.split() for row in rows[2 : 2 + count]]
    if len(body) != count or any(len(row) < 4 for row in body):
        raise ValueError(f"{path.name} is not a complete XYZ file")
    return [row[0] for row in body], np.asarray([row[1:4] for row in body], dtype=float)


def read_cp2k_band_input(path: str | Path) -> dict[str, Any]:
    """Parse a deck written by :func:`write_cp2k_band_input` for a dry run.

    Returns the run type, band type, replica count, charge, multiplicity, the
    ``UKS`` flag, the cell rows, the periodicity keyword, the ``&COORD``
    symbols and positions, and the symbols and positions of every referenced
    replica file. It reads the small subset this module writes; it is not a
    general CP2K input parser and runs no calculation.
    """
    deck = Path(path)
    stack: list[str] = []
    values: dict[str, list[list[str]]] = {}
    for raw in deck.read_text(encoding="utf-8").splitlines():
        line = raw.split("!")[0].split("#")[0].strip()
        if not line:
            continue
        tokens = line.split()
        if tokens[0].upper() == "&END":
            if not stack:
                raise ValueError(f"{deck.name}: unbalanced &END")
            stack.pop()
            continue
        if tokens[0].startswith("&"):
            stack.append(tokens[0][1:].upper())
            if len(tokens) > 1:
                values.setdefault("/".join(stack), []).append(tokens[1:])
            continue
        key = "/".join(stack + ([] if stack and stack[-1] == "COORD" else [tokens[0].upper()]))
        values.setdefault(key, []).append(tokens if stack and stack[-1] == "COORD" else tokens[1:])
    if stack:
        raise ValueError(f"{deck.name}: unclosed section {stack[-1]}")

    def single(key: str) -> list[str]:
        found = values.get(key)
        if not found or len(found) != 1:
            raise ValueError(f"{deck.name}: expected exactly one {key}")
        return found[0]

    coord = values.get("FORCE_EVAL/SUBSYS/COORD", [])
    replica_names = [row[0] for row in values.get("MOTION/BAND/REPLICA/COORD_FILE_NAME", [])]
    replicas = [_read_xyz(deck.parent / name) for name in replica_names]
    return {
        "project": single("GLOBAL/PROJECT")[0],
        "run_type": single("GLOBAL/RUN_TYPE")[0],
        "band_type": single("MOTION/BAND/BAND_TYPE")[0],
        "number_of_replica": int(single("MOTION/BAND/NUMBER_OF_REPLICA")[0]),
        "charge": int(single("FORCE_EVAL/DFT/CHARGE")[0]),
        "multiplicity": int(single("FORCE_EVAL/DFT/MULTIPLICITY")[0]),
        "uks": single("FORCE_EVAL/DFT/UKS")[0].upper() in {".TRUE.", "T", "TRUE"},
        "basis_set_file": single("FORCE_EVAL/DFT/BASIS_SET_FILE_NAME")[0],
        "potential_file": single("FORCE_EVAL/DFT/POTENTIAL_FILE_NAME")[0],
        "cell": np.asarray(
            [single(f"FORCE_EVAL/SUBSYS/CELL/{axis}") for axis in "ABC"], dtype=float
        ),
        "periodic": single("FORCE_EVAL/SUBSYS/CELL/PERIODIC")[0],
        "symbols": [row[0] for row in coord],
        "positions": np.asarray([row[1:4] for row in coord], dtype=float).reshape(-1, 3),
        "kinds": sorted(row[0] for row in values.get("FORCE_EVAL/SUBSYS/KIND", [])),
        "replica_files": replica_names,
        "replica_symbols": [item[0] for item in replicas],
        "replica_positions": [item[1] for item in replicas],
    }


def register_cp2k_writer(*, overwrite: bool = False) -> None:
    """Make ``engine="cp2k"`` available to ``molcrys_kit.io.write_neb_input``."""
    register_neb_input_writer(ENGINE_NAME, write_cp2k_band_input, overwrite=overwrite)


__all__ = ["read_cp2k_band_input", "register_cp2k_writer", "write_cp2k_band_input"]