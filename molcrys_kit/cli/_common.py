"""Shared helpers for the MolCrysKit command line interface."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

import click

if TYPE_CHECKING:
    from molcrys_kit.structures import CrystalMolecule, MolecularCrystal


CRYSTAL_INPUT_EXTENSIONS = {".cif", ".vasp", ".poscar", ".contcar", ".extxyz", ".mryx"}


STRICT_FORMULA = click.option(
    "--strict-formula",
    is_flag=True,
    help=(
        "Require formula moiety and Z and reject mismatched candidates "
        "during disorder resolution."
    ),
)
INDEPENDENT_ASSEMBLIES = click.option(
    "--independent-assemblies",
    is_flag=True,
    help=(
        "Treat complete multi-group assemblies as independent during disorder "
        "resolution; verify source semantics first."
    ),
)
ALLOW_LOSSY_OCCUPANCY = click.option(
    "--allow-lossy-occupancy",
    is_flag=True,
    help=(
        "Allow writing a structure that still has partial occupancy to a "
        "format that cannot express occupancy (POSCAR, plain XYZ). "
        "Occupancy is dropped. The default is to refuse."
    ),
)


CHECK_EDIT = click.option(
    "--check",
    is_flag=True,
    help=(
        "Read the written file back, compare it with the input and print a "
        "report. Exits 1 when a check fails; the file is kept."
    ),
)


def require_ase(operation: str) -> None:
    """Fail explicitly only when the selected operation needs unavailable ASE."""
    try:
        import_module("ase")
    except ModuleNotFoundError as error:
        if error.name != "ase":
            raise
        raise click.ClickException(
            f'{operation} requires ASE. Install with: python -m pip install "molcrys-kit[desktop]"'
        ) from error


def load_crystal(
    path: str | Path,
    *,
    resolve_disorder: bool = False,
    bond_scale: float = 1.0,
    strict_formula: bool = False,
    independent_assemblies: bool = False,
    attach_chemistry: bool = True,
) -> MolecularCrystal:
    """Load a MolecularCrystal from a supported structure file.

    ``strict_formula`` and ``independent_assemblies`` are forwarded to CIF
    disorder resolution. Both default to false. They apply only when
    ``resolve_disorder`` is true, so callers that omit them keep legacy
    coupling, geometry heuristics, and soft formula filtering.
    Geometry-only CIF commands can omit the inferred chemistry snapshot.
    """
    from molcrys_kit.io import read_mol_crystal

    if (strict_formula or independent_assemblies) and not resolve_disorder:
        raise click.UsageError(
            "strict_formula and independent_assemblies apply only when "
            "resolve_disorder is true."
        )

    file_path = Path(path)
    suffix = file_path.suffix.lower()
    name = file_path.name.lower()

    if suffix == ".mryx":
        from molcrys_kit.io import read_mryx

        if resolve_disorder:
            raise click.UsageError("MRYX disorder resolution is not supported; raw groups are retained as metadata.")
        return read_mryx(file_path, bond_scale=bond_scale)

    if suffix == ".cif":
        try:
            return read_mol_crystal(
                str(file_path),
                attach_chemistry=attach_chemistry,
                resolve_disorder=resolve_disorder,
                bond_scale=bond_scale,
                strict_formula=strict_formula,
                independent_assemblies=independent_assemblies,
            )
        except ValueError as exc:
            # Opt-in flags should fail as a CLI error, matching ``disorder``.
            # Callers that omit them still see the original exception.
            if strict_formula or independent_assemblies:
                raise click.ClickException(str(exc)) from exc
            raise
    if suffix in {".vasp", ".poscar"} or name in {"poscar", "contcar"}:
        if resolve_disorder:
            raise click.UsageError(
                "POSCAR/CONTCAR disorder resolution is not supported."
            )
        require_ase("POSCAR input")
        from molcrys_kit.io import read_poscar

        return read_poscar(str(file_path), bond_scale=bond_scale)
    if suffix == ".extxyz":
        if resolve_disorder:
            raise click.UsageError(
                "ExtXYZ disorder resolution is not supported; "
                "raw occupancy and disorder metadata are retained."
            )
        require_ase("ExtXYZ input")
        from molcrys_kit.io import read_extxyz

        crystal = read_extxyz(str(file_path), bond_scale=bond_scale)
        if isinstance(crystal, list):
            if not crystal:
                raise click.ClickException(f"No frames found in {file_path}")
            return crystal[-1]
        return crystal

    raise click.ClickException(
        f"Unsupported input format for {file_path!s}; expected CIF, POSCAR/CONTCAR, ExtXYZ, or MRYX."
    )


def structure_export_format(path: str | Path) -> str | None:
    """Return the describe_structure_export key for a CLI output path."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    name = file_path.name.lower()
    if suffix == ".cif":
        return "cif_p1"
    if suffix in {".vasp", ".poscar"} or name in {"poscar", "contcar"}:
        return "poscar"
    if suffix == ".xyz":
        return "xyz"
    if suffix == ".extxyz":
        return "extxyz"
    return None


def collect_occupancies(obj: MolecularCrystal | CrystalMolecule | Iterable[MolecularCrystal]) -> list[float]:
    """Collect per-site occupancies from a crystal, molecule, or frame sequence."""
    from molcrys_kit.constants.config import KEY_OCCUPANCY
    from molcrys_kit.structures import CrystalMolecule, MolecularCrystal

    if isinstance(obj, MolecularCrystal):
        occupancies: list[float] = []
        for molecule in obj.molecules:
            arrays = getattr(molecule, "arrays", {})
            values = arrays.get(KEY_OCCUPANCY) if arrays else None
            if values is None:
                occupancies.extend(1.0 for _ in range(len(molecule)))
            else:
                occupancies.extend(float(value) for value in values)
        return occupancies
    if isinstance(obj, CrystalMolecule):
        arrays = getattr(obj, "arrays", {})
        values = arrays.get(KEY_OCCUPANCY) if arrays else None
        if values is None:
            return []
        return [float(value) for value in values]
    occupancies = []
    for item in obj:
        occupancies.extend(collect_occupancies(item))
    return occupancies


def format_remaining_partial_occupancy_warning(subject: str, partial_count: int) -> str:
    """Return the shared residual-occupancy warning for a replica or supercell."""
    return (
        f"Warning: {subject} still contains {partial_count} "
        "partial-occupancy sites. Inspect the source alternatives before using it as "
        "a fully occupied model."
    )


def format_partial_sites(entries: Iterable[dict[str, Any]], limit: int = 5) -> list[str]:
    """Lines naming the sites left partly occupied and why."""
    entries = list(entries)
    lines = [
        f"  {entry['label']} ({len(entry['sites'])} site(s), occupancy "
        f"{entry['occupancy']:g}): {entry['reason']}"
        for entry in entries[:limit]
    ]
    if len(entries) > limit:
        lines.append(f"  ... and {len(entries) - limit} more label(s); --report lists all")
    return lines


def _resolve_allow_lossy_occupancy(allow_lossy_occupancy: bool | None) -> bool:
    if allow_lossy_occupancy is not None:
        return bool(allow_lossy_occupancy)
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return False
    return bool(ctx.params.get("allow_lossy_occupancy", False))


def _format_expresses_occupancy(fmt: str) -> bool:
    """Return whether *fmt* can store occupancy, using describe_structure_export.

    CIF and ExtXYZ are answered without importing the catalogue: that import
    loads ``operations.forward`` through ``operations/__init__.py`` and
    requires ASE, which must not happen on a core-profile CIF write.
    """
    if fmt in {
        "cif_p1",
        "cif_asu",
        "cif_statistical_p1",
        "cif_statistical_asu",
        "extxyz",
        "ase",
    }:
        return True
    try:
        from molcrys_kit.io import describe_structure_export
    except ModuleNotFoundError:
        return False
    try:
        return bool(describe_structure_export(fmt).get("occupancy"))
    except ModuleNotFoundError as error:
        if getattr(error, "name", None) == "ase":
            return False
        raise


def _refuse_unsupported_partial_occupancy(
    obj: MolecularCrystal | CrystalMolecule | Iterable[MolecularCrystal],
    path: str | Path,
    *,
    allow_lossy_occupancy: bool,
) -> None:
    from molcrys_kit.io.cif import DisorderInfo

    fmt = structure_export_format(path)
    if fmt is None or _format_expresses_occupancy(fmt):
        return
    partial_count = DisorderInfo.count_partial_occupancies(collect_occupancies(obj))
    if not partial_count:
        return
    if allow_lossy_occupancy:
        return
    pretty = {"poscar": "POSCAR", "xyz": "plain XYZ"}.get(fmt, fmt)
    raise click.ClickException(
        f"Refusing to write {partial_count} partial-occupancy site(s) to "
        f"{Path(path).name}: {pretty} cannot express occupancy. Re-run with "
        "--allow-lossy-occupancy for a lossy conversion, or choose a format "
        "that preserves occupancy (CIF, ExtXYZ)."
    )


def write_structure(
    obj: MolecularCrystal | CrystalMolecule | Iterable[MolecularCrystal],
    path: str | Path,
    *,
    allow_lossy_occupancy: bool | None = None,
) -> None:
    """Write a crystal, molecule, or frame sequence using the output suffix."""
    import numpy as np

    from molcrys_kit.io import write_cif, write_xyz
    from molcrys_kit.structures import CrystalMolecule, MolecularCrystal

    file_path = Path(path)
    suffix = file_path.suffix.lower()
    name = file_path.name.lower()
    # Require ASE before consulting the export catalogue for formats whose
    # writers already need it, so a core-profile install still gets the
    # desktop-extra message instead of a raw import traceback.
    if suffix in {".vasp", ".poscar"} or name in {"poscar", "contcar"}:
        require_ase("POSCAR output")
    elif suffix == ".xyz" and isinstance(obj, MolecularCrystal):
        require_ase("Whole-crystal XYZ output")
    elif suffix == ".extxyz":
        require_ase("ExtXYZ output")
    _refuse_unsupported_partial_occupancy(
        obj,
        file_path,
        allow_lossy_occupancy=_resolve_allow_lossy_occupancy(allow_lossy_occupancy),
    )
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".cif":
        if isinstance(obj, MolecularCrystal):
            # CIF supports a small MolCrysKit side-table for transform
            # provenance; pass crystal metadata so it survives this export.
            write_cif(obj, str(file_path), metadata=obj.metadata)
            return
        if isinstance(obj, CrystalMolecule):
            lattice = np.asarray(obj.get_cell().array, dtype=float)
            if np.allclose(lattice, 0) or abs(float(np.linalg.det(lattice))) < 1e-8:
                raise click.ClickException(
                    "CIF output for a molecule requires a non-zero cell; use --center-vacuum."
                )
            crystal = MolecularCrystal(
                lattice=lattice,
                molecules=[obj],
                pbc=tuple(bool(flag) for flag in obj.get_pbc()),
            )
            write_cif(crystal, str(file_path))
            return
        raise click.ClickException("CIF output requires a MolecularCrystal")
    if suffix in {".vasp", ".poscar"} or name in {"poscar", "contcar"}:
        if isinstance(obj, MolecularCrystal):
            require_ase("POSCAR output")
            from molcrys_kit.io import write_poscar

            write_poscar(obj, str(file_path))
            return
        raise click.ClickException("POSCAR output requires a MolecularCrystal")
    if suffix == ".xyz":
        if isinstance(obj, MolecularCrystal):
            # Whole-crystal XYZ output is a flattened ASE Atoms view.  The
            # project writer below is intentionally molecule/cluster oriented.
            require_ase("Whole-crystal XYZ output")
            from ase.io import write

            write(str(file_path), obj.to_ase(), format="xyz")
            return
        if isinstance(obj, CrystalMolecule):
            write_xyz(obj, str(file_path))
            return
        raise click.ClickException("XYZ output requires a MolecularCrystal or CrystalMolecule")
    if suffix == ".extxyz":
        require_ase("ExtXYZ output")
        from molcrys_kit.io import write_extxyz

        if isinstance(obj, CrystalMolecule):
            from ase.io import write

            write(str(file_path), obj.to_ase(), format="extxyz")
            return
        write_extxyz(obj, str(file_path))
        return

    raise click.ClickException(
        f"Unsupported output format for {file_path!s}; use .cif, .vasp/.poscar, .xyz, or .extxyz."
    )


def write_crystal_sequence(
    crystals: list[MolecularCrystal],
    output: str | Path,
    *,
    allow_lossy_occupancy: bool | None = None,
) -> list[Path]:
    """Write one or more crystal frames to a file or a numbered file set."""
    output_path = Path(output)
    allow = _resolve_allow_lossy_occupancy(allow_lossy_occupancy)
    if len(crystals) == 1:
        write_structure(crystals[0], output_path, allow_lossy_occupancy=allow)
        return [output_path]

    if output_path.suffix.lower() == ".extxyz":
        write_structure(crystals, output_path, allow_lossy_occupancy=allow)
        return [output_path]

    stem = output_path.with_suffix("")
    suffix = output_path.suffix or ".cif"
    written: list[Path] = []
    for idx, crystal in enumerate(crystals):
        path = stem.parent / f"{stem.name}_replica{idx}{suffix}"
        write_structure(crystal, path, allow_lossy_occupancy=allow)
        written.append(path)
    return written


def rows_to_json(rows: Any) -> str:
    """Return pretty JSON using dataclass/object __dict__ fallback."""
    def default(obj: Any) -> Any:
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        return str(obj)

    return json.dumps(rows, indent=2, default=default)


def echo_paths(paths: Iterable[Path]) -> None:
    for path in paths:
        click.echo(f"Wrote {path}")


def check_written_edit(
    source: str | Path,
    written: Iterable[Path],
    edit: str,
    *,
    bond_scale: float = 1.0,
    as_json: bool = False,
    undecided: Iterable[Any] = (),
    findings: Iterable[Any] = (),
    **requested: Any,
) -> None:
    """Report whether written files are sound edits of ``source``; exit 1 if not.

    ``undecided`` holds the ``partial_sites`` of each written frame, in order,
    and ``findings`` what the resolver found on it.
    """
    from molcrys_kit.analysis.edit_check import check_edit

    before = load_crystal(source, bond_scale=bond_scale, attach_chemistry=False)
    undecided, findings = list(undecided), list(findings)
    reports = []
    for path in written:
        if Path(path).suffix.lower() == ".extxyz":
            from molcrys_kit.io import read_extxyz

            frames = read_extxyz(str(path), index=":", bond_scale=bond_scale)
            frames = frames if isinstance(frames, list) else [frames]
        elif Path(path).suffix.lower() == ".xyz":
            raise click.ClickException("--check needs a format that stores the cell; write CIF, POSCAR or ExtXYZ.")
        else:
            frames = [load_crystal(path, bond_scale=bond_scale, attach_chemistry=False)]
        for number, frame in enumerate(frames):
            label = str(path) if len(frames) == 1 else f"{path} frame {number}"
            reasons = undecided[len(reports)] if len(reports) < len(undecided) else ()
            known = findings[len(reports)] if len(reports) < len(findings) else None
            reports.append(
                (label, check_edit(before, frame, edit, undecided=reasons, findings=known, **requested))
            )
    if as_json:
        click.echo(rows_to_json([{"file": label, **report.to_dict()} for label, report in reports]))
    else:
        for label, report in reports:
            click.echo(f"{label}\n{report.summary()}")
    if not all(report.passed for _, report in reports):
        raise SystemExit(1)
