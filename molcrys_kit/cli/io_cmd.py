"""I/O commands for the MolCrysKit CLI."""

from __future__ import annotations

import json
import logging
import os
import shlex
from pathlib import Path
from typing import Any

import click

from molcrys_kit.io.cif import DisorderInfo

from ._common import (
    ALLOW_LOSSY_OCCUPANCY,
    INDEPENDENT_ASSEMBLIES,
    STRICT_FORMULA,
    load_crystal,
    rows_to_json,
    write_structure,
)


logger = logging.getLogger(__name__)


def _round_triplet(values) -> list[float]:
    """Return a JSON-friendly coordinate triplet."""
    return [float(value) for value in values]


def _species_ids(crystal) -> list[str]:
    """Assign species labels using the shared StoichiometryAnalyzer classifier.

    Labels use formula grouping, a graph_invariant prefilter, and
    element-labeled VF2 isomorphism.  They are local to the current
    structure and molecule traversal order, not stable cross-structure
    chemical identifiers.
    """
    from molcrys_kit.analysis.stoichiometry import StoichiometryAnalyzer

    return StoichiometryAnalyzer(crystal).molecule_species_ids()


def _molecule_inventory(crystal) -> list[dict[str, Any]]:
    """Build JSON-friendly molecule inventory rows for a crystal."""
    from molcrys_kit.analysis.molecular_identity import ChemicalIdentity

    labels = _species_ids(crystal)
    rows: list[dict[str, Any]] = []
    atom_offset = 0

    for idx, molecule in enumerate(crystal.molecules):
        identity = ChemicalIdentity.from_molecule(
            molecule,
            idx,
            crystal=crystal,
            species_id=labels[idx],
        )
        row = identity.to_dict()
        row["index"] = idx
        row["atom_count"] = len(molecule)
        row["centroid"] = _round_triplet(molecule.get_centroid())
        try:
            row["centroid_frac"] = _round_triplet(molecule.get_centroid_frac())
        except (AttributeError, ValueError):
            row["centroid_frac"] = None
        atom_indices = getattr(molecule, "info", {}).get("atom_indices")
        if atom_indices is None:
            atom_indices = list(range(atom_offset, atom_offset + len(molecule)))
        row["atom_indices"] = [int(atom_index) for atom_index in atom_indices]
        rows.append(row)
        atom_offset += len(molecule)
    return rows


def _format_coord(values: list[float] | None) -> str:
    if values is None:
        return "-"
    return "(" + ", ".join(f"{value:.3f}" for value in values) + ")"


def _selector_count(
    index: int | None,
    formula: str | None,
    species_id: str | None,
    largest: bool,
    all_molecules: bool,
) -> int:
    return sum(
        [
            index is not None,
            formula is not None,
            species_id is not None,
            largest,
            all_molecules,
        ]
    )


def _selected_molecule_indices(
    rows: list[dict[str, Any]],
    *,
    index: int | None,
    formula: str | None,
    species_id: str | None,
    largest: bool,
    all_molecules: bool,
) -> list[int]:
    """Resolve CLI selector options to one or more molecule indices."""
    # Keep this guard even though extract_molecule() pre-validates the same
    # selector exclusivity at the CLI entrypoint. This helper remains a second
    # line of defense for any future non-CLI callers or refactors.
    selector_count = _selector_count(index, formula, species_id, largest, all_molecules)
    if selector_count > 1:
        raise click.UsageError(
            "Use only one molecule selector: --index, --formula, --species-id, --largest, or --all."
        )
    if not rows:
        raise click.ClickException("No molecules found in input structure.")
    if selector_count == 0:
        index = 0

    if all_molecules:
        return [int(row["index"]) for row in rows]
    if largest:
        return [int(max(rows, key=lambda row: row["atom_count"])["index"])]
    if index is not None:
        if index < 0 or index >= len(rows):
            raise click.ClickException(f"Molecule index {index} out of range 0..{len(rows) - 1}.")
        return [int(index)]
    if formula is not None:
        for row in rows:
            if row["formula"] == formula or row.get("hill_formula") == formula:
                return [int(row["index"])]
        raise click.ClickException(f"No molecule with formula {formula!r} found.")
    if species_id is not None:
        for row in rows:
            if row["species_id"] == species_id:
                return [int(row["index"])]
        raise click.ClickException(f"No molecule with species id {species_id!r} found.")

    raise click.ClickException("Could not resolve molecule selector.")


def _format_output_path(template: Path, row: dict[str, Any], *, multi: bool) -> Path:
    """Resolve an output template for a selected molecule."""
    values = {
        "index": row["index"],
        "molecule_index": row["index"],
        "formula": row["formula"],
        "species_id": row["species_id"],
    }
    text = str(template)
    if "{" in text and "}" in text:
        return Path(text.format(**values))
    if multi:
        return template.with_name(f"{template.stem}_{row['index']}{template.suffix}")
    return template


def _write_sidecar(path: Path, row: dict[str, Any], output_path: Path) -> None:
    payload = dict(row)
    payload["output"] = str(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _format_occupancy_sum(value: float) -> str:
    """Format an occupancy total without trailing zeros."""
    rounded = round(float(value), 6)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:.6f}".rstrip("0").rstrip(".")


def _replace_total_atoms_line(summary: str, replacement_lines: list[str]) -> str:
    """Swap the summary atom-count line for CLI-specific wording."""
    lines = summary.splitlines()
    rewritten: list[str] = []
    replaced = False
    for line in lines:
        if not replaced and line.startswith("  Total atoms:"):
            rewritten.extend(replacement_lines)
            replaced = True
        else:
            rewritten.append(line)
    if not replaced:
        rewritten.extend(replacement_lines)
    return "\n".join(rewritten)


def _loaded_site_count(crystal) -> int:
    return sum(len(molecule) for molecule in crystal.molecules)


def _assembly_labels(assemblies) -> list[str]:
    return sorted({str(item) for item in assemblies if item and str(item) != "."})


def _nonzero_groups(groups) -> list[int]:
    return sorted({int(item) for item in groups if int(item) != 0})


def _source_disorder_stats(dinfo) -> tuple[int, float, list[str], list[int], int]:
    n_partial = DisorderInfo.count_partial_occupancies(dinfo.occupancies)
    occupancy_sum = float(sum(dinfo.occupancies))
    assemblies = _assembly_labels(dinfo.assemblies)
    groups = _nonzero_groups(dinfo.disorder_groups)
    special = (
        sum(1 for order in dinfo.site_symmetry_order if order > 1)
        if dinfo.site_symmetry_order
        else 0
    )
    return n_partial, occupancy_sum, assemblies, groups, special


def _loaded_disorder_stats(crystal) -> tuple[int, float, list[str], list[int]]:
    # Read only the three metadata columns. Exporting the entire crystal to
    # ASE would also reconstruct periodic bond records and chemistry.
    from molcrys_kit.constants.config import KEY_ASSEMBLY, KEY_DISORDER_GROUP, KEY_OCCUPANCY

    def column(key, default):
        for molecule in crystal.molecules:
            if key in molecule.arrays:
                yield from molecule.arrays[key]
            else:
                yield from [default] * len(molecule)

    occupancies = list(column(KEY_OCCUPANCY, 1.0))
    return (
        DisorderInfo.count_partial_occupancies(occupancies),
        float(sum(occupancies)),
        _assembly_labels(column(KEY_ASSEMBLY, "")),
        _nonzero_groups(column(KEY_DISORDER_GROUP, 0)),
    )


def _counting_space_label(crystal) -> str:
    """Return 'unit cell' for a fully periodic crystal, else 'loaded structure'."""
    pbc = tuple(bool(flag) for flag in crystal.pbc)
    if pbc == (True, True, True):
        return "unit cell"
    return "loaded structure"


def _atom_count_lines(
    *,
    loaded_sites: int,
    remaining_partial: int,
    resolution_applied: bool,
    unresolved_disorder: bool,
    source_site_count: int | None,
    occupancy_sum: float | None,
    counting_space: str,
) -> list[str]:
    # Labels follow the loaded model's actual state, not the CLI flag.
    # Provenance (resolution applied) and remaining non-unit occupancies
    # are independent: a selected replica may still carry partial occupancy.
    if resolution_applied and remaining_partial == 0:
        lines = [f"  Total atoms (ordered {counting_space}): {loaded_sites}"]
        if source_site_count is not None:
            lines.append(
                f"  Source refined sites ({counting_space}): {source_site_count}"
            )
        return lines
    if resolution_applied:
        lines = [
            "  Disorder resolution: applied",
            f"  Total sites (selected replica): {loaded_sites}",
            f"  Partial-occupancy sites: {remaining_partial}",
        ]
        if occupancy_sum is not None:
            lines.append(
                f"  Occupancy sum ({counting_space}): {_format_occupancy_sum(occupancy_sum)}"
            )
        return lines
    if unresolved_disorder:
        lines = [
            f"  Total sites (including disorder, {counting_space}): {loaded_sites}"
        ]
        if occupancy_sum is not None:
            lines.append(
                f"  Occupancy sum ({counting_space}): {_format_occupancy_sum(occupancy_sum)}"
            )
        return lines
    return [f"  Total atoms: {loaded_sites}"]


_WINDOWS_CMD_UNSAFE = frozenset(' \t"&|<>^()%!^=;,')


def _quote_windows_cmd_path(text: str) -> str:
    """Quote a path for cmd.exe without treating backslashes as escapes."""
    if text and not any(ch in _WINDOWS_CMD_UNSAFE for ch in text):
        return text
    escaped = text.replace("%", "%%").replace('"', '""')
    return f'"{escaped}"'


def _quote_cli_path(path: Path | str) -> str:
    """Quote a path so the warning command is copy-pasteable on this platform."""
    text = os.fspath(path)
    if os.name == "nt":
        return _quote_windows_cmd_path(text)
    return shlex.quote(text)


def _supports_disorder_resolution(path: Path) -> bool:
    return path.suffix.lower() == ".cif"


def _unresolved_disorder_warning(path: Path) -> list[str]:
    lines = [
        "Warning: The current model contains partial occupancies "
        "or unresolved disorder metadata. The reported site "
        "count should not be interpreted as an ordered atom count.",
    ]
    if _supports_disorder_resolution(path):
        lines.append(
            "To inspect an ordered replica, re-run with --resolve-disorder, "
            "for example:"
        )
        lines.append(f"  mck io info --resolve-disorder {_quote_cli_path(path)}")
    return lines


def _remaining_partial_occupancy_warning() -> list[str]:
    return [
        "Warning: The selected replica still contains non-unit occupancies. "
        "The reported site count is not a fully occupied atom count.",
    ]


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--resolve-disorder", is_flag=True, default=False,
              help="Resolve crystallographic disorder before molecule identification.")
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@click.option("--bond-scale", type=float, default=1.0, show_default=True,
              help="Scale factor for bonding thresholds (< 1.0 tightens, > 1.0 loosens).")
def info(
    input: Path,
    resolve_disorder: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    bond_scale: float,
) -> None:
    """Print a concise molecular-crystal summary."""
    crystal = load_crystal(
        input,
        attach_chemistry=False,
        resolve_disorder=resolve_disorder,
        bond_scale=bond_scale,
        strict_formula=strict_formula,
        independent_assemblies=independent_assemblies,
    )

    source_site_count = None
    occupancy_sum = None
    source_has_disorder = False
    dinfo = None
    n_partial = 0
    assemblies: list[str] = []
    groups: list[int] = []
    special = 0

    if input.suffix.lower() == ".cif":
        # CIF: use scan_cif_disorder for rich source-file metadata
        from molcrys_kit.io.cif import scan_cif_disorder

        try:
            dinfo = scan_cif_disorder(str(input))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not scan disorder for %s: %s", input, exc)
            dinfo = None

        if dinfo is not None:
            source_site_count = len(dinfo.labels)
            n_partial, occupancy_sum, assemblies, groups, special = (
                _source_disorder_stats(dinfo)
            )
            source_has_disorder = dinfo.has_disorder

    loaded_partial, loaded_occupancy_sum, loaded_assemblies, loaded_groups = (
        _loaded_disorder_stats(crystal)
    )
    loaded_has_disorder = bool(loaded_partial or loaded_groups)
    # The --resolve-disorder flag is a request, not proof of success.
    # Provenance records that configuration selection was applied; it does
    # not imply that every remaining site has unit occupancy. Retained
    # disorder-group labels on fully occupied sites are source metadata.
    resolution_applied = crystal.disorder_provenance is not None
    remaining_partial = loaded_partial
    unresolved_disorder = loaded_has_disorder and not resolution_applied
    if resolution_applied or occupancy_sum is None:
        occupancy_sum = loaded_occupancy_sum

    count_lines = _atom_count_lines(
        loaded_sites=_loaded_site_count(crystal),
        remaining_partial=remaining_partial,
        resolution_applied=resolution_applied,
        unresolved_disorder=unresolved_disorder,
        source_site_count=source_site_count,
        occupancy_sum=occupancy_sum,
        counting_space=_counting_space_label(crystal),
    )
    click.echo(_replace_total_atoms_line(crystal.summary().rstrip(), count_lines))
    try:
        a, b, c, alpha, beta, gamma = crystal.get_lattice_parameters()
        click.echo(
            "  Cell: "
            f"a={a:.4f} b={b:.4f} c={c:.4f} "
            f"alpha={alpha:.2f} beta={beta:.2f} gamma={gamma:.2f}"
        )
    except (ArithmeticError, ValueError) as exc:
        logger.debug("Could not compute lattice parameters for %s: %s", input, exc)
    click.echo("  Molecules:")
    for idx, molecule in enumerate(crystal.molecules):
        formula = molecule.get_chemical_formula()
        click.echo(f"    [{idx}] {formula} atoms={len(molecule)}")

    # ── disorder section ─────────────────────────────────────────────
    if dinfo is not None:
        if source_has_disorder:
            click.echo("  Disorder:")
            click.echo(f"    Atoms with occupancy < 1.0: {n_partial}")
            if assemblies:
                click.echo(f"    Assemblies: {', '.join(assemblies)}")
            if groups:
                click.echo(f"    Disorder groups: {groups}")
            if special:
                click.echo(f"    Atoms on special positions: {special}")
        else:
            click.echo("  Disorder: none detected")
    else:
        # Non-CIF or a CIF whose disorder scan failed: use loaded arrays.
        if loaded_has_disorder:
            click.echo("  Disorder:")
            click.echo(f"    Atoms with occupancy < 1.0: {loaded_partial}")
            if loaded_assemblies:
                click.echo(f"    Assemblies: {', '.join(loaded_assemblies)}")
            if loaded_groups:
                click.echo(f"    Disorder groups: {loaded_groups}")
        else:
            click.echo("  Disorder: none detected")

    if unresolved_disorder:
        for line in _unresolved_disorder_warning(input):
            click.echo(line)
    elif resolution_applied and remaining_partial:
        for line in _remaining_partial_occupancy_warning():
            click.echo(line)


@click.command(name="molecules")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
@click.option("--resolve-disorder", is_flag=True, default=False,
              help="Resolve crystallographic disorder before molecule identification.")
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@click.option("--bond-scale", type=float, default=1.0, show_default=True,
              help="Scale factor for bonding thresholds (< 1.0 tightens, > 1.0 loosens).")
def molecules(
    input: Path,
    as_json: bool,
    resolve_disorder: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    bond_scale: float,
) -> None:
    """List molecule inventory for a crystal.

    Species IDs come from the shared StoichiometryAnalyzer classifier used
    by extract-molecule and operate desolvate.  They are local to the
    current structure and molecule traversal order, not stable
    cross-structure chemical IDs.
    """
    crystal = load_crystal(
        input,
        attach_chemistry=False,  # Inventory uses the element-labelled distance graph.
        resolve_disorder=resolve_disorder,
        bond_scale=bond_scale,
        strict_formula=strict_formula,
        independent_assemblies=independent_assemblies,
    )
    rows = _molecule_inventory(crystal)
    if as_json:
        click.echo(rows_to_json(rows))
        return

    click.echo("index  formula         atoms  species_id      centroid")
    click.echo("-----  --------------  -----  --------------  ------------------------------")
    for row in rows:
        click.echo(
            f"{row['index']:>5}  "
            f"{row['formula']:<14}  "
            f"{row['atom_count']:>5}  "
            f"{row['species_id']:<14}  "
            f"{_format_coord(row['centroid'])}"
        )


@click.command(name="extract-molecule")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output path or template. Use {index}, {formula}, or {species_id} with --all.")
@click.option("--index", type=int, help="0-based molecule index to extract. Defaults to 0 if no selector is given.")
@click.option("--formula", help="Extract the first molecule matching this formula or Hill formula.")
@click.option("--species-id", help="Extract the first molecule matching this species id from the current structure inventory. IDs are local to this structure and traversal order.")
@click.option("--largest", is_flag=True, help="Extract the molecule with the largest atom count.")
@click.option("--all", "all_molecules", is_flag=True, help="Extract every molecule; output becomes a template.")
@click.option("--center-vacuum", type=float, help="Center each molecule in a box with this vacuum padding in angstrom.")
@click.option("--pbc", type=click.BOOL, default=False, show_default=True, help="Set periodic boundary conditions on the extracted molecule.")
@click.option("--json-sidecar", type=click.Path(dir_okay=False, path_type=Path), help="Write JSON metadata for the extracted molecule. With --all, this also acts as a template.")
@click.option("--resolve-disorder", is_flag=True, default=False,
              help="Resolve crystallographic disorder before molecule identification.")
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@ALLOW_LOSSY_OCCUPANCY
@click.option("--bond-scale", type=float, default=1.0, show_default=True,
              help="Scale factor for bonding thresholds (< 1.0 tightens, > 1.0 loosens).")
def extract_molecule(
    input: Path,
    output: Path,
    index: int | None,
    formula: str | None,
    species_id: str | None,
    largest: bool,
    all_molecules: bool,
    center_vacuum: float | None,
    pbc: bool,
    json_sidecar: Path | None,
    resolve_disorder: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    bond_scale: float,
    allow_lossy_occupancy: bool,
) -> None:
    """Extract one or more molecules from a crystal."""
    if center_vacuum is not None and center_vacuum < 0:
        raise click.UsageError("--center-vacuum must be non-negative.")

    crystal = load_crystal(
        input,
        resolve_disorder=resolve_disorder,
        bond_scale=bond_scale,
        strict_formula=strict_formula,
        independent_assemblies=independent_assemblies,
    )
    rows = _molecule_inventory(crystal)
    selected = _selected_molecule_indices(
        rows,
        index=index,
        formula=formula,
        species_id=species_id,
        largest=largest,
        all_molecules=all_molecules,
    )
    rows_by_index = {int(row["index"]): row for row in rows}
    multi = len(selected) > 1
    written: list[Path] = []

    for molecule_index in selected:
        row = rows_by_index[molecule_index]
        molecule = crystal.molecules[molecule_index].copy()
        molecule.set_pbc((bool(pbc), bool(pbc), bool(pbc)))
        if center_vacuum is not None:
            molecule.center(vacuum=center_vacuum, axis=(0, 1, 2))

        output_path = _format_output_path(output, row, multi=multi)
        write_structure(molecule, output_path, allow_lossy_occupancy=allow_lossy_occupancy)
        written.append(output_path)

        if json_sidecar is not None:
            sidecar_path = _format_output_path(json_sidecar, row, multi=multi)
            _write_sidecar(sidecar_path, row, output_path)

    for path in written:
        click.echo(f"Wrote {path}")


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output path; extension selects the format.")
@click.option("--resolve-disorder", is_flag=True, default=False,
              help="Resolve crystallographic disorder before molecule identification.")
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@click.option("--bond-scale", type=float, default=1.0, show_default=True,
              help="Scale factor for bonding thresholds (< 1.0 tightens, > 1.0 loosens).")
@click.option("--structure-index", type=int, default=0, show_default=True,
              help="Zero-based MRYX structure index; negative indices count from the end.")
@ALLOW_LOSSY_OCCUPANCY
def convert(
    input: Path,
    output: Path,
    resolve_disorder: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    bond_scale: float,
    structure_index: int,
    allow_lossy_occupancy: bool,
) -> None:
    """Convert a structure file by output extension."""
    if input.suffix.lower() == ".mryx":
        if resolve_disorder or strict_formula or independent_assemblies:
            raise click.UsageError("MRYX disorder resolution is not supported.")
        from molcrys_kit.io import read_mryx

        crystal = read_mryx(input, index=structure_index, bond_scale=bond_scale)
        write_structure(crystal, output, allow_lossy_occupancy=allow_lossy_occupancy)
        click.echo(f"Wrote {output}")
        return
    if structure_index != 0:
        raise click.UsageError("--structure-index applies only to MRYX input.")
    crystal = load_crystal(
        input,
        resolve_disorder=resolve_disorder,
        bond_scale=bond_scale,
        strict_formula=strict_formula,
        independent_assemblies=independent_assemblies,
    )
    write_structure(crystal, output, allow_lossy_occupancy=allow_lossy_occupancy)
    click.echo(f"Wrote {output}")


def register_io_commands(group: click.Group) -> None:
    group.add_command(info)
    group.add_command(molecules)
    group.add_command(extract_molecule)
    group.add_command(convert)
