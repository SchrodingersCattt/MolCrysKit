"""Structure-operation commands for the MolCrysKit CLI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple

import click

from molcrys_kit.constants.config import (
    DEFAULT_NANOCLUSTER_BATCH_SIZE,
    DEFAULT_SHAPE_BATCH_SIZE,
    KEY_OCCUPANCY,
)

from ._common import (
    CHECK_EDIT,
    ALLOW_LOSSY_OCCUPANCY,
    INDEPENDENT_ASSEMBLIES,
    STRICT_FORMULA,
    check_written_edit,
    echo_paths,
    format_partial_sites,
    format_remaining_partial_occupancy_warning,
    load_crystal,
    rows_to_json,
    write_crystal_sequence,
    write_structure,
)

if TYPE_CHECKING:
    from molcrys_kit.operations import ImplicitShape


_VALID_SLAB_TERMINATIONS = {"single", "tasker_preferred", "all"}


def _parse_seed(seed_element: str | None, seed_index: tuple[int, ...] | None):
    if seed_element is not None and seed_index:
        raise click.UsageError("Specify --seed-element OR --seed-index, not both.")
    if seed_element is not None:
        return seed_element
    if seed_index:
        return list(seed_index)
    raise click.UsageError("Specify a seed via --seed-element ELEMENT or --seed-index I [I ...].")


def _parse_cut_cc_bonds(text: str | None) -> List[Tuple[int, int]]:
    """Parse ``i,j;k,l`` into parent-index edge pairs."""
    if text is None or not text.strip():
        return []
    out: List[Tuple[int, int]] = []
    for chunk in text.split(";"):
        item = chunk.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(",")]
        if len(parts) != 2:
            raise click.UsageError("--cut-cc-bonds expects 'i,j;k,l' parent-index pairs.")
        try:
            out.append((int(parts[0]), int(parts[1])))
        except ValueError as exc:
            raise click.UsageError("--cut-cc-bonds entries must be integer pairs.") from exc
    return out


def _parse_cap_bond_lengths(entries: tuple[str, ...]) -> dict[str, float]:
    cap_overrides: dict[str, float] = {}
    for entry in entries:
        if "=" not in entry:
            raise click.UsageError(f"--cap-bond-length expects ELEM=DIST, got {entry!r}.")
        elem, dist_str = entry.split("=", 1)
        try:
            cap_overrides[elem.strip()] = float(dist_str)
        except ValueError as exc:
            raise click.UsageError(f"Invalid cap distance in {entry!r}.") from exc
    return cap_overrides


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output file or file stem.")
@click.option("--method", type=click.Choice(["optimal", "random", "enumerate"]), default="optimal", show_default=True)
@click.option("--count", type=int, default=1, show_default=True, help="Number of structures for random/enumerate modes (random: at most this many distinct ones).")
@click.option("--seed", type=int, default=None, help="Random seed for random mode; drawn and printed when omitted.")
@click.option(
    "--coupled",
    is_flag=True,
    help=(
        "Lock symmetry-expanded copies of one labelled disorder assembly to "
        "the same PART/orientation. Does not couple distinct assemblies or "
        "sites that only share a local group number."
    ),
)
@click.option(
    "--report",
    "report_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write a JSON parent-symmetry audit for each replica.",
)
@click.option(
    "--symmetry-consistent",
    is_flag=True,
    help=(
        "Keep only replicas whose completed parent-symmetry audit closes. "
        "An unassessed cell is not kept and is not reported as a proved failure."
    ),
)
@click.option(
    "--no-symmetry-audit",
    is_flag=True,
    help="Skip parent-symmetry audit attachment on disorder_provenance.",
)
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@CHECK_EDIT
@ALLOW_LOSSY_OCCUPANCY
def disorder(
    input: Path,
    output: Path,
    method: str,
    count: int,
    seed: int | None,
    coupled: bool,
    report_path: Path | None,
    symmetry_consistent: bool,
    no_symmetry_audit: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    allow_lossy_occupancy: bool,
    check: bool,
) -> None:
    """Resolve CIF disorder into ordered replica structures.

    Example: mck operate disorder in.cif -o out.cif --check
    """
    import json

    from molcrys_kit.analysis.disorder import generate_ordered_replicas_from_disordered_sites
    from molcrys_kit.analysis.disorder.composition_check import describe

    try:
        replicas = generate_ordered_replicas_from_disordered_sites(
            str(input),
            generate_count=count,
            method=method,
            random_seed=seed,
            coupled=coupled,
            strict_formula=strict_formula,
            independent_assemblies=independent_assemblies,
            symmetry_audit=not no_symmetry_audit or report_path is not None,
            symmetry_consistent=symmetry_consistent,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    crystals = [item[0] if isinstance(item, tuple) else item for item in replicas]
    if method == "random" and seed is None:
        _echo_random_seed(crystals)
    from molcrys_kit.io.cif import DisorderInfo

    partial_counts = [
        DisorderInfo.count_partial_occupancies(
            crystal.to_ase().arrays.get(KEY_OCCUPANCY, ())
        )
        for crystal in crystals
    ]
    for index, partial_count in enumerate(partial_counts):
        if partial_count:
            click.echo(
                format_remaining_partial_occupancy_warning(
                    f"Replica {index}", partial_count
                ),
                err=True,
            )
            provenance = crystals[index].disorder_provenance
            for line in format_partial_sites(getattr(provenance, "partial_sites", ())):
                click.echo(line, err=True)
    for index, crystal in enumerate(crystals):
        provenance = crystal.disorder_provenance
        for finding in (
            *getattr(provenance, "composition_findings", ()),
            *getattr(provenance, "geometry_findings", ()),
        ):
            click.echo(f"Replica {index}: {describe(finding)}", err=True)
    if report_path is not None:
        rows = []
        for index, (crystal, partial_count) in enumerate(zip(crystals, partial_counts)):
            provenance = crystal.disorder_provenance
            if provenance is None:
                payload = {"symmetry_audit": None}
            elif hasattr(provenance, "to_dict"):
                payload = provenance.to_dict()
            elif isinstance(provenance, dict):
                payload = dict(provenance)
            else:
                payload = {"repr": str(provenance)}
            # The row index applies to every method; provenance records
            # replica_index for random draws only.
            rows.append({**payload, "replica_index": index, "remaining_partial_occupancy_sites": partial_count})
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        click.echo(f"Wrote {report_path}")
    written = write_crystal_sequence(crystals, output, allow_lossy_occupancy=allow_lossy_occupancy)
    echo_paths(written)
    if check:
        repeat = None
        if method == "random" and seed is None and crystals:
            drawn = crystals[0].disorder_provenance.random_seed
            repeat = (
                f"running again with --seed {drawn} will not change this result; "
                "without --seed another structure is drawn"
            )
        check_written_edit(
            input,
            written,
            "disorder",
            undecided=[
                getattr(crystal.disorder_provenance, "partial_sites", ())
                for crystal in crystals
            ],
            findings=[
                [
                    *getattr(crystal.disorder_provenance, "composition_findings", ()),
                    *getattr(crystal.disorder_provenance, "geometry_findings", ()),
                ]
                for crystal in crystals
            ],
            repeat=repeat,
        )


def _echo_random_seed(crystals) -> None:
    """Print the seed of an unseeded ``--method random`` run."""
    if crystals:
        seed = crystals[0].disorder_provenance.random_seed
        click.echo(f"Random seed: {seed} (pass --seed {seed} to repeat this run)")


def _parse_rule(rule_str: str) -> Dict:
    """Parse a compact rule string into a dict for ``add_hydrogens``.

    Format: ``SYMBOL[:key=value,...]``

    Examples
    --------
    >>> _parse_rule("N:target_coordination=3,geometry=trigonal_planar")
    {'symbol': 'N', 'target_coordination': 3, 'geometry': 'trigonal_planar'}
    >>> _parse_rule("O:neighbors=C+S,target_coordination=1")
    {'symbol': 'O', 'neighbors': ['C', 'S'], 'target_coordination': 1}
    """
    parts = rule_str.split(":", 1)
    symbol = parts[0].strip()
    if not symbol or not symbol[0].isupper():
        raise click.BadParameter(
            f"Invalid rule '{rule_str}': must start with an element symbol (e.g. 'N:target_coordination=3')."
        )
    rule: Dict = {"symbol": symbol}
    if len(parts) == 2 and parts[1].strip():
        for kv in parts[1].split(","):
            kv = kv.strip()
            if "=" not in kv:
                raise click.BadParameter(
                    f"Invalid key=value pair '{kv}' in rule '{rule_str}'."
                )
            key, value = kv.split("=", 1)
            key, value = key.strip(), value.strip()
            if key == "target_coordination":
                try:
                    rule[key] = int(value)
                except ValueError:
                    raise click.BadParameter(
                        f"target_coordination must be an integer, got '{value}'."
                    )
            elif key == "neighbors":
                rule[key] = [v.strip() for v in value.split("+")]
            elif key == "geometry":
                rule[key] = value
            else:
                raise click.BadParameter(
                    f"Unknown rule key '{key}'. Valid keys: target_coordination, geometry, neighbors."
                )
    return rule


@click.command(name="add-h")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--bond-scale", type=float, default=1.0, show_default=True,
              help="Scale factor for bonding thresholds (< 1.0 tightens, > 1.0 loosens).")
@click.option("--target-elements", multiple=True, help="Element symbols to hydrogenate; repeatable.")
@click.option("--rule", "rules_raw", multiple=True,
              help="Hydrogen-placement rule as SYMBOL:key=value,... (repeatable). "
                   "Keys: target_coordination (int), geometry (str), neighbors (elem+elem).")
@click.option("--optimize-torsion", is_flag=True, help="Enable torsion optimization during placement.")
@click.option("--no-formula-moiety", is_flag=True, help="Disable CIF formula-moiety H-count correction.")
@CHECK_EDIT
@ALLOW_LOSSY_OCCUPANCY
def add_h(
    input: Path,
    output: Path,
    bond_scale: float,
    target_elements: tuple[str, ...],
    rules_raw: tuple[str, ...],
    optimize_torsion: bool,
    no_formula_moiety: bool,
    allow_lossy_occupancy: bool,
    check: bool,
) -> None:
    """Add missing hydrogen atoms.

    Example: mck operate add-h in.cif -o out.cif --check
    """
    from molcrys_kit.operations import add_hydrogens

    crystal = load_crystal(input, bond_scale=bond_scale)
    rules: Optional[List[Dict]] = [_parse_rule(r) for r in rules_raw] or None
    result = add_hydrogens(
        crystal,
        target_elements=list(target_elements) or None,
        optimize_torsion=optimize_torsion,
        use_formula_moiety=not no_formula_moiety,
        rules=rules,
    )
    write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
    click.echo(f"Wrote {output}")
    if check:
        check_written_edit(input, [output], "add-h", bond_scale=bond_scale)


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--miller", nargs=3, type=int, required=True, metavar="H K L", help="Miller indices.")
@click.option("--layers", type=int, default=None, help="Explicit number of unit planes.")
@click.option("--min-thickness", type=float, default=None, help="Minimum slab thickness in Angstrom.")
@click.option("--vacuum", type=float, default=10.0, show_default=True, help="Vacuum thickness in Angstrom.")
@click.option("--terminations", default="single", show_default=True, help="single, tasker_preferred, all, or a termination index.")
@CHECK_EDIT
@ALLOW_LOSSY_OCCUPANCY
def slab(input: Path, output: Path, miller: tuple[int, int, int], layers: int | None, min_thickness: float | None, vacuum: float, terminations: str, allow_lossy_occupancy: bool, check: bool) -> None:
    """Generate a topology-preserving surface slab.

    \b
    Example:
      mck operate slab in.cif -o out.cif --miller 1 0 0 --min-thickness 15 \\
          --vacuum 15 --check
    """
    if layers is None and min_thickness is None:
        raise click.UsageError("Specify --layers N or --min-thickness T (at least one is required).")
    if all(m == 0 for m in miller):
        raise click.UsageError("Miller indices cannot all be zero.")
    if terminations not in _VALID_SLAB_TERMINATIONS and not terminations.isdigit():
        raise click.UsageError(
            f"--terminations must be one of {sorted(_VALID_SLAB_TERMINATIONS)} "
            f"or a termination index (integer), got {terminations!r}."
        )
    crystal = load_crystal(input)
    from molcrys_kit.operations import (
        generate_slabs_with_terminations,
        generate_topological_slab,
    )

    if terminations == "single":
        result = generate_topological_slab(crystal, miller, layers=layers, min_thickness=min_thickness, vacuum=vacuum)
        write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
        click.echo(f"Wrote {output}")
        if check:
            check_written_edit(input, [output], "slab", miller=miller, vacuum=vacuum, min_thickness=min_thickness)
        return

    term_selection = terminations
    indices = None
    if terminations.isdigit():
        term_selection = "by_index"
        indices = [int(terminations)]
    if term_selection == "tasker":
        term_selection = "tasker_preferred"
    results = generate_slabs_with_terminations(
        crystal,
        miller_index=miller,
        layers=layers,
        min_slab_size=min_thickness,
        min_vacuum_size=vacuum,
        term_selection=term_selection,
        termination_indices=indices,
    )
    written = []
    stem = output.with_suffix("")
    suffix = output.suffix or ".cif"
    for slab_crystal, info in results:
        path = stem.parent / f"{stem.name}_term{info.termination_index}{suffix}"
        write_structure(slab_crystal, path, allow_lossy_occupancy=allow_lossy_occupancy)
        written.append(path)
    echo_paths(written)
    if check:
        check_written_edit(input, written, "slab", miller=miller, vacuum=vacuum, min_thickness=min_thickness)


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output stem; writes <stem>__group<k>.xyz plus JSON sidecar.")
@click.option("--mode", type=click.Choice(["bond_shells", "rcut"]), default="bond_shells", show_default=True)
@click.option("--seed-element", type=str, default=None, help="Seed on every atom of this element.")
@click.option("--seed-index", type=int, multiple=True, help="Explicit zero-based global atom seed index; repeatable.")
@click.option("--max-atoms", type=int, default=500, show_default=True, help="Hard safety cap for bond_shells mode.")
@click.option("--cut-cc-bonds", type=str, default=None, metavar="I,J;K,L", help="Parent-index C-C bonds to truncate.")
@click.option("--rcut", type=float, default=None, help="Radial cutoff in Angstrom for rcut mode.")
@click.option("--freeze-shell", type=click.Choice(["0", "1", "2"]), default="1", show_default=True)
@click.option("--cap-distance", type=float, default=None, help="Uniform cap distance in Angstrom.")
@click.option("--cap-bond-length", multiple=True, metavar="ELEM=DIST", help="Override one X-H cap length; repeatable.")
@click.option("--seed-merge-radius", type=float, default=0.0, show_default=True, help="Group adjacent seeds within this radius.")
@click.option("--convention-reference", type=str, default="", help="Free-text citation/protocol note for the sidecar JSON.")
@click.option("--no-stop-at-non-seed-metals", is_flag=True, help="Disable implicit metal-boundary rule.")
def cluster(
    input: Path,
    output: Path,
    mode: str,
    seed_element: str | None,
    seed_index: tuple[int, ...],
    max_atoms: int,
    cut_cc_bonds: str | None,
    rcut: float | None,
    freeze_shell: str,
    cap_distance: float | None,
    cap_bond_length: tuple[str, ...],
    seed_merge_radius: float,
    convention_reference: str,
    no_stop_at_non_seed_metals: bool,
) -> None:
    """Carve finite, H-capped QM cluster models."""
    seed = _parse_seed(seed_element, seed_index)
    if mode == "rcut" and rcut is None:
        raise click.UsageError("--rcut is required when --mode rcut.")
    cut_edges = _parse_cut_cc_bonds(cut_cc_bonds)
    cap_overrides = _parse_cap_bond_lengths(cap_bond_length)

    crystal = load_crystal(input)
    from molcrys_kit.operations import ClusterCarver, LigandTopologyOverflowError

    carver = ClusterCarver(crystal, seed_merge_radius=seed_merge_radius)
    try:
        if mode == "bond_shells":
            clusters = carver.carve_bond_shells(
                seed,
                max_atoms=max_atoms,
                cut_cc_bonds=cut_edges,
                freeze_shell=int(freeze_shell),
                cap_distance=cap_distance,
                cap_bond_lengths=cap_overrides or None,
                parent_label=os.path.abspath(input),
                convention_reference=convention_reference,
                stop_at_non_seed_metals=not no_stop_at_non_seed_metals,
            )
        else:
            clusters = carver.carve_rcut(
                seed,
                rcut=rcut,
                freeze_shell=int(freeze_shell),
                cap_distance=cap_distance,
                cap_bond_lengths=cap_overrides or None,
                parent_label=os.path.abspath(input),
                convention_reference=convention_reference,
            )
    except LigandTopologyOverflowError as exc:
        if exc.candidates:
            formatted = ";".join(f"{a},{b}" for a, b in exc.candidates)
            raise click.ClickException(f"{exc}\nAll candidate bonds: --cut-cc-bonds \"{formatted}\"") from exc
        raise click.ClickException(str(exc)) from exc

    out_dir = output.parent
    if str(out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
    for idx, carved in enumerate(clusters):
        xyz_path = f"{output}__group{idx}.xyz"
        from molcrys_kit.io import write_xyz_with_freeze

        sidecar = write_xyz_with_freeze(carved, xyz_path)
        click.echo(
            f"[group {idx}] mode={carved.provenance.mode} natoms={len(carved)} "
            f"frozen={len(carved.frozen_local_indices)} caps={len(carved.cap_local_indices)} "
            f"-> {xyz_path}\n            sidecar: {sidecar}"
        )


def _implicit_shape_from_cli(
    shape_name: str,
    *,
    size: tuple[float, float, float] | None,
    radius: float | None,
    semi_axes: tuple[float, float, float] | None,
    height: float | None,
    axis: str,
    axis_vector: tuple[float, float, float] | None = None,
    lattice: Sequence[Sequence[float]] | None = None,
    direction_hkl: tuple[int, int, int] | None = None,
) -> ImplicitShape:
    from molcrys_kit.operations import ImplicitShape

    if shape_name == "sphere":
        if radius is None:
            raise click.UsageError("--radius is required for --shape sphere.")
        return ImplicitShape.sphere(radius)
    if shape_name == "box":
        if size is None:
            raise click.UsageError("--size X Y Z is required for --shape box.")
        return ImplicitShape.box(size)
    if shape_name == "ellipsoid":
        if semi_axes is None:
            raise click.UsageError(
                "--semi-axes A B C is required for --shape ellipsoid."
            )
        return ImplicitShape.ellipsoid(semi_axes)
    if shape_name == "through-cylinder":
        if radius is None or direction_hkl is None or lattice is None:
            raise click.UsageError(
                "--radius and --direction-hkl H K L are required for "
                "--shape through-cylinder."
            )
        return ImplicitShape.through_cylinder(radius, lattice, direction_hkl)
    if radius is None or height is None:
        raise click.UsageError(
            "--radius and --height are required for --shape cylinder."
        )
    return ImplicitShape.cylinder(
        radius,
        height,
        axis=axis_vector if axis_vector is not None else axis,
    )


def _parse_species_counts(
    entries: tuple[tuple[str, str], ...],
) -> dict[str, int] | None:
    if not entries:
        return None
    parsed: dict[str, int] = {}
    for species_id, count_text in entries:
        try:
            count = int(count_text)
        except ValueError as exc:
            raise click.UsageError(
                f"--species COUNT must be an integer, got {count_text!r}."
            ) from exc
        if count <= 0:
            raise click.UsageError("--species COUNT must be a positive integer.")
        if species_id in parsed:
            raise click.UsageError(f"Duplicate --species entry for {species_id!r}.")
        parsed[species_id] = count
    return parsed


def _parse_species_charges(
    entries: tuple[tuple[str, str], ...],
) -> dict[str, float] | None:
    if not entries:
        return None
    parsed: dict[str, float] = {}
    for species_id, charge_text in entries:
        try:
            charge = float(charge_text)
        except ValueError as exc:
            raise click.UsageError(
                f"--species-charge CHARGE must be numeric, got {charge_text!r}."
            ) from exc
        if species_id in parsed:
            raise click.UsageError(
                f"Duplicate --species-charge entry for {species_id!r}."
            )
        parsed[species_id] = charge
    return parsed


def _write_stats_sidecar(path: Path | None, info: Mapping[str, object]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rows_to_json(dict(info)) + "\n", encoding="utf-8")
    except OSError as exc:
        raise click.ClickException(f"Could not write JSON sidecar {path}: {exc}") from exc
    click.echo(f"Wrote {path}")


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--shape",
    "shape_name",
    type=click.Choice(["sphere", "box", "ellipsoid", "cylinder", "bfdh"]),
    required=True,
)
@click.option("--size", nargs=3, type=float, default=None, metavar="X Y Z")
@click.option("--radius", type=float, default=None, help="Sphere/cylinder radius in Angstrom.")
@click.option("--semi-axes", nargs=3, type=float, default=None, metavar="A B C")
@click.option("--height", type=float, default=None, help="Cylinder height in Angstrom.")
@click.option("--axis", type=click.Choice(["x", "y", "z"]), default="z", show_default=True)
@click.option("--axis-vector", nargs=3, type=float, default=None, metavar="X Y Z")
@click.option(
    "--max-dimension",
    type=float,
    default=None,
    help="Largest Cartesian span in Angstrom for --shape bfdh.",
)
@click.option(
    "--max-index",
    type=int,
    default=2,
    show_default=True,
    help="Maximum absolute Miller index for automatic BFDH facets.",
)
@click.option(
    "--miller",
    "miller_indices",
    nargs=3,
    type=int,
    multiple=True,
    metavar="H K L",
    help="Explicit BFDH facet family; repeatable and overrides --max-index.",
)
@click.option(
    "--extinction-filter/--no-extinction-filter",
    default=True,
    show_default=True,
    help="Apply parent-space-group systematic-absence filtering to BFDH facets.",
)
@click.option(
    "--topology-unit",
    type=click.Choice(["molecule", "unit_cell"]),
    default="molecule",
    show_default=True,
)
@click.option("--target-units", type=int, default=None, help="Select exactly this many units.")
@click.option("--center", nargs=3, type=float, default=None, metavar="X Y Z")
@click.option("--center-frac", nargs=3, type=float, default=None, metavar="U V W")
@click.option(
    "--center-kind",
    type=click.Choice(["centroid", "com"]),
    default="centroid",
    show_default=True,
)
@click.option("--vacuum", type=float, default=0.0, show_default=True)
@click.option(
    "--batch-size",
    type=int,
    default=DEFAULT_NANOCLUSTER_BATCH_SIZE,
    show_default=True,
)
@click.option("--resolve-disorder", is_flag=True, help="Resolve CIF disorder before carving.")
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@click.option(
    "--json-sidecar",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write nanocluster statistics as JSON.",
)
@ALLOW_LOSSY_OCCUPANCY
def nanocluster(
    input: Path,
    output: Path,
    shape_name: str,
    size: tuple[float, float, float] | None,
    radius: float | None,
    semi_axes: tuple[float, float, float] | None,
    height: float | None,
    axis: str,
    axis_vector: tuple[float, float, float] | None,
    max_dimension: float | None,
    max_index: int,
    miller_indices: tuple[tuple[int, int, int], ...],
    extinction_filter: bool,
    topology_unit: str,
    target_units: int | None,
    center: tuple[float, float, float] | None,
    center_frac: tuple[float, float, float] | None,
    center_kind: str,
    vacuum: float,
    batch_size: int,
    resolve_disorder: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    json_sidecar: Path | None,
    allow_lossy_occupancy: bool,
) -> None:
    """Carve a topology-preserving nanocluster without cutting molecules."""
    from molcrys_kit.io import read_cif_symmetry
    from molcrys_kit.operations import ImplicitShape, NanoClusterCarver

    try:
        if shape_name == "bfdh" and max_dimension is None:
            raise click.UsageError(
                "--max-dimension is required for --shape bfdh."
            )
        parent_symmetry = (
            read_cif_symmetry(str(input))
            if shape_name == "bfdh" and input.suffix.lower() == ".cif"
            else None
        )
        crystal = load_crystal(
            input,
            resolve_disorder=resolve_disorder,
            strict_formula=strict_formula,
            independent_assemblies=independent_assemblies,
        )
        if shape_name == "bfdh":
            shape = ImplicitShape.bfdh(
                crystal,
                max_dimension,
                max_index=max_index,
                miller_indices=miller_indices or None,
                symmetry=parent_symmetry,
                extinction_filter=extinction_filter,
            )
        else:
            shape = _implicit_shape_from_cli(
                shape_name,
                size=size,
                radius=radius,
                semi_axes=semi_axes,
                height=height,
                axis=axis,
                axis_vector=axis_vector,
            )
        result = NanoClusterCarver(crystal, batch_size=batch_size).carve(
            shape,
            topology_unit=topology_unit,
            center=center,
            center_frac=center_frac,
            center_kind=center_kind,
            target_units=target_units,
            vacuum=vacuum,
        )
    except (TypeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
    info = result.metadata["nanocluster"]
    _write_stats_sidecar(json_sidecar, info)
    click.echo(
        f"Wrote {output}  |  units: {info['selected_unit_count']}  |  "
        f"molecules: {info['selected_molecule_count']}  |  "
        f"atoms: {info['selected_atom_count']}"
    )


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--shape",
    "shape_name",
    type=click.Choice(["sphere", "box", "ellipsoid", "cylinder", "through-cylinder"]),
    required=True,
)
@click.option("--size", nargs=3, type=float, default=None, metavar="X Y Z")
@click.option("--radius", type=float, default=None, help="Sphere/cylinder radius in Angstrom.")
@click.option("--semi-axes", nargs=3, type=float, default=None, metavar="A B C")
@click.option("--height", type=float, default=None, help="Finite cylinder height in Angstrom.")
@click.option("--axis", type=click.Choice(["x", "y", "z"]), default="z", show_default=True)
@click.option("--axis-vector", nargs=3, type=float, default=None, metavar="X Y Z")
@click.option("--direction-hkl", nargs=3, type=int, default=None, metavar="H K L")
@click.option("--center", nargs=3, type=float, default=None, metavar="X Y Z")
@click.option("--center-frac", nargs=3, type=float, default=None, metavar="U V W")
@click.option(
    "--hit-mode",
    type=click.Choice(["centroid", "any_atom", "all_atoms"]),
    default="centroid",
    show_default=True,
)
@click.option(
    "--boundary-policy",
    type=click.Choice(["inside", "cover"]),
    default="inside",
    show_default=True,
)
@click.option("--target-units", type=int, default=None, help="Remove exactly this many formula units.")
@click.option("--species", nargs=2, multiple=True, metavar="SPECIES_ID COUNT")
@click.option("--species-charge", nargs=2, multiple=True, metavar="SPECIES_ID CHARGE")
@click.option(
    "--periodic-images/--no-periodic-images",
    default=True,
    show_default=True,
)
@click.option("--batch-size", type=int, default=DEFAULT_SHAPE_BATCH_SIZE, show_default=True)
@click.option("--resolve-disorder", is_flag=True, help="Resolve CIF disorder before carving.")
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@click.option(
    "--json-sidecar",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write void statistics as JSON.",
)
@ALLOW_LOSSY_OCCUPANCY
def void(
    input: Path,
    output: Path,
    shape_name: str,
    size: tuple[float, float, float] | None,
    radius: float | None,
    semi_axes: tuple[float, float, float] | None,
    height: float | None,
    axis: str,
    axis_vector: tuple[float, float, float] | None,
    direction_hkl: tuple[int, int, int] | None,
    center: tuple[float, float, float] | None,
    center_frac: tuple[float, float, float] | None,
    hit_mode: str,
    boundary_policy: str,
    target_units: int | None,
    species: tuple[tuple[str, str], ...],
    species_charge: tuple[tuple[str, str], ...],
    periodic_images: bool,
    batch_size: int,
    resolve_disorder: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    json_sidecar: Path | None,
    allow_lossy_occupancy: bool,
) -> None:
    """Remove complete molecular/ionic units to form an implicit-shape void."""
    from molcrys_kit.operations import VoidCarver

    try:
        crystal = load_crystal(
            input,
            resolve_disorder=resolve_disorder,
            strict_formula=strict_formula,
            independent_assemblies=independent_assemblies,
        )
        shape = _implicit_shape_from_cli(
            shape_name,
            size=size,
            radius=radius,
            semi_axes=semi_axes,
            height=height,
            axis=axis,
            axis_vector=axis_vector,
            lattice=crystal.lattice,
            direction_hkl=direction_hkl,
        )
        target_spec = _parse_species_counts(species)
        charge_map = _parse_species_charges(species_charge)
        result = VoidCarver(crystal, batch_size=batch_size).carve(
            shape,
            center=center,
            center_frac=center_frac,
            hit_mode=hit_mode,
            target_spec=target_spec,
            target_units=target_units,
            boundary_policy=boundary_policy,
            periodic_images=periodic_images,
            species_charge_map=charge_map,
        )
    except (TypeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
    info = result.metadata["void"]
    _write_stats_sidecar(json_sidecar, info)
    click.echo(
        f"Wrote {output}  |  removed units: {info['selected_unit_count']}  |  "
        f"removed molecules: {info['removed_molecule_count']}  |  "
        f"remaining atoms: {info['remaining_atom_count']}"
    )


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--scale", nargs=3, type=int, required=True, metavar="A B C", help="Supercell replication factors.")
@click.option("--resolve-disorder", is_flag=True, help="Resolve CIF disorder before replication.")
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@ALLOW_LOSSY_OCCUPANCY
def supercell(
    input: Path,
    output: Path,
    scale: tuple[int, int, int],
    resolve_disorder: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    allow_lossy_occupancy: bool,
) -> None:
    """Create a supercell."""
    from molcrys_kit.operations import create_supercell

    if any(s < 1 for s in scale):
        raise click.UsageError("--scale factors must each be >= 1.")
    result = create_supercell(
        load_crystal(
            input,
            resolve_disorder=resolve_disorder,
            strict_formula=strict_formula,
            independent_assemblies=independent_assemblies,
        ),
        scale,
    )
    write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
    click.echo(f"Wrote {output}")


@click.command("disorder-supercell")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path)
)
@click.option(
    "--scale",
    nargs=3,
    type=int,
    required=True,
    metavar="A B C",
    help="Supercell dimensions.",
)
@click.option(
    "--replica-index",
    "replica_indices",
    type=click.IntRange(min=0),
    multiple=True,
    required=True,
    help="Zero-based replica index for one translated cell; repeat in cell order.",
)
@click.option(
    "--method",
    type=click.Choice(["optimal", "random", "enumerate"]),
    default="enumerate",
    show_default=True,
)
@click.option("--seed", type=int, default=None, help="Random seed for random mode.")
@click.option(
    "--coupled",
    is_flag=True,
    help=(
        "Lock symmetry-expanded copies of one labelled disorder assembly to "
        "the same PART/orientation. Does not couple distinct assemblies or "
        "sites that only share a local group number."
    ),
)
@click.option(
    "--symmetry-consistent",
    is_flag=True,
    help=(
        "Keep only replicas whose completed parent-symmetry audit closes. "
        "An unassessed cell is not kept and is not reported as a proved failure."
    ),
)
@STRICT_FORMULA
@INDEPENDENT_ASSEMBLIES
@ALLOW_LOSSY_OCCUPANCY
def disorder_supercell(
    input: Path,
    output: Path,
    scale: tuple[int, int, int],
    replica_indices: tuple[int, ...],
    method: str,
    seed: int | None,
    coupled: bool,
    symmetry_consistent: bool,
    strict_formula: bool,
    independent_assemblies: bool,
    allow_lossy_occupancy: bool,
) -> None:
    """Assemble explicitly selected disorder replicas into a supercell."""
    from molcrys_kit.analysis.disorder import generate_ordered_replicas_from_disordered_sites

    if any(value < 1 for value in scale):
        raise click.UsageError("--scale factors must each be >= 1.")
    expected_count = scale[0] * scale[1] * scale[2]
    if len(replica_indices) != expected_count:
        raise click.UsageError(
            f"Provide exactly {expected_count} --replica-index values for "
            f"--scale {' '.join(str(value) for value in scale)}."
        )

    try:
        replicas = generate_ordered_replicas_from_disordered_sites(
            str(input),
            generate_count=max(replica_indices) + 1,
            method=method,
            random_seed=seed,
            coupled=coupled,
            strict_formula=strict_formula,
            independent_assemblies=independent_assemblies,
            symmetry_consistent=symmetry_consistent,
        )
    except ValueError as exc:
        if strict_formula or independent_assemblies:
            raise click.ClickException(str(exc)) from exc
        raise
    crystals = [item[0] if isinstance(item, tuple) else item for item in replicas]
    if method == "random" and seed is None:
        _echo_random_seed(crystals)
    try:
        from molcrys_kit.operations import assemble_replica_supercell

        result = assemble_replica_supercell(crystals, scale, replica_indices)
    except (TypeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    from molcrys_kit.io.cif import DisorderInfo

    partial_count = DisorderInfo.count_partial_occupancies(
        result.to_ase().arrays.get(KEY_OCCUPANCY, ())
    )
    if partial_count:
        click.echo(
            format_remaining_partial_occupancy_warning(
                "The assembled supercell", partial_count
            ),
            err=True,
        )
    write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
    click.echo(f"Wrote {output}")



@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--species", nargs=2, multiple=True, metavar="SPECIES_ID COUNT", help="Species/count pair; repeatable.")
@click.option("--seed-index", type=int, default=None, help="Seed molecule index.")
@click.option("--method", default="spatial_cluster", show_default=True)
@click.option("--random-seed", type=int, default=None)
@ALLOW_LOSSY_OCCUPANCY
def vacancy(input: Path, output: Path, species: tuple[tuple[str, str], ...], seed_index: int | None, method: str, random_seed: int | None, allow_lossy_occupancy: bool) -> None:
    """Generate a vacancy by removing a molecule cluster."""
    from molcrys_kit.operations import generate_vacancy

    if seed_index is not None and seed_index < 0:
        raise click.UsageError("--seed-index must be non-negative.")
    species_list: list[dict] | None = None
    if species:
        species_list = []
        for sid, count_str in species:
            try:
                count = int(count_str)
            except ValueError:
                raise click.UsageError(f"--species COUNT must be an integer, got {count_str!r}.")
            if count < 1:
                raise click.UsageError(f"--species COUNT must be >= 1, got {count}.")
            species_list.append({"species_id": sid, "count": count})
    result = generate_vacancy(load_crystal(input), species_list=species_list, seed_index=seed_index, method=method, random_seed=random_seed)
    write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
    click.echo(f"Wrote {output}")


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--targets", multiple=True, required=True, help="Exact species ID, solvent name or formula; repeatable. Species IDs are local to the current structure and traversal order.")
@click.option("--allow-unmatched", is_flag=True, default=False, help="Continue if some --targets selectors match nothing. Default: reject unmatched selectors before deletion.")
@CHECK_EDIT
@ALLOW_LOSSY_OCCUPANCY
def desolvate(input: Path, output: Path, targets: tuple[str, ...], allow_unmatched: bool, allow_lossy_occupancy: bool, check: bool) -> None:
    """Remove solvent species from a crystal.

    \b
    Example:
      mck io molecules in.cif --json              # find the species_id
      mck operate desolvate in.cif -o out.cif --targets H2O_1 --check

    Species IDs must be taken from `mck io molecules` on the same loaded
    structure. They are local to that structure and molecule traversal
    order, not stable cross-structure chemical IDs. By default every
    --targets selector must match; unmatched selectors are rejected
    before any molecule is deleted.
    """
    from molcrys_kit.operations.desolvation import (
        format_unmatched_target_error,
        remove_solvents,
        resolve_desolvation_targets,
    )

    crystal = load_crystal(input)
    plan = resolve_desolvation_targets(crystal, list(targets))
    if plan.matched_targets:
        click.echo("Matched targets: " + ", ".join(plan.matched_targets))
    if plan.unmatched_targets:
        message = format_unmatched_target_error(plan)
        if not allow_unmatched:
            raise click.ClickException(message)
        click.echo("Warning: " + message, err=True)
    result = remove_solvents(
        crystal,
        list(targets),
        allow_unmatched=allow_unmatched,
        plan=plan,
    )
    write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
    removed = len(crystal.molecules) - len(result.molecules)
    click.echo(f"Removed {removed} molecule(s).")
    click.echo(f"Wrote {output}")
    if check:
        check_written_edit(input, [output], "desolvate")


@click.command()
@click.argument("start", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("end", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output file (.extxyz for bundle) or filename stem.")
@click.option("--method", type=click.Choice(["se3_screw", "com_so3", "slerp"]), default="se3_screw", show_default=True)
@click.option("--n-images", type=int, default=11, show_default=True)
@click.option("--n-output-images", type=click.IntRange(min=2), help="Export exactly this many of the generated images.")
@click.option("--sampling", type=click.Choice(["uniform-index"]), help="Sampling policy with --n-output-images (default: uniform-index).")
@click.option("--include-endpoints/--exclude-endpoints", default=True, show_default=True)
@ALLOW_LOSSY_OCCUPANCY
def interpolate(
    start: Path, end: Path, output: Path, method: str, n_images: int,
    n_output_images: int | None, sampling: str | None, include_endpoints: bool,
    allow_lossy_occupancy: bool,
) -> None:
    """Interpolate crystal images between two endpoints.

    Uses the rigid, fixed-cell CoFrame (co-rotating molecular-frame)
    interpolator. The frames are an initial guess, not an optimized path.
    """
    from molcrys_kit.operations import UniformIndexSampling, interpolate_crystal, sample_path_frames
    from molcrys_kit.operations._path_core import path_lambda_values

    if n_images < 1:
        raise click.UsageError("--n-images must be >= 1.")
    if sampling is not None and n_output_images is None:
        raise click.UsageError("--sampling requires --n-output-images.")
    if n_output_images is not None and n_output_images > n_images:
        raise click.UsageError("--n-output-images cannot exceed --n-images.")
    frames = interpolate_crystal(
        load_crystal(start), load_crystal(end), method=method,
        n_images=n_images, include_endpoints=include_endpoints,
    )
    if n_output_images is not None:
        progress = path_lambda_values(n_images, include_endpoints)
        indices = sample_path_frames(
            range(len(frames)),
            sampling=UniformIndexSampling(n_output_images),
        )
        summary = {
            "strategy": sampling or "uniform-index",
            "requested_frame_count": n_images,
            "stored_frame_count": len(frames),
            "eligible_frame_count": len(frames),
            "export_frame_count": len(indices),
            "method": method,
            "include_endpoints": include_endpoints,
        }
        frames = [frames[index] for index in indices]
        for ordinal, (index, frame) in enumerate(zip(indices, frames, strict=True)):
            frame.metadata["path_sampling"] = {
                **summary, "export_index": ordinal, "source_index": index,
                "progress": float(progress[index]),
            }
    echo_paths(write_crystal_sequence(frames, output, allow_lossy_occupancy=allow_lossy_occupancy))


@click.command("transform-cell")
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--lattice", nargs=9, type=float, default=None, metavar="A11 A12 A13 A21 A22 A23 A31 A32 A33")
@click.option("--matrix", nargs=9, type=float, default=None, metavar="M11 M12 M13 M21 M22 M23 M31 M32 M33")
@click.option(
    "--position-mode",
    type=click.Choice(["rigid_molecule", "affine", "rigid_fractional_com"]),
    default="rigid_molecule",
    show_default=True,
    help=(
        "rigid_molecule keeps Cartesian positions; affine strains every atom; "
        "rigid_fractional_com keeps each molecule rigid and moves its center of "
        "mass with the lattice."
    ),
)
@click.option(
    "--wrap-mode",
    type=click.Choice(["centroid", "atom", "none"]),
    default="centroid",
    show_default=True,
)
@click.option("--json", "as_json", is_flag=True, help="Print the integrity report as JSON.")
@ALLOW_LOSSY_OCCUPANCY
def transform_cell(
    input: Path,
    output: Path,
    lattice: tuple[float, ...] | None,
    matrix: tuple[float, ...] | None,
    position_mode: str,
    wrap_mode: str,
    as_json: bool,
    allow_lossy_occupancy: bool,
) -> None:
    """Transform a periodic cell while preserving molecular units."""
    import json as json_mod

    if (lattice is None) == (matrix is None):
        raise click.UsageError("Provide exactly one of --lattice or --matrix (9 values each).")
    source = load_crystal(input)
    lattice_matrix = None if lattice is None else tuple(lattice)
    basis_matrix = None if matrix is None else tuple(matrix)
    import numpy as np

    try:
        target = source.transform_cell(
            new_lattice=None if lattice_matrix is None else np.asarray(lattice_matrix).reshape(3, 3),
            matrix=None if basis_matrix is None else np.asarray(basis_matrix).reshape(3, 3),
            position_mode=position_mode,
            wrap_mode=wrap_mode,
        )
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    from molcrys_kit.analysis import check_cell_integrity

    report = check_cell_integrity(target, reference=source)
    if not report.passed:
        failed = ", ".join(name for name, passed in report.checks.items() if not passed)
        raise click.ClickException(f"Cell transform failed integrity checks: {failed}")
    write_structure(target, output, allow_lossy_occupancy=allow_lossy_occupancy)
    if as_json:
        click.echo(json_mod.dumps(report.to_dict(), indent=2, default=str))
    else:
        contacts = report.details.get("contacts", {})
        overlap = (
            f"  |  short contacts: {contacts['count']}" if contacts.get("count") else ""
        )
        if contacts.get("available") is False:
            overlap = "  |  short contacts: unknown"
        click.echo(f"Wrote {output}  |  cell integrity: PASS{overlap}")


@click.command()
@click.argument("input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output file path.")
@click.option("--direction", nargs=3, type=int, required=True, metavar="H K L", help="Miller indices of the direction to align.")
@click.option("--target-axis", type=click.Choice(["x", "y", "z"]), default="z", show_default=True, help="Cartesian axis to align the direction to.")
@click.option("--no-reduce", is_flag=True, default=False, help="Skip 2D Gauss reduction of in-plane vectors.")
@ALLOW_LOSSY_OCCUPANCY
def reorient(input: Path, output: Path, direction: tuple[int, int, int], target_axis: str, no_reduce: bool, allow_lossy_occupancy: bool) -> None:
    """Reorient a crystal so that a Miller direction aligns with a Cartesian axis.

    Useful for setting up MSST shock simulations or strain loading along
    arbitrary crystallographic directions.
    """
    if all(d == 0 for d in direction):
        raise click.UsageError("Direction cannot be (0, 0, 0).")
    crystal = load_crystal(input)
    from molcrys_kit.operations import reorient_crystal

    result, info = reorient_crystal(crystal, direction, target_axis=target_axis, reduce_2d=not no_reduce)
    write_structure(result, output, allow_lossy_occupancy=allow_lossy_occupancy)
    click.echo(
        f"Wrote {output}  |  d-spacing: {info.d_spacing:.4f} Å  |  "
        f"supercell factor: {info.supercell_factor}x  |  "
        f"surface area: {info.surface_area:.2f} Å²"
    )


def register_operate_commands(group: click.Group) -> None:
    from .packing_cmd import pack

    group.add_command(pack)
    group.add_command(disorder)
    group.add_command(add_h)
    group.add_command(slab)
    group.add_command(cluster)
    group.add_command(nanocluster)
    group.add_command(void)
    group.add_command(supercell)
    group.add_command(disorder_supercell)
    group.add_command(vacancy)
    group.add_command(desolvate)
    group.add_command(interpolate)
    group.add_command(transform_cell)
    group.add_command(reorient)
