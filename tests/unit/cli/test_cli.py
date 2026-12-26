from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import pytest
from ase import Atoms
from ase.io import read, write
from click.testing import CliRunner

from molcrys_kit.analysis.sanity_check import _SINGLE_CRYSTAL_CHECKS
from molcrys_kit.cli import main
from molcrys_kit.__main__ import main as module_main


DATA = Path(__file__).resolve().parents[2] / "data" / "cif"
DAP4 = DATA / "DAP-4.cif"
CAFFEINE = DATA / "anhydrousCaffeine_CGD_2007_7_1406.cif"
PETN = DATA / "PETN_PERYTN10.cif"
WATER_ORIENTATION = DATA / "synthetic_water_orientation.cif"
ACETAMINOPHEN = DATA / "Acetaminophen_HXACAN.cif"
PARENT_SYMMETRY_DISORDER = DATA / "synthetic_parent_symmetry_disorder.cif"
ONE_HTP = DATA / "1-HTP.cif"
REPO_ROOT = Path(__file__).resolve().parents[3]
PERIODIC_REQUEST = REPO_ROOT / "examples" / "periodic_chains" / "periodic_winding_regression.json"


def _load_carve_cluster_module():
    script_path = REPO_ROOT / "scripts" / "carve_cluster.py"
    spec = importlib.util.spec_from_file_location("carve_cluster_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_root_help() -> None:
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "io" in result.output
    assert "operate" in result.output
    assert "analyze" in result.output


def test_desolvate_uses_inventory_species_id(tmp_path: Path) -> None:
    source = tmp_path / "hydrate.cif"
    dry = tmp_path / "dry.cif"
    write(source, Atoms("COOHH", positions=[
        (1, 1, 1), (2.2, 1, 1), (7, 7, 7), (7.96, 7, 7), (7, 7.96, 7),
    ], cell=[12, 12, 12], pbc=True))
    runner = CliRunner()
    inventory = runner.invoke(main, ["io", "molecules", str(source), "--json"])
    assert inventory.exit_code == 0, inventory.output
    rows = json.loads(inventory.output)
    target = next(row["species_id"] for row in rows if row["formula"] == "H2O")

    result = runner.invoke(main, ["operate", "desolvate", str(source), "-o", str(dry), "--targets", target])

    assert result.exit_code == 0, result.output
    assert f"Matched targets: {target}" in result.output
    assert "Removed 1 molecule(s)." in result.output
    actual = runner.invoke(main, ["io", "molecules", str(dry), "--json"])
    assert actual.exit_code == 0, actual.output
    assert [row["formula"] for row in json.loads(actual.output)] == ["CO"]


def test_desolvate_rejects_unmatched_targets_before_deletion(tmp_path: Path) -> None:
    source = tmp_path / "hydrate.cif"
    dry = tmp_path / "dry.cif"
    write(source, Atoms("COOHH", positions=[
        (1, 1, 1), (2.2, 1, 1), (7, 7, 7), (7.96, 7, 7), (7, 7.96, 7),
    ], cell=[12, 12, 12], pbc=True))
    runner = CliRunner()
    inventory = runner.invoke(main, ["io", "molecules", str(source), "--json"])
    assert inventory.exit_code == 0, inventory.output
    rows = json.loads(inventory.output)
    water_id = next(row["species_id"] for row in rows if row["formula"] == "H2O")

    result = runner.invoke(
        main,
        ["operate", "desolvate", str(source), "-o", str(dry), "--targets", water_id, "--targets", "C2H6O_999"],
    )

    assert result.exit_code != 0
    assert "Unmatched target selector" in result.output
    assert "C2H6O_999" in result.output
    assert not dry.exists()
    leftover = runner.invoke(main, ["io", "molecules", str(source), "--json"])
    assert leftover.exit_code == 0, leftover.output
    assert sorted(row["formula"] for row in json.loads(leftover.output)) == ["CO", "H2O"]


def test_desolvate_allow_unmatched_continues_for_loose_behavior(tmp_path: Path) -> None:
    source = tmp_path / "hydrate.cif"
    dry = tmp_path / "dry.cif"
    write(source, Atoms("COOHH", positions=[
        (1, 1, 1), (2.2, 1, 1), (7, 7, 7), (7.96, 7, 7), (7, 7.96, 7),
    ], cell=[12, 12, 12], pbc=True))
    runner = CliRunner()
    inventory = runner.invoke(main, ["io", "molecules", str(source), "--json"])
    assert inventory.exit_code == 0, inventory.output
    water_id = next(row["species_id"] for row in json.loads(inventory.output) if row["formula"] == "H2O")

    result = runner.invoke(
        main,
        [
            "operate",
            "desolvate",
            str(source),
            "-o",
            str(dry),
            "--targets",
            water_id,
            "--targets",
            "C2H6O_999",
            "--allow-unmatched",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "C2H6O_999" in result.stderr
    assert "Removed 1 molecule(s)." in result.output
    actual = runner.invoke(main, ["io", "molecules", str(dry), "--json"])
    assert actual.exit_code == 0, actual.output
    assert [row["formula"] for row in json.loads(actual.output)] == ["CO"]


def test_desolvate_inventory_species_id_distinguishes_cco_coc_isomers(tmp_path: Path) -> None:
    source = tmp_path / "isomers.cif"
    dry = tmp_path / "dry.cif"
    write(source, Atoms("CCOCOC", positions=[
        (0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (2.9, 0.0, 0.0),
        (4.0, 5.0, 5.0), (5.4, 5.0, 5.0), (6.8, 5.0, 5.0),
    ], cell=[12, 12, 12], pbc=True))
    runner = CliRunner()
    inventory = runner.invoke(main, ["io", "molecules", str(source), "--json"])
    assert inventory.exit_code == 0, inventory.output
    rows = json.loads(inventory.output)
    assert len(rows) == 2
    species_ids = [row["species_id"] for row in rows]
    assert species_ids[0] != species_ids[1]
    assert sorted(species_ids) == ["C2O_1", "C2O_2"]
    # Inventory C2O_1 must name only one isomer, not both C–C–O and C–O–C.
    targeted = [row for row in rows if row["species_id"] == "C2O_1"]
    leftover = [row for row in rows if row["species_id"] == "C2O_2"]
    assert len(targeted) == 1
    assert len(leftover) == 1

    result = runner.invoke(
        main,
        ["operate", "desolvate", str(source), "-o", str(dry), "--targets", "C2O_1"],
    )
    assert result.exit_code == 0, result.output
    assert "Removed 1 molecule(s)." in result.output

    actual = runner.invoke(main, ["io", "molecules", str(dry), "--json"])
    assert actual.exit_code == 0, actual.output
    after = json.loads(actual.output)
    assert len(after) == 1
    assert after[0]["formula"] == leftover[0]["formula"]
    # CIF write/read can nudge coordinates slightly; the kept molecule must
    # be the isomer that inventory did not call C2O_1.
    assert after[0]["centroid"] == pytest.approx(leftover[0]["centroid"], abs=1e-4)
    assert after[0]["centroid"] != pytest.approx(targeted[0]["centroid"], abs=1e-2)


@pytest.mark.parametrize(
    "command, expected",
    [
        (["io", "info", str(PETN)], "Number of molecules"),
        (["analyze", "sanity-check", str(PETN), "--json"], '"n_frames": 1'),
    ],
)
def test_geometry_report_uses_cif_without_bond_order_inference(monkeypatch, command, expected):
    def unexpected_inference(*args, **kwargs):
        raise AssertionError("A geometry report started bond-order inference")

    monkeypatch.setattr("molcrys_kit.chemistry.infer_chemistry", unexpected_inference)
    result = CliRunner().invoke(main, command)
    assert result.exit_code == 0, result.exception
    assert expected in result.output


def _strip_cif_disorder_userwarning_artifact(text: str) -> str:
    """Remove a captured cif.py disorder UserWarning from CLI output."""
    cleaned: list[str] = []
    skip_source_line = False
    for line in text.splitlines(keepends=True):
        if skip_source_line:
            skip_source_line = False
            if line.startswith("  "):
                continue
        if "UserWarning" in line and "cif.py" in line.replace("\\", "/"):
            skip_source_line = True
            continue
        cleaned.append(line)
    return "".join(cleaned)


def _invoke_geometry_report(monkeypatch, command: list[str], *, attach_chemistry: bool) -> str:
    from molcrys_kit.cli._common import load_crystal as load_crystal_impl

    def load_crystal(*args, **kwargs):
        kwargs["attach_chemistry"] = attach_chemistry
        return load_crystal_impl(*args, **kwargs)

    monkeypatch.setattr("molcrys_kit.cli.io_cmd.load_crystal", load_crystal)
    monkeypatch.setattr("molcrys_kit.cli.analyze_cmd.load_crystal", load_crystal)
    result = CliRunner().invoke(main, command)
    assert result.exit_code == 0, result.exception or result.output
    return _strip_cif_disorder_userwarning_artifact(result.output)


@pytest.mark.parametrize(
    "command",
    [
        ["io", "info", str(PETN)],
        ["analyze", "sanity-check", str(PETN), "--json"],
        ["io", "info", str(PARENT_SYMMETRY_DISORDER)],
        ["analyze", "sanity-check", str(PARENT_SYMMETRY_DISORDER), "--json"],
        ["io", "info", str(PARENT_SYMMETRY_DISORDER), "--resolve-disorder"],
    ],
    ids=[
        "ordered-io-info",
        "ordered-sanity-check",
        "disordered-io-info",
        "disordered-sanity-check",
        "resolved-io-info",
    ],
)
def test_geometry_report_equivalent_with_or_without_chemistry_inference(
    monkeypatch, command
) -> None:
    """Geometry reports stay byte-identical when chemistry inference is enabled."""
    without_inference = _invoke_geometry_report(
        monkeypatch, command, attach_chemistry=False
    )
    with_inference = _invoke_geometry_report(
        monkeypatch, command, attach_chemistry=True
    )
    assert without_inference
    assert without_inference == with_inference


@pytest.mark.parametrize(
    ("format_name", "structure_name"),
    ((None, "structure.cif"), ("extxyz", "structure.extxyz")),
)
def test_periodic_chain_cli_build_then_validate(
    tmp_path: Path, format_name: str | None, structure_name: str
) -> None:
    output_dir = tmp_path / "periodic-bundle"
    runner = CliRunner()
    format_args = ["--format", format_name] if format_name is not None else []
    built = runner.invoke(
        main,
        [
            "build",
            "chain",
            str(PERIODIC_REQUEST),
            "-o",
            str(output_dir),
            *format_args,
        ],
    )
    assert built.exit_code == 0, built.output
    structure = output_dir / structure_name
    assert structure.is_file()
    assert structure.with_suffix(".json").is_file()
    validated = runner.invoke(
        main, ["validate-periodic-bundle", str(structure), "--json"]
    )
    assert validated.exit_code == 0, validated.output
    report = json.loads(validated.output)
    assert report["ok"] is True
    assert report["atom_count"] == 2


def test_periodic_chain_cli_reports_malformed_request(tmp_path: Path) -> None:
    request = tmp_path / "invalid.json"
    request.write_text('{"templates": "notalist"}', encoding="utf-8")
    result = CliRunner().invoke(
        main, ["build", "chain", str(request), "-o", str(tmp_path / "out")]
    )
    assert result.exit_code != 0
    assert "Invalid chain request" in result.output


def test_io_info() -> None:
    result = CliRunner().invoke(main, ["io", "info", str(DAP4)])
    assert result.exit_code == 0
    assert "MolecularCrystal" in result.output
    assert "Total sites (including disorder, unit cell)" in result.output


def test_io_info_shows_disorder_for_disordered_cif() -> None:
    """``mck io info`` should print disorder stats for a disordered CIF."""
    result = CliRunner().invoke(main, ["io", "info", str(DAP4)])
    assert result.exit_code == 0, result.output
    assert "Disorder:" in result.output
    assert "Atoms with occupancy < 1.0:" in result.output
    # DAP-4 has special-position disorder (occupancy < 1.0)
    assert "none detected" not in result.output


def test_io_info_shows_disorder_assemblies() -> None:
    """``mck io info`` should show assemblies when present (caffeine CIF)."""
    result = CliRunner().invoke(main, ["io", "info", str(CAFFEINE)])
    assert result.exit_code == 0, result.output
    assert "Disorder:" in result.output
    assert "Assemblies:" in result.output


def test_io_info_no_disorder_for_ordered_cif() -> None:
    """``mck io info`` should report 'none detected' for ordered CIFs."""
    result = CliRunner().invoke(main, ["io", "info", str(PETN)])
    assert result.exit_code == 0, result.output
    assert "Disorder: none detected" in result.output


def test_io_info_resolve_disorder_flag() -> None:
    """--resolve-disorder should produce clean molecules without partial-occ fragments."""
    result = CliRunner().invoke(
        main, ["io", "info", str(CAFFEINE), "--resolve-disorder"]
    )
    assert result.exit_code == 0, result.output
    # After disorder resolution, molecule list should be clean —
    # no tiny single-atom or 2-atom fragments from disorder remnants
    assert "CH2" not in result.output
    assert "MolecularCrystal" in result.output
    assert "Total atoms (ordered unit cell)" in result.output
    assert "includes alternate disorder sites" not in result.output


def test_io_info_disordered_as_refined_uses_site_wording() -> None:
    """Unresolved disordered CIFs report refined sites, not ordered atoms."""
    result = CliRunner().invoke(main, ["io", "info", str(WATER_ORIENTATION)])
    assert result.exit_code == 0, result.output
    assert "Total sites (including disorder, unit cell): 5" in result.output
    assert "Occupancy sum (unit cell): 3" in result.output
    assert "Total atoms (ordered" not in result.output
    assert "  Total atoms:" not in result.output


def _split_printed_command(command_line: str) -> list[str]:
    """Split a printed command line the way this platform's shell would."""
    import os
    import shlex

    if os.name != "nt":
        return shlex.split(command_line)
    # cmd.exe hands the quoted command line to the native Windows parser;
    # POSIX shlex would treat backslashes as escapes outside its shell.
    import ctypes

    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int))
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    count = ctypes.c_int()
    argv = parse(command_line, ctypes.byref(count))
    assert argv
    try:
        return [argv[index] for index in range(count.value)]
    finally:
        free = ctypes.windll.kernel32.LocalFree
        free.argtypes = (ctypes.c_void_p,)
        free.restype = ctypes.c_void_p
        free(ctypes.cast(argv, ctypes.c_void_p))


def _assert_resolve_command_names(output: str, path: Path) -> list[str]:
    """The warning prints a copy-pasteable command for exactly this file.

    Paths are quoted by the CLI when they contain spaces or shell-sensitive
    characters, so the printed line is parsed back to argv instead of being
    compared with the raw path text.
    """
    from molcrys_kit.cli.io_cmd import _quote_cli_path

    assert f"mck io info --resolve-disorder {_quote_cli_path(path)}" in output
    command_lines = [
        line.strip()
        for line in output.splitlines()
        if "mck io info --resolve-disorder" in line
    ]
    assert len(command_lines) == 1, command_lines
    args = _split_printed_command(command_lines[0])
    assert args == ["mck", "io", "info", "--resolve-disorder", str(path)]
    return args


def test_io_info_warns_when_resolve_disorder_not_passed() -> None:
    """Teach the exact flag needed to inspect an ordered replica."""
    result = CliRunner().invoke(main, ["io", "info", str(WATER_ORIENTATION)])
    assert result.exit_code == 0, result.output
    assert "partial occupancies" in result.output
    assert "unresolved disorder metadata" in result.output
    assert "should not be interpreted as an ordered atom count" in result.output
    assert "includes alternate disorder sites" not in result.output
    _assert_resolve_command_names(result.output, WATER_ORIENTATION)


@pytest.mark.parametrize(
    "source_name,directory",
    [
        ("water_orientation", "dir with space"),
        ("issue226_lone_partial_na", "dir with space"),
        ("issue226_lone_partial_na", "plain_dir"),
    ],
)
def test_io_info_resolve_command_round_trips_through_quoting(
    tmp_path: Path, source_name: str, directory: str
) -> None:
    """The printed command reruns on the same file wherever it lives."""
    source = WATER_ORIENTATION if source_name == "water_orientation" else (
        DATA / "issue226_lone_partial_na.cif"
    )
    dest = tmp_path / directory / f"{source_name} copy.cif"
    dest.parent.mkdir()
    dest.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    result = CliRunner().invoke(main, ["io", "info", str(dest)])
    assert result.exit_code == 0, result.output
    args = _assert_resolve_command_names(result.output, dest)
    rerun = CliRunner().invoke(main, args[1:])
    assert rerun.exit_code == 0, rerun.output
    # The rerun resolved disorder on that same file: no hint is printed again.
    assert "mck io info --resolve-disorder" not in rerun.output


def test_io_info_no_resolve_warning_for_ordered_cif() -> None:
    """Ordered structures keep a plain atom count and do not warn."""
    result = CliRunner().invoke(main, ["io", "info", str(PETN)])
    assert result.exit_code == 0, result.output
    assert "Total atoms: 42" in result.output
    assert "Total sites (including disorder" not in result.output
    assert "Total atoms (ordered" not in result.output
    assert "includes alternate disorder sites" not in result.output
    assert "Occupancy sum" not in result.output


def test_io_info_resolved_uses_ordered_atom_count() -> None:
    """After --resolve-disorder, the atom count is the ordered replica."""
    result = CliRunner().invoke(
        main, ["io", "info", str(WATER_ORIENTATION), "--resolve-disorder"]
    )
    assert result.exit_code == 0, result.output
    assert "Total atoms (ordered unit cell): 3" in result.output
    assert "Source refined sites (unit cell): 5" in result.output
    assert "Total sites (including disorder" not in result.output
    assert "includes alternate disorder sites" not in result.output


def _write_minimal_cif(
    path: Path,
    *,
    data_name: str,
    space_group: str,
    it_number: int,
    symops: list[str],
    sites: list[str],
    extra_loop_headers: list[str] | None = None,
) -> Path:
    headers = [
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        *(extra_loop_headers or []),
    ]
    symop_lines = "\n".join(f"{idx} {op}" for idx, op in enumerate(symops, start=1))
    path.write_text(
        "\n".join(
            [
                f"data_{data_name}",
                f"_space_group_IT_number {it_number}",
                f"_space_group_name_H-M_alt '{space_group}'",
                "_cell_length_a 10",
                "_cell_length_b 10",
                "_cell_length_c 10",
                "_cell_angle_alpha 90",
                "_cell_angle_beta 90",
                "_cell_angle_gamma 90",
                "",
                "loop_",
                "_space_group_symop_id",
                "_space_group_symop_operation_xyz",
                symop_lines,
                "",
                "loop_",
                *headers,
                *sites,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_io_info_disordered_extxyz_uses_site_wording(tmp_path: Path) -> None:
    """ExtXYZ that preserves partial occupancies is reported as unresolved."""
    from molcrys_kit.io import read_mol_crystal, write_extxyz

    crystal = read_mol_crystal(str(WATER_ORIENTATION), resolve_disorder=False)
    path = tmp_path / "disordered.extxyz"
    write_extxyz(crystal, str(path))
    result = CliRunner().invoke(main, ["io", "info", str(path)])
    assert result.exit_code == 0, result.output
    assert "Total sites (including disorder, unit cell): 5" in result.output
    assert "Occupancy sum (unit cell): 3" in result.output
    assert "Total atoms (ordered" not in result.output
    assert "partial occupancies" in result.output
    assert "should not be interpreted as an ordered atom count" in result.output
    assert "mck io info --resolve-disorder" not in result.output


def test_io_info_rejects_resolve_disorder_for_extxyz(tmp_path: Path) -> None:
    """ExtXYZ does not implement disorder resolution and must reject the flag."""
    from molcrys_kit.io import read_mol_crystal, write_extxyz

    crystal = read_mol_crystal(str(WATER_ORIENTATION), resolve_disorder=False)
    path = tmp_path / "disordered.extxyz"
    write_extxyz(crystal, str(path))
    result = CliRunner().invoke(main, ["io", "info", str(path), "--resolve-disorder"])
    assert result.exit_code != 0
    assert "ExtXYZ disorder resolution is not supported" in result.output
    assert "Total atoms (ordered" not in result.output


def test_io_info_assembly_only_cif_is_not_disordered(tmp_path: Path) -> None:
    """Assembly IDs alone are not a disorder criterion."""
    path = _write_minimal_cif(
        tmp_path / "assembly_only.cif",
        data_name="assembly_only",
        space_group="P 1",
        it_number=1,
        symops=["x,y,z"],
        extra_loop_headers=[
            "_atom_site_disorder_assembly",
            "_atom_site_disorder_group",
        ],
        sites=["C1 C 0.1 0.1 0.1 1.0 A 0", "O1 O 0.2 0.1 0.1 1.0 A 0"],
    )
    runner = CliRunner()
    unresolved = runner.invoke(main, ["io", "info", str(path)])
    assert unresolved.exit_code == 0, unresolved.output
    assert "Total atoms: 2" in unresolved.output
    assert "Total sites (including disorder" not in unresolved.output
    assert "Total atoms (ordered" not in unresolved.output
    assert "Disorder: none detected" in unresolved.output
    assert "should not be interpreted as an ordered atom count" not in unresolved.output

    resolved = runner.invoke(main, ["io", "info", str(path), "--resolve-disorder"])
    assert resolved.exit_code == 0, resolved.output
    assert "Total atoms: 2" in resolved.output
    assert "Total atoms (ordered" not in resolved.output


def test_io_info_near_unity_occupancy_uses_tolerance(tmp_path: Path) -> None:
    """Occupancy within PARTIAL_OCCUPANCY_TOLERANCE of 1 is not disorder."""
    from molcrys_kit.constants.config import PARTIAL_OCCUPANCY_TOLERANCE

    runner = CliRunner()
    near = 1.0 - PARTIAL_OCCUPANCY_TOLERANCE / 10
    near_path = _write_minimal_cif(
        tmp_path / "near_unity.cif",
        data_name="near_unity",
        space_group="P 1",
        it_number=1,
        symops=["x,y,z"],
        sites=[f"C1 C 0.1 0.1 0.1 {near:.12f}"],
    )
    near_result = runner.invoke(main, ["io", "info", str(near_path)])
    assert near_result.exit_code == 0, near_result.output
    assert "Total atoms: 1" in near_result.output
    assert "Total sites (including disorder" not in near_result.output
    assert "Disorder: none detected" in near_result.output

    partial = 1.0 - 10 * PARTIAL_OCCUPANCY_TOLERANCE
    partial_path = _write_minimal_cif(
        tmp_path / "just_partial.cif",
        data_name="just_partial",
        space_group="P 1",
        it_number=1,
        symops=["x,y,z"],
        sites=[f"C1 C 0.1 0.1 0.1 {partial:.12f}"],
    )
    partial_result = runner.invoke(main, ["io", "info", str(partial_path)])
    assert partial_result.exit_code == 0, partial_result.output
    assert "Total sites (including disorder, unit cell): 1" in partial_result.output
    assert "Occupancy sum (unit cell):" in partial_result.output
    assert "Total atoms (ordered" not in partial_result.output
    assert "should not be interpreted as an ordered atom count" in partial_result.output


def test_io_info_quotes_path_with_whitespace(tmp_path: Path) -> None:
    """Warning commands preserve shell-sensitive characters on each platform."""
    import os
    import shlex

    dest = tmp_path / "water $& orientation.cif"
    dest.write_text(WATER_ORIENTATION.read_text(encoding="utf-8"), encoding="utf-8")
    result = CliRunner().invoke(main, ["io", "info", str(dest)])
    assert result.exit_code == 0, result.output
    encoded = f'"{dest}"' if os.name == "nt" else shlex.quote(str(dest))
    command = f"mck io info --resolve-disorder {encoded}"
    assert command in result.output

    args = _assert_resolve_command_names(result.output, dest)
    rerun = CliRunner().invoke(main, args[1:])
    assert rerun.exit_code == 0, rerun.output
    assert "Total atoms (ordered unit cell): 3" in rerun.output


def test_io_info_vacancy_partial_occupancy_warning() -> None:
    """Vacancy-type partial occupancy must not be described as alternate sites."""
    path = DATA / "issue226_lone_partial_na.cif"
    result = CliRunner().invoke(main, ["io", "info", str(path)])
    assert result.exit_code == 0, result.output
    assert "Total sites (including disorder, unit cell): 2" in result.output
    assert "Occupancy sum (unit cell): 1.5" in result.output
    assert "partial occupancies" in result.output
    assert "should not be interpreted as an ordered atom count" in result.output
    assert "includes alternate disorder sites" not in result.output
    assert "Disorder resolution: applied" not in result.output
    _assert_resolve_command_names(result.output, path)


def test_io_info_non_p1_counts_are_unit_cell(tmp_path: Path) -> None:
    """Site counts come from the symmetry-expanded unit cell, not the ASU loop."""
    from molcrys_kit.io.cif import scan_cif_disorder

    # Ordered non-P1 fixture: 21 raw _atom_site rows, 6 unique ASU parents,
    # 42 symmetry-expanded unit-cell sites.
    petn = CliRunner().invoke(main, ["io", "info", str(PETN)])
    assert petn.exit_code == 0, petn.output
    assert "Total atoms: 42" in petn.output
    dinfo = scan_cif_disorder(str(PETN))
    assert len(dinfo.labels) == 42
    assert len(set(dinfo.source_asu_index)) == 6
    assert len(dinfo.labels) != len(set(dinfo.source_asu_index))

    path = _write_minimal_cif(
        tmp_path / "p-1_special.cif",
        data_name="pminus1_special",
        space_group="P -1",
        it_number=2,
        symops=["x,y,z", "-x,-y,-z"],
        sites=[
            "C1 C 0.20 0.30 0.40 1.0",
            "Na1 Na 0.00 0.00 0.00 0.5",
        ],
    )
    asu_rows = 2
    result = CliRunner().invoke(main, ["io", "info", str(path)])
    assert result.exit_code == 0, result.output
    scanned = scan_cif_disorder(str(path))
    assert len(scanned.labels) == 3
    assert len(set(scanned.source_asu_index)) == asu_rows
    assert "Total sites (including disorder, unit cell): 3" in result.output
    assert "Occupancy sum (unit cell): 2.5" in result.output
    assert "Source refined sites" not in result.output
    assert "Total atoms (ordered" not in result.output


def test_io_info_resolved_lone_partial_na_reports_remaining_occupancy() -> None:
    """Resolution applied is independent of remaining non-unit occupancy."""
    path = DATA / "issue226_lone_partial_na.cif"
    result = CliRunner().invoke(
        main, ["io", "info", str(path), "--resolve-disorder"]
    )
    assert result.exit_code == 0, result.output
    assert "Disorder resolution: applied" in result.output
    assert "Total sites (selected replica): 2" in result.output
    assert "Partial-occupancy sites: 1" in result.output
    assert "Occupancy sum (unit cell): 1.5" in result.output
    assert "Total atoms (ordered" not in result.output
    assert "still contains non-unit occupancies" in result.output
    assert "mck io info --resolve-disorder" not in result.output


def test_io_info_resolved_explicit_alternatives_is_ordered() -> None:
    """A fully occupied selected replica keeps the ordered-atom wording."""
    path = DATA / "issue226_explicit_alternatives.cif"
    result = CliRunner().invoke(
        main, ["io", "info", str(path), "--resolve-disorder"]
    )
    assert result.exit_code == 0, result.output
    assert "Total atoms (ordered unit cell): 1" in result.output
    assert "Source refined sites (unit cell): 2" in result.output
    assert "Total sites (selected replica)" not in result.output
    assert "still contains non-unit occupancies" not in result.output
    assert "mck io info --resolve-disorder" not in result.output


def test_io_info_resolved_overlap_uses_loaded_occupancy_stats() -> None:
    """After resolve, occupancy stats come from the loaded replica, not the source CIF."""
    path = DATA / "issue226_group0_geometric_overlap.cif"
    result = CliRunner().invoke(
        main, ["io", "info", str(path), "--resolve-disorder"]
    )
    assert result.exit_code == 0, result.output
    assert "Disorder resolution: applied" in result.output
    assert "Total sites (selected replica): 1" in result.output
    assert "Partial-occupancy sites: 1" in result.output
    assert "Occupancy sum (unit cell): 0.65" in result.output
    assert "Total atoms (ordered" not in result.output
    assert "Occupancy sum (unit cell): 1" not in result.output


def test_io_info_nonperiodic_extxyz_uses_loaded_structure_wording(
    tmp_path: Path,
) -> None:
    """A non-periodic ExtXYZ cluster is not described as a unit cell."""
    from molcrys_kit.io import read_mol_crystal, write_extxyz

    crystal = read_mol_crystal(str(WATER_ORIENTATION), resolve_disorder=False)
    crystal.pbc = (False, False, False)
    path = tmp_path / "cluster.extxyz"
    write_extxyz(crystal, str(path))
    result = CliRunner().invoke(main, ["io", "info", str(path)])
    assert result.exit_code == 0, result.output
    assert "Total sites (including disorder, loaded structure): 5" in result.output
    assert "Occupancy sum (loaded structure): 3" in result.output
    assert "unit cell" not in result.output
    assert "Total atoms (ordered" not in result.output
    assert "mck io info --resolve-disorder" not in result.output


def test_io_info_quote_cli_path_posix_special_characters(monkeypatch) -> None:
    """POSIX warnings must use shlex.quote so $ and backticks cannot expand."""
    import shlex

    from molcrys_kit.cli.io_cmd import _quote_cli_path

    monkeypatch.setattr("molcrys_kit.cli.io_cmd.os.name", "posix")
    assert _quote_cli_path("structure.cif") == "structure.cif"
    cases = (
        "water orientation.cif",
        "foo$bar.cif",
        "foo`bar.cif",
        "foo&bar.cif",
        "foo'bar.cif",
        'foo"bar.cif',
    )
    for raw in cases:
        quoted = _quote_cli_path(raw)
        assert quoted == shlex.quote(raw)
        assert quoted.startswith("'") and quoted.endswith("'")
        assert shlex.split(quoted) == [raw]


def test_io_info_quote_cli_path_windows_cmd(monkeypatch) -> None:
    """Windows warnings quote for cmd.exe and must not double path backslashes."""
    from molcrys_kit.cli.io_cmd import _quote_cli_path

    monkeypatch.setattr("molcrys_kit.cli.io_cmd.os.name", "nt")
    assert _quote_cli_path(r"C:\Users\me\file.cif") == r"C:\Users\me\file.cif"
    spaced = _quote_cli_path(r"C:\Users\me\my file.cif")
    assert spaced == r'"C:\Users\me\my file.cif"'
    assert spaced.count("\\") == r"C:\Users\me\my file.cif".count("\\")
    assert (
        _quote_cli_path(r"C:\Users\me\$charge&data.cif")
        == r'"C:\Users\me\$charge&data.cif"'
    )
    assert (
        _quote_cli_path(r'C:\Users\me\foo"bar.cif')
        == r'"C:\Users\me\foo""bar.cif"'
    )
    assert (
        _quote_cli_path(r"C:\Users\me\%TEMP%\a.cif")
        == r'"C:\Users\me\%%TEMP%%\a.cif"'
    )


def test_io_info_bond_scale_changes_output() -> None:
    """--bond-scale < 1 should produce different molecule counts."""
    default = CliRunner().invoke(main, ["io", "info", str(DAP4)])
    scaled = CliRunner().invoke(
        main, ["io", "info", str(DAP4), "--bond-scale", "0.5"]
    )
    assert default.exit_code == 0
    assert scaled.exit_code == 0
    # With tighter thresholds, output should differ
    assert default.output != scaled.output


def test_io_convert_cif(tmp_path: Path) -> None:
    output = tmp_path / "converted.cif"
    result = CliRunner().invoke(main, ["io", "convert", str(DAP4), "-o", str(output)])
    assert result.exit_code == 0
    assert output.exists()
    assert output.read_text(encoding="utf-8").startswith("data_")


def test_io_convert_rejects_unknown_output_format(tmp_path: Path) -> None:
    output = tmp_path / "converted.unknown"
    result = CliRunner().invoke(main, ["io", "convert", str(DAP4), "-o", str(output)])
    assert result.exit_code != 0
    assert "Unsupported output format" in result.output


def test_io_molecules_text() -> None:
    result = CliRunner().invoke(main, ["io", "molecules", str(DAP4)])
    assert result.exit_code == 0
    assert "index" in result.output
    assert "formula" in result.output
    assert "species_id" in result.output


def test_io_molecules_json() -> None:
    result = CliRunner().invoke(main, ["io", "molecules", str(DAP4), "--json"])
    assert result.exit_code == 0
    rows = json.loads(result.output)
    assert rows
    assert rows[0]["index"] == 0
    assert rows[0]["formula"]
    assert rows[0]["atom_count"] > 0
    assert len(rows[0]["centroid"]) == 3
    assert rows[0]["species_id"]


def test_analyze_sanity_check_accepts_cif() -> None:
    result = CliRunner().invoke(
        main,
        ["analyze", "sanity-check", str(PETN), "--json"],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["n_frames"] == 1
    names = [item["name"] for item in report["frames"][0]["results"]]
    assert names == list(_SINGLE_CRYSTAL_CHECKS)
    assert "intramolecular_overlap" in names
    assert "covalent_degree" in names


def test_analyze_sanity_check_reads_all_extxyz_frames(tmp_path: Path) -> None:
    from molcrys_kit.io import read_mol_crystal, write_extxyz

    crystal = read_mol_crystal(str(PETN))
    path = tmp_path / "frames.extxyz"
    write_extxyz([crystal, crystal], str(path))

    result = CliRunner().invoke(
        main,
        ["analyze", "sanity-check", str(path), "--json"],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["n_frames"] == 2


def _two_methane_crystal(*, invert_lattice: bool = False, clash: bool = False):
    """Simple passing two-methane cell, optionally with a known failure mode."""
    import numpy as np
    from ase import Atoms
    from molcrys_kit.structures.crystal import MolecularCrystal

    cell = np.diag([10.0, 10.0, 10.0])
    positions_1 = np.array(
        [
            [2.0, 2.0, 2.0],
            [3.09, 2.0, 2.0],
            [1.64, 3.03, 2.0],
            [1.64, 1.33, 2.89],
            [1.64, 1.33, 1.11],
        ]
    )
    if clash:
        positions_1[1] = positions_1[0]
    positions = np.vstack([positions_1, positions_1 + 5.0])
    symbols = ["C", "H", "H", "H", "H"] * 2
    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.arrays["molecule_index"] = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    crystal = MolecularCrystal.from_ase_atoms(atoms)
    if invert_lattice:
        crystal.lattice = np.diag([-10.0, 10.0, 10.0])
    return crystal


def test_analyze_sanity_check_reports_failing_middle_extxyz_frame(
    tmp_path: Path,
) -> None:
    from molcrys_kit.io import write_extxyz

    good = _two_methane_crystal()
    path = tmp_path / "path.extxyz"
    write_extxyz([good, _two_methane_crystal(clash=True), good], str(path))

    result = CliRunner().invoke(
        main,
        ["analyze", "sanity-check", str(path), "--json"],
    )
    # Failed frames are reported in JSON; the command still exits 0.
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["n_frames"] == 3
    assert report["n_passed"] == 2
    assert report["n_failed"] == 1
    assert [frame["frame"] for frame in report["frames"]] == [0, 1, 2]
    assert [frame["passed"] for frame in report["frames"]] == [True, False, True]
    failed_checks = [
        item["name"]
        for item in report["frames"][1]["results"]
        if not item["passed"]
    ]
    assert "hard_clash" in failed_checks

    # cell-integrity reads every ExtXYZ frame but does not treat a hard clash
    # as a lattice/integrity failure.
    audited = CliRunner().invoke(
        main, ["analyze", "cell-integrity", str(path), "--json"]
    )
    assert audited.exit_code == 0, audited.output
    integrity = json.loads(audited.output)
    assert integrity["n_frames"] == 3
    assert [frame["passed"] for frame in integrity["frames"]] == [True, True, True]


def test_analyze_cell_integrity_reports_failing_middle_extxyz_frame(
    tmp_path: Path,
) -> None:
    from molcrys_kit.io import write_extxyz

    good = _two_methane_crystal()
    path = tmp_path / "path.extxyz"
    write_extxyz(
        [good, _two_methane_crystal(invert_lattice=True), good], str(path)
    )

    result = CliRunner().invoke(
        main, ["analyze", "cell-integrity", str(path), "--json"]
    )
    # Failed frames are reported in JSON; the command still exits 0 and has
    # no top-level n_failed field.
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["n_frames"] == 3
    assert "n_failed" not in report
    assert [frame["frame"] for frame in report["frames"]] == [0, 1, 2]
    assert [frame["passed"] for frame in report["frames"]] == [True, False, True]
    assert report["frames"][1]["checks"]["lattice_right_handed"] is False


def test_analyze_sanity_check_fragment_profile_skips_hydrogen(tmp_path: Path) -> None:
    from ase import Atoms
    from ase.io import write
    import numpy as np

    path = tmp_path / "cn.extxyz"
    atoms = Atoms(
        "C2N2",
        positions=[[0, 0, 0], [1.4, 0, 0], [4, 4, 4], [5.4, 4, 4]],
        cell=[10, 10, 10],
        pbc=True,
        info={"structure_scope": "fragment"},
    )
    atoms.set_array("molecule_index", np.array([0, 0, 1, 1]))
    write(path, atoms, format="extxyz")

    result = CliRunner().invoke(
        main, ["analyze", "sanity-check", str(path), "--json"]
    )
    assert result.exit_code == 0, result.output
    frame = json.loads(result.output)["frames"][0]
    by_name = {item["name"]: item for item in frame["results"]}
    assert by_name["hydrogen_presence"]["status"] == "skipped"
    assert by_name["formula_consistency"]["status"] == "skipped"
    assert frame["passed"] is True


def test_analyze_sanity_check_skip_check_option(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["analyze", "sanity-check", str(PETN), "--skip-check", "hydrogen_presence", "--json"],
    )
    assert result.exit_code == 0, result.output
    frame = json.loads(result.output)["frames"][0]
    hydrogen = next(item for item in frame["results"] if item["name"] == "hydrogen_presence")
    assert hydrogen["status"] == "skipped"


def _write_split_site_cif(path: Path) -> Path:
    """One silver position split over two alternatives 0.6 Angstrom apart."""
    path.write_text(
        """data_split_site
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_disorder_group
Ag1 Ag 0.20 0.20 0.20 0.9 1
Ag1A Ag 0.26 0.20 0.20 0.1 2
""",
        encoding="utf-8",
    )
    return path


def _only_frame(args: list[str]) -> dict:
    result = CliRunner().invoke(main, [*args, "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["frames"][0]


def test_analyze_sanity_check_resolve_disorder(tmp_path: Path) -> None:
    from molcrys_kit.cli.io_cmd import _quote_cli_path

    source = _write_split_site_cif(tmp_path / "split site.cif")
    args = ["analyze", "sanity-check", str(source), "--checks", "hard_clash"]

    raw = CliRunner().invoke(main, args)
    assert raw.exit_code == 0, raw.output
    assert "0/1 frames passed" in raw.output
    assert "The checked model contains 2 partial-occupancy sites" in raw.output
    command = f"mck analyze sanity-check --resolve-disorder {_quote_cli_path(source)}"
    assert command in raw.output
    frame = _only_frame(args)
    assert frame["partial_occupancy_sites"] == 2
    assert frame["disorder_resolved"] is False

    resolved = CliRunner().invoke(main, [*args, "--resolve-disorder"])
    assert resolved.exit_code == 0, resolved.output
    assert "1/1 frames passed" in resolved.output
    assert "partial-occupancy sites" not in resolved.stdout
    frame = _only_frame([*args, "--resolve-disorder"])
    assert frame["partial_occupancy_sites"] == 0
    assert frame["disorder_resolved"] is True


def test_analyze_sanity_check_warns_when_replica_keeps_partial_sites() -> None:
    result = CliRunner().invoke(
        main, ["analyze", "sanity-check", str(DAP4), "--resolve-disorder"]
    )
    assert result.exit_code == 0, result.output
    assert "1/1 frames passed" in result.output
    assert "The checked replica still contains 32 partial-occupancy sites" in result.output
    assert "re-run with --resolve-disorder" not in result.output


def test_analyze_sanity_check_ordered_input_has_no_occupancy_warning() -> None:
    result = CliRunner().invoke(main, ["analyze", "sanity-check", str(PETN)])
    assert result.exit_code == 0, result.output
    assert "partial-occupancy" not in result.stdout
    frame = _only_frame(["analyze", "sanity-check", str(PETN)])
    assert frame["partial_occupancy_sites"] == 0


def test_analyze_sanity_check_counts_partial_frames_in_extxyz(tmp_path: Path) -> None:
    from molcrys_kit.io import read_mol_crystal, write_extxyz

    source = str(_write_split_site_cif(tmp_path / "split.cif"))
    path = tmp_path / "frames.extxyz"
    write_extxyz(
        [
            read_mol_crystal(source, resolve_disorder=True),
            read_mol_crystal(source),
        ],
        str(path),
    )
    args = ["analyze", "sanity-check", str(path), "--checks", "hard_clash"]

    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "1 of 2 frames contain partial-occupancy sites" in result.output
    assert "re-run with --resolve-disorder" not in result.output

    refused = CliRunner().invoke(main, [*args, "--resolve-disorder"])
    assert refused.exit_code != 0
    assert "ExtXYZ disorder resolution is not supported" in refused.output
    refused = CliRunner().invoke(main, [*args, "--strict-formula"])
    assert refused.exit_code != 0
    assert "resolve_disorder is true" in refused.output


def test_analyze_summary_json() -> None:
    result = CliRunner().invoke(main, ["analyze", "summary", str(PETN), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["n_atoms"] == sum(report["species_counts"].values())
    assert report["formula"]
    assert report["pbc"] == [True, True, True]
    assert report["cell"]["volume_A3"] > 0
    assert report["symmetry"]["status"] == "ok"
    assert report["symmetry"]["space_group_number"] > 0
    assert report["symmetry"]["wyckoff_sites"]


def test_analyze_summary_reports_disorder() -> None:
    result = CliRunner().invoke(main, ["analyze", "summary", str(DAP4), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["disorder"]["has_disorder"] is True
    assert report["disorder"]["partial_occupancy_sites"] > 0
    assert report["n_atoms"] == sum(report["species_counts"].values())
    assert report["formula"] == "H22C6N3(ClO4)3"


def test_analyze_summary_text() -> None:
    result = CliRunner().invoke(main, ["analyze", "summary", str(PETN)])
    assert result.exit_code == 0, result.output
    assert "Structure summary:" in result.output
    assert "Reduced site formula:" in result.output
    assert "Symmetry:" in result.output
    assert "Wyckoff:" in result.output


def test_analyze_bond_orders_json_is_auditable() -> None:
    result = CliRunner().invoke(
        main, ["analyze", "bond-orders", str(PETN), "--json"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["components"]
    first = report["components"][0]
    assert first["status"] in {"inferred", "provisional", "indeterminate"}
    assert "diagnostics" in first
    assert "entity" in first


def test_analyze_bond_orders_strict_rejects_unsupported_input() -> None:
    # ``--strict`` is wired through the same solver options as the Python API.
    result = CliRunner().invoke(
        main, ["analyze", "bond-orders", str(DAP4), "--strict", "--json"]
    )
    # Depending on the input's disorder/topology, strict may either resolve or
    # reject; both outcomes must remain structured CLI behaviour.
    if result.exit_code == 0:
        payload = json.loads(result.output)
        assert "components" in payload
    else:
        assert "Error:" in result.output


def test_operate_transform_cell_and_integrity(tmp_path: Path) -> None:
    import numpy as np
    from ase import Atoms
    from molcrys_kit.io import write_extxyz
    from molcrys_kit.structures.crystal import MolecularCrystal

    source = tmp_path / "source.extxyz"
    output = tmp_path / "transformed.extxyz"
    atoms = Atoms(
        "CO",
        positions=[[7.7, 5.0, 5.0], [8.9, 5.0, 5.0]],
        cell=np.diag([8.0, 8.0, 8.0]),
        pbc=True,
    )
    atoms.set_array("molecule_index", np.array([0, 0]))
    write_extxyz(MolecularCrystal.from_ase_atoms(atoms), str(source))

    transformed = CliRunner().invoke(
        main,
        [
            "operate",
            "transform-cell",
            str(source),
            "-o",
            str(output),
            "--lattice",
            "6",
            "0",
            "0",
            "0",
            "8",
            "0",
            "0",
            "0",
            "8",
            "--json",
        ],
    )
    assert transformed.exit_code == 0, transformed.output
    assert output.is_file()
    report = json.loads(transformed.output)
    assert report["passed"] is True

    audited = CliRunner().invoke(
        main, ["analyze", "cell-integrity", str(output), "--json"]
    )
    assert audited.exit_code == 0, audited.output
    assert json.loads(audited.output)["frames"][0]["passed"] is True


def test_operate_transform_cell_rigid_fractional_com(tmp_path: Path) -> None:
    import numpy as np
    from ase import Atoms
    from ase.io import read
    from molcrys_kit.io import write_extxyz
    from molcrys_kit.structures.crystal import MolecularCrystal

    source = tmp_path / "source.extxyz"
    output = tmp_path / "expanded.extxyz"
    positions = np.array([[2.0, 3.0, 4.0], [3.2, 3.0, 4.0]])
    atoms = Atoms("CO", positions=positions, cell=np.diag([8.0, 8.0, 8.0]), pbc=True)
    atoms.set_array("molecule_index", np.array([0, 0]))
    write_extxyz(MolecularCrystal.from_ase_atoms(atoms), str(source))
    arguments = [
        "operate", "transform-cell", str(source), "-o", str(output),
        "--matrix", "1.5", "0", "0", "0", "1.5", "0", "0", "0", "1.5",
        "--position-mode", "rigid_fractional_com",
    ]

    result = CliRunner().invoke(main, [*arguments, "--wrap-mode", "centroid", "--json"])

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["passed"] is True
    assert report["checks"]["fractional_com"] is True
    assert report["checks"]["intramolecular_vectors"] is True
    assert report["details"]["contacts"]["count"] == 0
    written = read(output)
    masses = written.get_masses()
    np.testing.assert_allclose(
        masses @ written.positions / masses.sum(),
        1.5 * (masses @ positions) / masses.sum(),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        written.positions[1] - written.positions[0], positions[1] - positions[0], atol=1e-6
    )

    refused = CliRunner().invoke(main, [*arguments, "--wrap-mode", "atom"])
    assert refused.exit_code != 0
    assert "Error:" in refused.output


def test_operate_transform_cell_says_when_contacts_are_unknown(
    tmp_path: Path, monkeypatch
) -> None:
    from ase import Atoms
    from molcrys_kit.io import write_extxyz
    from molcrys_kit.operations import chemical_edit
    from molcrys_kit.structures.crystal import MolecularCrystal

    def unavailable(crystal):
        raise ValueError("no radius")

    monkeypatch.setattr(chemical_edit, "periodic_clash_diagnostics", unavailable)
    source = tmp_path / "source.extxyz"
    atoms = Atoms("CO", positions=[[2, 3, 4], [3.2, 3, 4]], cell=[8, 8, 8], pbc=True)
    write_extxyz(MolecularCrystal.from_ase(atoms), str(source))

    result = CliRunner().invoke(main, [
        "operate", "transform-cell", str(source), "-o", str(tmp_path / "out.extxyz"),
        "--matrix", "1.1", "0", "0", "0", "1.1", "0", "0", "0", "1.1",
        "--position-mode", "rigid_fractional_com",
    ])

    assert result.exit_code == 0, result.output
    assert "short contacts: unknown" in result.output


def test_analyze_summary_rejects_non_positive_symprec() -> None:
    result = CliRunner().invoke(
        main, ["analyze", "summary", str(PETN), "--symprec", "0"]
    )
    assert result.exit_code != 0
    assert "--symprec must be positive." in result.output


def test_analyze_summary_nonperiodic_extxyz(tmp_path: Path) -> None:
    from ase import Atoms
    from ase.io import write

    path = tmp_path / "molecule.extxyz"
    atoms = Atoms(
        "OH2",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        pbc=False,
    )
    write(path, atoms, format="extxyz")

    json_result = CliRunner().invoke(
        main, ["analyze", "summary", str(path), "--json"]
    )
    assert json_result.exit_code == 0, json_result.output
    report = json.loads(json_result.output)
    assert report["pbc"] == [False, False, False]
    assert report["periodic"] is False
    assert report["symmetry"] is None

    text_result = CliRunner().invoke(main, ["analyze", "summary", str(path)])
    assert text_result.exit_code == 0, text_result.output
    assert "Symmetry: not evaluated (nonperiodic structure)" in text_result.output


def test_analyze_summary_partial_pbc_message(tmp_path: Path) -> None:
    from ase import Atoms
    from ase.io import write

    path = tmp_path / "slab.extxyz"
    atoms = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [1.8, 1.8, 0.0]],
        cell=[3.6, 3.6, 12.0],
        pbc=[True, True, False],
    )
    write(path, atoms, format="extxyz")

    result = CliRunner().invoke(main, ["analyze", "summary", str(path)])
    assert result.exit_code == 0, result.output
    assert "Symmetry: not evaluated (requires full 3D periodicity)" in result.output


def test_analyze_summary_json_preserves_symmetry_failure(monkeypatch) -> None:
    module = importlib.import_module("molcrys_kit.analysis.structure_summary")

    class BrokenSpacegroupAnalyzer:
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("synthetic symmetry failure")

    monkeypatch.setattr(module, "SpacegroupAnalyzer", BrokenSpacegroupAnalyzer)
    result = CliRunner().invoke(
        main, ["analyze", "summary", str(PETN), "--json"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["symmetry"]["status"] == "unavailable"
    assert report["symmetry"]["reason"] == (
        "RuntimeError: synthetic symmetry failure"
    )


def test_analyze_summary_sorts_disorder_metadata() -> None:
    result = CliRunner().invoke(
        main, ["analyze", "summary", str(CAFFEINE), "--json"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["disorder"]["groups"] == [-4, 1, 2, 3]
    assert report["disorder"]["assemblies"] == ["A", "B", "C"]


def test_io_extract_molecule_by_index(tmp_path: Path) -> None:
    output = tmp_path / "mol.xyz"
    result = CliRunner().invoke(
        main,
        ["io", "extract-molecule", str(DAP4), "-o", str(output), "--index", "0"],
    )
    assert result.exit_code == 0
    assert output.exists()
    lines = output.read_text(encoding="utf-8").splitlines()
    assert int(lines[0]) > 0


def test_io_extract_molecule_by_formula(tmp_path: Path) -> None:
    rows_result = CliRunner().invoke(main, ["io", "molecules", str(DAP4), "--json"])
    assert rows_result.exit_code == 0
    formula = json.loads(rows_result.output)[0]["formula"]
    output = tmp_path / "mol.xyz"
    result = CliRunner().invoke(
        main,
        ["io", "extract-molecule", str(DAP4), "-o", str(output), "--formula", formula],
    )
    assert result.exit_code == 0
    assert output.exists()


def test_io_extract_molecule_all(tmp_path: Path) -> None:
    output = tmp_path / "mol.extxyz"
    result = CliRunner().invoke(
        main,
        ["io", "extract-molecule", str(DAP4), "-o", str(output), "--all"],
    )
    assert result.exit_code == 0, result.output
    assert list(tmp_path.glob("mol_*.extxyz"))


def test_io_extract_molecule_json_sidecar(tmp_path: Path) -> None:
    output = tmp_path / "mol.xyz"
    sidecar = tmp_path / "mol.json"
    result = CliRunner().invoke(
        main,
        [
            "io",
            "extract-molecule",
            str(DAP4),
            "-o",
            str(output),
            "--index",
            "0",
            "--json-sidecar",
            str(sidecar),
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["index"] == 0
    assert payload["formula"]
    assert len(payload["centroid"]) == 3
    assert payload["output"] == str(output)


def test_io_extract_molecule_center_vacuum_cif(tmp_path: Path) -> None:
    output = tmp_path / "mol.cif"
    result = CliRunner().invoke(
        main,
        [
            "io",
            "extract-molecule",
            str(DAP4),
            "-o",
            str(output),
            "--index",
            "0",
            "--center-vacuum",
            "10",
            "--pbc",
            "true",
        ],
    )
    assert result.exit_code == 0
    assert output.exists()
    assert output.read_text(encoding="utf-8").startswith("data_")


def test_io_extract_molecule_rejects_multiple_selectors_before_load(tmp_path: Path) -> None:
    output = tmp_path / "mol.xyz"
    result = CliRunner().invoke(
        main,
        [
            "io",
            "extract-molecule",
            str(DAP4),
            "-o",
            str(output),
            "--index",
            "0",
            "--largest",
        ],
    )
    assert result.exit_code != 0
    assert "Use only one molecule selector" in result.output


def test_operate_supercell(tmp_path: Path) -> None:
    output = tmp_path / "super.cif"
    result = CliRunner().invoke(
        main,
        ["operate", "supercell", str(DAP4), "-o", str(output), "--scale", "1", "1", "1"],
    )
    assert result.exit_code == 0
    assert output.exists()


def test_operate_supercell_rejects_zero_scale(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["operate", "supercell", str(DAP4), "-o", str(tmp_path / "super.cif"), "--scale", "0", "1", "1"],
    )
    assert result.exit_code != 0
    assert "--scale factors must each be >= 1." in result.output


def test_count_partial_occupancies_lives_on_disorder_info() -> None:
    from molcrys_kit.constants.config import PARTIAL_OCCUPANCY_TOLERANCE
    from molcrys_kit.io.cif import DisorderInfo

    assert DisorderInfo.count_partial_occupancies([1.0, 0.5, 0.0]) == 2
    almost_unit = 1.0 - (PARTIAL_OCCUPANCY_TOLERANCE / 2.0)
    assert DisorderInfo.count_partial_occupancies([almost_unit]) == 0
    info = DisorderInfo(
        labels=["C1", "H1"],
        symbols=["C", "H"],
        frac_coords=__import__("numpy").array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        occupancies=[1.0, 0.5],
        disorder_groups=[0, 0],
    )
    assert info.n_partial_occupancies == 1


def test_operate_disorder_reports_remaining_partial_occupancies(tmp_path: Path) -> None:
    from molcrys_kit.io import scan_cif_disorder

    source = DATA / "synthetic_methyl_rotor.cif"
    output = tmp_path / "selected.cif"
    report = tmp_path / "audit.json"
    result = CliRunner().invoke(
        main, ["operate", "disorder", str(source), "-o", str(output), "--report", str(report)],
    )
    assert result.exit_code == 0
    assert "Warning: Replica 0 still contains 3 partial-occupancy sites" in result.output
    rows = json.loads(report.read_text(encoding="utf-8"))
    assert rows[0]["replica_index"] == 0
    assert rows[0]["remaining_partial_occupancy_sites"] == 3
    assert sorted(scan_cif_disorder(str(output)).occupancies) == [0.5, 0.5, 0.5, 1.0, 1.0]


def test_operate_disorder_unifies_zero_based_replica_indices(tmp_path: Path) -> None:
    source = DATA / "synthetic_methyl_rotor.cif"
    output = tmp_path / "selected.cif"
    report = tmp_path / "audit.json"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "disorder",
            str(source),
            "-o",
            str(output),
            "--method",
            "random",
            "--count",
            "2",
            "--seed",
            "0",
            "--report",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    rows = json.loads(report.read_text(encoding="utf-8"))
    assert [row["replica_index"] for row in rows] == [0, 1]
    written = [tmp_path / "selected_replica0.cif", tmp_path / "selected_replica1.cif"]
    for path in written:
        assert path.exists(), result.output
    for index in (0, 1):
        assert f"Warning: Replica {index} still contains" in result.output
        assert rows[index]["remaining_partial_occupancy_sites"] == 3


def test_operate_disorder_refuses_lossy_poscar_by_default(tmp_path: Path) -> None:
    source = DATA / "synthetic_methyl_rotor.cif"
    output = tmp_path / "resolved.poscar"
    result = CliRunner().invoke(
        main, ["operate", "disorder", str(source), "-o", str(output)],
    )
    assert result.exit_code != 0
    assert "cannot express occupancy" in result.output
    assert "--allow-lossy-occupancy" in result.output
    assert not output.exists()


def test_operate_disorder_refuses_plain_xyz_by_default(tmp_path: Path) -> None:
    source = DATA / "synthetic_methyl_rotor.cif"
    output = tmp_path / "resolved.xyz"
    result = CliRunner().invoke(
        main, ["operate", "disorder", str(source), "-o", str(output)],
    )
    assert result.exit_code != 0
    assert "plain XYZ cannot express occupancy" in result.output
    assert not output.exists()


def test_operate_disorder_lossy_poscar_opt_in_drops_occupancy(tmp_path: Path) -> None:
    from molcrys_kit.constants.config import KEY_OCCUPANCY
    from molcrys_kit.io import read_poscar

    source = DATA / "synthetic_methyl_rotor.cif"
    output = tmp_path / "resolved.poscar"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "disorder",
            str(source),
            "-o",
            str(output),
            "--allow-lossy-occupancy",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Warning: Replica 0 still contains 3 partial-occupancy sites" in result.output
    assert output.exists()
    occupancies = read_poscar(str(output)).to_ase().arrays[KEY_OCCUPANCY]
    assert occupancies is not None
    assert all(float(value) == 1.0 for value in occupancies)


def test_operate_disorder_preserves_occupancy_in_cif_and_extxyz(tmp_path: Path) -> None:
    from molcrys_kit.constants.config import KEY_OCCUPANCY
    from molcrys_kit.io import read_extxyz, scan_cif_disorder

    source = DATA / "synthetic_methyl_rotor.cif"
    cif_output = tmp_path / "resolved.cif"
    extxyz_output = tmp_path / "resolved.extxyz"
    cif_result = CliRunner().invoke(
        main, ["operate", "disorder", str(source), "-o", str(cif_output)],
    )
    extxyz_result = CliRunner().invoke(
        main, ["operate", "disorder", str(source), "-o", str(extxyz_output)],
    )
    assert cif_result.exit_code == 0, cif_result.output
    assert extxyz_result.exit_code == 0, extxyz_result.output
    assert sorted(scan_cif_disorder(str(cif_output)).occupancies) == [0.5, 0.5, 0.5, 1.0, 1.0]
    occupancies = list(read_extxyz(str(extxyz_output)).to_ase().arrays[KEY_OCCUPANCY])
    assert sorted(occupancies) == [0.5, 0.5, 0.5, 1.0, 1.0]


def test_io_convert_refuses_lossy_poscar_by_default(tmp_path: Path) -> None:
    source = DATA / "synthetic_methyl_rotor.cif"
    output = tmp_path / "raw.poscar"
    result = CliRunner().invoke(
        main, ["io", "convert", str(source), "-o", str(output)],
    )
    assert result.exit_code != 0
    assert "cannot express occupancy" in result.output
    assert not output.exists()


def test_operate_disorder_supercell(tmp_path: Path) -> None:
    from molcrys_kit.io import read_extxyz

    output = tmp_path / "disorder_supercell.extxyz"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "disorder-supercell",
            str(ONE_HTP),
            "-o",
            str(output),
            "--scale",
            "2",
            "1",
            "1",
            "--method",
            "enumerate",
            "--replica-index",
            "0",
            "--replica-index",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    crystal = read_extxyz(str(output))
    assert crystal.metadata["supercell"]["scaling_factors"] == [2, 1, 1]
    assert [
        cell["replica_index"] for cell in crystal.metadata["replica_supercell"]["cells"]
    ] == [0, 1]


def test_operate_disorder_supercell_reports_remaining_partial_occupancies(
    tmp_path: Path,
) -> None:
    from molcrys_kit.io import scan_cif_disorder

    source = DATA / "synthetic_methyl_rotor.cif"
    output = tmp_path / "super.cif"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "disorder-supercell",
            str(source),
            "-o",
            str(output),
            "--scale",
            "1",
            "1",
            "1",
            "--method",
            "optimal",
            "--replica-index",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Warning: The assembled supercell still contains 3 partial-occupancy sites" in result.output
    assert sorted(scan_cif_disorder(str(output)).occupancies) == [0.5, 0.5, 0.5, 1.0, 1.0]


def test_operate_disorder_supercell_refuses_lossy_poscar_by_default(tmp_path: Path) -> None:
    source = DATA / "synthetic_methyl_rotor.cif"
    output = tmp_path / "super.poscar"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "disorder-supercell",
            str(source),
            "-o",
            str(output),
            "--scale",
            "1",
            "1",
            "1",
            "--replica-index",
            "0",
        ],
    )
    assert result.exit_code != 0
    assert "cannot express occupancy" in result.output
    assert "The assembled supercell still contains" in result.output
    assert not output.exists()


def test_operate_disorder_supercell_rejects_mapping_length(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "disorder-supercell",
            str(DAP4),
            "-o",
            str(tmp_path / "disorder_supercell.cif"),
            "--scale",
            "2",
            "1",
            "1",
            "--replica-index",
            "0",
        ],
    )

    assert result.exit_code != 0
    assert "exactly 2 --replica-index values" in result.output




def test_operate_nanocluster_fixed_unit_cell_count(tmp_path: Path) -> None:
    output = tmp_path / "nanocluster.extxyz"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "nanocluster",
            str(DAP4),
            "-o",
            str(output),
            "--shape",
            "sphere",
            "--radius",
            "15",
            "--topology-unit",
            "unit_cell",
            "--target-units",
            "1",
            "--vacuum",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert "units: 1" in result.output
    assert "atoms: 368" in result.output


def test_operate_nanocluster_requires_shape_dimensions(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "nanocluster",
            str(DAP4),
            "-o",
            str(tmp_path / "nanocluster.extxyz"),
            "--shape",
            "sphere",
        ],
    )
    assert result.exit_code != 0
    assert "--radius is required for --shape sphere" in result.output


def test_operate_nanocluster_bfdh_requires_max_dimension(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "nanocluster",
            str(DAP4),
            "-o",
            str(tmp_path / "bfdh.extxyz"),
            "--shape",
            "bfdh",
        ],
    )

    assert result.exit_code != 0
    assert "--max-dimension is required for --shape bfdh" in result.output


def test_operate_nanocluster_bfdh_explicit_millers(tmp_path: Path) -> None:
    input_path = tmp_path / "p1.cif"
    input_path.write_text(
        """data_p1
_cell_length_a 5
_cell_length_b 6
_cell_length_c 7
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_IT_number 1
_space_group_name_H-M_alt 'P 1'
loop_
_space_group_symop_operation_xyz
'x,y,z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
He1 He 0.5 0.5 0.5
""",
        encoding="utf-8",
    )
    output = tmp_path / "bfdh.extxyz"
    sidecar = tmp_path / "bfdh.json"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "nanocluster",
            str(input_path),
            "-o",
            str(output),
            "--shape",
            "bfdh",
            "--max-dimension",
            "10",
            "--max-index",
            "0",
            "--miller",
            "1",
            "0",
            "0",
            "--miller",
            "0",
            "1",
            "0",
            "--miller",
            "0",
            "0",
            "1",
            "--topology-unit",
            "unit_cell",
            "--json-sidecar",
            str(sidecar),
        ],
    )

    assert result.exit_code == 0, result.output
    stats = json.loads(sidecar.read_text(encoding="utf-8"))
    parameters = stats["shape_parameters"]
    assert parameters["max_dimension_A"] == 10.0
    assert parameters["miller_indices"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert parameters["symmetry"]["kind"] == "explicit_parent"
    assert parameters["symmetry"]["space_group_number"] == 1
    distances = {
        tuple(plane["miller_index"]): plane["distance_A"]
        for plane in parameters["planes"]
    }
    assert distances[(1, 0, 0)] / distances[(0, 1, 0)] == pytest.approx(6.0 / 5.0)


def test_operate_nanocluster_bfdh_can_disable_parent_extinctions(
    tmp_path: Path,
) -> None:
    common_args = [
        "operate",
        "nanocluster",
        str(DAP4),
        "--shape",
        "bfdh",
        "--max-dimension",
        "60",
        "--max-index",
        "0",
        "--miller",
        "1",
        "0",
        "0",
        "--topology-unit",
        "unit_cell",
        "--target-units",
        "1",
    ]
    filtered = CliRunner().invoke(
        main,
        [*common_args, "-o", str(tmp_path / "filtered.extxyz")],
    )

    assert filtered.exit_code != 0
    assert "BFDH enumeration produced no allowed facets" in filtered.output

    sidecar = tmp_path / "unfiltered.json"
    unfiltered = CliRunner().invoke(
        main,
        [
            *common_args,
            "-o",
            str(tmp_path / "unfiltered.extxyz"),
            "--no-extinction-filter",
            "--json-sidecar",
            str(sidecar),
        ],
    )

    assert unfiltered.exit_code == 0, unfiltered.output
    parameters = json.loads(sidecar.read_text(encoding="utf-8"))["shape_parameters"]
    assert parameters["extinction_filter"] is False
    assert parameters["miller_indices"] == [[1, 0, 0]]
    assert len(parameters["planes"]) == 6


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--max-index", "0"], "max_index must be >= 1"),
        (["--miller", "0", "0", "0"], "cannot all be zero"),
    ],
)
def test_operate_nanocluster_bfdh_rejects_invalid_facet_options(
    tmp_path: Path,
    extra_args: list[str],
    message: str,
) -> None:
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "nanocluster",
            str(DAP4),
            "-o",
            str(tmp_path / "invalid_bfdh.extxyz"),
            "--shape",
            "bfdh",
            "--max-dimension",
            "20",
            *extra_args,
        ],
    )

    assert result.exit_code != 0
    assert message in result.output


def test_operate_nanocluster_bfdh_uses_disordered_cif_parent_symmetry(
    tmp_path: Path,
) -> None:
    output = tmp_path / "ordered_bfdh.extxyz"
    sidecar = tmp_path / "ordered_bfdh.json"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "nanocluster",
            str(DAP4),
            "-o",
            str(output),
            "--shape",
            "bfdh",
            "--max-dimension",
            "80",
            "--topology-unit",
            "unit_cell",
            "--target-units",
            "1",
            "--resolve-disorder",
            "--json-sidecar",
            str(sidecar),
        ],
    )

    assert result.exit_code == 0, result.output
    stats = json.loads(sidecar.read_text(encoding="utf-8"))
    assert stats["input_disorder"]["all_atom_ordered"] is True
    assert stats["shape_parameters"]["symmetry"]["kind"] == "explicit_parent"
    assert stats["shape_parameters"]["symmetry"]["space_group_number"] is not None


def test_operate_nanocluster_resolves_disorder_and_writes_sidecar(
    tmp_path: Path,
) -> None:
    output = tmp_path / "ordered_nanocluster.extxyz"
    sidecar = tmp_path / "ordered_nanocluster.json"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "nanocluster",
            str(DAP4),
            "-o",
            str(output),
            "--shape",
            "cylinder",
            "--radius",
            "12",
            "--height",
            "20",
            "--axis-vector",
            "1",
            "1",
            "0.5",
            "--center-frac",
            "0.5",
            "0.5",
            "0.5",
            "--topology-unit",
            "unit_cell",
            "--target-units",
            "1",
            "--resolve-disorder",
            "--json-sidecar",
            str(sidecar),
        ],
    )
    assert result.exit_code == 0, result.output
    stats = json.loads(sidecar.read_text(encoding="utf-8"))
    assert stats["selected_atom_count"] == 336
    assert stats["input_disorder"]["all_atom_ordered"] is True


def test_operate_void_fixed_stoichiometry_charge_and_sidecar(tmp_path: Path) -> None:
    output = tmp_path / "void.extxyz"
    sidecar = tmp_path / "void.json"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "void",
            str(DAP4),
            "-o",
            str(output),
            "--shape",
            "sphere",
            "--radius",
            "5",
            "--center-frac",
            "0.5",
            "0.5",
            "0.5",
            "--target-units",
            "1",
            "--species-charge",
            "C6H14N2_1",
            "2",
            "--species-charge",
            "ClO4_1",
            "-1",
            "--species-charge",
            "H4N_1",
            "1",
            "--resolve-disorder",
            "--json-sidecar",
            str(sidecar),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    stats = json.loads(sidecar.read_text(encoding="utf-8"))
    assert stats["removed_species_counts"] == {
        "C6H14N2_1": 1,
        "ClO4_1": 3,
        "H4N_1": 1,
    }
    assert stats["removed_atom_count"] == 42
    assert stats["remaining_atom_count"] == 294
    assert stats["charge_verified"] is True
    assert stats["removed_net_charge_e"] == 0.0
    assert stats["input_disorder"]["all_atom_ordered"] is True


def test_operate_void_cover_nonperiodic_and_species_validation(tmp_path: Path) -> None:
    import numpy as np
    from ase import Atoms

    from molcrys_kit.io import write_extxyz
    from molcrys_kit.structures import MolecularCrystal

    cell = 10.0 * np.eye(3)
    entries = [
        ("H", (5.0, 5.0, 5.0)),
        ("H", (5.9, 5.0, 5.0)),
        ("H", (8.0, 5.0, 5.0)),
        ("He", (5.2, 5.0, 5.0)),
        ("He", (6.2, 5.0, 5.0)),
        ("He", (8.5, 5.0, 5.0)),
    ]
    crystal = MolecularCrystal(
        cell,
        [
            Atoms(symbol, positions=[position], cell=cell, pbc=False)
            for symbol, position in entries
        ],
        pbc=(False, False, False),
    )
    input_path = tmp_path / "cover_input.extxyz"
    output = tmp_path / "cover_void.extxyz"
    sidecar = tmp_path / "cover_void.json"
    write_extxyz(crystal, str(input_path))

    result = CliRunner().invoke(
        main,
        [
            "operate",
            "void",
            str(input_path),
            "-o",
            str(output),
            "--shape",
            "sphere",
            "--radius",
            "1",
            "--center",
            "5",
            "5",
            "5",
            "--boundary-policy",
            "cover",
            "--no-periodic-images",
            "--species",
            "H_1",
            "1",
            "--species",
            "He_1",
            "1",
            "--json-sidecar",
            str(sidecar),
        ],
    )
    assert result.exit_code == 0, result.output
    stats = json.loads(sidecar.read_text(encoding="utf-8"))
    assert stats["boundary_policy"] == "cover"
    assert stats["periodic_images"] is False
    assert stats["removed_species_counts"] == {"H_1": 2, "He_1": 2}

    invalid = CliRunner().invoke(
        main,
        [
            "operate",
            "void",
            str(input_path),
            "-o",
            str(output),
            "--shape",
            "sphere",
            "--radius",
            "1",
            "--species",
            "H_1",
            "not-an-integer",
        ],
    )
    assert invalid.exit_code != 0
    assert "--species COUNT must be an integer" in invalid.output


def test_stats_sidecar_reports_filesystem_errors(tmp_path: Path) -> None:
    import click
    import pytest

    from molcrys_kit.cli.operate_cmd import _write_stats_sidecar

    blocking_file = tmp_path / "not-a-directory"
    blocking_file.write_text("occupied", encoding="utf-8")
    with pytest.raises(click.ClickException, match="Could not write JSON sidecar"):
        _write_stats_sidecar(blocking_file / "stats.json", {"count": 1})


def test_operate_void_through_cylinder_requires_hkl(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "void",
            str(DAP4),
            "-o",
            str(tmp_path / "void.extxyz"),
            "--shape",
            "through-cylinder",
            "--radius",
            "3",
        ],
    )
    assert result.exit_code != 0
    assert "--direction-hkl H K L" in result.output


def test_slab_requires_layers_or_thickness(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["operate", "slab", str(DAP4), "-o", str(tmp_path / "slab.cif"), "--miller", "1", "1", "0"],
    )
    assert result.exit_code != 0
    assert "Specify --layers N or --min-thickness T" in result.output


def test_slab_rejects_all_zero_miller(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["operate", "slab", str(DAP4), "-o", str(tmp_path / "slab.cif"), "--miller", "0", "0", "0", "--layers", "1"],
    )
    assert result.exit_code != 0
    assert "Miller indices cannot all be zero." in result.output


def test_slab_rejects_invalid_terminations(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["operate", "slab", str(DAP4), "-o", str(tmp_path / "slab.cif"), "--miller", "1", "1", "0", "--layers", "1", "--terminations", "garbage"],
    )
    assert result.exit_code != 0
    assert "--terminations must be one of" in result.output


def test_vacancy_rejects_bad_species_count(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["operate", "vacancy", str(DAP4), "-o", str(tmp_path / "vacancy.cif"), "--species", "foo", "bar"],
    )
    assert result.exit_code != 0
    assert "--species COUNT must be an integer" in result.output


def test_vacancy_rejects_negative_seed_index(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["operate", "vacancy", str(DAP4), "-o", str(tmp_path / "vacancy.cif"), "--seed-index", "-1"],
    )
    assert result.exit_code != 0
    assert "--seed-index must be non-negative." in result.output


def test_interpolate_rejects_zero_images(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["operate", "interpolate", str(DAP4), str(DAP4), "-o", str(tmp_path / "traj.extxyz"), "--n-images", "0"],
    )
    assert result.exit_code != 0
    assert "--n-images must be >= 1." in result.output


@pytest.mark.parametrize(
    "generation_count, export_count, extra_args, indices",
    [
        (1000, 10, [], list(range(0, 1000, 111))),
        (4, 3, ["--exclude-endpoints"], [0, 2, 3]),
    ],
)
def test_interpolate_samples_original_frames(
    tmp_path: Path, generation_count, export_count, extra_args, indices,
) -> None:
    start, end = tmp_path / "start.cif", tmp_path / "end.cif"
    atoms = Atoms("CO", positions=[(1, 1, 1), (2.2, 1, 1)], cell=[12, 12, 12], pbc=True)
    write(start, atoms)
    atoms.translate([4, 0, 0])
    write(end, atoms)
    full, sampled = tmp_path / "full.extxyz", tmp_path / "sampled.extxyz"
    command = ["operate", "interpolate", str(start), str(end), "--n-images", str(generation_count), *extra_args]
    runner = CliRunner()
    unsampled = runner.invoke(main, [*command, "-o", str(full)])
    assert unsampled.exit_code == 0, unsampled.output
    sampling_args = ["--sampling", "uniform-index"] if extra_args else []
    result = runner.invoke(main, [*command, "-o", str(sampled), "--n-output-images", str(export_count), *sampling_args])
    assert result.exit_code == 0, result.output

    original = read(full, index=":")
    exports = read(sampled, index=":")
    assert len(original) == generation_count
    assert all("path_sampling" not in frame.info for frame in original)
    assert len(exports) == export_count
    for ordinal, (index, frame) in enumerate(zip(indices, exports, strict=True)):
        assert (frame.positions == original[index].positions).all()
        assert (frame.cell.array == original[index].cell.array).all()
        provenance = frame.info["path_sampling"]
        assert provenance["source_index"] == index
        assert provenance["export_index"] == ordinal
        assert provenance["requested_frame_count"] == generation_count
        assert provenance["export_frame_count"] == export_count
        assert provenance["strategy"] == "uniform-index"
    bounds = (0.2, 0.8) if extra_args else (0., 1.)
    assert tuple(exports[i].info["path_sampling"]["progress"] for i in (0, -1)) == pytest.approx(bounds)


@pytest.mark.parametrize(
    "args, message",
    [
        (["--sampling", "uniform-index"], "--sampling requires --n-output-images"),
        (["--n-output-images", "1"], "Invalid value for '--n-output-images'"),
        (["--n-output-images", "12"], "--n-output-images cannot exceed --n-images"),
        (["--n-output-images", "3", "--sampling", "uniform-progress"], "uniform-progress"),
        (["--n-output-images", "3", "--sampling", "arc-length"], "arc-length"),
    ],
)
def test_interpolate_rejects_invalid_sampling(tmp_path: Path, args, message) -> None:
    output = tmp_path / "sampled.extxyz"
    result = CliRunner().invoke(
        main, ["operate", "interpolate", str(DAP4), str(DAP4), "-o", str(output), *args]
    )
    assert result.exit_code == 2
    assert message in result.output
    assert not output.exists()


def test_analyze_bfdh() -> None:
    result = CliRunner().invoke(main, ["analyze", "bfdh", str(DAP4), "--top-n", "1"])
    assert result.exit_code == 0
    assert "miller" in result.output
    assert "d_hkl" in result.output


def test_analyze_bfdh_json() -> None:
    result = CliRunner().invoke(main, ["analyze", "bfdh", str(DAP4), "--top-n", "1", "--json"])
    assert result.exit_code == 0
    assert '"miller_index"' in result.output


def test_bfdh_rejects_max_index_zero() -> None:
    result = CliRunner().invoke(main, ["analyze", "bfdh", str(DAP4), "--max-index", "0"])
    assert result.exit_code != 0
    assert "--max-index must be >= 1." in result.output


def test_polyhedra_rejects_non_positive_cutoff() -> None:
    result = CliRunner().invoke(
        main,
        ["analyze", "polyhedra", str(DAP4), "--central", "Zn", "--ligand", "N", "--cutoff", "0"],
    )
    assert result.exit_code != 0
    assert "--cutoff must be positive." in result.output


def test_cluster_seed_options_are_mutually_exclusive(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "cluster",
            str(DAP4),
            "-o",
            str(tmp_path / "cluster"),
            "--seed-index",
            "0",
            "--seed-element",
            "Zn",
        ],
    )
    assert result.exit_code != 0
    assert "Specify --seed-element OR --seed-index" in result.output


def test_cluster_requires_seed(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["operate", "cluster", str(DAP4), "-o", str(tmp_path / "cluster")],
    )
    assert result.exit_code != 0
    assert "Specify a seed" in result.output


def test_carve_cluster_legacy_arg_translation_space_form() -> None:
    _translate_legacy_args = _load_carve_cluster_module()._translate_legacy_args
    assert _translate_legacy_args(["--cif", "bulk.cif", "--out", "cluster", "--seed-index", "1"]) == [
        "bulk.cif",
        "--output",
        "cluster",
        "--seed-index",
        "1",
    ]


def test_carve_cluster_legacy_arg_translation_equals_form() -> None:
    _translate_legacy_args = _load_carve_cluster_module()._translate_legacy_args
    assert _translate_legacy_args(["--cif=bulk.cif", "--out=cluster", "--seed-index", "1"]) == [
        "bulk.cif",
        "--output=cluster",
        "--seed-index",
        "1",
    ]


def test_module_entrypoint_imports() -> None:
    assert module_main is main


# ---------------------------------------------------------------------------
# operate reorient
# ---------------------------------------------------------------------------

def test_reorient_basic(tmp_path: Path) -> None:
    """Smoke test: mck operate reorient should produce an output file."""
    out = tmp_path / "reoriented.cif"
    result = CliRunner().invoke(
        main,
        ["operate", "reorient", str(ACETAMINOPHEN), "-o", str(out), "--direction", "1", "1", "0"],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "d-spacing" in result.output
    assert "supercell factor" in result.output


def test_reorient_target_axis_x(tmp_path: Path) -> None:
    """Reorient with --target-axis x."""
    out = tmp_path / "reoriented.cif"
    result = CliRunner().invoke(
        main,
        ["operate", "reorient", str(ACETAMINOPHEN), "-o", str(out), "--direction", "1", "0", "0", "--target-axis", "x"],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_reorient_rejects_zero_direction(tmp_path: Path) -> None:
    """(0,0,0) direction should fail."""
    out = tmp_path / "reoriented.cif"
    result = CliRunner().invoke(
        main,
        ["operate", "reorient", str(ACETAMINOPHEN), "-o", str(out), "--direction", "0", "0", "0"],
    )
    assert result.exit_code != 0
    assert "cannot be (0, 0, 0)" in result.output


# =====================================================================
# operate add-h
# =====================================================================


def test_add_h_basic(tmp_path: Path) -> None:
    """Smoke test: mck operate add-h produces output."""
    out = tmp_path / "hydrogenated.cif"
    result = CliRunner().invoke(
        main,
        ["operate", "add-h", str(PETN), "-o", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "Wrote" in result.output


def test_add_h_bond_scale(tmp_path: Path) -> None:
    """add-h with --bond-scale should succeed and produce output."""
    out = tmp_path / "hydrogenated.cif"
    result = CliRunner().invoke(
        main,
        ["operate", "add-h", str(PETN), "-o", str(out), "--bond-scale", "0.95"],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_add_h_rule(tmp_path: Path) -> None:
    """add-h with --rule should pass the rule through to add_hydrogens."""
    out = tmp_path / "hydrogenated.cif"
    result = CliRunner().invoke(
        main,
        [
            "operate", "add-h", str(PETN), "-o", str(out),
            "--rule", "N:target_coordination=3,geometry=trigonal_planar",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_add_h_rule_multiple(tmp_path: Path) -> None:
    """Multiple --rule options should all be parsed."""
    out = tmp_path / "hydrogenated.cif"
    result = CliRunner().invoke(
        main,
        [
            "operate", "add-h", str(PETN), "-o", str(out),
            "--rule", "N:target_coordination=3",
            "--rule", "O:neighbors=C+S,target_coordination=1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_add_h_rule_parse_error() -> None:
    """Malformed --rule should produce an error."""
    from molcrys_kit.cli.operate_cmd import _parse_rule
    import pytest

    # Missing element symbol
    with pytest.raises(Exception):
        _parse_rule(":target_coordination=3")

    # Invalid key
    with pytest.raises(Exception):
        _parse_rule("N:bogus_key=3")

    # Non-integer target_coordination
    with pytest.raises(Exception):
        _parse_rule("N:target_coordination=abc")


def test_parse_rule_valid() -> None:
    """_parse_rule should correctly parse valid rule strings."""
    from molcrys_kit.cli.operate_cmd import _parse_rule

    # Simple case
    r = _parse_rule("N:target_coordination=3")
    assert r == {"symbol": "N", "target_coordination": 3}

    # With geometry
    r = _parse_rule("N:target_coordination=3,geometry=trigonal_planar")
    assert r == {"symbol": "N", "target_coordination": 3, "geometry": "trigonal_planar"}

    # With neighbors
    r = _parse_rule("O:neighbors=C+Cl,target_coordination=1")
    assert r == {"symbol": "O", "neighbors": ["C", "Cl"], "target_coordination": 1}

    # Symbol only (no overrides)
    r = _parse_rule("N")
    assert r == {"symbol": "N"}


def test_operate_disorder_strict_formula_rejects_missing_reference(tmp_path):
    from click.testing import CliRunner

    fixture = Path("tests/data/cif/synthetic_water_orientation.cif")
    bad = tmp_path / "missing_formula.cif"
    bad.write_text(fixture.read_text().replace("_chemical_formula_moiety 'H2 O'", ""))
    output = tmp_path / "out.cif"
    result = CliRunner().invoke(main, ["operate", "disorder", str(bad), "-o", str(output), "--strict-formula"])
    assert result.exit_code != 0
    assert "requires a parseable formula moiety" in result.output
    assert not output.exists()


def test_operate_disorder_independent_assemblies_option(tmp_path):
    fixture = Path("tests/data/cif/synthetic_two_assemblies.cif")
    source = tmp_path / "input.cif"
    source.write_text(fixture.read_text().replace("0.6 B 1", "0.6 B 3").replace("0.4 B 2", "0.4 B 4"))
    output = tmp_path / "ordered.cif"
    result = CliRunner().invoke(main, [
        "operate", "disorder", str(source), "-o", str(output),
        "--independent-assemblies", "--strict-formula",
    ])
    assert result.exit_code == 0, result.output
    assert output.exists()


WATER = Path("tests/data/cif/synthetic_water_orientation.cif")


def _missing_formula_cif(tmp_path: Path) -> Path:
    path = tmp_path / "missing_formula.cif"
    path.write_text(WATER.read_text().replace("_chemical_formula_moiety 'H2 O'", ""))
    return path


def _resolver_spy(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Record kwargs that reach the disorder resolver, then call the real one."""
    import molcrys_kit.analysis.disorder as disorder_api
    import molcrys_kit.analysis.disorder.process as process

    calls: list[dict] = []
    real = process.generate_ordered_replicas_from_disordered_sites

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(process, "generate_ordered_replicas_from_disordered_sites", spy)
    monkeypatch.setattr(
        disorder_api,
        "generate_ordered_replicas_from_disordered_sites",
        spy,
    )
    return calls


def test_read_and_load_forward_disorder_flags(tmp_path, monkeypatch) -> None:
    """resolve_disorder loads must pass opt-in flags through, and default them off."""
    import click

    from molcrys_kit.cli._common import load_crystal
    from molcrys_kit.io import read_mol_crystal

    calls = _resolver_spy(monkeypatch)
    read_mol_crystal(str(WATER), resolve_disorder=True)
    assert calls[-1]["strict_formula"] is False
    assert calls[-1]["independent_assemblies"] is False

    read_mol_crystal(
        str(WATER),
        resolve_disorder=True,
        strict_formula=True,
        independent_assemblies=True,
    )
    assert calls[-1]["strict_formula"] is True
    assert calls[-1]["independent_assemblies"] is True

    load_crystal(
        WATER,
        resolve_disorder=True,
        strict_formula=True,
        independent_assemblies=True,
    )
    assert calls[-1]["strict_formula"] is True
    assert calls[-1]["independent_assemblies"] is True

    with pytest.raises(click.UsageError, match="resolve_disorder is true"):
        load_crystal(WATER, strict_formula=True)

    bad = _missing_formula_cif(tmp_path)
    legacy = read_mol_crystal(str(bad), resolve_disorder=True)
    assert legacy.molecules
    with pytest.raises(ValueError, match="requires a parseable formula moiety"):
        read_mol_crystal(str(bad), resolve_disorder=True, strict_formula=True)
    with pytest.raises(click.ClickException, match="requires a parseable formula moiety"):
        load_crystal(bad, resolve_disorder=True, strict_formula=True)
    assert load_crystal(bad, resolve_disorder=True).molecules


def test_operate_disorder_supercell_forwards_semantics_flags(tmp_path, monkeypatch) -> None:
    calls = _resolver_spy(monkeypatch)
    source = _missing_formula_cif(tmp_path)
    output = tmp_path / "supercell.cif"
    base = [
        "operate",
        "disorder-supercell",
        str(source),
        "-o",
        str(output),
        "--scale",
        "1",
        "1",
        "1",
        "--replica-index",
        "0",
    ]
    legacy = CliRunner().invoke(main, base)
    assert legacy.exit_code == 0, legacy.output
    assert output.exists()
    assert calls[-1]["strict_formula"] is False
    assert calls[-1]["independent_assemblies"] is False

    output.unlink()
    strict = CliRunner().invoke(main, [*base, "--strict-formula", "--independent-assemblies"])
    assert strict.exit_code != 0
    assert "requires a parseable formula moiety" in strict.output
    assert not output.exists()
    assert calls[-1]["strict_formula"] is True
    assert calls[-1]["independent_assemblies"] is True

    ordered = tmp_path / "ordered_super.cif"
    renumbered = tmp_path / "renumbered.cif"
    fixture = Path("tests/data/cif/synthetic_two_assemblies.cif")
    renumbered.write_text(
        fixture.read_text().replace("0.6 B 1", "0.6 B 3").replace("0.4 B 2", "0.4 B 4")
    )
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "disorder-supercell",
            str(renumbered),
            "-o",
            str(ordered),
            "--scale",
            "1",
            "1",
            "1",
            "--replica-index",
            "0",
            "--independent-assemblies",
            "--strict-formula",
        ],
    )
    assert result.exit_code == 0, result.output
    assert ordered.exists()
    assert calls[-1]["independent_assemblies"] is True
    assert calls[-1]["strict_formula"] is True


@pytest.mark.parametrize(
    ("command", "tail"),
    [
        ("io info", []),
        ("analyze sanity-check", []),
        ("io molecules", []),
        ("io convert", ["-o", "{output}"]),
        ("io extract-molecule", ["-o", "{output}"]),
        ("operate supercell", ["-o", "{output}", "--scale", "1", "1", "1"]),
        (
            "operate nanocluster",
            ["-o", "{output}", "--shape", "sphere", "--radius", "20"],
        ),
        (
            "operate void",
            ["-o", "{output}", "--shape", "sphere", "--radius", "20"],
        ),
    ],
)
def test_resolve_disorder_cli_forwards_flags(tmp_path, monkeypatch, command, tail) -> None:
    calls = _resolver_spy(monkeypatch)
    output = tmp_path / "out.cif"
    argv = command.split()
    argv.append(str(WATER))
    argv.extend(part.replace("{output}", str(output)) for part in tail)
    argv.extend(["--resolve-disorder", "--strict-formula", "--independent-assemblies"])
    result = CliRunner().invoke(main, argv)
    assert calls[-1]["strict_formula"] is True
    assert calls[-1]["independent_assemblies"] is True
    if command == "operate void":
        # One-molecule water: a sphere that contains the cell cannot leave a host.
        # The flags still have to reach the resolver before that refusal.
        assert result.exit_code != 0
        assert "remove every molecule" in result.output
        return
    assert result.exit_code == 0, result.output


def test_semantics_flags_require_resolve_disorder(tmp_path) -> None:
    output = tmp_path / "super.cif"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "supercell",
            str(WATER),
            "-o",
            str(output),
            "--scale",
            "1",
            "1",
            "1",
            "--strict-formula",
        ],
    )
    assert result.exit_code != 0
    assert "resolve_disorder is true" in result.output
    assert not output.exists()


def test_convert_help_documents_mercury_structure_selection():
    """The shared converter exposes deterministic multi-structure selection."""
    from click.testing import CliRunner
    from molcrys_kit.cli import main

    result = CliRunner().invoke(main, ["io", "convert", "--help"])
    assert result.exit_code == 0
    assert "--structure-index" in result.output
    assert "MRYX" in result.output


def test_operate_pack_json_spec_keeps_counts_and_stable_atom_ids(tmp_path: Path) -> None:
    from ase.io import read
    from molcrys_kit.constants.config import KEY_ATOM_ID

    spec = REPO_ROOT / "examples" / "packing" / "skew_slab.json"
    output = tmp_path / "packed.extxyz"
    result = CliRunner().invoke(main, ["operate", "pack", str(spec), "-o", str(output), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "accepted"
    atoms = read(output)
    assert len(atoms) == 20
    assert tuple(atoms.pbc) == (True, True, False)
    assert list(atoms.arrays[KEY_ATOM_ID]) == [
        atom_id for row in payload["instances"] for atom_id in row["atom_ids"]
    ]


def test_operate_pack_refuses_unknown_json_fields_without_writing(tmp_path: Path) -> None:
    spec = tmp_path / "invalid.json"
    spec.write_text(json.dumps({"cell": [], "pbc": [], "components": [], "unknown": 1}))
    output = tmp_path / "packed.extxyz"
    result = CliRunner().invoke(main, ["operate", "pack", str(spec), "-o", str(output)])
    assert result.exit_code != 0
    assert "unexpected fields" in result.output
    assert not output.exists()


def test_disorder_reports_full_atom_overlap_on_stderr(tmp_path):
    source = (DATA / "synthetic_face_crossing_water.cif").read_text()
    path = tmp_path / "close.cif"
    path.write_text(source.replace("0.0657000000", "0.0100000000"))
    report = tmp_path / "report.json"
    result = CliRunner().invoke(main, [
        "operate", "disorder", str(path), "-o", str(tmp_path / "out.cif"),
        "--report", str(report),
    ])
    assert result.exit_code == 0, result.output
    assert "unresolved atom overlap" in result.stderr
    assert "overlap" not in result.stdout
    row, = json.loads(report.read_text())
    assert sorted(row["kept_indices"]) == [0, 1, 2]
    assert row["geometry_findings"][0]["image"] == [1, 0, 0]


def test_inventory_does_not_export_or_infer_chemistry(monkeypatch):
    from molcrys_kit import chemistry
    from molcrys_kit.structures.crystal import MolecularCrystal

    def unused(*args, **kwargs):
        pytest.fail("inventory does not need chemistry or a full ASE export")

    monkeypatch.setattr(chemistry, "infer_chemistry", unused)
    monkeypatch.setattr(MolecularCrystal, "to_ase", unused)
    for command in (["info"], ["molecules", "--json"]):
        result = CliRunner().invoke(main, ["io", *command, str(DATA / "synthetic_ice_part.cif")])
        assert result.exit_code == 0, result.output
        if command[0] == "molecules":
            assert sum(r["atom_count"] for r in json.loads(result.stdout)) == 40
        else:
            assert "Atoms with occupancy < 1.0: 32" in result.stdout
