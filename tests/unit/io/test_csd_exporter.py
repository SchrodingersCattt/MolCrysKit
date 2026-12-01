"""Regression tests for the CCDC export boundary without a CCDC install."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

SCRIPT = Path("skills/query-csd-structures/scripts/demo_csd_disorder_workflow.py")
SPEC = importlib.util.spec_from_file_location("csd_exporter", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class _Coords:
    def __init__(self, x: float, y: float, z: float):
        self.x, self.y, self.z = x, y, z


class _BrokenCoords:
    @property
    def x(self):
        raise RuntimeError("null TSite component")


class _Atom:
    def __init__(self, label: str, symbol: str, coords: _Coords | None, occupancy: float = 1.0):
        self.label = label
        self.atomic_symbol = symbol
        self.fractional_coordinates = coords
        self.occupancy = occupancy
        self.displacement_parameters = None


class _Bond:
    def __init__(self, a1: _Atom, a2: _Atom, broken: bool = False):
        self.atoms = (a1, a2)
        self._broken = broken
        self.bond_type = "Single"

    @property
    def length(self):
        if self._broken:
            raise RuntimeError("null TSite")
        return 1.4


class _AnisotropicDisplacement:
    isotropic_equivalent = 0.25
    type = "Anisotropic"
    values = (
        (0.10, 0.01, 0.02),
        (0.01, 0.20, 0.03),
        (0.02, 0.03, 0.30),
    )
    uncertainties = (
        (0.01, 0.01, 0.01),
        (0.01, 0.01, 0.01),
        (0.01, 0.01, 0.01),
    )


class _Group:
    def __init__(self, group_id: int, atoms: list[_Atom]):
        self.id = group_id
        self.atoms = atoms


class _Assembly:
    def __init__(self, assembly_id: int, groups: list[_Group]):
        self.id = assembly_id
        self.groups = groups


class _Disorder:
    def __init__(self, assemblies: list[_Assembly]):
        self.assemblies = assemblies


class _Molecule:
    def __init__(self, atoms: list[_Atom], bonds: list[_Bond]):
        self.atoms = atoms
        self.bonds = bonds


class _Crystal:
    # BENZEN02-like path: no disordered molecule, but a regular molecule exists.
    disordered_molecule = None
    cell_lengths = (7.46, 9.66, 7.03)
    cell_angles = (90.0, 90.0, 90.0)
    cell_volume = 506.61
    z_value = 4
    spacegroup_symbol = "Pbca"
    spacegroup_number_and_setting = (61, 1)
    symmetry_operators = ("x,y,z", "-x,-y,-z")

    def __init__(self, molecule: _Molecule, disorder: _Disorder | None = None):
        self.molecule = molecule
        self.disorder = disorder


class _Entry:
    chemical_name = "private name"
    formula = "C2 H1"
    r_factor = 2.0


class _Reader:
    def __init__(self, crystal: _Crystal):
        self.crystal_value = crystal

    def entry(self, _refcode: str):
        return _Entry()

    def crystal(self, _refcode: str):
        return self.crystal_value


class _MemoryPath:
    """Path-like sink so this test does not depend on pytest temp ACLs."""

    def __init__(self):
        self.text = ""
        self.parent = self
        self.name = "memory.cif"

    def mkdir(self, **_kwargs):
        return None

    def write_text(self, text: str, **_kwargs):
        self.text = text
        return len(text)

    def __str__(self):
        return self.name


def test_exporter_falls_back_from_null_disordered_molecule_and_skips_null_bonds():
    c = _Atom("C1", "C", _Coords(0.1, 0.2, 0.3))
    h = _Atom("H1", "H", None, occupancy=1.0)
    molecule = _Molecule([c, h], [_Bond(c, h, broken=True)])
    output = _MemoryPath()
    result = MODULE.export_full_cif_from_csd(_Reader(_Crystal(molecule)), "BENZEN02", output)
    assert result["status"] == "ok"
    assert result["n_source_atoms"] == 2
    assert result["n_written_atoms"] == 1
    assert "_space_group_IT_number 61" in output.text
    assert "_audit_creation_method" in output.text
    assert "_chemical_name_common 'private name'" in output.text
    assert "_chemical_formula_sum 'C2 H1'" in output.text
    assert "_refine_ls_R_factor_all 2.00" in output.text
    assert "H1       H" not in output.text
    assert any("omitted because fractional coordinates are unavailable" in warning for warning in result["warnings"])
    assert any("Bond export skipped" in warning for warning in result["warnings"])


def test_exporter_treats_component_level_null_coordinates_as_missing():
    """A null TSite can fail while reading x/y/z, not only at property access."""
    c = _Atom("C1", "C", _Coords(0.1, 0.2, 0.3))
    h = _Atom("H1", "H", _BrokenCoords())
    output = _MemoryPath()

    result = MODULE.export_full_cif_from_csd(
        _Reader(_Crystal(_Molecule([c, h], [_Bond(c, h)]))),
        "NULLCOMP",
        output,
    )

    assert result["n_written_atoms"] == 1
    assert "  H1 H " not in output.text
    assert any("fractional coordinates are unavailable" in warning for warning in result["warnings"])


def test_exporter_drops_bonds_and_aniso_rows_for_omitted_atoms():
    """A valid CCDC bond/ADP object must not resurrect a null-coordinate atom."""
    c = _Atom("C1", "C", _Coords(0.1, 0.2, 0.3))
    h = _Atom("H1", "H", None)
    c.displacement_parameters = _AnisotropicDisplacement()
    h.displacement_parameters = _AnisotropicDisplacement()
    output = _MemoryPath()

    result = MODULE.export_full_cif_from_csd(
        _Reader(_Crystal(_Molecule([c, h], [_Bond(c, h)]))),
        "NULLADP",
        output,
    )

    assert result["n_written_atoms"] == 1
    assert " H1 H " not in output.text
    assert "_atom_site_aniso_label" in output.text
    assert " H1 " not in output.text.split("_atom_site_aniso_label", 1)[1]
    assert "_geom_bond_atom_site_label_1" not in output.text
    assert any("omitted atom endpoint" in warning for warning in result["warnings"])


def test_exporter_preserves_disorder_when_ccdc_groups_start_at_zero():
    a = _Atom("A1", "C", _Coords(0.1, 0.2, 0.3), occupancy=0.5)
    b = _Atom("B1", "N", _Coords(0.2, 0.2, 0.3), occupancy=0.5)
    disorder = _Disorder([_Assembly(0, [_Group(0, [a]), _Group(1, [b])])])
    crystal = _Crystal(_Molecule([a, b], [_Bond(a, b)]), disorder)
    output = _MemoryPath()
    result = MODULE.export_full_cif_from_csd(_Reader(crystal), "IQUHUY", output)
    assert result["n_partial_occupancy"] == 2
    assert "_atom_site_disorder_assembly" in output.text
    assert "_atom_site_disorder_group" in output.text
    assert result["n_disorder_sites"] == 2
    # Raw CCDC group 0 is reserved for ordered atoms in MolCrysKit.
    assert " 0.5000 ? ? 0 1" in output.text
    assert " 0.5000 ? ? 0 0" not in output.text


def test_root_exporter_filters_null_coordinate_adps_and_bonds(monkeypatch):
    """The root CSD demo must not emit rows for omitted null-coordinate atoms."""
    root_script = Path("scripts/demo_csd_disorder_workflow.py")
    spec = importlib.util.spec_from_file_location("root_csd_exporter", root_script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    c = _Atom("C1", "C", _Coords(0.1, 0.2, 0.3))
    h = _Atom("H1", "H", None)
    c.displacement_parameters = _AnisotropicDisplacement()
    h.displacement_parameters = _AnisotropicDisplacement()
    crystal = _Crystal(_Molecule([c, h], [_Bond(c, h)]))

    class _EntryReader:
        def __init__(self, _database):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def entry(self, _refcode):
            return _Entry()

        def crystal(self, _refcode):
            return crystal

    ccdc_io = types.ModuleType("ccdc.io")
    ccdc_io.EntryReader = _EntryReader
    ccdc = types.ModuleType("ccdc")
    ccdc.io = ccdc_io
    monkeypatch.setitem(sys.modules, "ccdc", ccdc)
    monkeypatch.setitem(sys.modules, "ccdc.io", ccdc_io)

    output = _MemoryPath()
    result = module.export_full_cif_from_csd("NULLADP", output)

    assert result["n_atoms"] == 2
    assert result["n_aniso"] == 1
    assert result["n_bonds"] == 0
    assert result["output"] == output.name

    class _AbsolutePath(_MemoryPath):
        def __str__(self) -> str:
            return "example/output/NULLADP.cif"

    absolute = _AbsolutePath()
    absolute_result = module.export_full_cif_from_csd("NULLADP", absolute)
    assert absolute_result["output"] == absolute.name
    assert "/" not in absolute_result["output"]
    assert "example/output" not in json.dumps(absolute_result)
    assert " H1 H " not in output.text
    aniso_section = output.text.split("_atom_site_aniso_label", 1)[1]
    assert "H1" not in aniso_section.split("#END", 1)[0]
    assert "_geom_bond_atom_site_label_1" not in output.text


def _load_root_exporter():
    spec = importlib.util.spec_from_file_location("root_csd_integrity_test", Path("scripts/demo_csd_disorder_workflow.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_both_exporters_keep_group_objects_distinct_when_ids_missing_or_duplicate():
    # Synthetic labels only: no CSD data are used in this regression.
    atom_a = _Atom("C1", "C", _Coords(.1, .1, .1), .6)
    atom_b = _Atom("C2", "C", _Coords(.11, .1, .1), .4)
    group_a = _Group(None, [atom_a])
    group_b = _Group(None, [atom_b])
    crystal = _Crystal(_Molecule([atom_a, atom_b], []), _Disorder([_Assembly(4, [group_a, group_b])]))
    for module in (MODULE, _load_root_exporter()):
        mapping, warnings = module._disorder_lookup(crystal)
        assert not warnings
        assert mapping["C1"][0] > 0 and mapping["C2"][0] > 0
        assert mapping["C1"] != mapping["C2"]
        assert mapping["C1?"] == mapping["C1"]


def test_both_exporters_never_overwrite_exact_label_with_question_alias():
    a = _Atom("C1", "C", _Coords(.1, .1, .1), .5)
    b = _Atom("C1?", "C", _Coords(.11, .1, .1), .5)
    crystal = _Crystal(_Molecule([a, b], []), _Disorder([_Assembly(0, [_Group(0, [a]), _Group(1, [b])])]))
    for module in (MODULE, _load_root_exporter()):
        mapping, _ = module._disorder_lookup(crystal)
        assert mapping["C1"] != mapping["C1?"]


def test_both_exporters_reject_exact_label_in_multiple_groups():
    import pytest
    a = _Atom("C1", "C", _Coords(.1, .1, .1), .5)
    crystal = _Crystal(_Molecule([a], []), _Disorder([_Assembly(0, [_Group(0, [a]), _Group(1, [a])])]))
    for module in (MODULE, _load_root_exporter()):
        with pytest.raises(ValueError, match="multiple groups"):
            module._disorder_lookup(crystal)


def test_skill_exporter_reports_unassigned_partial_occupancy():
    a = _Atom("C1", "C", _Coords(.1, .1, .1), .5)
    out = _MemoryPath()
    result = MODULE.export_full_cif_from_csd(_Reader(_Crystal(_Molecule([a], []))), "SYNTH", out)
    assert result["status"] == "ok"
    assert any("no explicit disorder group" in w for w in result["warnings"])


def test_root_demo_summary_json_uses_basenames(tmp_path: Path) -> None:
    """workflow_summary.json must stay portable if the output directory moves."""
    module = _load_root_exporter()
    cif = Path("tests/data/cif/synthetic_water_orientation.cif").resolve()
    code = module.main(["--cifs", str(cif), "--output-dir", str(tmp_path), "--mode", "major"])
    assert code == 0
    summary_path = tmp_path / "workflow_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload[0]["source"] == cif.name
    assert payload[0]["states"]
    for state in payload[0]["states"]:
        assert state["output"] == Path(state["output"]).name
        assert "/" not in state["output"]
    text = summary_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in text
    assert str(cif.parent) not in text


def test_group_numbering_is_local_to_each_assembly():
    a = _Atom("C1", "C", _Coords(.1, .1, .1), .5)
    b = _Atom("C2", "C", _Coords(.11, .1, .1), .5)
    c = _Atom("C3", "C", _Coords(.5, .5, .5), .5)
    d = _Atom("C4", "C", _Coords(.51, .5, .5), .5)
    crystal = _Crystal(_Molecule([a, b, c, d], []), _Disorder([
        _Assembly(0, [_Group(0, [a]), _Group(1, [b])]),
        _Assembly(1, [_Group(0, [c]), _Group(1, [d])]),
    ]))
    for module in (MODULE, _load_root_exporter()):
        mapping, _ = module._disorder_lookup(crystal)
        assert mapping["C1"] == (1, "0") and mapping["C2"] == (2, "0")
        assert mapping["C3"] == (1, "1") and mapping["C4"] == (2, "1")


def test_csd_database_version_uses_current_flag_and_never_invents():
    import types

    ccdc_io = types.ModuleType("ccdc.io")

    def _csd_version(return_current_version=False):
        return "6.01" if return_current_version else "5.45"

    ccdc_io.csd_version = _csd_version
    ccdc = types.ModuleType("ccdc")
    ccdc.io = ccdc_io
    import sys

    sys.modules["ccdc"] = ccdc
    sys.modules["ccdc.io"] = ccdc_io
    try:
        assert MODULE._csd_database_version() == "6.01"
    finally:
        sys.modules.pop("ccdc", None)
        sys.modules.pop("ccdc.io", None)


def test_csd_database_version_is_unknown_when_flag_is_unavailable():
    import types
    import sys

    ccdc_io = types.ModuleType("ccdc.io")

    def _csd_version():
        return "5.45"

    ccdc_io.csd_version = _csd_version
    ccdc = types.ModuleType("ccdc")
    ccdc.io = ccdc_io
    sys.modules["ccdc"] = ccdc
    sys.modules["ccdc.io"] = ccdc_io
    try:
        # Default, flag-less csd_version() is release-time latest, not the
        # installed database; do not record it as a substitute.
        assert MODULE._csd_database_version() == "unknown"
    finally:
        sys.modules.pop("ccdc", None)
        sys.modules.pop("ccdc.io", None)


def test_csd_database_version_is_unknown_when_api_is_missing():
    import types
    import sys

    ccdc = types.ModuleType("ccdc")
    ccdc.io = types.ModuleType("ccdc.io")
    sys.modules["ccdc"] = ccdc
    sys.modules["ccdc.io"] = ccdc.io
    try:
        assert MODULE._csd_database_version() == "unknown"
    finally:
        sys.modules.pop("ccdc", None)
        sys.modules.pop("ccdc.io", None)


def test_skill_exporter_records_csd_database_version_in_manifest(tmp_path, monkeypatch):
    class _EntryReader:
        def __init__(self, _database):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    ccdc_io = types.ModuleType("ccdc.io")
    ccdc_io.EntryReader = _EntryReader

    def _csd_version(return_current_version=False):
        return "6.01" if return_current_version else "5.45"

    ccdc_io.csd_version = _csd_version
    ccdc = types.ModuleType("ccdc")
    ccdc.__version__ = "3.8.0"
    ccdc.io = ccdc_io
    monkeypatch.setitem(sys.modules, "ccdc", ccdc)
    monkeypatch.setitem(sys.modules, "ccdc.io", ccdc_io)

    def _export(_reader, refcode, output_path: Path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("data_test\n", encoding="utf-8")
        return {"refcode": refcode, "status": "ok", "output": output_path.name}

    monkeypatch.setattr(MODULE, "export_full_cif_from_csd", _export)
    code = MODULE.main(["--refcodes", "ABACIR", "--output-dir", str(tmp_path)])
    assert code == 0
    manifest = json.loads((tmp_path / "retrieval_manifest.json").read_text(encoding="utf-8"))
    assert manifest["csd_database_version"] == "6.01"
    assert manifest["ccdc_api_version"] == "3.8.0"
    assert manifest["database"] == "CSD"
    assert manifest["requested_refcodes"] == ["ABACIR"]
    assert "csd_database_version" in manifest


def test_skill_exporter_manifest_records_unknown_database_version(tmp_path, monkeypatch):
    class _EntryReader:
        def __init__(self, _database):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    ccdc_io = types.ModuleType("ccdc.io")
    ccdc_io.EntryReader = _EntryReader
    ccdc = types.ModuleType("ccdc")
    ccdc.__version__ = "3.5.0"
    ccdc.io = ccdc_io
    monkeypatch.setitem(sys.modules, "ccdc", ccdc)
    monkeypatch.setitem(sys.modules, "ccdc.io", ccdc_io)

    def _export(_reader, refcode, output_path: Path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("data_test\n", encoding="utf-8")
        return {"refcode": refcode, "status": "ok", "output": output_path.name}

    monkeypatch.setattr(MODULE, "export_full_cif_from_csd", _export)
    code = MODULE.main(["--refcodes", "ABACIR", "--output-dir", str(tmp_path)])
    assert code == 0
    manifest = json.loads((tmp_path / "retrieval_manifest.json").read_text(encoding="utf-8"))
    assert manifest["csd_database_version"] == "unknown"
