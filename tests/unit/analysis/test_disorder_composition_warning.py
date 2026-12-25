"""A replica that does not hold what its CIF states is never returned quietly."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from click.testing import CliRunner

from molcrys_kit.analysis.disorder import (
    ReplicaCompositionWarning,
    UnresolvedDisorderWarning,
    generate_ordered_replicas_from_disordered_sites,
)
from molcrys_kit.analysis.disorder.solver import DisorderSolver
from molcrys_kit.cli import main

DATA = Path(__file__).resolve().parents[2] / "data" / "cif"
HEXAFLUOROPHOSPHATE = DATA / "grouping" / "cod_2015813.cif"


def _run(path, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        replicas = generate_ordered_replicas_from_disordered_sites(str(path), **kwargs)
    return replicas, [
        w for w in caught if issubclass(w.category, UnresolvedDisorderWarning)
    ]


def _lose_a_fluorine(monkeypatch):
    original = DisorderSolver._postprocess_independent_set

    def broken(self, independent_set):
        kept = original(self, independent_set)
        lost = next(i for i in kept if self.info.symbols[i] == "F")
        return [i for i in kept if i != lost]

    monkeypatch.setattr(DisorderSolver, "_postprocess_independent_set", broken)


def test_category_is_a_user_warning_of_the_disorder_family():
    assert issubclass(ReplicaCompositionWarning, UnresolvedDisorderWarning)
    assert issubclass(ReplicaCompositionWarning, UserWarning)


def test_correct_structure_gives_none():
    replicas, caught = _run(HEXAFLUOROPHOSPHATE)
    assert not caught
    assert replicas[0].disorder_provenance.composition_findings == ()
    assert "composition_findings" not in replicas[0].disorder_provenance.to_dict()


def test_broken_selection_warns_once_per_call(monkeypatch):
    _lose_a_fluorine(monkeypatch)
    replicas, caught = _run(HEXAFLUOROPHOSPHATE, method="enumerate", generate_count=3)
    assert len(replicas) > 1
    assert len(caught) == 1
    assert caught[0].category is ReplicaCompositionWarning
    assert caught[0].filename == __file__
    message = str(caught[0].message)
    assert "cod_2015813.cif" in message
    assert "replica" in message
    assert "F 23 per cell" in message
    assert "resolver failed" in message


def test_findings_are_structured_and_survive_serialisation(monkeypatch):
    _lose_a_fluorine(monkeypatch)
    replicas, _caught = _run(HEXAFLUOROPHOSPHATE)
    provenance = replicas[0].disorder_provenance
    payload = json.loads(json.dumps(provenance.to_dict()))
    assert payload["composition_findings"] == list(provenance.composition_findings)
    element = next(
        f for f in payload["composition_findings"] if f["check"] == "element"
    )
    assert (element["element"], element["expected"], element["found"]) == ("F", 24, 23)
    assert element["cause"] == "resolver"


def test_formula_is_named_when_the_choice_cannot_meet_it():
    replicas, caught = _run(DATA / "NOKGIH01.cif", coupled=True)
    assert [w.category for w in caught] == [ReplicaCompositionWarning]
    assert "formula x Z" in str(caught[0].message)
    checks = {f["check"] for f in replicas[0].disorder_provenance.composition_findings}
    assert "formula" in checks
    _replicas, caught = _run(DATA / "NOKGIH01.cif")
    assert not caught


def test_cli_prints_findings_on_stderr_and_writes_them_to_the_report(
    tmp_path, monkeypatch
):
    _lose_a_fluorine(monkeypatch)
    report = tmp_path / "report.json"
    result = CliRunner().invoke(
        main,
        [
            "operate",
            "disorder",
            str(HEXAFLUOROPHOSPHATE),
            "-o",
            str(tmp_path / "out.cif"),
            "--report",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Replica 0: resolver failed" in result.stderr
    assert json.loads(report.read_text())[0]["composition_findings"]


def test_occupancies_below_the_formula_are_named_as_the_cif_disagreeing():
    """PAP-4 lists its ammonium H too low: not a failure of the resolver."""
    replicas, caught = _run(DATA / "PAP-4.cif", symmetry_audit=False)
    findings = replicas[0].disorder_provenance.composition_findings
    assert findings
    assert {f["cause"] for f in findings} == {"input_disagreement"}
    assert "disagrees with itself" in str(caught[0].message)
    assert "resolver failed" not in str(caught[0].message)


def test_moiety_with_fractional_units_names_no_molecule():
    """PAP-M5 writes its perchlorates as "Cl2.5 O10, Cl0.5 O2"."""
    replicas, caught = _run(DATA / "PAP-M5.cif", symmetry_audit=False)
    formulas = [m.get_chemical_formula() for m in replicas[0].molecules]
    assert formulas.count("ClO4") == 24
    assert not caught


def test_molecule_listed_whole_about_an_inversion_centre():
    """IQUHUY lists N at one end and C-H at the other for each PART.

    Reading the images of the first row over the listed ones gave each PART
    the same atom at both ends: C8H4N2 and C10H6 instead of two C9H5N.
    """
    for coupled in (False, True):
        for method in ("optimal", "enumerate", "random"):
            replicas, caught = _run(
                DATA / "forward" / "IQUHUY.cif",
                method=method,
                coupled=coupled,
                generate_count=2,
                random_seed=1,
            )
            assert not caught
            for replica in replicas:
                formulas = [m.get_chemical_formula() for m in replica.molecules]
                assert formulas == ["C9H5N", "C9H5N"]


def test_ends_of_a_molecule_about_a_centre_are_chosen_together(tmp_path):
    """The same crystal as SHELXL writes it: unique atoms, PART -1 and -2.

    A half N at each end is one N per molecule, not two in every other one.
    """
    unique = {"N1", "C1", "C2", "C3", "H1", "C4", "H2"}
    lines = []
    for line in (DATA / "forward" / "IQUHUY.cif").read_text().splitlines():
        fields = line.split()
        if len(fields) == 10 and fields[1] in ("C", "H", "N"):
            if fields[0] not in unique:
                continue
            if fields[-1] in ("1", "2"):
                line = " ".join([*fields[:-1], "-" + fields[-1]])
        lines.append(line)
    path = tmp_path / "unique.cif"
    path.write_text("\n".join(lines) + "\n")
    for method in ("optimal", "random"):
        replicas, _caught = _run(
            path, method=method, generate_count=4, random_seed=1
        )
        for replica in replicas:
            formulas = [m.get_chemical_formula() for m in replica.molecules]
            assert formulas == ["C9H5N", "C9H5N"]
