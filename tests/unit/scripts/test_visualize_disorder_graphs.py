"""The disorder figure script: alternatives, exclusions and output."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tests" / "data" / "cif"


@pytest.fixture(scope="module")
def viz():
    spec = importlib.util.spec_from_file_location(
        "visualize_disorder_graphs", ROOT / "scripts" / "visualize_disorder_graphs.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def test_places_that_exclude_each_other_are_one_picture(viz):
    structure = viz.analyse(DATA / "synthetic_two_assemblies.cif")
    (place,) = structure.places
    assert len(place.units) == 4
    assert len(place.exclusions) == 4
    assert viz.most_together(place) == 2


def test_equal_places_are_counted_once(viz):
    structure = viz.analyse(DATA / "DAP-4.cif")
    (place,) = structure.places
    assert place.copies == structure.n_places == 8
    assert [len(unit.atoms) for unit in place.units] == [4, 4]
    assert viz.choice_text(place).startswith("pick 1 of 2")


def test_without_the_graph_alternatives_still_exclude(viz):
    structure = viz.analyse(DATA / "DAP-4.cif", use_graph=False)
    (place,) = structure.places
    assert list(place.exclusions) == [(0, 1)]


def test_unknown_reason_is_shown_as_it_is(viz):
    assert viz.reason_text("some_new_kind") == "some_new_kind"
    assert viz.why({"overlap": 1, "geometric": 2, "some_new_kind": 1}) == [
        ("too close", 3),
        ("some_new_kind", 1),
    ]


@pytest.mark.parametrize("extra", [[], ["--all-edges", "--view", "c"]])
def test_writes_a_figure(viz, tmp_path, extra):
    pytest.importorskip("matplotlib")
    output = tmp_path / "figure.svg"
    viz.main([str(DATA / "synthetic_two_assemblies.cif"), "-o", str(output), *extra])
    assert output.stat().st_size > 1000
