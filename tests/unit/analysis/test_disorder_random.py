"""``method="random"``: every replica is a recorded, occupancy-weighted draw."""

import json
import random
from pathlib import Path

import pytest
from click.testing import CliRunner

from molcrys_kit import __version__
from molcrys_kit.analysis.disorder import generate_ordered_replicas_from_disordered_sites
from molcrys_kit.cli import main
from molcrys_kit.constants.config import DISORDER_CONFIG
from molcrys_kit.io.extxyz import read_extxyz, write_extxyz

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tests" / "data" / "cif"
TWO_WAY = DATA / "issue226_explicit_alternatives.cif"  # one site, 0.65 / 0.35
TWO_ORBITS = DATA / "decision_model_two_orbits.cif"  # general solver, no formula
ICE = DATA / "cod_1538173_ice_ih.cif"  # ice-rule solver
TILPEN = ROOT / "examples" / "TILPEN.cif"  # formula matched by some draws only
DAP4 = ROOT / "examples" / "DAP-4.cif"  # NH4 perchlorate salt, no formula
UNMATCHED = DATA / "NOKGIH01.cif"  # declared formula no candidate matches
NEW_KEYS = ("random_seed", "replica_index", "requested_count", "molcrys_kit_version")


def _run(path, method="random", count=1, seed=None, **options):
    return generate_ordered_replicas_from_disordered_sites(
        str(path),
        method=method,
        generate_count=count,
        random_seed=seed,
        return_kept_indices=True,
        **options,
    )


def _kept(replicas):
    return [tuple(sorted(int(i) for i in kept)) for _crystal, kept in replicas]


@pytest.mark.parametrize("path", [TWO_ORBITS, ICE, DAP4], ids=lambda p: p.stem)
def test_single_replica_depends_on_the_seed(path):
    drawn = {_kept(_run(path, seed=seed))[0] for seed in range(8)}
    assert len(drawn) >= 4
    # Negative control: ``optimal`` ignores the seed.
    assert len({_kept(_run(path, "optimal", seed=s))[0] for s in range(3)}) == 1


def test_single_replica_frequency_follows_occupancy():
    draws = 2000
    major = _kept(_run(TWO_WAY, "optimal"))[0]
    hits = sum(_kept(_run(TWO_WAY, seed=s))[0] == major for s in range(draws))
    # Exact probability 0.65; binomial standard deviation
    # sqrt(0.65 * 0.35 / 2000) = 0.0107, so 0.043 is 4 sigma.  Always taking
    # ``optimal`` gives 1.0 and ignoring occupancy gives 0.5.
    assert abs(hits / draws - 0.65) < 0.043


@pytest.mark.parametrize(
    "path", [TWO_ORBITS, ICE, TILPEN, UNMATCHED], ids=lambda p: p.stem
)
def test_same_seed_same_list_and_smaller_count_is_a_prefix(path):
    five = _run(path, count=5, seed=7)
    assert len(set(_kept(five))) == len(five) == 5
    assert _kept(_run(path, count=5, seed=7)) == _kept(five)
    for count in (1, 3):
        smaller = _run(path, count=count, seed=7)
        assert _kept(smaller) == _kept(five)[:count]
        for (left, _), (right, _) in zip(smaller, five):
            assert (left.to_ase().positions == right.to_ase().positions).all()
    for index, (crystal, _kept_indices) in enumerate(five):
        provenance = crystal.disorder_provenance
        assert (provenance.random_seed, provenance.replica_index) == (7, index)
        assert provenance.requested_count == 5
        assert provenance.molcrys_kit_version == __version__


def test_combination_pool_is_reproducible_and_keeps_the_prefix(monkeypatch):
    # With no patience every candidate comes from the weighted combination pool.
    monkeypatch.setitem(DISORDER_CONFIG, "RANDOM_MAX_REPEATS", 0)
    five = _kept(_run(TWO_ORBITS, count=5, seed=3))
    assert len(set(five)) == 5
    assert _kept(_run(TWO_ORBITS, count=3, seed=3)) == five[:3]
    assert len({_kept(_run(TWO_ORBITS, seed=s))[0] for s in range(8)}) >= 4


@pytest.mark.parametrize("path", [TWO_ORBITS, ICE], ids=lambda p: p.stem)
def test_unseeded_run_records_a_seed_that_repeats_it(path):
    random.seed(12345)
    state = random.getstate()
    first = _run(path, count=3)
    seeds = {crystal.disorder_provenance.random_seed for crystal, _ in first}
    assert len(seeds) == 1
    seed = seeds.pop()
    assert isinstance(seed, int) and 0 <= seed < 2**32
    assert random.getstate() == state
    assert _kept(_run(path, count=3, seed=seed)) == _kept(first)
    # A second unseeded call draws another seed (collision chance 2**-32).
    assert _run(path)[0][0].disorder_provenance.random_seed != seed


@pytest.mark.parametrize("path", [TWO_ORBITS, ICE], ids=lambda p: p.stem)
@pytest.mark.parametrize("method", ["optimal", "enumerate"])
def test_deterministic_methods_record_no_seed(path, method):
    provenance = _run(path, method, count=2, seed=5)[0][0].disorder_provenance
    assert provenance.random_seed is None
    assert provenance.replica_index is None
    assert provenance.requested_count is None
    assert provenance.molcrys_kit_version == __version__


def test_provenance_survives_dict_and_extxyz(tmp_path):
    crystal = _run(TWO_ORBITS, count=2, seed=11)[1][0]
    payload = crystal.disorder_provenance.to_dict()
    assert [payload[key] for key in NEW_KEYS] == [11, 1, 2, __version__]
    write_extxyz(crystal, str(tmp_path / "replica.xyz"))
    restored = read_extxyz(str(tmp_path / "replica.xyz")).disorder_provenance
    assert [restored[key] for key in NEW_KEYS] == [11, 1, 2, __version__]


@pytest.mark.parametrize("seed", [None, 4])
def test_cli_reports_and_prints_the_seed(tmp_path, seed):
    report = tmp_path / "report.json"
    arguments = [
        "operate", "disorder", str(TWO_ORBITS), "-o", str(tmp_path / "out.cif"),
        "--method", "random", "--count", "2", "--report", str(report),
    ]
    if seed is not None:
        arguments += ["--seed", str(seed)]
    result = CliRunner().invoke(main, arguments)
    assert result.exit_code == 0, result.output
    rows = json.loads(report.read_text())
    used = rows[0]["random_seed"]
    assert [row["random_seed"] for row in rows] == [used, used]
    assert [row["replica_index"] for row in rows] == [0, 1]
    assert (f"Random seed: {used}" in result.output) is (seed is None)


def test_symmetry_consistent_random_replicas_close():
    path = DATA / "synthetic_parent_symmetry_disorder.cif"
    for seed in range(4):
        replicas = _run(path, count=3, seed=seed, symmetry_consistent=True)
        assert replicas
        assert all(c.disorder_provenance.respects_parent_group for c, _ in replicas)
        assert _kept(replicas)[:1] == _kept(
            _run(path, seed=seed, symmetry_consistent=True)
        )


def test_strict_formula_random_replicas_match_the_formula():
    replicas = _run(TILPEN, count=4, seed=1, strict_formula=True)
    assert len(set(_kept(replicas))) == 4
    reference = _run(TILPEN, "optimal", strict_formula=True)[0][0]
    expected = sorted(m.get_chemical_formula() for m in reference.molecules)
    for crystal, _kept_indices in replicas:
        assert sorted(m.get_chemical_formula() for m in crystal.molecules) == expected


def test_random_replicas_do_not_lose_ammonium():
    # With coupled=True almost every draw of DAP-4 loses H from NH4 groups.
    replicas = _run(DAP4, count=3, seed=0, coupled=True)
    for crystal, _kept_indices in replicas:
        formulas = [m.get_chemical_formula() for m in crystal.molecules]
        assert formulas.count("H4N") == 8
