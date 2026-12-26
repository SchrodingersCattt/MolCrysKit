"""Acceptance tests for substitutional disorder (SPEC_substitution.md).

Expected values come from how each file was built (synthetic) or from the
occupancies, PART/EXYZ records and moiety of the CIF (real), never from the
output of the resolver.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest

import model
import real
import synth

_TMP = Path(tempfile.mkdtemp(prefix="truth_"))
CASES = synth.synthetic_cases(_TMP) + real.real_cases()
NOTED = [(c, kind) for c in CASES for kind in c.notes]


def _ids(case):
    return str(case)


def _show(problems):
    return "\n".join(map(str, list(problems)[:8])) + f"\n({len(problems)} in all)"


def _need(case):
    if not Path(case.path).exists():
        pytest.skip(f"{case.path} not found (TRUTH_COD_DIR, TRUTH_BENCH_DIR)")


@pytest.fixture(params=CASES, ids=_ids)
def case(request):
    _need(request.param)
    return request.param


# -- random ---------------------------------------------------------------------


def test_random_keeps_every_occupant_whole(case):
    bad = [(k, v) for d in model.drawn(case) for k, v in model.broken(d).items()]
    assert not bad, _show(bad)


def test_random_conserves_each_entity(case):
    if not case.rules:
        pytest.skip("no conserved entity beyond one occupant per place")
    bad = [v for d in model.drawn(case) for v in model.violated(case, d)]
    assert not bad, _show(bad)


def test_random_marginals_are_the_occupancies(case, request):
    if case.name == "NOKGIH01_NO_CN":
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                reason="Orientational disorder of the cation, not substitution: two "
                "orientations chosen as one decision are weighted by the product of "
                "their occupancies (0.51 to 0.08 instead of 0.714 to 0.286).",
            )
        )
    bad = model.check_marginals(case, model.drawn(case))
    assert not bad, _show(bad)


def test_random_positions_are_independent(case):
    if not case.independent:
        pytest.skip("places are tied by conservation or joint unknown")
    bad = model.independent_pairs(case, model.drawn(case))
    assert not bad, _show(bad)


# -- optimal and enumerate -------------------------------------------------------


def test_optimal_is_whole_conserving_and_representative(case):
    table = model.states(case, model.optimal(case.path, case.coupled).kept)
    bad = [*model.broken(table).items()]
    if not bad:
        bad = model.violated(case, table) + model.representative(case, table)
    assert not bad, _show(bad)


def test_optimal_does_not_call_the_input_a_resolver_failure(case):
    run = model.optimal(case.path, case.coupled)
    table = model.states(case, run.kept)
    if model.broken(table) or (
        model.violated(case, table) + model.representative(case, table)
    ):
        pytest.skip("output is wrong; counted by the composition test")
    bad = [f for f in run.findings if f.get("cause") == "resolver"]
    assert not bad, _show(bad)


def test_enumerate_has_one_composition_without_repeats(case):
    runs = model.enumerated(case.path, case.coupled)
    tables = [model.states(case, r.kept) for r in runs]
    bad = [(i, k, v) for i, t in enumerate(tables) for k, v in model.broken(t).items()]
    assert not bad, _show(bad)
    bad = [
        (i, p)
        for i, t in enumerate(tables)
        for p in model.violated(case, t)
        + model.representative(case, t, composition_only=True)
    ]
    assert not bad, _show(bad)
    formulas = {r.crystal.to_ase().get_chemical_formula() for r in runs}
    assert len(formulas) == 1, formulas
    assert len({frozenset(r.kept) for r in runs}) == len(runs), "repeated replica"


# -- messages --------------------------------------------------------------------


@pytest.mark.parametrize(
    "case,kind", NOTED, ids=[f"{c}-{k}" for c, k in NOTED]
)
def test_optimal_says_what_it_assumed_or_misses(case, kind):
    _need(case)
    run = model.optimal(case.path, case.coupled)
    spoken = run.messages + [str(f) for f in run.findings]
    assert any(re.search(model.MESSAGE[kind], m, re.I) for m in spoken), spoken


def test_equal_charges_raise_no_charge_message():
    [case] = [c for c in CASES if c.name == "k_na_cl1"]
    run = model.optimal(case.path, False)
    assert not [m for m in run.messages if re.search(model.MESSAGE["charge"], m, re.I)]
