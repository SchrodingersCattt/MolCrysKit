"""Differential and work-budget checks, independent of machine speed."""

from itertools import islice
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from molcrys_kit.analysis.disorder import _grouping_search
from molcrys_kit.analysis.disorder.graph import DisorderGraphBuilder
from molcrys_kit.analysis.disorder.grouping import group_disorder
from molcrys_kit.analysis.disorder.solver import _independent_sets
from molcrys_kit.io.cif import scan_cif_disorder

DATA = Path(__file__).resolve().parents[2] / "data" / "cif"


@pytest.mark.parametrize("density", [0.02, 0.4, 0.98])
def test_scan_preserves_clique_prefix(density):
    # Even a permutation of the same maximal sets can change a capped search.
    graph = nx.gnp_random_graph(90, density, seed=18)
    graph = nx.relabel_nodes(graph, {i: 19 * i for i in graph})
    expected = nx.find_cliques(nx.complement(graph))
    assert list(islice(_independent_sets(graph), 512)) == list(islice(expected, 512))


def test_large_symmetry_bucket_batches_screened_pairs(monkeypatch):
    info = scan_cif_disorder(str(DATA / "synthetic_ice_part.cif"))
    builder = DisorderGraphBuilder(info, info.lattice_matrix)
    indices = list(range(8, len(info.labels)))
    # Simulate screening all pairs out. The same exact linkage must result.
    reference = DisorderGraphBuilder(info, info.lattice_matrix)
    reference._cluster_and_add_sp_edges(indices)
    builder.dist_matrix[:] = np.inf
    batches = []
    lengths = builder._lengths

    def count(deltas):
        batches.append(deltas.shape)
        return lengths(deltas)

    monkeypatch.setattr(builder, "_lengths", count)
    builder._cluster_and_add_sp_edges(indices)
    assert len(batches) == 1
    assert set(builder.graph.edges) == set(reference.graph.edges)
    assert builder.graph.number_of_edges() > 0


def test_large_grouping_matches_scalar_scores(monkeypatch):
    # A connected row of split carbon sites exercises the heuristic path.
    from ase import Atoms

    x = np.repeat(np.arange(36) * 1.4, 2)
    xyz = np.column_stack((x, np.tile([0.0, 0.4], 36), np.zeros(len(x))))
    atoms = Atoms("C72", positions=xyz, cell=[60, 10, 10], pbc=True)
    atoms.new_array("occupancy", np.full(72, 0.04))
    original = _grouping_search._local_evaluator
    evaluated = []

    def compare(*args):
        scalar = args[-1]
        fast = original(*args)

        def checked(colours, changed=None, best_bad=None):
            score = fast(colours, changed)
            assert score == scalar(colours)
            evaluated.append(score)
            return score

        checked.accept = fast.accept
        return checked

    monkeypatch.setattr(_grouping_search, "_local_evaluator", compare)
    monkeypatch.setitem(_grouping_search.CONFIG, "TRIAL_LIMIT", 20)
    group_disorder(atoms)
    assert len(evaluated) > 1


def test_progress_is_rate_limited_and_nested(monkeypatch, caplog):
    import logging
    from molcrys_kit.utils import _progress

    waits = []

    class Clock:
        def wait(self, seconds):
            waits.append(seconds)
            return len(waits) > 2

        def set(self):
            pass

    class Worker:
        def __init__(self, target, daemon):
            self.target = target

        def start(self):
            pass

        def join(self):
            pass

    workers = []

    def worker(**kwargs):
        workers.append(Worker(**kwargs))
        return workers[-1]

    monkeypatch.setattr(_progress, "Event", Clock)
    monkeypatch.setattr(_progress, "Thread", worker)
    with caplog.at_level(logging.INFO, logger="molcrys_kit.progress"):
        with _progress.monitored("reading"):
            with _progress.monitored("grouping"):
                assert not caplog.records
                workers[0].target()
    assert len(workers) == 1
    assert waits == [_progress.PROGRESS_INTERVAL_SECONDS] * 3
    assert len(caplog.records) == 2
    assert all("grouping" in message for message in caplog.messages)
    assert _progress._current.get() is None
