"""Special-position clustering uses NumPy only and matches SciPy's results."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from molcrys_kit.analysis.disorder.graph import _complete_linkage_maxclust

ROOT = Path(__file__).resolve().parents[3]
DAP4 = ROOT / "tests" / "data" / "cif" / "DAP-4.cif"


def _partition(labels):
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(index)
    return sorted(groups.values())


def _scipy_partition(dist, n_clusters):
    hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
    spatial = pytest.importorskip("scipy.spatial.distance")
    z = hierarchy.linkage(spatial.squareform(dist, checks=False), method="complete")
    return _partition(hierarchy.fcluster(z, t=n_clusters, criterion="maxclust"))


def _random_dist(rng, n):
    points = rng.normal(size=(n, 3))
    return np.linalg.norm(points[:, None] - points[None, :], axis=-1)


@pytest.mark.parametrize("n", [2, 3, 4, 6, 8, 12, 24])
def test_matches_scipy_on_random_geometry(n):
    rng = np.random.default_rng(1000 + n)
    for _ in range(25):
        dist = _random_dist(rng, n)
        for n_clusters in range(1, n + 1):
            assert _partition(_complete_linkage_maxclust(dist, n_clusters)) == (
                _scipy_partition(dist, n_clusters)
            )


def _tied_geometries():
    # Symmetry-generated special-position copies sit on regular lattices, so
    # many pair distances are exactly equal.
    grid = np.array([[i, j, 0.0] for i in range(3) for j in range(4)], dtype=float)
    ring = np.array(
        [[np.cos(a), np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    )
    return {"grid": grid, "ring": ring}


def _distances(points):
    return np.linalg.norm(points[:, None] - points[None, :], axis=-1)


def _assert_valid_complete_linkage_cut(dist, labels, n_clusters):
    """Certificate that ``labels`` is a complete-linkage ``maxclust`` cut.

    With tied distances the greedy merge order, and with it the partition,
    the cluster count, the sizes and even the cut height, depend on how ties
    are broken (SciPy's own result changes when the points are relabelled).
    What every tie order shares: each point is in exactly one cluster, at most
    ``n_clusters`` clusters remain, and because all merges at or below the cut
    height are applied, every pair of clusters is farther apart (complete
    linkage: largest cross distance) than the largest cluster diameter. Only
    existing distance values are compared, so the check is exact.
    """
    labels = np.asarray(labels)
    n = len(dist)
    assert labels.shape == (n,)
    groups = [np.flatnonzero(labels == value) for value in np.unique(labels)]
    assert sorted(int(i) for group in groups for i in group) == list(range(n))
    assert 1 <= len(groups) <= min(n_clusters, n)
    height = max(dist[np.ix_(group, group)].max() for group in groups)
    for i, first in enumerate(groups):
        for second in groups[i + 1 :]:
            assert dist[np.ix_(first, second)].max() > height


def _relabelled(labels, order):
    """Map labels computed on ``points[order]`` back to the original points."""
    back = np.empty(len(order), dtype=int)
    back[order] = labels
    return back


@pytest.mark.parametrize("n_clusters", [1, 2, 3, 4, 6])
def test_matches_scipy_with_tied_distances(n_clusters):
    rng = np.random.default_rng(4242 + n_clusters)
    for name, points in _tied_geometries().items():
        dist = _distances(points)
        n = len(points)
        # Exactly tied input, in the given order and under relabelling: ours
        # and SciPy's results are both valid complete-linkage cuts.
        orders = [np.arange(n)] + [rng.permutation(n) for _ in range(8)]
        for order in orders:
            sub = dist[np.ix_(order, order)]
            _assert_valid_complete_linkage_cut(
                sub, _complete_linkage_maxclust(sub, n_clusters), n_clusters
            )
            _assert_valid_complete_linkage_cut(
                sub, _scipy_labels(sub, n_clusters), n_clusters
            )

        # Break the ties by 1e-7 of the spacing: far above round-off, so the
        # cut is unique. It must equal SciPy's exactly and must not depend on
        # the order of the points.
        jittered = points + 1e-7 * rng.standard_normal(points.shape)
        dist = _distances(jittered)
        values = np.sort(dist[np.triu_indices(n, 1)])
        assert np.min(np.diff(values) / values[1:]) > 1e3 * np.finfo(float).eps, name
        expected = _scipy_partition(dist, n_clusters)
        assert _partition(_complete_linkage_maxclust(dist, n_clusters)) == expected, name
        for order in orders[1:]:
            sub = dist[np.ix_(order, order)]
            labels = _relabelled(_complete_linkage_maxclust(sub, n_clusters), order)
            assert _partition(labels) == expected, name


def test_label_edge_cases():
    dist = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert _partition(_complete_linkage_maxclust(dist, 1)) == [[0, 1]]
    assert _partition(_complete_linkage_maxclust(dist, 2)) == [[0], [1]]
    assert _partition(_complete_linkage_maxclust(dist, 5)) == [[0], [1]]


_SCRIPT = textwrap.dedent(
    """
    import json, sys
    class _Blocker:
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] in ("scipy", "ase", "pymatgen", "spglib"):
                raise ImportError(name)
    sys.meta_path.insert(0, _Blocker())
    from molcrys_kit.analysis.disorder import generate_ordered_replicas_from_disordered_sites as gen
    replicas, kept = gen({path!r}, generate_count=1, method="optimal", return_kept_indices=True)[0]
    print("RESULT" + json.dumps({{"kept": sorted(int(i) for i in kept), "n": len(replicas.molecules)}}))
    """
)


def _summary(result):
    replicas, kept = result[0]
    return {"kept": sorted(int(i) for i in kept), "n": len(replicas.molecules)}


def _generate():
    from molcrys_kit.analysis.disorder import (
        generate_ordered_replicas_from_disordered_sites as gen,
    )

    return gen(str(DAP4), generate_count=1, method="optimal", return_kept_indices=True)


def test_dap4_resolution_matches_scipy_reference_clustering(monkeypatch):
    pytest.importorskip("ase")
    from molcrys_kit.analysis.disorder import graph

    numpy_result = _summary(_generate())

    def scipy_reference(dist, n_clusters):
        return np.asarray(
            _scipy_labels(dist, n_clusters)
        )

    monkeypatch.setattr(graph, "_complete_linkage_maxclust", scipy_reference)
    assert _summary(_generate()) == numpy_result


def _scipy_labels(dist, n_clusters):
    hierarchy = pytest.importorskip("scipy.cluster.hierarchy")
    spatial = pytest.importorskip("scipy.spatial.distance")
    z = hierarchy.linkage(spatial.squareform(dist, checks=False), method="complete")
    return hierarchy.fcluster(z, t=n_clusters, criterion="maxclust")


def test_dap4_resolution_runs_without_scipy():
    pytest.importorskip("ase")  # reference comparison needs the desktop stack
    completed = subprocess.run(
        [sys.executable, "-c", _SCRIPT.format(path=str(DAP4))],
        capture_output=True,
        text=True,
        timeout=170,
        cwd=ROOT,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    line = next(x for x in completed.stdout.splitlines() if x.startswith("RESULT"))
    assert json.loads(line[len("RESULT") :]) == _summary(_generate())