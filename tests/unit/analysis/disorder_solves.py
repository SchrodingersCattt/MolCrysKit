"""One disorder solve per file, method and ``coupled``, shared between tests.

The regression table and the conservation invariant ask for the same
replicas.  Under ``pytest -n`` with ``--dist loadgroup`` the tests of one
solve also run on one worker (see ``conftest.py``), so it happens once per run.
"""

from functools import lru_cache

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites,
)

METHODS = {
    "optimal": {},
    "random": {"generate_count": 3, "random_seed": 42},
    "enumerate": {"generate_count": 4, "random_seed": 42},
}


# Small: the tests of one solve run together, and large crystals hold memory.
@lru_cache(maxsize=8)
def solve(path: str, method: str, coupled: bool):
    return generate_ordered_replicas_from_disordered_sites(
        path, method=method, coupled=coupled, **METHODS[method]
    )
