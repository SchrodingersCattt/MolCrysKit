import os

import pytest

# Which solve each test reads; see disorder_solves.py.
_METHOD_OF = {
    "test_disorder_regression": "optimal",
    "test_disorder_enumerate_all_replicas_match_optimal": "enumerate",
    "test_disorder_random_replica_chemistry_validity": "random",
}


def pytest_itemcollected(item):
    """Keep the tests that share a solve on one xdist worker."""
    params = getattr(getattr(item, "callspec", None), "params", {})
    if "coupled" not in params:
        return
    if "case" in params:
        cif = params["case"].cif
    elif "cif" in params:
        cif = os.path.basename(str(params["cif"]))
    else:
        return
    method = params.get("method") or _METHOD_OF.get(item.originalname)
    if method:
        item.add_marker(
            pytest.mark.xdist_group(f"{cif}-{method}-{int(params['coupled'])}")
        )
