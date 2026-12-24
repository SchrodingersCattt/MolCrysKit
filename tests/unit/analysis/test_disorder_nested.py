"""Ligands whose occupancies divide that of a partly occupied parent (COD 2011656).

One axial site of the cobalt holds Cl (0.50) or N (0.50) of a nitro group; the
nitro group has two orientations, its O listed at 0.35 and 0.15.
"""

import warnings

import numpy as np
import pytest

from molcrys_kit.analysis.disorder import (
    generate_ordered_replicas_from_disordered_sites as generate,
)
from molcrys_kit.io.cif import scan_cif_disorder

CIF = "tests/data/cif/2011656.cif"


@pytest.mark.parametrize("method", ["optimal", "random", "enumerate"])
def test_the_axial_site_holds_cl_or_a_whole_nitro_group(method):
    options = {} if method == "optimal" else {"method": method, "generate_count": 4}
    if method == "random":
        options["random_seed"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        replicas = generate(CIF, **options)
    for crystal in replicas:
        atoms = crystal.to_ase()
        symbols = np.array(atoms.get_chemical_symbols())
        distances = atoms.get_all_distances(mic=True)
        assert (symbols == "O").sum() == 12
        for cobalt in np.flatnonzero(symbols == "Co"):
            near = np.flatnonzero((distances[cobalt] > 0) & (distances[cobalt] < 2.4))
            assert len(near) == 6  # five N/Cl of the cation plus the sixth
        for nitrogen in np.flatnonzero(symbols == "N"):
            oxygens = np.flatnonzero((symbols == "O") & (distances[nitrogen] < 1.6))
            if not len(oxygens):
                continue
            assert len(oxygens) == 2
            np.testing.assert_allclose(
                distances[nitrogen, oxygens], 1.24, atol=0.02
            )
            angle = atoms.get_angle(oxygens[0], nitrogen, oxygens[1], mic=True)
            assert 114 < angle < 127


def test_random_draws_each_orientation_with_its_occupancy():
    # One nitro group per cell; its minor orientation holds 0.15 of 0.50.
    draws = 100
    occupancies = scan_cif_disorder(CIF).occupancies
    minor = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(draws):
            [(_crystal, kept)] = generate(
                CIF,
                method="random",
                generate_count=1,
                random_seed=seed,
                return_kept_indices=True,
                symmetry_audit=False,
            )
            minor += any(abs(occupancies[i] - 0.15) < 1e-6 for i in kept)
    # Binomial(100, 0.3): mean 30, three standard deviations either side.
    assert 16 <= minor <= 44
