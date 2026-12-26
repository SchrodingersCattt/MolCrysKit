"""
Regression tests for the disorder-resolution pipeline.

Each CIF in `tests/data/cif/` that the team has manually validated gets a
parametrised entry below.  Per case the suite enforces:

1. Total atom count after resolution equals ``expected_atoms``.
2. Molecular graphs contain no graph-level defects beyond
   ``expected_defects`` (over-coordinated atoms + orphans of elements
   that are not in ``ISOLATED_OK``); usually 0.
3. When ``expected_element_totals`` is set, the per-element atom count
   summed over all molecules matches the expected dict.  This is
   intentionally invariant under metal/ligand fragmentation choices
   (e.g. ``K1 N3 O9`` vs ``K1 + 3*N1O3``) so that a future split-metal
   refactor will not need to update the assertion.
4. When ``expected_nh4_count`` is set, the number of isolated H4N1
   fragments matches the expected count, and each NH4 fragment passes a
   tetrahedral-geometry sanity check (N-H bond lengths and H-N-H
   angles within physically meaningful ranges).
5. Closest interatomic contact across the whole crystal is at least
   ``min_interatomic_distance`` (default 0.65 Å); any closer pair would
   indicate that two disorder alternatives were kept simultaneously.

The cross-mode tests enforce the current three-mode contract:
``enumerate`` replica #0 must match optimal exactly; every ``enumerate``
replica must remain optimal-equivalent; every ``random`` replica is a draw,
allowed to sample lower-occupancy populations, but must remain chemically
valid (no close contacts, no broken NH4
motifs, and no severe atom-count collapse).

Cases that the *current* implementation cannot satisfy at all are
marked with ``xfail_reason`` on ``CifCase`` and become full xfails.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pytest
from ase.neighborlist import neighbor_list

from molcrys_kit.analysis.disorder.process import (
    generate_ordered_replicas_from_disordered_sites,
)
from molcrys_kit.constants import get_atomic_radius
from molcrys_kit.operations import assemble_replica_supercell

from disorder_solves import solve


CIF_DATA_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")
)


MAX_COORD = {
    "H": 1,
    "C": 4,
    "N": 4,
    "O": 3,
    "S": 6,
    "Cl": 4,
    "Cd": 8,
    "P": 4,
    "Zn": 6,
}

# Elements that legitimately appear as isolated single-atom species
# (counter-ions / metal cations).  Zero-degree atoms of these elements
# are *not* counted as defects.
ISOLATED_OK = frozenset({
    # halide counter-ions
    "F", "Cl", "Br", "I",
    # alkali / alkaline-earth cations
    "Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba",
    # divalent / monovalent transition-metal cations that often
    # crystallise as bare ions when the CIF refines no ligand
    "Cd", "Zn", "Ag", "Cu", "Co", "Ni", "Fe", "Mn", "Hg",
})


@dataclass(frozen=True)
class CifCase:
    """A single regression target.

    Attributes
    ----------
    expected_defects:
        Expected number of "graph-level defects" in the resolved
        structure: atoms that are over-coordinated (degree above its
        max-coord limit) plus orphan atoms (degree 0) of elements that
        are *not* in `ISOLATED_OK`.  Defaults to 0.  CIFs whose ground
        truth contains a non-zero number of legitimate orphans (most
        commonly solvent waters with no refined hydrogens) declare that
        count explicitly; see ZIF-8 below.
    expected_element_totals:
        Per-element atom-count totals summed across all molecules.
        Compared with the optimal-mode result element-by-element.
        Intentionally fragmentation-invariant so a future "split bare
        metals into their own molecules" change (DAN-2: K1 N3 O9 -> K1
        + 3*N1 O3) does not require updating the expectation.
    expected_nh4_count:
        Number of isolated H4N1 (ammonium) fragments expected after
        resolution.  When non-zero, every such fragment is also passed
        through ``_assert_nh4_tetrahedral`` for geometry validation.
    min_interatomic_distance:
        Minimum allowed nearest-neighbour distance, in Angstroms,
        across the whole resolved crystal (with PBC).  A closer pair
        almost always means two disorder alternatives were resolved
        on top of each other.
    """

    name: str
    cif: str
    expected_atoms: int | None
    expected_defects: int = 0
    xfail_reason: str | None = None
    timeout: int = 120
    expected_element_totals: Mapping[str, int] | None = None
    expected_nh4_count: int = 0
    min_interatomic_distance: float = 0.65
    # Floor on distinct random replicas with coupled=True.  It is 1 where the
    # other coupled choices are unsound (wrong formula or lost NH4 groups).
    minimum_random_replicas: int = 2


CASES: list[CifCase] = [
    CifCase(
        "synthetic-ice-part", "synthetic_ice_part.cif", 24,
        expected_element_totals={"H": 16, "O": 8},
    ),
    # COD 1538173 / 1567346: proton-disordered ice without PART labels.
    CifCase(
        "cod-ice-ih", "cod_1538173_ice_ih.cif", 12,
        expected_element_totals={"H": 8, "O": 4},
    ),
    CifCase(
        "cod-ice-vi", "cod_1567346_ice_vi.cif", 30,
        expected_element_totals={"H": 20, "O": 10},
    ),
    # One per way the graph used to split an alternative; anion completeness is
    # asserted in test_disorder_rigid_alternatives.py.
    CifCase(
        "cod-blank-clo4", "cod_8100368_disorder.cif", 134,
        expected_element_totals={"C": 48, "Cl": 4, "Cu": 2, "H": 48, "N": 8, "O": 24},
    ),
    CifCase(
        "cod-blank-sp-bf4", "cod_4327772_disorder.cif", 69,
        expected_element_totals={"B": 2, "C": 14, "F": 8, "Fe": 1, "H": 20, "N": 24},
    ),
    CifCase(
        "cod-blank-pf6", "cod_4314166_disorder.cif", 128,
        expected_defects=6,  # 4 P (six-coordinate, above MAX_COORD) and 2 H the refined model places between two atoms
        expected_element_totals={"Ag": 4, "C": 36, "F": 24, "H": 48, "N": 12, "P": 4},
    ),
    CifCase(
        "cod-part-bf4-clash", "cod_4328024_disorder.cif", 243,
        expected_element_totals={"B": 6, "C": 78, "F": 24, "Fe": 3, "H": 96, "N": 36},
    ),
    CifCase(
        "cod-part-pf6", "cod_2006788_disorder.cif", 180,
        expected_defects=4,  # 4 six-coordinate P
        expected_element_totals={"C": 60, "F": 24, "H": 76, "N": 4, "O": 12, "P": 4},
    ),
    CifCase(
        "cod-part-bf4-mirror", "cod_2226089_disorder.cif", 132,
        expected_element_totals={"B": 4, "C": 32, "F": 16, "H": 64, "N": 12, "O": 4},
    ),
    CifCase(
        "cod-blank-pf6-conservation", "cod_2205045_disorder.cif", 216,
        expected_defects=8,  # 4 six-coordinate P and 4 Cp-bound Co
        expected_element_totals={"C": 72, "Co": 4, "F": 24, "H": 108, "N": 4, "P": 4},
    ),
    CifCase(
        "cod-blank-bf4-coexisting", "cod_2205272_disorder.cif", 144,
        expected_element_totals={"B": 8, "C": 16, "Cl": 4, "F": 32, "H": 64, "N": 16, "Pt": 4},
    ),
    CifCase(
        "synthetic-crowded-oxonium", "synthetic_crowded_oxonium.cif", 7,
        expected_element_totals={"C": 1, "O": 1, "H": 5},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-sf4-seesaw",
        "synthetic_sf4_seesaw.cif",
        5,
        expected_element_totals={"F": 4, "S": 1},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-methyl-rotor", "synthetic_methyl_rotor.cif", 5,
        expected_element_totals={"C": 1, "Cl": 1, "H": 3}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-bonded-assemblies", "synthetic_bonded_assemblies.cif", 2,
        expected_element_totals={"C": 2},
    ),
    CifCase(
        "synthetic-two-assemblies", "synthetic_two_assemblies.cif", 3,
        expected_element_totals={"H": 2, "O": 1},
        # coupled=True leaves one sound ordering; see CifCase.
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-water-orientation", "synthetic_water_orientation.cif", 3,
        expected_element_totals={"H": 2, "O": 1},
        # coupled=True leaves one sound ordering; see CifCase.
        minimum_random_replicas=1,
    ),
    CifCase(
        "forward-methane-i43m", "forward_methane_i43m.cif", 10,
        expected_element_totals={"C": 2, "H": 8},
        minimum_random_replicas=1,  # Ordered input has exactly one state.
    ),
    CifCase(
        "rigid-motion-methane", "rigid_motion_methane.cif", 10,
        expected_element_totals={"C": 2, "H": 8},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-kinematic-water-pair", "synthetic_kinematic_water_pair.cif", 6,
        expected_element_totals={"H": 4, "O": 2}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-face-crossing-triangle", "synthetic_face_crossing_triangle.cif", 3,
        expected_element_totals={"C": 3}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-conserved-carbonyl-pair", "synthetic_conserved_carbonyl_pair.cif", 4,
        expected_element_totals={"C": 2, "O": 2}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-face-crossing-water", "synthetic_face_crossing_water.cif", 3,
        expected_element_totals={"H": 2, "O": 1}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-face-crossing-methanol", "synthetic_face_crossing_methanol.cif", 2,
        expected_element_totals={"C": 1, "O": 1}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-periodic-methylene-chain",
        "synthetic_periodic_methylene_chain.cif", 2,
        expected_element_totals={"C": 2}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-periodic-carbon-layer",
        "synthetic_periodic_carbon_layer.cif", 2,
        expected_element_totals={"C": 2}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-periodic-chain-disordered-guest",
        "synthetic_periodic_chain_disordered_guest.cif", 3,
        expected_element_totals={"C": 2, "Cl": 1}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-two-pairs-inversion",
        "synthetic_two_pairs_inversion.cif", 8,
        expected_element_totals={"C": 2, "O": 2, "N": 4}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-self-image-ladder",
        "synthetic_self_image_ladder.cif", 2,
        expected_element_totals={"C": 2}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-zigzag-chain",
        "synthetic_zigzag_chain.cif", 2,
        expected_element_totals={"C": 2}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-mixed-zigzag-chain",
        "synthetic_mixed_zigzag_chain.cif", 3,
        expected_element_totals={"C": 2, "O": 1}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-chiral-methane",
        "synthetic_chiral_methane.cif", 5,
        expected_element_totals={"C": 1, "H": 1, "F": 1, "Cl": 1, "Br": 1},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-face-split-pair",
        "synthetic_face_split_pair.cif", 4,
        expected_element_totals={"C": 1, "O": 1, "N": 2}, minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-face-split-water",
        "synthetic_face_split_water.cif", 3,
        expected_element_totals={"O": 1, "H": 2}, minimum_random_replicas=1,
    ),
    # --- locked baseline (currently green on main) ---
    CifCase(
        "olex2-embedded-fcf", "olex2_embedded_fcf.cif", 1,
        expected_element_totals={"Cl": 1},
    ),
    CifCase(
        "NatComm-1", "NatComm-1.cif", 60,
        expected_element_totals={"C": 16, "Cd": 2, "H": 28, "N": 8, "S": 6},
    ),
    CifCase(
        "ammonium-sp-explicit-hm4", "ammonium_sp_explicit_hm4.cif", 176,
        expected_element_totals={"C": 24, "Cl": 12, "H": 80, "N": 12, "O": 48},
        expected_nh4_count=4,
    ),
    CifCase(
        "DAP-4", "DAP-4.cif", 336,
        expected_element_totals={"C": 48, "Cl": 24, "H": 144, "N": 24, "O": 96},
        expected_nh4_count=8,
        # coupled=True leaves one sound ordering; see CifCase.
        minimum_random_replicas=1,
    ),
    CifCase(
        "DAC-4", "DAC-4.cif", 39,
        expected_element_totals={"C": 6, "Cl": 3, "H": 18, "N": 3, "O": 9},
        expected_nh4_count=1,
    ),
    CifCase(
        "anhydrousCaffeine", "anhydrousCaffeine_CGD_2007_7_1406.cif", 480,
        expected_element_totals={"C": 160, "H": 200, "N": 80, "O": 40},
    ),
    CifCase(
        "anhydrousCaffeine2", "anhydrousCaffeine2_CGD_2007_7_1406.cif", 144,
        expected_element_totals={"C": 48, "H": 60, "N": 24, "O": 12},
    ),
    CifCase(
        "ZIF-4", "ZIF-4.cif", 368,
        expected_element_totals={"C": 120, "H": 152, "N": 72, "O": 8, "Zn": 16},
    ),
    CifCase(
        "TILPEN", "TILPEN.cif", 84,
        expected_element_totals={"C": 24, "Fe": 2, "H": 40, "N": 16, "O": 2},
    ),
    CifCase(
        "1-HTP", "1-HTP.cif", 102,
        expected_element_totals={"C": 30, "Fe": 2, "H": 48, "N": 16, "O": 6},
    ),
    # MAF-4: porous Zn-imidazolate framework, Zn(C4H5N2)2 . 2 H2O.  Its
    # ``C8 H14 N4 O2 Zn`` x Z=12 includes the water: 24 per cell, as do the O
    # occupancies (23.76), F(000) = 1632 (1702 with 31 water), the density
    # 1.067 and the formula weight 263.60.  The 369 atoms expected before were
    # the output of a resolver that kept every water site excluding no other.
    CifCase(
        "MAF-4", "MAF-4.cif", 348,
        expected_element_totals={"C": 96, "H": 168, "N": 48, "O": 24, "Zn": 12},
    ),
    CifCase(
        "DAN-2", "DAN-2.cif", 35,
        expected_element_totals={"C": 6, "H": 14, "K": 1, "N": 5, "O": 9},
    ),
    CifCase(
        "PAP-H4", "PAP-H4.cif", 656,
        expected_element_totals={"C": 80, "Cl": 48, "H": 288, "N": 48, "O": 192},
        expected_nh4_count=16,
    ),
    # 4-fluorophenethylammonium bromide.  The cation is encoded as
    # PART -1 on a mirror plane; SP-completion keeps both half-images,
    # snaps overlapping atoms, and removes/refits ghost hydrogens.  The
    # CIF formula_sum ``C6 H11 Br F N`` is wrong (phenethylammonium has
    # 8 C, not 6); the solver returns the chemically correct C8 cation.
    CifCase(
        "phenethylammonium-sp-p21m", "phenethylammonium_sp_p21m.cif", 88,
        expected_element_totals={"Br": 4, "C": 32, "F": 4, "H": 44, "N": 4},
        # The other states clash; main reached two by copying the reference.
        minimum_random_replicas=1,
    ),
    CifCase(
        "DAI-X1", "DAI-X1.cif", 112,
        expected_element_totals={"C": 12, "H": 52, "I": 6, "N": 4, "Na": 2, "O": 36},
    ),
    # ZIF-8: 40 orphan O atoms are solvent waters whose H atoms are not
    # refined in the CIF (labels O1S/O2S/O3S, where -S is SHELXL's
    # solvent suffix).  This is a CIF-side limitation, not a solver bug.
    CifCase(
        "ZIF-8", "ZIF-8.cif", 316, expected_defects=40,
        expected_element_totals={"C": 96, "H": 120, "N": 48, "O": 40, "Zn": 12},
    ),
    CifCase(
        "PAP-M5", "PAP-M5.cif", 296,
        expected_element_totals={"Ag": 8, "C": 40, "Cl": 24, "H": 112, "N": 16, "O": 96},
    ),
    CifCase(
        "DAP-O4", "DAP-O4.cif", 344,
        expected_element_totals={"C": 48, "Cl": 24, "H": 144, "N": 24, "O": 104},
        expected_nh4_count=8,
    ),
    # PAP-4: highly-disordered NH4+ at a special position (24 orientations).
    # Fixed by the chemistry-aware motif merge that ignores soft (geometric /
    # implicit_sp / valence_geometry) conflicts when reconstructing isolated
    # X(H)_n centres.  Full PAP-4 solve takes ~60 s on this machine.
    CifCase(
        "PAP-4", "PAP-4.cif", 304, timeout=180,
        expected_element_totals={"C": 32, "Cl": 24, "H": 128, "N": 24, "O": 96},
        expected_nh4_count=8,
    ),
    # DAI-4: two chemically equivalent NH4+ sites encoded with different CIF
    # styles (N1 implicit SHELX riding-H vs N4 explicit disorder_assembly
    # tags).  Regression guard for the "motif merge picks same-asym_id H
    # twice" bug where N1 sites were resolved as NH3 instead of NH4+.
    CifCase(
        "DAI-4", "DAI-4.cif", 336,
        expected_element_totals={"C": 48, "H": 144, "I": 24, "N": 24, "O": 96},
        expected_nh4_count=8,
        # coupled=True leaves one sound ordering; see CifCase.
        minimum_random_replicas=1,
    ),
    # DAP-7: hydrazinium/diaminopropane salt with 2 N per cation.  Checks
    # that the motif merge still handles multi-N cations correctly.  The
    # H1C protons sit on a 0.5-occupancy disorder pair (one proton per
    # hydrazinium); both N1-N1 cations must survive with a single H1C
    # each, giving 6×ClO4 + 2×C6H14N2 + 2×H5N2 = 88 atoms.
    CifCase(
        "DAP-7", "DAP-7.cif", 88,
        expected_element_totals={"C": 12, "Cl": 6, "H": 38, "N": 8, "O": 24},
    ),
    # overlap_ag_n: metal/ammonium site-occupancy disorder where Ag and N
    # sit at the exact same coordinates (dist=0).  The OVERLAP_SITE_THRESHOLD
    # fix ensures a geometric conflict edge is created despite _are_bonded
    # returning True for close metal-nonmetal pairs.  Ag must be excluded
    # from the optimal (N-dominant) replica.
    # Each of the 8 N sites outside the dabco carries NH4+, so 144 H (the
    # table used to record 132, with H2N and H3N fragments).  The listed H
    # positions on the inversion centres allow no better than a 75 degree
    # H-N-H angle, so only the composition is asserted.
    CifCase(
        "overlap-ag-n", "overlap_ag_n.cif", 336,
        expected_element_totals={"C": 48, "Cl": 24, "H": 144, "N": 24, "O": 96},
    ),
    # multisite_na_nh4: Na/NH4+ solid solution at two crystallographically
    # independent sites sharing the same disorder_group.  The solver must
    # split the group by asym_id so each site is an independent decision
    # (4 combinations for 2 sites x 2 choices in coupled mode).
    # Formula sum Na0.28 N2.72 with Z=8, and Na occupancies 4x0.21 + 4x0.36 =
    # 2.28: two Na in the cell, shared between the two sites, so 22 N. The 6
    # defects are the bare N atoms without H (CIF has no riding H for NH4+).
    CifCase(
        "multisite-na-nh4", "multisite_na_nh4.cif", 304, expected_defects=6,
        expected_element_totals={
            "C": 48, "Cl": 24, "H": 112, "N": 22, "Na": 2, "O": 96,
        },
    ),
    # NOKGIH01: nitroprusside with linkage disorder (NO isomerism).
    # formula_moiety = 'C5 Fe N6 O, 2(C4 H10 N O)'  Z=2, so C26 O6 per cell:
    # each Fe holds one NO and one CN, on symmetry-related positions.
    # coupled=True makes those two copies alike by definition and cannot give
    # this; see COUPLED_TOTALS.
    CifCase(
        "NOKGIH01", "NOKGIH01.cif", 90,
        expected_element_totals={"C": 26, "Fe": 2, "H": 40, "N": 16, "O": 6},
    ),
    CifCase(
        "kinematic-self-image-strain",
        "kinematic_self_image_strain.cif",
        1,
        expected_element_totals={"Na": 1},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-analytic-unsaturated-ring",
        "synthetic_analytic_unsaturated_ring.cif",
        16,
        expected_element_totals={"C": 6, "H": 8, "F": 2},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-ez-reference",
        "synthetic_ez_reference.cif",
        15,
        expected_element_totals={"C": 5, "H": 8, "Cl": 1, "N": 1},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-unsaturated-ring",
        "synthetic_unsaturated_ring.cif",
        15,
        expected_element_totals={"C": 5, "H": 8, "F": 1, "N": 1},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-substituted-heterocycle",
        "synthetic_substituted_heterocycle.cif",
        8,
        expected_element_totals={"C": 5, "N": 1, "F": 1, "H": 1},
        minimum_random_replicas=1,
    ),
    CifCase(
        "kinematic-symmetry-metric",
        "kinematic_symmetry_metric.cif",
        2,
        expected_element_totals={"C": 2},
        minimum_random_replicas=1,
    ),
    CifCase(
        "kinematic-bonded-image",
        "kinematic_bonded_image.cif",
        2,
        expected_element_totals={"C": 2},
        minimum_random_replicas=1,
    ),
    CifCase(
        "synthetic-face-crossing-formaldehyde",
        "synthetic_face_crossing_formaldehyde.cif",
        4,
        expected_element_totals={"C": 1, "H": 2, "O": 1},
        minimum_random_replicas=1,  # Ordered input has exactly one state.
    ),
    # Three-alternative assembly, independent two-alternative assembly and
    # one ordered molecule per asymmetric unit, two symmetry copies (P -1).
    CifCase(
        "decision-model-two-orbits",
        "decision_model_two_orbits.cif",
        14,
        expected_element_totals={"C": 4, "N": 4, "O": 6},
    ),
    # Orientational disorder of one ring: the nitrogen sits on either of two
    # para positions. The two positions are one choice, not two.
    CifCase(
        "orientation-pyridine-labelled",
        "orientation_pyridine_labelled.cif",
        22,
        expected_element_totals={"C": 10, "H": 10, "N": 2},
    ),
]


# coupled=True forces symmetry copies onto one orientation.  Where the CIF's
# occupancies need the copies to differ, its totals are those of the forced
# choice (and the call warns).
COUPLED_TOTALS: dict[str, dict[str, int]] = {
    "NOKGIH01": {"C": 28, "Fe": 2, "H": 40, "N": 16, "O": 4},
}


# coupled=True leaves these one state.
COUPLED_SINGLE_STATE = frozenset({"DAI-4", "DAP-4"})


def _expected_totals(case: CifCase, coupled: bool):
    if coupled and case.name in COUPLED_TOTALS:
        return COUPLED_TOTALS[case.name]
    return case.expected_element_totals


def _min_interatomic_distance(crystal) -> float:
    """Return the smallest pairwise atom-atom distance in the crystal.

    Uses ASE's ``neighbor_list`` with the crystal cell + PBC so that
    minimum-image contacts across periodic boundaries are picked up.
    Returns ``inf`` when the cutoff catches no neighbours (extremely
    sparse cell).
    """
    atoms = crystal.to_ase()
    distances = neighbor_list("d", atoms, cutoff=2.0)
    if len(distances) == 0:
        return float("inf")
    return float(np.min(distances))


def _assert_nh4_tetrahedral(mol, lattice, pbc, *, label: str) -> None:
    """Validate that an H4N1 fragment has reasonable tetrahedral geometry.

    The bond-length window (0.85-1.20 Å) is a generous covalent N-H
    range that accepts both the typical 1.00 Å neutron-refined value
    and the shorter X-ray riding-H placement.  The angle window
    (85-135°) accepts the ideal 109.5° tetrahedron with substantial
    crystal-field distortion while still rejecting linear or grossly
    pyramidal placements.
    """
    atoms = mol.to_ase()
    atoms.set_cell(lattice)
    atoms.set_pbc(pbc)
    symbols = atoms.get_chemical_symbols()
    n_indices = [i for i, s in enumerate(symbols) if s == "N"]
    h_indices = [i for i, s in enumerate(symbols) if s == "H"]
    assert len(n_indices) == 1, f"{label}: expected 1 N, got {len(n_indices)} ({symbols})"
    assert len(h_indices) == 4, f"{label}: expected 4 H, got {len(h_indices)} ({symbols})"

    n = n_indices[0]
    nh_distances = [atoms.get_distance(n, h, mic=True) for h in h_indices]
    bad_bonds = [d for d in nh_distances if not (0.85 <= d <= 1.20)]
    assert not bad_bonds, (
        f"{label}: N-H distances out of [0.85, 1.20] Å: "
        f"{[f'{d:.3f}' for d in nh_distances]}"
    )

    angles = []
    for i in range(4):
        for j in range(i + 1, 4):
            angles.append(atoms.get_angle(h_indices[i], n, h_indices[j], mic=True))
    bad_angles = [a for a in angles if not (85.0 <= a <= 135.0)]
    assert not bad_angles, (
        f"{label}: H-N-H angles out of [85, 135]° (ideal 109.5°): "
        f"{[f'{a:.1f}' for a in angles]}"
    )


# Atom counts alone do not show that a replica is a molecule.
HEAVY_CONTACT_FRACTION = 0.6


def _assert_no_heavy_overlap(crystals, context: str) -> None:
    for index, crystal in enumerate(crystals):
        atoms = crystal.to_ase()
        atoms = atoms[atoms.numbers > 1]
        symbols = atoms.get_chemical_symbols()
        first, second, distance = neighbor_list(
            "ijd",
            atoms,
            [HEAVY_CONTACT_FRACTION * get_atomic_radius(s) for s in symbols],
        )
        if len(distance):
            k = int(np.argmin(distance))
            raise AssertionError(
                f"{context}#{index}: {symbols[first[k]]}-{symbols[second[k]]} "
                f"{distance[k]:.3f} Å, under {HEAVY_CONTACT_FRACTION} of the "
                f"covalent radii ({len(distance) // 2} such pairs)"
            )


def _iter_nh4_fragments(crystal):
    """Yield molecules whose composition is exactly H4N1."""
    nh4_counter = Counter({"H": 4, "N": 1})
    for mol in crystal.molecules:
        if Counter(mol.get_chemical_symbols()) == nh4_counter:
            yield mol


def _element_totals(crystal) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for mol in crystal.molecules:
        totals.update(mol.get_chemical_symbols())
    return dict(totals)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve(path: str, coupled: bool = False):
    """Return (crystal, n_atoms, defects, formulas).

    `defects` counts both over-coordinated atoms (degree > MAX_COORD) and
    orphan atoms (degree 0 for elements that don't normally exist as
    isolated species).
    """
    crystal = solve(path, "optimal", coupled)[0]
    n_atoms = crystal.get_total_nodes()

    defects = 0
    formulas: list[str] = []
    for mol in crystal.molecules:
        symbols = mol.get_chemical_symbols()
        species = Counter(symbols)
        formulas.append("".join(f"{e}{species[e]}" for e in sorted(species)))
        graph = mol.graph
        for node in graph.nodes:
            elem = symbols[node] if node < len(symbols) else "?"
            limit = MAX_COORD.get(elem, 8)
            degree = graph.degree(node)
            if degree > limit:
                defects += 1
            elif degree == 0 and elem not in ISOLATED_OK:
                defects += 1
    return crystal, n_atoms, defects, Counter(formulas)


def _case_id(case: CifCase) -> str:
    return case.name


# ---------------------------------------------------------------------------
# Parametrised regression
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cif_data_dir() -> str:
    assert os.path.isdir(CIF_DATA_DIR), f"CIF data directory not found: {CIF_DATA_DIR}"
    return CIF_DATA_DIR


COUPLED = pytest.mark.parametrize("coupled", (False, True), ids=("default", "coupled"))


@COUPLED
@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_disorder_regression(case: CifCase, coupled: bool, cif_data_dir: str):
    """Optimal-mode regression: atom count, over-coordination, element
    totals, NH4 chemistry, and minimum interatomic contact."""
    if case.xfail_reason:
        pytest.xfail(case.xfail_reason)

    cif_path = os.path.join(cif_data_dir, case.cif)
    assert os.path.exists(cif_path), f"missing CIF fixture: {case.cif}"

    crystal, n_atoms, defects, formulas = _resolve(cif_path, coupled)

    if case.expected_atoms is not None:
        assert n_atoms == case.expected_atoms, (
            f"{case.name}: expected {case.expected_atoms} atoms, "
            f"got {n_atoms} (formulas={dict(formulas)})"
        )
    assert defects == case.expected_defects, (
        f"{case.name}: expected {case.expected_defects} defective "
        f"atoms (over-coord or orphan), got {defects}"
    )

    expected_totals = _expected_totals(case, coupled)
    if expected_totals is not None:
        actual_totals = _element_totals(crystal)
        assert actual_totals == dict(expected_totals), (
            f"{case.name}: per-element totals mismatch.\n"
            f"  expected: {dict(expected_totals)}\n"
            f"  actual:   {actual_totals}\n"
            f"  formulas: {dict(formulas)}"
        )

    if case.expected_nh4_count:
        nh4_fragments = list(_iter_nh4_fragments(crystal))
        assert len(nh4_fragments) == case.expected_nh4_count, (
            f"{case.name}: expected {case.expected_nh4_count} H4N1 fragments, "
            f"got {len(nh4_fragments)} (formulas={dict(formulas)})"
        )
        for idx, mol in enumerate(nh4_fragments):
            _assert_nh4_tetrahedral(
                mol,
                lattice=crystal.lattice,
                pbc=crystal.pbc,
                label=f"{case.name} NH4#{idx}",
            )

    d_min = _min_interatomic_distance(crystal)
    assert d_min >= case.min_interatomic_distance, (
        f"{case.name}: closest interatomic contact {d_min:.3f} Å is below "
        f"the {case.min_interatomic_distance:.2f} Å threshold; two disorder "
        f"alternatives may have been resolved on top of each other"
    )
    _assert_no_heavy_overlap([crystal], f"{case.name} optimal")


# ---------------------------------------------------------------------------
# Cross-mode consistency (random / enumerate vs optimal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["enumerate"])
@COUPLED
@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_disorder_replica_zero_matches_optimal(
    case: CifCase, method: str, coupled: bool, cif_data_dir: str
):
    """The first enumerate replica is the deterministic MWIS reference."""
    if case.xfail_reason:
        pytest.xfail(case.xfail_reason)

    cif_path = os.path.join(cif_data_dir, case.cif)
    assert os.path.exists(cif_path), f"missing CIF fixture: {case.cif}"

    crystals = solve(cif_path, method, coupled)
    assert crystals, f"{case.name}: {method} returned no replicas"

    _assert_matches_optimal(case, crystals[0], f"{case.name} {method}#0", coupled)
    _assert_no_heavy_overlap(crystals[:1], f"{case.name} {method}")


@COUPLED
@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_disorder_enumerate_all_replicas_match_optimal(
    case: CifCase, coupled: bool, cif_data_dir: str
):
    """Enumerate is deterministic: every returned replica must be optimal-equivalent."""
    if case.xfail_reason:
        pytest.xfail(case.xfail_reason)

    cif_path = os.path.join(cif_data_dir, case.cif)
    assert os.path.exists(cif_path), f"missing CIF fixture: {case.cif}"

    crystals = solve(cif_path, "enumerate", coupled)
    assert crystals, f"{case.name}: enumerate returned no replicas"

    for idx, crystal in enumerate(crystals):
        _assert_matches_optimal(case, crystal, f"{case.name} enumerate#{idx}", coupled)
    _assert_no_heavy_overlap(crystals, f"{case.name} enumerate")


@COUPLED
@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_disorder_random_replica_chemistry_validity(
    case: CifCase, coupled: bool, cif_data_dir: str
):
    """Random replicas may sample lower-occupancy populations, but
    must remain chemically valid: no broken NH4 motifs, no close contacts, and
    no severe atom-count collapse."""
    if case.xfail_reason:
        pytest.xfail(case.xfail_reason)

    cif_path = os.path.join(cif_data_dir, case.cif)
    assert os.path.exists(cif_path), f"missing CIF fixture: {case.cif}"

    crystals = solve(cif_path, "random", coupled)
    minimum = case.minimum_random_replicas
    if coupled and case.name in COUPLED_SINGLE_STATE:
        minimum = 1
    assert len(crystals) >= minimum, (
        f"{case.name}: random returned too few replicas"
    )

    for idx, crystal in enumerate(crystals):
        n_atoms = crystal.get_total_nodes()
        if case.expected_atoms is not None:
            min_atoms = int(case.expected_atoms * 0.85)
            assert n_atoms >= min_atoms, (
                f"{case.name} random#{idx}: atoms {n_atoms} below "
                f"the 85% chemistry-validity floor ({min_atoms})"
            )

        if case.expected_nh4_count:
            nh4_fragments = list(_iter_nh4_fragments(crystal))
            assert len(nh4_fragments) == case.expected_nh4_count, (
                f"{case.name} random#{idx}: NH4 count "
                f"{len(nh4_fragments)} != {case.expected_nh4_count}"
            )
            for nh4_idx, mol in enumerate(nh4_fragments):
                _assert_nh4_tetrahedral(
                    mol,
                    lattice=crystal.lattice,
                    pbc=crystal.pbc,
                    label=f"{case.name} random#{idx} NH4#{nh4_idx}",
                )

        d_min = _min_interatomic_distance(crystal)
        assert d_min >= case.min_interatomic_distance, (
            f"{case.name} random#{idx}: closest contact {d_min:.3f} Å "
            f"below the {case.min_interatomic_distance:.2f} Å threshold"
        )
    _assert_no_heavy_overlap(crystals, f"{case.name} random")


def _assert_matches_optimal(
    case: CifCase, crystal, context: str, coupled: bool
) -> None:
    """Strict optimal-equivalence assertion used by replica #0 and enumerate."""
    totals = _expected_totals(case, coupled)
    expected_totals = None if totals is None else dict(totals)

    n_atoms = crystal.get_total_nodes()
    if case.expected_atoms is not None:
        assert n_atoms == case.expected_atoms, (
            f"{context}: atoms {n_atoms} != optimal {case.expected_atoms}"
        )

    if expected_totals is not None:
        actual_totals = _element_totals(crystal)
        assert actual_totals == expected_totals, (
            f"{context}: totals {actual_totals} != {expected_totals}"
        )

    if case.expected_nh4_count:
        nh4_fragments = list(_iter_nh4_fragments(crystal))
        assert len(nh4_fragments) == case.expected_nh4_count, (
            f"{context}: NH4 count {len(nh4_fragments)} != "
            f"{case.expected_nh4_count}"
        )
        for nh4_idx, mol in enumerate(nh4_fragments):
            _assert_nh4_tetrahedral(
                mol,
                lattice=crystal.lattice,
                pbc=crystal.pbc,
                label=f"{context} NH4#{nh4_idx}",
            )

    d_min = _min_interatomic_distance(crystal)
    assert d_min >= case.min_interatomic_distance, (
        f"{context}: closest contact {d_min:.3f} Å below "
        f"the {case.min_interatomic_distance:.2f} Å threshold"
    )


# ---------------------------------------------------------------------------
# Targeted formula assertions (catch silent topology drift)
# ---------------------------------------------------------------------------


def test_synthetic_crowded_oxonium_topology(cif_data_dir: str):
    """Identify an anchored H-H overlap even when distance perception bonds it."""
    from ase import Atoms
    from ase.io import read
    from molcrys_kit.analysis import check_covalent_degree, check_intramolecular_overlap
    from molcrys_kit.structures import MolecularCrystal

    path = os.path.join(cif_data_dir, "synthetic_crowded_oxonium.cif")
    _, _, _, formulas = _resolve(path)
    assert formulas == Counter({"C1H5O1": 1})
    atoms = read(path, store_tags=True)
    names = list(atoms.info["_atom_site_label"])
    atoms.positions[names.index("HO1")] = [5.249, 4.912, 4.0]
    atoms += Atoms("H2", positions=[[8.5, 8.5, 8.5], [9.24, 8.5, 8.5]])
    atoms.set_array("molecule_index", np.array([0]*len(names) + [1, 1]))
    atoms.set_array("label", np.array(names + ["HA", "HB"]))
    crystal = MolecularCrystal.from_ase_atoms(atoms)
    labels = {r.global_index: r.label for r in crystal.get_site_records()}
    graph_edges = {
        frozenset((labels[b.left_global_index], labels[b.right_global_index]))
        for b in crystal.get_bond_records()
    }
    assert frozenset(("HC1", "HO1")) in graph_edges
    assert frozenset(("HA", "HB")) in graph_edges
    overlap = check_intramolecular_overlap(crystal)
    degree = check_covalent_degree(crystal)
    assert not overlap.passed
    clashes = overlap.details["contacts"]
    assert len(clashes) == 1
    assert {labels[i] for i in clashes[0]["pair"]} == {"HC1", "HO1"}
    assert clashes[0]["distance_A"] == pytest.approx(0.8977, abs=0.0002)
    assert {labels[h["atom"]] for h in degree.details["violations"]} == {"HC1", "HO1"}


@pytest.mark.parametrize(
    "cif,n_water",
    [("cod_1538173_ice_ih.cif", 4), ("cod_1567346_ice_vi.cif", 10)],
    ids=["ice-ih", "ice-vi"],
)
def test_cod_ice_topology(cif: str, n_water: int, cif_data_dir: str):
    """Every molecule of the ordered ice is one whole water."""
    crystal = generate_ordered_replicas_from_disordered_sites(
        os.path.join(cif_data_dir, cif), method="optimal"
    )[0]
    assert Counter(m.get_chemical_formula() for m in crystal.molecules) == {
        "H2O": n_water
    }


def test_synthetic_ice_part_topology(cif_data_dir):
    crystal = generate_ordered_replicas_from_disordered_sites(
        os.path.join(cif_data_dir, "synthetic_ice_part.cif")
    )[0]
    assert Counter(m.get_chemical_formula() for m in crystal.molecules) == {"H2O": 8}
    assert any("ice rules" in note for note in crystal.disorder_provenance.notes)


def test_synthetic_sf4_seesaw_topology(cif_data_dir: str):
    """The four fluorine vertices of the resolved molecule form a seesaw."""
    from molcrys_kit.analysis.shape import classify_shell

    path = os.path.join(cif_data_dir, "synthetic_sf4_seesaw.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 5
    assert formulas == Counter({"F4S1": 1})
    molecule = crystal.molecules[0]
    positions = np.asarray(molecule.get_positions())
    symbols = np.asarray(molecule.get_chemical_symbols())
    result = classify_shell(positions[symbols == "F"], center=positions[symbols == "S"][0])
    assert result["primary_label"] == "seesaw"


def test_synthetic_methyl_rotor_topology(cif_data_dir: str):
    from molcrys_kit.constants.config import KEY_OCCUPANCY

    path = os.path.join(cif_data_dir, "synthetic_methyl_rotor.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 5
    assert formulas == Counter({"C1Cl1H3": 1})
    assert Counter(crystal.to_ase().arrays[KEY_OCCUPANCY]) == Counter({1.0: 2, 0.5: 3})


def test_forward_methane_i43m_topology(cif_data_dir: str):
    """Special-site bonds retain two complete CH4 components."""
    path = os.path.join(cif_data_dir, "forward_methane_i43m.cif")
    _, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 10
    assert formulas == Counter({"C1H4": 2})


def test_rigid_motion_methane_topology(cif_data_dir: str):
    """Rigid coordinate changes preserve complete molecule formula counts."""
    from molcrys_kit.operations import rotate_molecule, translate_molecule

    path = os.path.join(cif_data_dir, "rigid_motion_methane.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 10
    assert formulas == Counter({"C1H4": 2})
    moved = translate_molecule(crystal, 0, [0.1, 0.0, 0.0])
    rotated = rotate_molecule(moved, 0, [0.0, 0.0, 1.0], 45.0)
    assert Counter(mol.get_chemical_formula() for mol in rotated.molecules) == Counter({"CH4": 2})


def test_synthetic_kinematic_water_pair_topology(cif_data_dir, tmp_path):
    from molcrys_kit.io.extxyz import read_extxyz, write_extxyz
    from molcrys_kit.kinematics import ContactPolicy, KinematicModel
    from molcrys_kit.operations import IntervalContactOptions, optimize_kinematic_path, path_from_states

    source = os.path.join(cif_data_dir, "synthetic_kinematic_water_pair.cif")
    crystal, _, _, formulas = _resolve(source)
    assert formulas == Counter({"H2O1": 2})
    model = KinematicModel.from_structure(crystal)
    state = model.reference_state()
    path = path_from_states(model, (state, state), contact_policy=ContactPolicy())
    result = optimize_kinematic_path(path, interval_contacts=IntervalContactOptions(.1, feasibility_only=True))
    assert result.solver.converged
    output = str(tmp_path / "water_path.extxyz")
    write_extxyz(result.path.to_crystal_frames(), output)
    for frame in read_extxyz(output, index=":"):
        assert Counter(mol.get_chemical_formula() for mol in frame.molecules) == Counter({"H2O": 2})


def test_synthetic_face_crossing_triangle_topology(cif_data_dir: str):
    """All three relative site images have to agree around a closed ring."""
    from molcrys_kit.operations import translate_molecule

    path = os.path.join(cif_data_dir, "synthetic_face_crossing_triangle.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 3
    assert formulas == Counter({"C3": 1})
    assert len(crystal.get_bond_records()) == 3
    assert crystal.get_connectivity_report().max_rank == 0

    repeated = crystal.get_supercell(2, 1, 1)
    moved = translate_molecule(repeated, 1, [0, 0.1, 0])
    assert Counter(bond.molecule_index for bond in moved.get_bond_records()) == {
        0: 3, 1: 3,
    }

    broken = crystal.copy()
    record = broken.molecules[0].info["bond_records"][0]
    record["right_image_shift"] = [1, 0, 0] + np.asarray(record["right_image_shift"])
    with pytest.raises(ValueError, match="inconsistent site images"):
        broken.get_site_records()


def test_synthetic_conserved_carbonyl_pair_topology(cif_data_dir):
    source = os.path.join(cif_data_dir, "synthetic_conserved_carbonyl_pair.cif")
    crystal, count, _, formulas = _resolve(source)
    assert count == 4
    assert formulas == Counter({"C1O1": 2})
    assert Counter(mol.get_chemical_formula() for mol in crystal.molecules) == Counter({"CO": 2})


def test_synthetic_face_crossing_water_topology(cif_data_dir: str):
    """Rotating a face-crossing molecule keeps its bond records on the atoms."""
    from molcrys_kit.operations import rotate_molecule_at_com

    path = os.path.join(cif_data_dir, "synthetic_face_crossing_water.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 3
    assert formulas == Counter({"H2O1": 1})
    assert any(
        record.right_image_shift != (0, 0, 0) for record in crystal.get_bond_records()
    )

    rotate_molecule_at_com(crystal.molecules[0], np.array([0.0, 0.0, 1.0]), 120.0)

    positions = crystal.molecules[0].get_positions()
    records = crystal.get_bond_records()
    assert len(records) == 2
    for record in records:
        np.testing.assert_allclose(
            record.vector_A,
            positions[record.right_local_index] - positions[record.left_local_index],
            atol=1e-8,
        )
        assert record.distance_A < 1.0


def test_synthetic_face_crossing_methanol_topology(cif_data_dir: str):
    """Hydrogens added to a molecule are bonded to the atoms they sit on."""
    from molcrys_kit.operations import add_hydrogens

    path = os.path.join(cif_data_dir, "synthetic_face_crossing_methanol.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 2
    assert formulas == Counter({"C1O1": 1})

    completed = add_hydrogens(crystal)

    (molecule,) = completed.molecules
    symbols = molecule.get_chemical_symbols()
    assert Counter(symbols) == Counter({"C": 1, "H": 4, "O": 1})
    assert molecule.graph.number_of_edges() == 5
    assert [molecule.graph.degree(i) for i, s in enumerate(symbols) if s == "H"] == [1] * 4
    assert len(completed.get_bond_records()) == 5
    # Bond images count from the sites reported with them.
    lattice = np.asarray(completed.lattice, dtype=float)
    sources = [
        np.asarray(site.cartesian_position_A) - np.asarray(site.image_shift) @ lattice
        for site in completed.get_site_records()
    ]
    for record in completed.get_bond_records():
        rebuilt = (
            sources[record.right_global_index]
            + np.asarray(record.right_image_shift) @ lattice
            - sources[record.left_global_index]
        )
        np.testing.assert_allclose(rebuilt, record.vector_A, atol=1e-8)


def test_synthetic_periodic_methylene_chain_topology(cif_data_dir: str):
    """A bond across a cell face counts towards both carbons' coordination."""
    from molcrys_kit.constants.config import KEY_BOND_RECORDS_INFO
    from molcrys_kit.operations import add_hydrogens
    from molcrys_kit.structures import MolecularCrystal

    path = os.path.join(cif_data_dir, "synthetic_periodic_methylene_chain.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 2
    assert formulas == Counter({"C2": 1})

    # An identity cell transform leaves the cached bond vector alone.
    (source,) = crystal.molecules
    (same,) = crystal.transform_cell(matrix=np.eye(3)).molecules
    np.testing.assert_allclose(
        same.graph.edges[0, 1]["vector"], source.graph.edges[0, 1]["vector"], atol=1e-8
    )

    completed = add_hydrogens(crystal)

    (molecule,) = completed.molecules
    assert Counter(molecule.get_chemical_symbols()) == Counter({"C": 2, "H": 4})
    # Two C-C contacts (one in the cell, one across it) and four C-H.
    assert len(completed.get_bond_records()) == 6

    # Both contacts now leave the stored positions. Only one can be kept
    # without the records, even though both join separate pieces.
    atoms = crystal.to_ase()
    atoms.positions[1] += 2 * atoms.cell[0]
    del atoms.info[KEY_BOND_RECORDS_INFO]
    with pytest.warns(UserWarning, match="1 periodic contact"):
        finite = MolecularCrystal.from_ase_atoms(atoms)
    (bond,) = finite.get_bond_records()
    assert bond.distance_A == pytest.approx(crystal.get_bond_records()[0].distance_A)
    assert any(finite.molecules[0].graph.edges[0, 1]["image_shift"])


def test_synthetic_periodic_carbon_layer_topology(cif_data_dir: str):
    """A supercell of a sheet stays one sheet, with three contacts per atom."""
    path = os.path.join(cif_data_dir, "synthetic_periodic_carbon_layer.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 2
    assert formulas == Counter({"C2": 1})

    supercell = crystal.get_supercell(2, 2, 1)

    (sheet,) = supercell.molecules
    assert sheet.get_chemical_formula() == "C8"
    assert len(supercell.get_bond_records()) == 12
    assert [sheet.graph.degree(i) for i in range(8)] == [3] * 8


def test_synthetic_periodic_chain_disordered_guest_topology(cif_data_dir: str):
    """Replicas that differ only in a guest still make one chain."""
    path = os.path.join(
        cif_data_dir, "synthetic_periodic_chain_disordered_guest.cif"
    )
    _, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 3
    assert formulas == Counter({"C2": 1, "Cl1": 1})

    replicas = generate_ordered_replicas_from_disordered_sites(
        path, generate_count=2, method="random", random_seed=0
    )
    replicas = [r[0] if isinstance(r, tuple) else r for r in replicas]
    supercell = assemble_replica_supercell(replicas, (2, 1, 1), [0, 1])

    formulas = Counter(m.get_chemical_formula() for m in supercell.molecules)
    assert formulas == Counter({"C4": 1, "Cl": 2})
    assert len(supercell.get_bond_records()) == 4


def test_synthetic_two_pairs_inversion_topology(cif_data_dir: str, tmp_path):
    """The asymmetric-unit export keeps the bond of every molecule."""
    from molcrys_kit.io.cif import read_mol_crystal
    from molcrys_kit.io.output import write_cif_asu
    from molcrys_kit.structures import MolecularCrystal

    path = os.path.join(cif_data_dir, "synthetic_two_pairs_inversion.cif")
    _, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 8
    assert formulas == Counter({"C1O1": 2, "N2": 2})

    # Every standalone ASU copy starts with local bond endpoints. The final
    # crystal must number the copies independently before validating images.
    expanded = MolecularCrystal.from_cif(path, use_asu_first=True)
    bonds = expanded.get_bond_records()
    assert {b.molecule_index for b in bonds} == set(range(4))
    assert sorted(b.distance_A for b in bonds) == pytest.approx([1.10, 1.10, 1.13, 1.13])
    endpoints = [i for b in bonds for i in (b.left_global_index, b.right_global_index)]
    assert sorted(endpoints) == list(range(8))

    crystal = read_mol_crystal(path)
    target = tmp_path / "asu.cif"
    write_cif_asu(crystal, str(target), symmetry=crystal.metadata["crystal_symmetry"])

    rows = target.read_text(encoding="utf-8")
    assert "  C1 O1 1.130000" in rows
    assert "  N1 N2 1.100000" in rows


def test_synthetic_face_split_pair_topology(cif_data_dir: str):
    """A molecule that ASE wraps across a face keeps its bond into a supercell."""
    from molcrys_kit.chemistry.annotation import annotate_chemistry
    from molcrys_kit.constants.config import KEY_ATOM_ID
    from molcrys_kit.io.cif import read_mol_crystal
    from molcrys_kit.structures import MolecularCrystal

    path = os.path.join(cif_data_dir, "synthetic_face_split_pair.cif")
    _, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 4
    assert formulas == Counter({"C1O1": 1, "N2": 1})

    crystal = read_mol_crystal(path)
    annotate_chemistry(crystal)
    atoms = crystal.to_ase()
    contiguous = atoms.positions.copy()
    atoms.wrap()
    assert not np.allclose(atoms.positions, contiguous)
    restored = MolecularCrystal.from_ase_atoms(atoms)
    for molecule in restored.molecules:
        (bond,) = molecule.chemical_entity.bonds
        ids = [str(value) for value in molecule.arrays[KEY_ATOM_ID]]
        first, second = ids.index(bond.atom1_id), ids.index(bond.atom2_id)
        vector = molecule.positions[second] - molecule.positions[first]
        vector = vector + np.asarray(bond.atom2_image_shift) @ restored.lattice
        assert np.linalg.norm(vector) == pytest.approx(1.1, abs=1e-6)

    supercell = restored.get_supercell(2, 1, 1)

    assert Counter(m.get_chemical_formula() for m in supercell.molecules) == Counter(
        {"CO": 2, "N2": 2}
    )
    assert [round(r.distance_A, 3) for r in supercell.get_bond_records()] == [1.1] * 4


def test_synthetic_face_split_water_topology(cif_data_dir: str):
    """A water that ASE wraps across a face keeps both bonds."""
    from ase import Atoms

    from molcrys_kit.constants.config import KEY_BOND_RECORDS_INFO
    from molcrys_kit.io.cif import read_mol_crystal
    from molcrys_kit.structures import MolecularCrystal

    path = os.path.join(cif_data_dir, "synthetic_face_split_water.cif")
    _, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 3
    assert formulas == Counter({"H2O1": 1})

    # Bonds perceived from geometry, as for any structure that is not a CIF.
    flat = read_mol_crystal(path).to_ase()
    crystal = MolecularCrystal.from_ase(
        Atoms(flat.get_chemical_symbols(), flat.positions, cell=flat.cell, pbc=True)
    )
    atoms = crystal.to_ase()
    assert KEY_BOND_RECORDS_INFO not in atoms.info
    contiguous = atoms.positions.copy()
    atoms.wrap()
    assert not np.allclose(atoms.positions, contiguous)
    restored = MolecularCrystal.from_ase_atoms(atoms)

    assert Counter(m.get_chemical_formula() for m in restored.molecules) == Counter(
        {"H2O": 1}
    )
    lengths = sorted(round(r.distance_A, 3) for r in restored.get_bond_records())
    assert lengths == [0.854, 0.943]
    # A second read uses the saved records. Its graph must keep the same
    # short edges even though the caller's atoms are still far apart.
    again = MolecularCrystal.from_ase_atoms(restored.to_ase())
    assert sorted(
        round(data["distance"], 3)
        for _, _, data in again.molecules[0].graph.edges(data=True)
    ) == lengths

    # Only the shorter, direct O-H is below the reduced distance threshold.
    reduced = MolecularCrystal.from_ase_atoms(atoms, bond_scale=0.7)
    assert [round(r.distance_A, 3) for r in reduced.get_bond_records()] == [0.854]


def test_synthetic_self_image_ladder_topology(cif_data_dir: str):
    """Bonds of atoms with their own images follow a reordered cell basis."""
    from molcrys_kit.chemistry.annotation import annotate_chemistry
    from molcrys_kit.io.cif import read_mol_crystal
    from molcrys_kit.structures import MolecularCrystal

    path = os.path.join(cif_data_dir, "synthetic_self_image_ladder.cif")
    _, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 2
    assert formulas == Counter({"C2": 1})

    crystal = read_mol_crystal(path)
    annotate_chemistry(crystal)
    atoms = crystal.to_ase()
    atoms.set_cell(atoms.cell.array[[1, 2, 0]], scale_atoms=False)
    restored = MolecularCrystal.from_ase_atoms(atoms)

    (molecule,) = restored.molecules
    entity = molecule.chemical_entity
    own = [b for b in entity.bonds if b.atom1_id == b.atom2_id]
    assert [np.abs(b.atom2_image_shift).tolist() for b in own] == [[0, 0, 1]] * 2
    assert np.abs(entity.translation_generators).tolist() == [[0, 0, 1]]
    supercell = restored.get_supercell(1, 1, 3)
    assert Counter(m.get_chemical_formula() for m in supercell.molecules) == Counter(
        {"C6": 1}
    )
    lengths = Counter(round(r.distance_A, 3) for r in supercell.get_bond_records())
    assert lengths == Counter({1.45: 6, 1.5: 3})


def test_reoriented_ladder_topology(cif_data_dir: str):
    """The rotated self contacts count periods in the new stacking direction."""
    from molcrys_kit.chemistry import annotate_chemistry
    from molcrys_kit.io.cif import read_mol_crystal
    from molcrys_kit.operations import reorient_crystal

    crystal = read_mol_crystal(os.path.join(cif_data_dir, "synthetic_self_image_ladder.cif"))
    annotate_chemistry(crystal)
    with pytest.warns(UserWarning, match="chemistry"):
        result, info = reorient_crystal(crystal, (1, 0, 0))
    assert Counter(m.get_chemical_formula() for m in result.molecules) == {"C2": 1}
    assert result.chemistry is None
    assert result.molecules[0].chemical_entity is None
    assert crystal.chemistry is not None
    own = [r for r in result.get_bond_records() if r.left_local_index == r.right_local_index]
    assert len(own) == 2
    for bond in own:
        assert np.abs(bond.right_image_shift).tolist() == [0, 0, 1]
        np.testing.assert_allclose(
            bond.vector_A, bond.right_image_shift @ info.rotated_lattice, atol=1e-8
        )


def test_synthetic_zigzag_chain_topology(cif_data_dir: str):
    """Chemistry of a chain follows a change of basis made by transform_cell."""
    from molcrys_kit.chemistry.annotation import annotate_chemistry
    from molcrys_kit.constants.config import KEY_ATOM_ID
    from molcrys_kit.io.cif import read_mol_crystal

    path = os.path.join(cif_data_dir, "synthetic_zigzag_chain.cif")
    _, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 2
    assert formulas == Counter({"C2": 1})

    crystal = read_mol_crystal(path)
    annotate_chemistry(crystal)
    result = crystal.transform_cell(matrix=[[0, 1, 0], [0, 0, 1], [1, 0, 0]])

    (molecule,) = result.molecules
    entity = molecule.chemical_entity
    assert np.abs(entity.translation_generators).tolist() == [[0, 0, 1]]
    ids = [str(value) for value in molecule.arrays[KEY_ATOM_ID]]
    lengths = []
    for bond in entity.bonds:
        first, second = ids.index(bond.atom1_id), ids.index(bond.atom2_id)
        vector = molecule.positions[second] - molecule.positions[first]
        vector = vector + np.asarray(bond.atom2_image_shift) @ result.lattice
        lengths.append(round(float(np.linalg.norm(vector)), 3))
    expected = sorted(round(r.distance_A, 3) for r in result.get_bond_records())
    assert sorted(lengths) == expected
    # The public records count images in the new basis as the entity does.
    sites = [
        np.asarray(s.cartesian_position_A) - np.asarray(s.image_shift) @ result.lattice
        for s in result.get_site_records()
    ]
    for record in result.get_bond_records():
        rebuilt = (
            sites[record.right_global_index]
            + np.asarray(record.right_image_shift) @ result.lattice
            - sites[record.left_global_index]
        )
        np.testing.assert_allclose(rebuilt, record.vector_A, atol=1e-8)
    supercell = result.get_supercell(1, 1, 3)
    assert Counter(m.get_chemical_formula() for m in supercell.molecules) == Counter(
        {"C6": 1}
    )


def test_synthetic_chiral_methane_topology(cif_data_dir: str):
    """A reflection mirrors the stored parity of a stereocentre, a rotation keeps it."""
    from dataclasses import replace

    from molcrys_kit.chemistry.annotation import annotate_chemistry
    from molcrys_kit.io.cif import read_mol_crystal
    from molcrys_kit.operations import transform_crystal_fractional
    from molcrys_kit.structures.symmetry import FractionalAffineOperation

    path = os.path.join(cif_data_dir, "synthetic_chiral_methane.cif")
    _, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 5
    assert formulas == Counter({"Br1C1Cl1F1H1": 1})

    crystal = read_mol_crystal(path)
    annotate_chemistry(crystal)
    molecule = crystal.molecules[0]
    entity = molecule.chemical_entity
    molecule.chemical_entity = replace(
        entity,
        atoms=tuple(
            replace(atom, stereochemistry="@") if atom.element == "C" else atom
            for atom in entity.atoms
        ),
    )
    crystal._set_chemistry(
        replace(crystal.chemistry, components=(molecule.chemical_entity,))
    )

    def parity(structure):
        found = {
            atom.stereochemistry
            for atom in structure.molecules[0].chemical_entity.atoms
            if atom.stereochemistry
        }
        assert found == {
            atom.stereochemistry
            for atom in structure.chemistry.components[0].atoms
            if atom.stereochemistry
        }
        return found.pop()

    turn = FractionalAffineOperation(np.diag([-1, -1, 1]), np.zeros(3))
    inversion = FractionalAffineOperation(-np.eye(3), np.zeros(3))
    mirror = FractionalAffineOperation(np.diag([1, 1, -1]), np.zeros(3))
    assert parity(transform_crystal_fractional(crystal, turn)) == "@"
    for operation in (inversion, mirror):
        image = transform_crystal_fractional(crystal, operation)
        assert parity(image) == "@@"
        assert parity(transform_crystal_fractional(image, operation)) == "@"


def test_synthetic_mixed_zigzag_chain_topology(cif_data_dir: str):
    """The (100) surface cuts the C2 to O1 contact between adjacent cells."""
    from molcrys_kit.io.cif import read_mol_crystal
    from molcrys_kit.operations import generate_topological_slab

    path = os.path.join(cif_data_dir, "synthetic_mixed_zigzag_chain.cif")
    source = read_mol_crystal(path)
    assert Counter(m.get_chemical_formula() for m in source.molecules) == {"C2O": 1}
    assert source.get_connectivity_report().max_rank == 1
    with pytest.warns(UserWarning, match="end at the slab surfaces"):
        cut = generate_topological_slab(source, (1, 0, 0), layers=3)
    assert Counter(m.get_chemical_formula() for m in cut.molecules) == {"C6O3": 1}
    assert cut.get_connectivity_report().max_rank == 0
    assert cut.metadata["slab_dangling_bonds"] == 2


def test_synthetic_zigzag_chain_contacts_topology(cif_data_dir: str):
    """Symmetry moves, slabs and replica assembly keep the bonds of a chain."""
    from molcrys_kit.chemistry.annotation import annotate_chemistry
    from molcrys_kit.io.cif import read_mol_crystal
    from molcrys_kit.operations import (
        assemble_replica_supercell,
        build_symmetry_path_plan,
        generate_topological_slab,
        interpolate_symmetry_path,
        transform_crystal_fractional,
    )
    from molcrys_kit.structures import MolecularCrystal
    from molcrys_kit.structures.symmetry import FractionalAffineOperation

    path = os.path.join(cif_data_dir, "synthetic_zigzag_chain.cif")
    crystal = read_mol_crystal(path)
    annotate_chemistry(crystal)

    def lengths(structure):
        return sorted(round(r.distance_A, 3) for r in structure.get_bond_records())

    def formulas(structure):
        return Counter(m.get_chemical_formula() for m in structure.molecules)

    assert lengths(crystal) == [1.505, 1.505]

    inversion = FractionalAffineOperation(-np.eye(3), np.array([0.3, 0.1, 0.0]))
    assert lengths(transform_crystal_fractional(crystal, inversion)) == [1.505] * 2
    # Exchanging the equivalent carbon sites realizes this inversion as a
    # slide. The two parallel contacts must keep their individual images.
    plan = build_symmetry_path_plan(crystal, inversion)
    match = plan.provenance.correspondence.molecule_matches[0]
    np.testing.assert_array_equal(match.atom_correspondence.source_to_target, [1, 0])
    np.testing.assert_allclose(match.proper_rotation, np.eye(3), atol=1e-10)
    initial = crystal.get_bond_records()
    for frame in interpolate_symmetry_path(plan, n_images=3):
        rows = frame.get_bond_records()
        assert [b.right_image_shift for b in rows] == [
            b.right_image_shift for b in initial
        ]
        np.testing.assert_allclose(
            [b.vector_A for b in rows], [b.vector_A for b in initial], atol=1e-10
        )

    along = generate_topological_slab(crystal, (0, 0, 1), layers=2)
    assert formulas(along) == Counter({"C2": 2})
    assert lengths(along) == [1.505] * 4
    with pytest.warns(UserWarning, match="end at the slab surfaces"):
        across = generate_topological_slab(crystal, (1, 0, 0), layers=3)
    assert formulas(across) == Counter({"C6": 1})
    assert lengths(across) == [1.505] * 5
    assert across.metadata["slab_dangling_bonds"] == 2

    assembled = assemble_replica_supercell([crystal, crystal.copy()], (2, 1, 1), [0, 1])
    restored = MolecularCrystal.from_ase_atoms(assembled.to_ase())
    assert formulas(restored) == Counter({"C4": 1})
    assert lengths(restored) == [1.505] * 4


def test_synthetic_periodic_chain_guest_removal_topology(cif_data_dir: str):
    """Removing a guest keeps the contacts of the chain beside it."""
    from molcrys_kit.operations import generate_vacancy

    path = os.path.join(
        cif_data_dir, "synthetic_periodic_chain_disordered_guest.cif"
    )
    crystal, _, _, formulas = _resolve(path)
    assert formulas == Counter({"C2": 1, "Cl1": 1})
    chain = [r for r in crystal.get_bond_records() if r.distance_A > 0]

    result = generate_vacancy(crystal, [{"species_id": "Cl_1", "count": 1}])

    assert Counter(m.get_chemical_formula() for m in result.molecules) == Counter(
        {"C2": 1}
    )
    assert sorted(r.distance_A for r in result.get_bond_records()) == pytest.approx(
        sorted(r.distance_A for r in chain)
    )
    assert len(chain) == 2


def test_olex2_embedded_fcf_topology(cif_data_dir: str):
    """An embedded FCF data block must not hide the structural CIF block."""
    cif = os.path.join(cif_data_dir, "olex2_embedded_fcf.cif")
    assert os.path.exists(cif), "olex2_embedded_fcf.cif fixture not found"

    _, n_atoms, _, formulas = _resolve(cif)
    assert n_atoms == 1
    assert formulas == Counter({"Cl1": 1})


def test_natcomm1_topology(cif_data_dir: str):
    """NatComm-1 should resolve into 2 organic cations + 1 Cd-thiocyanate cluster.

    The earlier expectation of "6 separate SCN units" was wrong: SCN groups
    bridge Cd centres, so the Cd-thiocyanate framework is one connected
    cluster (Cd2(SCN)6 -> formula C6Cd2N6S6 in this representation).
    """
    cif = os.path.join(cif_data_dir, "NatComm-1.cif")
    assert os.path.exists(cif), "NatComm-1.cif fixture not found"

    _, n_atoms, _, formulas = _resolve(cif)
    assert n_atoms == 60
    assert formulas.get("C5H14N1", 0) == 2, f"organic cation count wrong: {formulas}"
    assert formulas.get("C6Cd2N6S6", 0) == 1, (
        f"expected one bridged Cd2(SCN)6 cluster: {formulas}"
    )


def test_ammonium_sp_explicit_hm4_topology(cif_data_dir: str):
    cif = os.path.join(cif_data_dir, "ammonium_sp_explicit_hm4.cif")
    assert os.path.exists(cif), "ammonium_sp_explicit_hm4.cif fixture not found"

    _, n_atoms, _, formulas = _resolve(cif)
    assert n_atoms == 176
    assert formulas.get("Cl1O4", 0) == 12
    assert formulas.get("H4N1", 0) == 4
    assert formulas.get("C6H16N2", 0) == 4


def test_dap4_topology(cif_data_dir: str):
    cif = os.path.join(cif_data_dir, "DAP-4.cif")
    assert os.path.exists(cif), "DAP-4.cif fixture not found"

    _, n_atoms, _, formulas = _resolve(cif)
    assert n_atoms == 336
    assert formulas.get("C6H14N2", 0) == 8
    assert formulas.get("Cl1O4", 0) == 24
    # Each ammonium must have exactly 4 H (not 3 as in the pre-fix regression).
    assert formulas.get("H4N1", 0) == 8, (
        f"Expected 8 × NH4+ (H4N1), got: {dict(formulas)}"
    )


def test_dai4_topology(cif_data_dir: str):
    """DAI-4: both implicit-tagged (N1) and explicit-tagged (N4) NH4+ sites
    must resolve to H4N1.

    This is the primary regression guard for the motif-merge bug where
    the greedy loop picked 3× H1D (same asym_id) for N1, producing NH3
    instead of NH4+.
    """
    cif = os.path.join(cif_data_dir, "DAI-4.cif")
    assert os.path.exists(cif), "DAI-4.cif fixture not found"

    _, n_atoms, _, formulas = _resolve(cif)
    assert n_atoms == 336, f"Expected 336 atoms, got {n_atoms}"
    assert formulas.get("C6H14N2", 0) == 8, (
        f"Expected 8 × C6H14N2 cation, got: {dict(formulas)}"
    )
    assert formulas.get("I1O4", 0) == 24, (
        f"Expected 24 × IO4- anion, got: {dict(formulas)}"
    )
    # This is the key assertion: all 8 ammonium sites (4 N1 + 4 N4) must
    # have 4 H each.  Before the fix, N1 sites were resolved as H3N1 (NH3).
    assert formulas.get("H4N1", 0) == 8, (
        f"Expected 8 × NH4+ (H4N1), got: {dict(formulas)} — "
        "likely the same-asym_id greedy regression"
    )


def test_dap7_topology(cif_data_dir: str):
    """DAP-7: diaminopropane/hydrazinium salt.

    Checks the chemically correct stoichiometry: 6 perchlorate anions, 2
    diaminopropanediium cations (C6H14N2), and 2 mono-protonated
    hydrazinium cations (H5N2 each, with one of the two 0.5-occupancy
    H1C protons surviving per cation).
    """
    cif = os.path.join(cif_data_dir, "DAP-7.cif")
    assert os.path.exists(cif), "DAP-7.cif fixture not found"

    _, n_atoms, _, formulas = _resolve(cif)
    assert n_atoms == 88, f"Expected 88 atoms, got {n_atoms}"
    assert formulas.get("Cl1O4", 0) == 6, (
        f"Expected 6 × ClO4- anion, got: {dict(formulas)}"
    )
    assert formulas.get("C6H14N2", 0) == 2, (
        f"Expected 2 × C6H14N2 dication, got: {dict(formulas)}"
    )
    # Hydrazinium cation: monoprotonated N2H5+ (5 H across the 2 N atoms).
    assert formulas.get("H5N2", 0) == 2, (
        f"Expected 2 × H5N2+ hydrazinium cation, got: {dict(formulas)}"
    )


def test_dap7_no_unphysical_proton_split(cif_data_dir: str):
    """DAP-7: every enumerated/random replica must give 2 × H5N2+.

    The two hydrazinium cations are independent decision components, each
    with two mutually-exclusive H1C alternatives.  A regression in the
    implicit-SP conflict edges or the rigid-body splitter could merge
    both cations into a single component (producing N2H6 + N2H4) or
    drop the conflict edge altogether (producing N2H6 × 2).  Walk every
    enumerated alternative and every random sample and refuse anything
    that is not exactly H5N2 × 2.
    """
    cif = os.path.join(cif_data_dir, "DAP-7.cif")
    assert os.path.exists(cif), "DAP-7.cif fixture not found"

    forbidden = {"H4N2", "N2H4", "H6N2", "N2H6"}
    expected_hydrazinium = 2

    for method, count in (("enumerate", 8), ("random", 16)):
        crystals = generate_ordered_replicas_from_disordered_sites(
            cif,
            generate_count=count,
            method=method,
            random_seed=0,
        )
        assert crystals, f"{method}: no replicas returned"
        for replica_idx, crystal in enumerate(crystals):
            moiety = Counter()
            for mol in crystal.molecules:
                ce = Counter(mol.get_chemical_symbols())
                key = "".join(
                    f"{el}{ce[el]}" if ce[el] != 1 else el
                    for el in sorted(ce)
                )
                moiety[key] += 1
            unphysical = forbidden & set(moiety)
            assert not unphysical, (
                f"{method} replica {replica_idx}: forbidden hydrazinium "
                f"moiety {unphysical} present in {dict(moiety)}"
            )
            assert moiety.get("H5N2", 0) == expected_hydrazinium, (
                f"{method} replica {replica_idx}: expected "
                f"{expected_hydrazinium}× H5N2+, got {dict(moiety)}"
            )


@pytest.mark.xdist_group("DAP-O4.cif-optimal-0")
def test_dapo4_topology(cif_data_dir: str):
    """DAP-O4: Fm-3c (IT 226), 8 diaminopropane dications + 24 perchlorate.

    Regression guard for the graph-invariant pre-check: before the fix,
    VF2 isomorphism on the large (>50-node) perchlorate molecular graphs
    (from disorder-connected bond perception) ran in O(N!) time and hung
    indefinitely.
    """
    cif = os.path.join(cif_data_dir, "DAP-O4.cif")
    assert os.path.exists(cif), "DAP-O4.cif fixture not found"

    _, n_atoms, _, formulas = _resolve(cif)
    assert n_atoms == 344
    # The dication C6H14N2O (diaminopropanol) carries its own hydroxyl
    # O; this is the cation moiety from the CIF, not a perchlorate O.
    assert formulas.get("C6H14N2O1", 0) == 8, (
        f"Expected 8 × C6H14N2O1 dication, got: {dict(formulas)}"
    )
    assert formulas.get("Cl1O4", 0) == 24, (
        f"Expected 24 × ClO4- anion, got: {dict(formulas)}"
    )
    assert formulas.get("H4N1", 0) == 8, (
        f"Expected 8 × NH4+ (H4N1), got: {dict(formulas)}"
    )


def test_overlap_ag_n_no_ag_in_optimal(cif_data_dir: str):
    """Ag/N at the same site: Ag (occ=0.18) must be excluded from optimal."""
    cif = os.path.join(cif_data_dir, "overlap_ag_n.cif")
    assert os.path.exists(cif), "overlap_ag_n.cif fixture not found"

    _, n_atoms, _, formulas = _resolve(cif)
    assert n_atoms == 336
    # NH4+ on all 8 ammonium sites (Hill notation as built by _resolve).
    assert formulas["H4N1"] == 8, dict(formulas)
    # Ag must not appear in the optimal replica (N is higher occupancy)
    ag_count = sum(v for k, v in formulas.items() if "Ag" in k)
    assert ag_count == 0, f"Ag should be excluded from optimal, got: {dict(formulas)}"


def test_multisite_na_nh4_enumerate_count(cif_data_dir: str):
    """Na/NH4+ at 2 independent sites (coupled).

    ``enumerate`` keeps the element totals of its first replica; the other three
    Na/N choices have other totals.  It used to return ``optimal`` four times.
    """
    cif = os.path.join(cif_data_dir, "multisite_na_nh4.cif")
    assert os.path.exists(cif), "multisite_na_nh4.cif fixture not found"

    replicas = generate_ordered_replicas_from_disordered_sites(
        cif, method="enumerate", generate_count=10, coupled=True,
    )
    assert len(replicas) == 1


def test_synthetic_water_orientation_topology():
    from collections import Counter
    path = os.path.join(CIF_DATA_DIR, "synthetic_water_orientation.cif")
    for method in ("optimal", "random", "enumerate"):
        crystals = generate_ordered_replicas_from_disordered_sites(
            path, generate_count=3, method=method, random_seed=7,
            strict_formula=True,
        )
        assert crystals
        for crystal in crystals:
            assert Counter(m.get_chemical_formula() for m in crystal.molecules) == Counter({"H2O": 1})


def test_synthetic_two_assemblies_topology():
    from collections import Counter
    path = os.path.join(CIF_DATA_DIR, "synthetic_two_assemblies.cif")
    for method in ("optimal", "random", "enumerate"):
        crystals = generate_ordered_replicas_from_disordered_sites(
            path, generate_count=3, method=method, random_seed=7, strict_formula=True
        )
        assert crystals
        for crystal in crystals:
            assert Counter(m.get_chemical_formula() for m in crystal.molecules) == Counter({"H2O": 1})


def test_synthetic_bonded_assemblies_topology():
    from collections import Counter
    path = os.path.join(CIF_DATA_DIR, "synthetic_bonded_assemblies.cif")
    crystals = generate_ordered_replicas_from_disordered_sites(
        path, method="enumerate", generate_count=10,
        strict_formula=True, independent_assemblies=True,
    )
    assert len(crystals) == 4
    for crystal in crystals:
        assert Counter(m.get_chemical_formula() for m in crystal.molecules) == Counter({"C2": 1})


def test_synthetic_analytic_unsaturated_ring_topology(cif_data_dir: str):
    """The synthetic equal-bond reference keeps its atom and bond declarations."""
    from molcrys_kit.io.cif import read_mol_crystal

    filename = os.path.join(cif_data_dir, "synthetic_analytic_unsaturated_ring.cif")
    crystal, n_atoms, defects, formulas = _resolve(filename)
    assert n_atoms == 16 and defects == 0
    assert formulas == Counter({"C6F2H8": 1})
    assert crystal.pbc == (True, True, True)
    reference = read_mol_crystal(filename)
    assert len(reference.molecules) == 1
    molecule = reference.molecules[0]
    entity = molecule.chemical_entity
    assert entity is not None and len(entity.bonds) == 16
    assert len([bond for bond in entity.bonds if bond.order == 2.0]) == 1
    points = molecule.positions[:6]
    np.testing.assert_allclose(
        np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1),
        np.full(6, 1.4),
        atol=1e-10,
        rtol=0,
    )


def test_synthetic_face_crossing_formaldehyde_topology(cif_data_dir: str):
    """Annotated bond images do not count a cell-face crossing twice."""
    from molcrys_kit.io.cif import read_mol_crystal

    filename = os.path.join(
        cif_data_dir, "synthetic_face_crossing_formaldehyde.cif"
    )
    _, n_atoms, defects, formulas = _resolve(filename)
    assert n_atoms == 4 and defects == 0
    assert formulas == Counter({"C1H2O1": 1})

    reference = read_mol_crystal(filename)
    records = reference.get_bond_records()
    assert any(record.right_image_shift != (0, 0, 0) for record in records)
    site_ids = {s.global_index: s.site_id for s in reference.get_site_records()}
    recorded = {
        (site_ids[r.left_global_index], site_ids[r.right_global_index]): r.vector_A
        for r in records
    }
    entity = reference.molecules[0].chemical_entity
    assert sorted(bond.order for bond in entity.bonds) == [1.0, 1.0, 2.0]
    for bond in entity.bonds:
        np.testing.assert_allclose(
            entity.embedding.vector(
                bond.atom1_id, bond.atom2_id, bond.atom2_image_shift
            ),
            recorded[bond.atom1_id, bond.atom2_id],
            atol=1e-8,
            rtol=0,
        )


def test_synthetic_ez_reference_topology(cif_data_dir: str):
    """The constructed stereochemistry reference retains its formula."""
    import networkx as nx

    crystal, n_atoms, defects, formulas = _resolve(
        os.path.join(cif_data_dir, "synthetic_ez_reference.cif")
    )
    assert n_atoms == 15
    assert defects == 0
    assert formulas == Counter({"C5Cl1H8N1": 1})
    assert crystal.pbc == (True, True, True)
    graph = crystal.molecules[0].get_graph()
    assert graph.number_of_edges() == 15
    assert sorted(map(len, nx.cycle_basis(graph))) == [6]


def test_synthetic_unsaturated_ring_topology(cif_data_dir: str):
    """The constructed, explicitly typed ring keeps its molecular formula."""
    crystal, n_atoms, defects, formulas = _resolve(
        os.path.join(cif_data_dir, "synthetic_unsaturated_ring.cif")
    )
    assert n_atoms == 15
    assert defects == 0
    assert formulas == Counter({"C5F1H8N1": 1})
    assert crystal.pbc == (True, True, True)


def test_synthetic_substituted_heterocycle_topology(cif_data_dir: str):
    """A constructed crystal retains formula, cycle invariants and identity."""
    from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
    from molcrys_kit.kinematics import constraint_residuals
    from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
    from molcrys_kit.operations.kinematic_bridge import crystal_frames_from_path
    from molcrys_kit.operations.kinematic_path import interpolate_kinematic

    crystal, n_atoms, defects, formulas = _resolve(
        os.path.join(cif_data_dir, "synthetic_substituted_heterocycle.cif")
    )
    assert n_atoms == 8
    assert defects == 0
    assert formulas == Counter({"C5F1H1N1": 1})
    assert crystal.pbc == (True, True, True)
    ring = build_ring_model(crystal, RingPolicy(range(6), stereo_centers=(0,)))
    model = ring.model
    reference = model.reference_state()
    assert (
        len([item for item in model.invariants if item.name.startswith("ring_bond_")])
        == 6
    )
    assert not any(
        item.violated()
        for item in constraint_residuals(model, reference, model.invariants)
    )
    assert np.allclose(model.forward(reference), model.view.positions, atol=1e-12)
    path = interpolate_kinematic(model, reference, reference, n_images=2)
    assert validate_kinematic_path(path).accepted
    frames = crystal_frames_from_path(path)
    for frame in frames:
        assert frame.pbc == crystal.pbc
        assert np.allclose(frame.lattice, crystal.lattice, atol=1e-12)
        assert tuple(frame.to_ase().arrays["mck_atom_id"]) == model.atom_ids


def test_kinematic_symmetry_metric_topology(cif_data_dir: str):
    """The same C2 topology cannot make an anisotropic cell admit x/y swap."""
    from molcrys_kit.kinematics import (
        CellPolicy,
        KinematicModel,
        SymmetryCouplingConstraint,
        constraint_residuals,
    )

    crystal, n_atoms, _, formulas = _resolve(
        os.path.join(cif_data_dir, "kinematic_symmetry_metric.cif")
    )
    assert n_atoms == 2
    assert formulas == Counter({"C2": 1})
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.1))
    swap = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    constraint = SymmetryCouplingConstraint(
        pairs=(), operation=(swap, np.zeros(3)), tolerance=1e-6
    )
    reference = model.reference_state()
    assert not constraint_residuals(model, reference, (constraint,))[0].violated()
    values = reference.as_array()
    values[model.layout.slice_for("cell")][0] = 0.02
    assert constraint_residuals(model, model.state_from_array(values), (constraint,))[
        0
    ].violated()


def test_kinematic_self_image_strain_topology(cif_data_dir: str):
    """An isolated Na site has a cell-dependent self-image distance."""
    from molcrys_kit.kinematics import (
        CellPolicy,
        DistanceConstraint,
        KinematicModel,
        constraint_jacobian,
        tangent_slices,
    )

    crystal, n_atoms, defects, formulas = _resolve(
        os.path.join(cif_data_dir, "kinematic_self_image_strain.cif")
    )
    assert n_atoms == 1
    assert defects == 0
    assert formulas == Counter({"Na1": 1})
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=0.2))
    atom = model.atom_ids[0]
    constraint = DistanceConstraint(atom, atom, 1e-8, target=10.0, image_shift=(1, 0, 0))
    reference = model.reference_state()
    assert constraint.residual(model, reference) == pytest.approx([0.0], abs=1e-12)
    cell = tangent_slices(model)["cell"]
    assert constraint_jacobian(model, reference, constraint)[0, cell] == pytest.approx(
        [10, 0, 0, 0, 0, 0], abs=1e-12
    )


def test_kinematic_bonded_image_topology(cif_data_dir: str):
    """A bonded C2 molecule remains whole while its periodic image collides."""
    from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
    from molcrys_kit.kinematics import CellPolicy, KinematicModel
    from molcrys_kit.operations.kinematic_path import interpolate_kinematic

    path = os.path.join(cif_data_dir, "kinematic_bonded_image.cif")
    crystal, n_atoms, _, formulas = _resolve(path)
    assert n_atoms == 2
    assert formulas == Counter({"C2": 1})
    model = KinematicModel.from_structure(crystal, cell=CellPolicy(max_strain=2.0))
    values = model.reference_state().as_array()
    values[model.layout.slice_for("cell")][0] = np.log(2.6 / 8.0)
    state = model.state_from_array(values)
    path = interpolate_kinematic(model, state, state, n_images=2)
    contact = validate_kinematic_path(path).check("periodic_contact")
    assert not contact.passed
    assert contact.worst_value == pytest.approx(1.2, abs=1e-8)


def test_decision_model_two_orbits_topology(cif_data_dir: str):
    """Every replica keeps one whole molecule per disordered assembly copy."""
    path = os.path.join(cif_data_dir, "decision_model_two_orbits.cif")
    expected = Counter({"CO": 2, "N2": 2, "CO2": 2})
    for coupled, n_replicas in ((True, 6), (False, 36)):
        crystals = generate_ordered_replicas_from_disordered_sites(
            path, method="enumerate", generate_count=0, coupled=coupled
        )
        assert len(crystals) == n_replicas
        for crystal in crystals:
            assert (
                Counter(m.get_chemical_formula() for m in crystal.molecules)
                == expected
            )


def _molecule_formulas(crystal) -> list[str]:
    formulas = []
    for molecule in crystal.molecules:
        counts = Counter(molecule.get_chemical_symbols())
        formulas.append("".join(f"{element}{counts[element]}" for element in sorted(counts)))
    return sorted(formulas)


# Generous covalent cutoffs for the synthetic ring (C-C/C-N 1.39 A, C-H 1.08 A).
_RING_BOND_MAX_A = 1.6
_XH_BOND_MAX_A = 1.25


def _assert_pyridine_rings(crystal) -> None:
    """Each molecule is one six-membered ring with one N and five CH.

    A formula check alone would accept a ring whose atoms are right but whose
    hydrogens sit on the wrong atoms. This walks the heavy-atom ring and
    counts the hydrogens bonded to every ring atom.
    """
    assert len(crystal.molecules) == 2
    for molecule in crystal.molecules:
        symbols = molecule.get_chemical_symbols()
        positions = np.asarray(molecule.get_positions(), dtype=float)
        heavy = [index for index, symbol in enumerate(symbols) if symbol != "H"]
        hydrogens = [index for index, symbol in enumerate(symbols) if symbol == "H"]
        assert sorted(symbols[index] for index in heavy) == ["C"] * 5 + ["N"]
        neighbours = {
            index: [
                other
                for other in heavy
                if other != index
                and np.linalg.norm(positions[index] - positions[other]) < _RING_BOND_MAX_A
            ]
            for index in heavy
        }
        assert all(len(linked) == 2 for linked in neighbours.values())
        # One closed walk through all six heavy atoms: a single ring.
        walk, previous, current = [heavy[0]], None, heavy[0]
        while True:
            step = [item for item in neighbours[current] if item != previous]
            previous, current = current, step[0]
            if current == walk[0]:
                break
            walk.append(current)
        assert len(walk) == 6
        for index in heavy:
            attached = sum(
                np.linalg.norm(positions[index] - positions[hydrogen]) < _XH_BOND_MAX_A
                for hydrogen in hydrogens
            )
            assert attached == (0 if symbols[index] == "N" else 1)


@pytest.mark.parametrize("coupled", (False, True))
def test_orientation_pyridine_labelled_topology(coupled: bool) -> None:
    """Every replica keeps two pyridines; no ring becomes benzene or a diazine.

    With PART labels the nitrogen at one position and the CH at the other
    belong to one alternative, so a ring cannot take carbon at both positions
    or nitrogen at both.
    """
    path = os.path.join(CIF_DATA_DIR, "orientation_pyridine_labelled.cif")
    replicas = generate_ordered_replicas_from_disordered_sites(
        filepath=path, generate_count=0, method="enumerate", coupled=coupled
    )
    assert len(replicas) == (2 if coupled else 4)
    for replica in replicas:
        assert _molecule_formulas(replica) == ["C5H5N1", "C5H5N1"]
        _assert_pyridine_rings(replica)
    optimal = generate_ordered_replicas_from_disordered_sites(
        filepath=path, generate_count=1, method="optimal"
    )
    assert _molecule_formulas(optimal[0]) == ["C5H5N1", "C5H5N1"]
    _assert_pyridine_rings(optimal[0])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Without disorder labels the two ring positions are solved as independent "
        "choices and the hydrogens do not follow their carbon, so replicas contain "
        "benzene plus a diazine or rings with a wrong hydrogen count. The cell-level "
        "composition check passes because the element totals are unchanged. "
        "Tracked in #98."
    ),
)
def test_orientation_pyridine_unlabelled_topology() -> None:
    """Label-free target: the same input without PART labels must give the same rings."""
    path = os.path.join(CIF_DATA_DIR, "orientation_pyridine_unlabelled.cif")
    replicas = generate_ordered_replicas_from_disordered_sites(
        filepath=path, generate_count=0, method="enumerate"
    )
    assert replicas
    for replica in replicas:
        assert _molecule_formulas(replica) == ["C5H5N1", "C5H5N1"]
        _assert_pyridine_rings(replica)
