"""Real CIFs with substitutional or linkage disorder, and what they imply.

Every number is read from the CIF named in the comment (atom site occupancy,
PART, EXYZ, moiety), never from the resolver.  Where the file does not settle
something (the correlation between two places) nothing is asserted about it.

The linkage-isomer files come from the Crystallography Open Database and are
not part of the repository; they are read from ``TRUTH_COD_DIR`` and skipped
when absent.
"""

from __future__ import annotations

import os
from pathlib import Path

from model import Case, Exactly, place

_DATA = Path(__file__).resolve().parents[1] / "data" / "cif"
_BENCH = Path(os.environ.get("TRUTH_BENCH_DIR", "/home/claude/bench/cif"))
_COD = Path(os.environ.get("TRUTH_COD_DIR", "/home/claude/truth_work/cod"))


def _f(*labels):
    return labels


def _case(name, path, places, draws=60, **options):
    return Case(name, str(path), tuple(places), draws=draws, **options)


def _no2(name, major, minor, p, q, a=("N1", "O1", "O2"), b=("N1A", "O1A", "O2A")):
    return place(name, **{major: (p, *a), minor: (q, *b)})


def _bench_cases():
    cases = []
    # 7061190: PART 1/2 with EXYZ Rb1 K1 and Rb2 K2; FVAR-tied occupancies
    # 0.908/0.092 and 0.593/0.407; moiety 'C3 K0.498 N8 O Rb1.502', Z = 2.
    cases.append(_case("7061190_K_Rb", _BENCH / "7061190.cif", [
        place("M1", Rb=(0.908, "Rb1"), K=(0.092, "K1")),
        place("M2", Rb=(0.593, "Rb2"), K=(0.407, "K2"))],
        independent=("M1", "M2"), notes=("approximate",)))
    # 7005249: moiety '..., 1.56[B F4], 0.44[Cl O4]'; two anion sites at
    # 0.77/0.23 (PART 1 A / 2 B) and 0.79/0.21 (C / D).
    cases.append(_case("7005249_BF4_ClO4", _BENCH / "7005249.cif", [
        place("S1", BF4=(0.77, "B34", "F35", "F36", "F37", "F38"),
              ClO4=(0.23, "Cl34", "O35", "O36", "O37", "O38")),
        place("S2", BF4=(0.79, "B39", "F40", "F41", "F42", "F43"),
              ClO4=(0.21, "Cl39", "O40", "O41", "O42", "O43"))],
        independent=("S1", "S2"), notes=("approximate",)))
    # 2224473: moiety '2.5(Cl O4 -), 1.5(N O3 -)', Z = 2; the shared site is
    # Cl 0.25 (PART 1) / N 0.75 (PART 2) on a general position (4 images).
    cases.append(_case("2224473_ClO4_NO3", _BENCH / "2224473.cif", [
        place("S", ClO4=(0.25, "Cl2", "O5", "O6", "O7", "O8"),
              NO3=(0.75, "N11", "O12", "O13", "O14"))],
        independent=("S",)))
    # 4035562: CF3 (C6 F1-F3, PART 1) 0.95, I1 (PART 2) 0.05; formula
    # 'C21.95 H33 F2.85 I0.05 O7', Z = 4.
    cases.append(_case("4035562_CF3_I", _BENCH / "4035562.cif", [
        place("R", CF3=(0.95, "C6", "F1", "F2", "F3"), I=(0.05, "I1"))],
        independent=("R",), notes=("approximate",)))
    # 2021086: assembly B, PART 3 (N1A C4A) 0.45 / PART 4 (C4B N1B) 0.55,
    # EXYZ N1A C4B and N1B C4A: one N per ring at one of two positions.
    # Assembly A is a CF3 rotamer 0.7/0.3.
    cases.append(_case("2021086_C_N_flip", _BENCH / "2021086.cif", [
        place("ring", A=(0.45, "N1A", "C4A"), B=(0.55, "N1B", "C4B")),
        place("CF3", A=(0.7, "F2A", "F3A", "F1A"), B=(0.3, "F2B", "F3B", "F1B"))],
        independent=("ring",), any_mix=("ring", "CF3")))
    # 2311732: PART 1 (N1A N2A C13A) 0.53, PART 2 (N1B N2B C13B) 0.47.
    cases.append(_case("2311732_hydrazone_flip", _BENCH / "2311732.cif", [
        place("CNN", A=(0.53, "N1A", "H1A", "N2A", "C13A", "H13A"),
              B=(0.47, "N1B", "H1B", "N2B", "C13B", "H13B"))],
        independent=("CNN",), any_mix=("CNN",)))
    # 2018932: thiophene flip 0.845/0.155 and CF3 rotamer 0.569/0.431, both
    # written as assembly A but refined with their own free variables.
    cases.append(_case("2018932_thiophene_S_C", _BENCH / "2018932.cif", [
        place("ring", A=(0.845, "S1", "C9", "H9", "C10", "H10", "C11", "H11"),
              B=(0.155, "S1A", "C9A", "H9A", "C10A", "H10A", "C11A", "H11A")),
        place("CF3", A=(0.569, "C25", "F1", "F2", "F3"),
              B=(0.431, "C25A", "F1A", "F2A", "F3A"))],
        any_mix=("ring", "CF3")))
    # 7063843: PART 1 0.709 / PART 2 0.291 is one cation flip that exchanges
    # the S and Se positions; moiety 'C10 H12 S6 Se2, Cl O4'.
    cases.append(_case("7063843_S_Se_flip", _BENCH / "7063843.cif", [
        place("cation",
              A=(0.709, "Se1A", "Se2A", "S3", "S4", "C4A", "C5A", "C9A", "C10A"),
              B=(0.291, "Se1B", "Se2B", "S3B", "S4B", "C4B", "C5B", "C9B", "C10B"))],
        any_mix=("cation",)))
    # 2206865: Cl1 (PART 1) and S1 (PART 2) share a site at 0.5; moiety
    # 'C22 H30 Cl O4 P S': each P holds one Cl and one S.
    cases.append(_case("2206865_Cl_S", _BENCH / "2206865.cif", [
        place("X", Cl=(0.5, "Cl1"), S=(0.5, "S1"))],
        rules=(Exactly(("X",), "Cl", centre="P1"),), draws=40))
    return cases


def _test_data_cases():
    cases = []
    # multisite_na_nh4: EXYZ Na1 N3 (0.21/0.79) and Na2 N4 (0.36/0.64), 4
    # images each.  The moiety writes N without H, so NH4 hydrogens are absent.
    cases.append(_case("multisite_na_nh4", _DATA / "multisite_na_nh4.cif", [
        place("M1", Na=(0.21, "Na1"), N=(0.79, "N3")),
        place("M2", Na=(0.36, "Na2"), N=(0.64, "N4"))],
        independent=("M1", "M2"), notes=("approximate", "missing_h"), draws=40))
    # NOKGIH01: moiety 'C5 Fe N6 O, 2(C4 H10 N O)'.  Shared site PART A1
    # (O5 N6, NO) / PART A2 (C9 N13, CN) at 0.5: one NO per Fe.  Cation
    # assembly B 0.714 / 0.286.
    cases.append(_case("NOKGIH01_NO_CN", _DATA / "NOKGIH01.cif", [
        place("ligand", NO=(0.5, "N6", "O5"), CN=(0.5, "C9", "N13")),
        place("cation",
              major=(0.714, "N1", "C1", "C2", "C3", "C4", "O1"),
              minor=(0.286, "N1A", "C1A", "C2A", "C3A", "C4A", "O1A"))],
        rules=(Exactly(("ligand",), "NO", centre="Fe1"),), any_mix=("cation",)))
    # IQUHUY: PART 1 (N1, C8) / PART 2 (C4, N2) at 0.5, N1/C4 and C8/N2 on the
    # same coordinates: each molecule has one N and one C at the two ends.
    cases.append(_case("IQUHUY_C_N", _DATA / "forward" / "IQUHUY.cif", [
        place("ends", one=(0.5, "N1", "C8"), two=(0.5, "C4", "N2"))],
        any_mix=("ends",)))
    return cases


def _cod_cases():
    """Ground-state nitro / nitrito mixtures (one NO2 ligand per site)."""
    def cod(number):
        return _COD / f"{number}.cif"

    cases = [
        # 7017730: assembly B, PART 3 0.828 / PART 4 0.172.
        _case("7017730_NO2", cod(7017730), [
            _no2("L", "a", "b", 0.828, 0.172)], independent=("L",),
            notes=("approximate",)),
        # 7020108: PART 1/2/3 at 0.748 / 0.160 / 0.091 (sum 0.999).
        _case("7020108_NO2_three", cod(7020108), [
            place("L", a=(0.748, "N1", "O1", "O2"), b=(0.160, "N1A", "O1A", "O2A"),
                  c=(0.091, "N1B", "O1B", "O2B"))], independent=("L",)),
        # 7020110: PART 1 0.54 / PART 2 0.46 (slow file, few draws).
        _case("7020110_NO2", cod(7020110), [_no2("L", "a", "b", 0.54, 0.46)],
              draws=12),
        # 7131029 / 7131030: complementary occupancies without PART.
        *[_case(f"{number}_NO2_nopart", cod(number), [
            place("L", a=(p, "N3a", "O5a", "O6a"), b=(1 - p, "N3b", "O5b", "O6b"))],
            independent=("L",)) for number, p in ((7131029, 0.889), (7131030, 0.47))],
        # 7216709: three independent ligands, PART 1/2, 3/4, 5/6.
        _case("7216709_NO2_three_sites", cod(7216709), [
            _no2("L1", "a", "b", 0.107, 0.893),
            _no2("L2", "a", "b", 0.678, 0.322, ("N11", "O11", "O12"),
                 ("N11A", "O11A", "O12A")),
            _no2("L3", "a", "b", 0.122, 0.878, ("N21", "O21", "O22"),
                 ("N21A", "O21A", "O22A"))], independent=("L1", "L2", "L3")),
        # 7229109 / 7229115: two and three PARTs.
        _case("7229109_NO2", cod(7229109), [
            _no2("L", "a", "b", 0.443, 0.557, ("N1_a", "O1_a", "O2_a"),
                 ("N1A_b", "O1A_b", "O2A_b"))], independent=("L",)),
        _case("7229115_NO2_three", cod(7229115), [
            place("L", a=(0.430, "N1_a", "O1_a", "O2_a"),
                  b=(0.398, "N1A_b", "O1A_b", "O2A_b"),
                  c=(0.172, "N1B_c", "O1B_c", "O2B_c"))], independent=("L",)),
    ]
    return cases


def real_cases() -> list:
    cases = _bench_cases() + _test_data_cases() + _cod_cases()
    # A case whose file is absent is skipped by the tests, and listed as such.
    return cases
