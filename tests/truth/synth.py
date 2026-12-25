"""Synthetic disordered CIFs built from known ordered structures.

Every file superposes complete molecules in known proportions, so the atoms of
each occupant, the conserved entity and all probabilities are known exactly.
All cells are P1 (independent positions) unless stated, so each row is one site.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from model import Case, Exactly, place

_OPS = {
    "P1": ["x, y, z"],
    "P222": ["x, y, z", "-x, -y, z", "-x, y, -z", "x, -y, -z"],
}


class Cif:
    def __init__(self, cell, group="P1", moiety=None, z=1, oxidation=None):
        self.cell, self.group, self.moiety, self.z = cell, group, moiety, z
        self.oxidation = oxidation
        self.rows, self.count = [], {}

    def add(self, element, xyz, occ=1.0, part=".", assembly="."):
        self.count[element] = self.count.get(element, 0) + 1
        label = f"{element}{self.count[element]}"
        self.rows.append((label, element, np.asarray(xyz, float), occ, part, assembly))
        return label

    def write(self, path: Path) -> str:
        sums = {}
        for _, element, _, occ, _, _ in self.rows:
            sums[element] = sums.get(element, 0.0) + occ * len(_OPS[self.group]) / self.z
        lines = [f"data_{path.stem}"]
        lines += [f"_cell_length_{a} {v}" for a, v in zip("abc", self.cell)]
        lines += [f"_cell_angle_{a} 90" for a in ("alpha", "beta", "gamma")]
        lines += [f"_space_group_name_H-M_alt '{self.group.replace('P', 'P ')}'"]
        lines += [f"_cell_formula_units_Z {self.z}"]
        lines += [
            "_chemical_formula_sum '"
            + " ".join(f"{e}{round(n, 4):g}" for e, n in sorted(sums.items()))
            + "'"
        ]
        if self.moiety:
            lines += [f"_chemical_formula_moiety '{self.moiety}'"]
        if self.oxidation:
            lines += ["loop_", "_atom_type_symbol", "_atom_type_oxidation_number"]
            lines += [f"{e} {n}" for e, n in self.oxidation.items()]
        lines += ["loop_", "_space_group_symop_operation_xyz"]
        lines += [f"'{op}'" for op in _OPS[self.group]]
        lines += ["loop_", "_atom_site_label", "_atom_site_type_symbol"]
        lines += [f"_atom_site_fract_{a}" for a in "xyz"]
        lines += ["_atom_site_occupancy", "_atom_site_disorder_assembly",
                  "_atom_site_disorder_group"]
        for label, element, xyz, occ, part, assembly in self.rows:
            f = xyz / self.cell
            lines.append(
                f"{label} {element} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f} "
                f"{occ:.4f} {assembly} {part}"
            )
        path.write_text("\n".join(lines) + "\n")
        return str(path)


def _origins(n):
    return [np.array([4.0 + 9.0 * (i % 2), 4.0 + 9.0 * (i // 2), 4.0]) for i in range(n)]


def _box(n):
    return np.array([18.0, 9.0 * ((n + 1) // 2), 9.0])


def _ring(radius, k):
    return np.array([np.cos(k * np.pi / 3), np.sin(k * np.pi / 3), 0.0]) * radius


def _tetrahedron(centre, length=0.9):
    for v in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        yield centre + np.array(v) / np.sqrt(3) * length


def _part(flag, i, group):
    return dict(part=group, assembly="ABCDEFGH"[i]) if flag else {}


# -- a) single mixed positions -------------------------------------------------


def na_nh4(tmp, p, with_h=True, parts=False, units=4):
    cif = Cif(_box(units), z=units, moiety=f"Cl, {p:g}(Na), {1 - p:g}(H4 N)")
    places = []
    for i, o in enumerate(_origins(units)):
        na = cif.add("Na", o, p, **_part(parts, i, 1))
        nh4 = [cif.add("N", o, 1 - p, **_part(parts, i, 2))]
        if with_h:
            nh4 += [cif.add("H", h, 1 - p, **_part(parts, i, 2)) for h in _tetrahedron(o)]
        cif.add("Cl", o + [3.2, 0, 0])
        places.append(place(f"M{i}", Na=(p, na), NH4=(1 - p, *nh4)))
    tag = f"na{int(100 * p)}_nh4" + ("" if with_h else "_noH") + ("_part" if parts else "")
    return Case(
        tag, cif.write(tmp / f"{tag}.cif"), tuple(places),
        independent=tuple(pl.name for pl in places),
        notes=() if with_h else ("missing_h",),
    )


def br_cl_aryl(tmp, q, units=4):
    cif = Cif(_box(units), z=units, moiety=f"C6 H5 Br{q:g} Cl{1 - q:g}")
    places = []
    for i, o in enumerate(_origins(units)):
        for k in range(6):
            cif.add("C", o + _ring(1.39, k))
            if k:
                cif.add("H", o + _ring(2.34, k))
        br = cif.add("Br", o + _ring(1.39 + 1.90, 0), q)
        cl = cif.add("Cl", o + _ring(1.39 + 1.74, 0), 1 - q)
        places.append(place(f"X{i}", Br=(q, br), Cl=(1 - q, cl)))
    tag = f"br{int(100 * q)}_cl_aryl"
    return Case(tag, cif.write(tmp / f"{tag}.cif"), tuple(places),
                independent=tuple(pl.name for pl in places))


def n_o_two_positions(tmp, p, units=4):
    """Piperazine / morpholine / dioxane: two ring positions, each NH or O."""
    cif = Cif(_box(units), z=units,
              moiety=f"C4 H{8 + 2 * p:g} N{2 * p:g} O{2 - 2 * p:g}")
    places, names = [], []
    for i, o in enumerate(_origins(units)):
        for k in (1, 2, 4, 5):
            c = o + _ring(1.45, k)
            cif.add("C", c)
            for dz in (0.95, -0.95):
                cif.add("H", c + _ring(0.5, k) + [0, 0, dz])
        pair = []
        for j, k in enumerate((0, 3)):
            x = o + _ring(1.45, k)
            n = cif.add("N", x, p)
            h = cif.add("H", o + _ring(2.45, k), p)
            oxygen = cif.add("O", x, 1 - p)
            places.append(place(f"X{i}{j}", NH=(p, n, h), O=(1 - p, oxygen)))
            pair.append(f"X{i}{j}")
        names.append(tuple(pair))
    tag = f"n{int(100 * p)}_o_two_positions"
    rules, independent = (), tuple(pl.name for pl in places)
    if abs(p - 0.5) < 1e-6:
        # One N and one O per molecule add up to integers: conserved there.
        rules = tuple(Exactly(pair, "O") for pair in names)
        independent = ()
    return Case(tag, cif.write(tmp / f"{tag}.cif"), tuple(places), rules=rules,
                independent=independent)


# -- b) linkage isomers ----------------------------------------------------------

_AXES = [np.array(v, float) for v in
         ((0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]


def no_on(tmp, q, parts, units=4):
    cif = Cif(_box(units), z=units, moiety="Cl4 Fe N O")
    places = []
    for i, o in enumerate(_origins(units)):
        cif.add("Fe", o)
        for axis in _AXES[2:]:
            cif.add("Cl", o + 2.3 * axis)
        inner, outer = o + 1.70 * _AXES[0], o + 2.85 * _AXES[0]
        no = (cif.add("N", inner, q, **_part(parts, i, 1)),
              cif.add("O", outer, q, **_part(parts, i, 1)))
        on = (cif.add("O", inner, 1 - q, **_part(parts, i, 2)),
              cif.add("N", outer, 1 - q, **_part(parts, i, 2)))
        places.append(place(f"L{i}", NO=(q, *no), ON=(1 - q, *on)))
    tag = f"no_on_{int(100 * q)}" + ("_part" if parts else "_nopart")
    return Case(tag, cif.write(tmp / f"{tag}.cif"), tuple(places),
                independent=tuple(pl.name for pl in places))


def nitrosyl_sphere(tmp, mixed, units=2):
    """[Fe(CN)5(NO)]: ``mixed`` of the six positions share CN and NO."""
    w = 1.0 / mixed
    cif = Cif(np.array([22.0, 11.0, 11.0]), z=units, moiety="C5 Fe N6 O")
    places, rules = [], []
    for i in range(units):
        o = np.array([5.5 + 11.0 * i, 5.5, 5.5])
        cif.add("Fe", o)
        names = []
        for j, axis in enumerate(_AXES):
            inner, outer = o + 1.85 * axis, o + 3.0 * axis
            if j >= mixed:
                cif.add("C", inner)
                cif.add("N", outer)
                continue
            cn = (cif.add("C", inner, 1 - w), cif.add("N", outer, 1 - w))
            no = (cif.add("N", inner, w), cif.add("O", outer, w))
            places.append(place(f"F{i}L{j}", NO=(w, *no), CN=(1 - w, *cn)))
            names.append(f"F{i}L{j}")
        rules.append(Exactly(tuple(names), "NO"))
    tag = f"nitrosyl_{mixed}_positions"
    return Case(tag, cif.write(tmp / f"{tag}.cif"), tuple(places), rules=tuple(rules))


# -- c) flips ----------------------------------------------------------------


def amide_flip(tmp, q, units=4):
    cif = Cif(_box(units), z=units, moiety="C7 H7 N O")
    places = []
    for i, o in enumerate(_origins(units)):
        o = o - [1.0, 0, 0]
        for k in range(6):
            cif.add("C", o + _ring(1.39, k))
            if k:
                cif.add("H", o + _ring(2.34, k))
        carbon = o + _ring(1.39 + 1.50, 0)
        cif.add("C", carbon)
        up = carbon + [0.62, 1.08, 0]
        down = carbon + [0.66, -1.14, 0]
        o_up = cif.add("O", up, q)
        n_down = (cif.add("N", down, q),
                  cif.add("H", down + [-0.4, -0.77, 0], q),
                  cif.add("H", down + [0.87, -0.05, 0], q))
        n_up = (cif.add("N", up, 1 - q),
                cif.add("H", up + [-0.4, 0.77, 0], 1 - q),
                cif.add("H", up + [0.87, 0.05, 0], 1 - q))
        o_down = cif.add("O", down, 1 - q)
        places.append(place(f"A{i}", O_up=(q, o_up, *n_down),
                            N_up=(1 - q, *n_up, o_down)))
    tag = f"amide_flip_{int(100 * q)}"
    return Case(tag, cif.write(tmp / f"{tag}.cif"), tuple(places),
                independent=tuple(pl.name for pl in places))


def pyridine_swap(tmp, q, units=4):
    """2-fluoro... ring with N and CH exchanging the two sites next to C-F."""
    cif = Cif(_box(units), z=units, moiety="C5 H4 F N")
    places = []
    for i, o in enumerate(_origins(units)):
        cif.add("C", o + _ring(1.39, 0))
        cif.add("F", o + _ring(2.73, 0))
        for k in (2, 3, 4):
            cif.add("C", o + _ring(1.39, k))
            cif.add("H", o + _ring(2.34, k))
        left, right = o + _ring(1.39, 1), o + _ring(1.39, 5)
        a = (cif.add("N", left, q), cif.add("C", right, q),
             cif.add("H", o + _ring(2.34, 5), q))
        b = (cif.add("N", right, 1 - q), cif.add("C", left, 1 - q),
             cif.add("H", o + _ring(2.34, 1), 1 - q))
        places.append(place(f"R{i}", N_left=(q, *a), N_right=(1 - q, *b)))
    tag = f"pyridine_{int(100 * q)}"
    return Case(tag, cif.write(tmp / f"{tag}.cif"), tuple(places),
                independent=tuple(pl.name for pl in places))


# -- d) ambiguous, e) aliovalent --------------------------------------------------


def two_halogens(tmp, units=4):
    # The written moiety settles one Br and one Cl per molecule, so nothing is
    # ambiguous.  Molecules are 11 A apart: at the usual 9 A the para halogens
    # of neighbours would be 2.42 A from each other, as close as a bond.
    cell = np.array([22.0, 11.0 * ((units + 1) // 2), 9.0])
    cif = Cif(cell, z=units, moiety="C6 H4 Br Cl")
    places, rules = [], []
    for i in range(units):
        o = np.array([5.0 + 11.0 * (i % 2), 5.0 + 11.0 * (i // 2), 4.0])
        for k in range(6):
            cif.add("C", o + _ring(1.39, k))
            if k % 3:
                cif.add("H", o + _ring(2.34, k))
        for j, k in enumerate((0, 3)):
            br = cif.add("Br", o + _ring(1.39 + 1.90, k), 0.5)
            cl = cif.add("Cl", o + _ring(1.39 + 1.74, k), 0.5)
            places.append(place(f"X{i}{j}", Br=(0.5, br), Cl=(0.5, cl)))
        rules.append(Exactly((f"X{i}0", f"X{i}1"), "Br"))
    return Case("two_halogens_half", cif.write(tmp / "two_halogens_half.cif"),
                tuple(places), rules=tuple(rules))


def two_cations(tmp, first, second, charges, chlorides, units=4):
    cif = Cif(_box(units), z=units,
              moiety=f"Cl{chlorides if chlorides > 1 else ''}, 0.5({first}), 0.5({second})",
              oxidation={first: charges[0], second: charges[1], "Cl": -1})
    places = []
    for i, o in enumerate(_origins(units)):
        a, b = cif.add(first, o, 0.5), cif.add(second, o, 0.5)
        for j in range(chlorides):
            cif.add("Cl", o + [2.8 - 5.6 * j, 0, 0])
        places.append(place(f"M{i}", **{first: (0.5, a), second: (0.5, b)}))
    tag = f"{first.lower()}_{second.lower()}_cl{chlorides}"
    return Case(tag, cif.write(tmp / f"{tag}.cif"), tuple(places),
                independent=tuple(pl.name for pl in places),
                notes=("charge",) if charges[0] != charges[1] else ())


# -- f) symmetry-equivalent positions ----------------------------------------------


def na_nh4_p222(tmp, p, coupled):
    cell = np.array([14.0, 14.0, 14.0])
    cif = Cif(cell, group="P222", z=4, moiety=f"Cl, {p:g}(Na), {1 - p:g}(H4 N)")
    o = np.array([0.22, 0.17, 0.13]) * cell
    na = cif.add("Na", o, p)
    nh4 = [cif.add("N", o, 1 - p)]
    nh4 += [cif.add("H", h, 1 - p) for h in _tetrahedron(o)]
    cif.add("Cl", o + [3.2, 0.2, 0.3])
    tag = f"p222_na{int(100 * p)}_nh4"
    return Case(
        tag, cif.write(tmp / f"{tag}.cif"), (place("M", Na=(p, na), NH4=(1 - p, *nh4)),),
        # Enough draws that chance does not look like a correlation of images.
        independent=("M",), coupled=coupled, draws=600,
        notes=() if abs(4 * p - round(4 * p)) < 1e-6 else ("approximate",),
    )


def synthetic_cases(tmp: Path) -> list:
    cases = [na_nh4(tmp, p) for p in (0.28, 0.5, 0.7)]
    cases += [na_nh4(tmp, 0.28, parts=True), na_nh4(tmp, 0.5, with_h=False)]
    cases += [br_cl_aryl(tmp, q) for q in (0.28, 0.5, 0.7)]
    cases += [n_o_two_positions(tmp, p) for p in (0.28, 0.5, 0.7)]
    cases += [no_on(tmp, q, parts) for q in (0.7, 0.5) for parts in (True, False)]
    cases += [nitrosyl_sphere(tmp, mixed) for mixed in (2, 6)]
    cases += [amide_flip(tmp, q) for q in (0.28, 0.5, 0.7)]
    cases += [pyridine_swap(tmp, q) for q in (0.5, 0.7)]
    cases += [two_halogens(tmp)]
    cases += [two_cations(tmp, "Ca", "Na", (2, 1), 2),
              two_cations(tmp, "K", "Na", (1, 1), 1)]
    cases += [na_nh4_p222(tmp, p, c) for p in (0.28, 0.5, 0.7) for c in (False, True)]
    return cases
