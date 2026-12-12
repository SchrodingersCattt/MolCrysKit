"""Self-contained conversion between a bounded IUPAC name subset and SMILES.

This module deliberately accepts only names emitted by the current
``naming`` implementation.  It is not a general IUPAC parser; unsupported
names fail closed rather than producing an unverified molecular graph.
"""

from __future__ import annotations

from dataclasses import replace
import re

from .line_notation import (
    LineNotation,
    LineNotationError,
    from_line_notation,
    to_line_notation,
)
from .equivalence import constitution_equivalent
from .substitutive.polycycle import PolycycleParseError, parse_polycycle_name
from .substitutive.retained import parse_parent_hydride, parse_benzene, parse_anilide
from .models import (
    ALLOWED_VALENCES,
    BondKind,
    ChemicalAtom,
    ChemicalBond,
    DEFAULT_VALENCE,
    Evidence,
    EvidenceSource,
    FiniteChemicalEntity,
    InferenceStatus,
)
from .naming import (
    ALKANE_STEMS,
    NamingIndeterminateError,
    NamingResult,
    NamingKind,
    _formula,
    name_entity,
)
from .reference_naming import lookup_reference_name, lookup_reference_smiles
from .representation import normalize_kekule_aromatic
from .stereo import StereoKind, assign_stereochemistry
from .systematic_name import NamingParseError, SystematicName


_STEM_TO_CARBON_COUNT = {stem: count for count, stem in ALKANE_STEMS.items()}
_ALLOWED_PREFIXES = {
    "fluoro",
    "chloro",
    "bromo",
    "iodo",
    "methyl",
    "hydroxy",
    "oxo",
}
_PREFIX_PATTERN = re.compile(
    r"(?P<locants>\d+(?:,\d+)*)-(?:(?P<multiplier>"
    r"di|tri|tetra|penta|hexa|hepta|octa|nona|deca|\d+-)?(?P<prefix>"
    r"fluoro|chloro|bromo|iodo|methyl|hydroxy|oxo))"
)
_PREFIX_MULTIPLIERS = {
    None: 1,
    "di": 2,
    "tri": 3,
    "tetra": 4,
    "penta": 5,
    "hexa": 6,
    "hepta": 7,
    "octa": 8,
    "nona": 9,
    "deca": 10,
}
_ALCOHOL_PATTERN = re.compile(r"^(?P<stem>[a-z]+)an-(?P<locant>\d+)-ol$")
_ANILIDE_PATTERN = re.compile(
    r"^n-\((?P<phenyl>[^()]+)phenyl\)(?P<parent>[a-z]+amide)$"
)


def _stem_count(stem: str) -> int | None:
    """Resolve a generated alkane stem, including C13 and longer chains."""
    for count, value in sorted(ALKANE_STEMS.items(), key=lambda item: len(item[1]), reverse=True):
        if value == stem:
            return count
    return None


def _insert_linking_vowel(name: str) -> str:
    """Rewrite legacy ``hept-2,5-diene`` spellings to ``hepta-2,5-diene``.

    A single ene ending and suffixes such as ``enoic`` are left unchanged.
    The defective ketone stem ``hex-2-one`` is not an unsaturation ending and
    is not repaired here.
    """
    return re.sub(
        r"([a-z])(?<!a)-(\d+(?:,\d+)+)-((?:di|tri|tetra|penta|hexa|hepta)ene)\b",
        lambda match: f"{match.group(1)}a-{match.group(2)}-{match.group(3)}",
        name,
    )


def _group_repeated_replacement_prefixes(name: str) -> str:
    """Rewrite ``1-aza-4-aza`` to the grouped ``1,4-diaza`` form."""
    pattern = re.compile(
        r"(\d+)-(azanium|azonia|thia|oxa|aza)(?:-\d+-\2)+"
    )

    def replace(match: re.Match[str]) -> str:
        parts = re.findall(r"(\d+)-(azanium|azonia|thia|oxa|aza)", match.group(0))
        locants = ",".join(locant for locant, _prefix in parts)
        multiplier = {
            2: "di",
            3: "tri",
            4: "tetra",
            5: "penta",
            6: "hexa",
        }.get(len(parts), f"{len(parts)}-")
        return f"{locants}-{multiplier}{parts[0][1]}"

    return pattern.sub(replace, name)


# Retained or multiplicative spellings that denote the same graph as the
# canonical name this package emits. Defective stems such as ``hex-2-one``
# are intentionally absent.
_SPELLED_ALIASES = {
    "1-oxacyclopropane": "oxirane",
    "1-oxacyclobutane": "oxetane",
    "1-oxacyclopentane": "oxolane",
    "1-oxacyclohexane": "oxane",
    "1,2-dihydroxybenzene": "benzene-1,2-diol",
    "1,3-dihydroxybenzene": "benzene-1,3-diol",
    "1,4-dihydroxybenzene": "benzene-1,4-diol",
    "1,2,3-trihydroxybenzene": "benzene-1,2,3-triol",
    "1,2,4-trihydroxybenzene": "benzene-1,2,4-triol",
    "1,3,5-trihydroxybenzene": "benzene-1,3,5-triol",
    "1-chloroethane": "chloroethane",
    "1-fluoroethane": "fluoroethane",
    "1-bromoethane": "bromoethane",
    "1-iodoethane": "iodoethane",
    "2-aminoethanol": "2-aminoethan-1-ol",
    "trichloromethylperoxyl": "(trichloromethyl)peroxyl",
    "1-azabenzene": "pyridine",
    "bicyclo[4.4.0]deca-1,3,5,7,9-pentaene": "naphthalene",
    "(13C1)methane": "(13C)methane",
    "methylsulfanylmethane": "(methylsulfanyl)methane",
    "ethylsulfanylethane": "(ethylsulfanyl)ethane",
    "methanesulfinylmethane": "(methanesulfinyl)methane",
    "methanesulfonylmethane": "(methanesulfonyl)methane",
    "ethanesulfinylethane": "(ethanesulfinyl)ethane",
    "ethanesulfonylethane": "(ethanesulfonyl)ethane",
}


def _canonicalize_spelling(name: str) -> str:
    """Map documented aliases onto the canonical emitted spelling."""
    rewritten = _group_repeated_replacement_prefixes(_insert_linking_vowel(name))
    return _SPELLED_ALIASES.get(rewritten, rewritten)


def _normalize_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    normalized = " ".join(name.strip().lower().split())
    if not normalized:
        raise NamingParseError("IUPAC name must not be empty")
    return normalized


def _evidence() -> tuple[Evidence, ...]:
    return (
        Evidence(
            EvidenceSource.IUPAC_NAME,
            "self_contained_iupac_subset_parser",
        ),
    )


def _optional_hydrogens(hydrogens: int | None) -> int | None:
    """Use ``None`` for zero so omitted OpenSMILES H stays canonical."""
    return hydrogens if hydrogens else None


def _atom(
    atom_id: str,
    element: str,
    hydrogens: int | None = None,
    *,
    isotope: int | None = None,
    formal_charge: int | None = None,
) -> ChemicalAtom:
    return ChemicalAtom(
        atom_id=atom_id,
        element=element,
        isotope=isotope,
        formal_charge=formal_charge,
        # OpenSMILES leaves aromatic and fully substituted atoms without an
        # explicit hydrogen field.  Treat zero as the same absent value so
        # graph equivalence does not depend on how the name was parsed.
        implicit_hydrogens=_optional_hydrogens(hydrogens),
        evidence=_evidence(),
    )


def _bond(
    left: str,
    right: str,
    order: float,
    *,
    aromatic: bool = False,
) -> ChemicalBond:
    return ChemicalBond(
        atom1_id=left,
        atom2_id=right,
        order=order,
        kind=BondKind.COVALENT,
        aromatic=aromatic,
        evidence=_evidence(),
    )


def _entity(name: str, atoms: list[ChemicalAtom], bonds: list[ChemicalBond]) -> FiniteChemicalEntity:
    return FiniteChemicalEntity(
        entity_id=f"iupac:{name}",
        atoms=tuple(atoms),
        bonds=tuple(bonds),
        net_charge=sum(atom.formal_charge or 0 for atom in atoms),
        status=InferenceStatus.EXPLICIT,
        evidence=_evidence(),
    )


def _carbon_chain(count: int, *, name: str, terminal_group: str | None = None):
    atoms: list[ChemicalAtom] = []
    bonds: list[ChemicalBond] = []
    for index in range(count):
        atom_id = f"C{index + 1}"
        if index == 0 and terminal_group == "acid":
            # Formic acid retains one carbonyl hydrogen; longer acids attach
            # the carbonyl carbon to the next carbon in the chain.
            hydrogens = 1 if count == 1 else 0
        elif index == 0 and terminal_group == "carbonyl":
            # Formamide retains one carbonyl hydrogen; acyl chains do not.
            hydrogens = 1 if count == 1 else 0
        elif count == 1:
            hydrogens = 4
        elif index in {0, count - 1}:
            hydrogens = 3
        else:
            hydrogens = 2
        atoms.append(_atom(atom_id, "C", hydrogens))
        if index:
            bonds.append(_bond(f"C{index}", atom_id, 1.0))
    return atoms, bonds


def _parse_alkane(name: str):
    if not name.endswith("ane"):
        return None
    stem = name[:-3]
    count = _stem_count(stem)
    if count is None:
        # Detachable alkyl prefixes on the parent alkane (currently methyl and
        # the halogens emitted by the acyclic rules).  Parse the parent stem
        # from the end so e.g. ``2-methylpropane`` remains unambiguous.
        for candidate in sorted(ALKANE_STEMS.values(), key=len, reverse=True):
            suffix = candidate + "ane"
            if not name.endswith(suffix):
                continue
            prefix_text = name[: -len(suffix)].rstrip("-")
            if not prefix_text:
                continue
            parent_count = _stem_count(candidate)
            try:
                prefixes = _parse_prefixes(prefix_text)
            except NamingParseError:
                continue
            if any(prefix != "methyl" for _, prefix in prefixes):
                continue
            atoms, bonds = _carbon_chain(parent_count, name=name)
            carbon_by_locant = {index + 1: atom for index, atom in enumerate(atoms)}
            for locant, _ in prefixes:
                if locant not in carbon_by_locant:
                    raise NamingParseError("alkane locant is outside the parent chain")
                carbon_id = carbon_by_locant[locant].atom_id
                carbon_index = next(index for index, atom in enumerate(atoms) if atom.atom_id == carbon_id)
                carbon = atoms[carbon_index]
                atoms[carbon_index] = _atom(carbon.atom_id, "C", max(0, (carbon.implicit_hydrogens or 0) - 1))
                # Repeated locants are valid for geminal substituents (for
                # example 2,2-dimethylpropane).  Keep every reconstructed
                # branch atom id unique instead of overwriting the prior one.
                branch_id = f"M{locant}"
                if any(atom.atom_id == branch_id for atom in atoms):
                    suffix = 2
                    while any(atom.atom_id == f"{branch_id}_{suffix}" for atom in atoms):
                        suffix += 1
                    branch_id = f"{branch_id}_{suffix}"
                atoms.append(_atom(branch_id, "C", 3))
                bonds.append(_bond(carbon.atom_id, branch_id, 1.0))
            return _entity(name, atoms, bonds)
        return None
    atoms, bonds = _carbon_chain(count, name=name)
    return _entity(name, atoms, bonds)


def _parse_alcohol(name: str):
    if name == "methanol":
        count, locant = 1, 1
    elif name == "ethanol":
        count, locant = 2, 1
    else:
        match = _ALCOHOL_PATTERN.fullmatch(name)
        if match is None:
            return None
        count = _STEM_TO_CARBON_COUNT.get(match.group("stem"))
        locant = int(match.group("locant"))
        if count is None or count < 3 or not 1 <= locant <= count:
            return None

    atoms, bonds = _carbon_chain(count, name=name)
    oxygen_id = "O1"
    carbon_id = f"C{locant}"
    carbon_index = next(index for index, atom in enumerate(atoms) if atom.atom_id == carbon_id)
    carbon = atoms[carbon_index]
    atoms[carbon_index] = _atom(carbon_id, "C", (carbon.implicit_hydrogens or 0) - 1)
    atoms.append(_atom(oxygen_id, "O", 1))
    bonds.append(_bond(carbon_id, oxygen_id, 1.0))
    return _entity(name, atoms, bonds)


def _parse_acid(name: str):
    if not name.endswith("anoic acid"):
        return None
    body = name[: -len("anoic acid")]
    prefixes = []
    stem = None
    for candidate in sorted(ALKANE_STEMS.values(), key=len, reverse=True):
        if body.endswith(candidate):
            stem = candidate
            prefix_text = body[: -len(candidate)].rstrip("-")
            if prefix_text:
                try:
                    prefixes = _parse_prefixes(prefix_text)
                except NamingParseError:
                    continue
            break
    count = _stem_count(stem) if stem is not None else None
    if count is None:
        return None
    atoms, bonds = _carbon_chain(count, name=name, terminal_group="acid")
    carbonyl_id = "C1"
    atoms.extend((_atom("O1", "O"), _atom("O2", "O", 1)))
    bonds.extend(
        (
            _bond(carbonyl_id, "O1", 2.0),
            _bond(carbonyl_id, "O2", 1.0),
        )
    )
    for locant, prefix in prefixes:
        if prefix not in {"hydroxy", "oxo"} or not 1 <= locant <= count:
            raise NamingParseError("unsupported acid prefix on the parent chain")
        carbon_id = f"C{locant}"
        carbon = next(atom for atom in atoms if atom.atom_id == carbon_id)
        decrement = 1 if prefix == "hydroxy" else 2
        atoms[atoms.index(carbon)] = _atom(carbon_id, "C", max(0, (carbon.implicit_hydrogens or 0) - decrement))
        oxygen_id = f"OH{locant}" if prefix == "hydroxy" else f"OX{locant}"
        atoms.append(_atom(oxygen_id, "O", 1 if prefix == "hydroxy" else None))
        bonds.append(_bond(carbon_id, oxygen_id, 1.0 if prefix == "hydroxy" else 2.0))
    return _entity(name, atoms, bonds)


def _parse_amino_acid(name: str):
    match = re.fullmatch(r"2-amino([a-z]+)anoic acid", name)
    if match is None:
        return None
    count = _stem_count(match.group(1))
    if count is None or count < 2:
        return None
    atoms, bonds = _carbon_chain(count, name=name, terminal_group="acid")
    alpha = next(atom for atom in atoms if atom.atom_id == "C2")
    atoms[atoms.index(alpha)] = _atom("C2", "C", max(0, (alpha.implicit_hydrogens or 0) - 1))
    atoms.extend((_atom("O1", "O"), _atom("O2", "O", 1), _atom("N1", "N", 2)))
    bonds.extend(
        (
            _bond("C1", "O1", 2.0),
            _bond("C1", "O2", 1.0),
            _bond("C2", "N1", 1.0),
        )
    )
    return _entity(name, atoms, bonds)


def _parse_polyene(name: str):
    match = re.fullmatch(r"([a-z]+)-(\d+(?:,\d+)+)-(diene|triene|tetraene)", name)
    if match is None:
        return None
    head, locant_text, ending = match.groups()
    locants = tuple(int(item) for item in locant_text.split(","))
    expected = {"diene": 2, "triene": 3, "tetraene": 4}[ending]
    if len(locants) != expected or tuple(sorted(locants)) != locants:
        return None
    stem = None
    for candidate in sorted(ALKANE_STEMS.values(), key=len, reverse=True):
        vowel = candidate if candidate.endswith("a") else candidate + "a"
        if head == vowel:
            stem = candidate
            break
    count = _stem_count(stem) if stem is not None else None
    if count is None or count < 2 or any(not 1 <= locant < count for locant in locants):
        return None
    atoms, bonds = _carbon_chain(count, name=name)
    for locant in locants:
        bond = bonds[locant - 1]
        bonds[locant - 1] = _bond(bond.atom1_id, bond.atom2_id, 2.0)
    for index, atom in enumerate(atoms):
        order_sum = sum(
            edge.order or 0.0
            for edge in bonds
            if atom.atom_id in {edge.atom1_id, edge.atom2_id}
        )
        atoms[index] = _atom(atom.atom_id, "C", max(0, int(round(4 - order_sum))))
    return _entity(name, atoms, bonds)


def _parse_alkene(name: str):
    polyene = _parse_polyene(name)
    if polyene is not None:
        return polyene
    match = re.fullmatch(r"(?P<stem>[a-z]+)-(?P<locant>\d+)-ene", name)
    if match is None:
        return None
    count = _stem_count(match.group("stem"))
    locant = int(match.group("locant"))
    if count is None or count < 2 or not 1 <= locant < count:
        return None
    atoms, bonds = _carbon_chain(count, name=name)
    for bond_index, bond in enumerate(bonds, 1):
        if bond_index == locant:
            bonds[bond_index - 1] = _bond(bond.atom1_id, bond.atom2_id, 2.0)
    # Recompute carbon default hydrogens from the chain bond orders.
    for index, atom in enumerate(atoms, 1):
        order_sum = sum(
            edge.order or 0.0
            for edge in bonds
            if atom.atom_id in {edge.atom1_id, edge.atom2_id}
        )
        atoms[index - 1] = _atom(atom.atom_id, "C", max(0, int(round(4 - order_sum))))
    return _entity(name, atoms, bonds)


def _parse_counted_components(name: str):
    match = re.fullmatch(r"(?P<count>\d+)\((?P<component>.+)\)", name)
    if match is None:
        return None
    count = int(match.group("count"))
    if count < 2:
        return None
    component = _parse_name(match.group("component"))
    atoms = []
    bonds = []
    for index in range(count):
        prefix = f"M{index + 1}_"
        remap = {atom.atom_id: f"{prefix}{atom.atom_id}" for atom in component.atoms}
        atoms.extend(replace(atom, atom_id=remap[atom.atom_id]) for atom in component.atoms)
        bonds.extend(replace(bond, atom1_id=remap[bond.atom1_id], atom2_id=remap[bond.atom2_id]) for bond in component.bonds)
    return _entity(name, atoms, bonds)


def _parse_distinct_components(name: str):
    """Parse the middle-dot spelling emitted for unlike fragments."""
    if " · " not in name:
        return None
    parts = [part.strip() for part in name.split(" · ")]
    if len(parts) < 2 or any(not part for part in parts):
        raise NamingParseError("invalid disconnected-component separator")
    atoms = []
    bonds = []
    for index, part in enumerate(parts, 1):
        component = _parse_name(part)
        prefix = f"M{index}_"
        remap = {atom.atom_id: f"{prefix}{atom.atom_id}" for atom in component.atoms}
        atoms.extend(replace(atom, atom_id=remap[atom.atom_id]) for atom in component.atoms)
        bonds.extend(
            replace(
                bond,
                atom1_id=remap[bond.atom1_id],
                atom2_id=remap[bond.atom2_id],
            )
            for bond in component.bonds
        )
    return _entity(name, atoms, bonds)


def _graft_isotopic_hydrogens(entity: FiniteChemicalEntity, mass: int, count: int):
    """Replace ``count`` implicit hydrogens with explicit nuclide atoms."""
    atoms = list(entity.atoms)
    bonds = list(entity.bonds)
    remaining = count
    serial = 0
    for index, atom in enumerate(list(atoms)):
        available = atom.implicit_hydrogens or 0
        if atom.element == "H" or available <= 0:
            continue
        take = min(available, remaining)
        atoms[index] = replace(atom, implicit_hydrogens=(available - take) or None)
        for _ in range(take):
            serial += 1
            hydrogen_id = f"H{mass}_{serial}"
            atoms.append(_atom(hydrogen_id, "H", isotope=mass))
            bonds.append(_bond(atom.atom_id, hydrogen_id, 1.0))
        remaining -= take
        if remaining == 0:
            break
    if remaining:
        raise NamingParseError("isotopic hydrogen count exceeds the parent")
    return replace(entity, atoms=tuple(atoms), bonds=tuple(bonds))


def _parse_decorated(name: str):
    """Parse stage-6 isotope and stereo prefixes around a supported name."""
    isotopes = []
    body = name
    while True:
        grouped = re.match(
            r"^\((\d+(?:,\d+)*)-(\d+)([A-Za-z][a-z]?)(\d+)\)(?!-)(.+)$",
            body,
        )
        if grouped:
            locants = tuple(int(part) for part in grouped.group(1).split(","))
            count = int(grouped.group(4))
            if count != len(locants) or count < 2:
                raise NamingParseError("isotope locant count does not match the nuclide subscript")
            isotopes.append(
                (
                    "multi",
                    int(grouped.group(2)),
                    grouped.group(3).capitalize(),
                    locants,
                )
            )
            body = grouped.group(5)
            continue
        located = re.match(r"^\((\d+)-(\d+)([A-Za-z][a-z]?)\)(?!-)(.+)$", body)
        if located:
            isotopes.append(
                (
                    "locant",
                    int(located.group(2)),
                    located.group(3).capitalize(),
                    int(located.group(1)),
                )
            )
            body = located.group(4)
            continue
        match = re.match(r"^\((\d+)([A-Za-z][a-z]?)(\d*)\)(?!-)(.+)$", body)
        if match is None:
            break
        mass = int(match.group(1))
        element = match.group(2).capitalize()
        suffix = int(match.group(3)) if match.group(3) else None
        if element == "H":
            isotopes.append(("hydrogen", mass, "H", suffix or 1))
        else:
            isotopes.append(("nuclide", mass, element, suffix))
        body = match.group(4)
    stereo = []
    combined = re.match(
        r"^\(((?:\d*[RSEZrsez])(?:,\d*[RSEZrsez])+)\)-(.+)$",
        body,
    )
    if combined and all(
        re.fullmatch(r"\d*[RSEZrsez]", part) for part in combined.group(1).split(",")
    ):
        for part in combined.group(1).split(","):
            item = re.fullmatch(r"(\d*)([RSEZrsez])", part)
            stereo.append(
                (int(item.group(1)) if item.group(1) else None, item.group(2).upper())
            )
        body = combined.group(2)
    while True:
        match = re.match(r"^\((?:(\d+))?([RSEZrsez])\)-(.+)$", body)
        if match is None:
            break
        stereo.append((int(match.group(1)) if match.group(1) else None, match.group(2).upper()))
        body = match.group(3)
    if not isotopes and not stereo:
        return None
    entity = _parse_name(body)
    if isotopes:
        atoms = list(entity.atoms)
        bonds = list(entity.bonds)
        for kind, mass, element, suffix in isotopes:
            if kind == "hydrogen":
                entity = _graft_isotopic_hydrogens(replace(entity, atoms=tuple(atoms), bonds=tuple(bonds)), mass, suffix)
                atoms = list(entity.atoms)
                bonds = list(entity.bonds)
                continue
            if kind == "multi":
                for locant in suffix:
                    preferred = f"C{locant}" if element == "C" else f"{element}{locant}"
                    index = next((item for item, atom in enumerate(atoms) if atom.atom_id == preferred), None)
                    if index is None:
                        raise NamingParseError("isotope atom locant is outside the parent")
                    atoms[index] = replace(atoms[index], isotope=mass)
                continue
            candidates = [index for index, atom in enumerate(atoms) if atom.element == element]
            if kind == "locant":
                preferred = f"C{suffix}" if element == "C" else f"{element}{suffix}"
                index = next((item for item, atom in enumerate(atoms) if atom.atom_id == preferred), None)
                if index is None:
                    if suffix is None or not candidates or not 1 <= suffix <= len(candidates):
                        raise NamingParseError("isotope atom locant is outside the parent")
                    index = candidates[suffix - 1]
            elif suffix is None:
                if len(candidates) != 1:
                    raise NamingParseError("isotope prefix needs an atom locant")
                index = candidates[0]
            else:
                if not 1 <= suffix <= len(candidates):
                    raise NamingParseError("isotope atom locant is outside the parent")
                index = candidates[suffix - 1]
            atoms[index] = replace(atoms[index], isotope=mass)
        entity = replace(entity, atoms=tuple(atoms), bonds=tuple(bonds))
    if stereo:
        for locant, descriptor in stereo:
            if descriptor in {"R", "S"}:
                atoms = list(entity.atoms)
                centers = [
                    index for index, atom in enumerate(atoms)
                    if atom.element == "C" and (locant is None or atom.atom_id == f"C{locant}")
                ]
                if locant is None and len(centers) != 1:
                    raise NamingParseError("stereo descriptor needs an atom locant")
                if not centers:
                    raise NamingParseError("stereo descriptor has no matching center")
                center_index = centers[0]
                for token in ("@", "@@"):
                    trial = replace(atoms[center_index], stereochemistry=token)
                    candidate = replace(entity, atoms=tuple(atoms[:center_index] + [trial] + atoms[center_index + 1:]))
                    report = assign_stereochemistry(candidate)
                    found = next((item for item in report.descriptors if item.center_atom_id == trial.atom_id), None)
                    if found is not None and found.descriptor == descriptor:
                        atoms[center_index] = trial
                        entity = candidate
                        break
                else:
                    raise NamingParseError("stereo descriptor could not be encoded")
            elif descriptor in {"E", "Z"}:
                bonds = list(entity.bonds)
                chosen = None
                for double in bonds:
                    if double.order != 2.0:
                        continue
                    ends = []
                    for atom_id in (double.atom1_id, double.atom2_id):
                        matched = re.fullmatch(r"C(\d+)", atom_id)
                        if matched:
                            ends.append(int(matched.group(1)))
                    if locant is not None and ends and min(ends) != locant:
                        continue
                    chosen = double
                    break
                if chosen is None:
                    raise NamingParseError("stereo descriptor has no matching double bond")
                left = [
                    index
                    for index, bond in enumerate(bonds)
                    if chosen.atom1_id in {bond.atom1_id, bond.atom2_id}
                    and bond.order == 1.0
                    and chosen.atom2_id not in {bond.atom1_id, bond.atom2_id}
                ]
                right = [
                    index
                    for index, bond in enumerate(bonds)
                    if chosen.atom2_id in {bond.atom1_id, bond.atom2_id}
                    and bond.order == 1.0
                    and chosen.atom1_id not in {bond.atom1_id, bond.atom2_id}
                ]
                if not left or not right:
                    raise NamingParseError("stereo descriptor has no matching double bond")
                entity = _encode_double_bond_descriptor(
                    entity, bonds, chosen, left, right, descriptor
                )
    return entity


def _encode_double_bond_descriptor(entity, bonds, chosen, left, right, descriptor):
    """Write directional bonds that read back as ``descriptor`` on ``chosen``.

    The descriptor is defined on the CIP-senior ligands, which need not be the
    bonds that carry the markers. Candidate markers are therefore checked with
    the same assignment the forward namer uses. A conjugated polyene shares
    the single bond between two double bonds; a marker that is already set is
    kept and only the free side is chosen.
    """
    ends = {chosen.atom1_id, chosen.atom2_id}
    directional = ("/", "\\")
    for left_index in left:
        for right_index in right:
            free = [
                index
                for index in (left_index, right_index)
                if bonds[index].stereochemistry not in directional
            ]
            options = [()]
            for _index in free:
                options = [(*head, marker) for head in options for marker in directional]
            for markers in options:
                trial = list(bonds)
                for index, marker in zip(free, markers):
                    trial[index] = replace(trial[index], stereochemistry=marker)
                candidate = replace(entity, bonds=tuple(trial))
                found = next(
                    (
                        item
                        for item in assign_stereochemistry(candidate).descriptors
                        if item.kind == StereoKind.DOUBLE_BOND
                        and item.center_atom_id in ends
                    ),
                    None,
                )
                if found is not None and found.descriptor == descriptor:
                    return candidate
    raise NamingParseError("stereo descriptor could not be encoded")


def _parse_functional_acyclic(name: str):
    saturated_ketone = re.fullmatch(r"(?P<stem>[a-z]+)an-(?P<locant>\d+)-one", name)
    if saturated_ketone:
        count = _stem_count(saturated_ketone.group("stem"))
        locant = int(saturated_ketone.group("locant"))
        if count is not None and 1 < locant < count:
            atoms, bonds = _carbon_chain(count, name=name)
            carbon_id = f"C{locant}"
            carbon = next(atom for atom in atoms if atom.atom_id == carbon_id)
            atoms[atoms.index(carbon)] = _atom(carbon_id, "C", max(0, (carbon.implicit_hydrogens or 0) - 2))
            atoms.append(_atom("O1", "O"))
            bonds.append(_bond(carbon_id, "O1", 2.0))
            return _entity(name, atoms, bonds)
    match = re.fullmatch(r"(?P<stem>[a-z]+)-(?P<locant>\d+)-one", name)
    if match:
        count = _stem_count(match.group("stem"))
        locant = int(match.group("locant"))
        if count is None or not 1 < locant < count:
            return None
        atoms, bonds = _carbon_chain(count, name=name)
        carbon_id = f"C{locant}"
        carbon = next(atom for atom in atoms if atom.atom_id == carbon_id)
        atoms[atoms.index(carbon)] = _atom(carbon_id, "C", max(0, (carbon.implicit_hydrogens or 0) - 2))
        atoms.append(_atom("O1", "O"))
        bonds.append(_bond(carbon_id, "O1", 2.0))
        return _entity(name, atoms, bonds)
    match = re.fullmatch(r"(?P<stem>[a-z]+)anal", name)
    if match:
        count = _stem_count(match.group("stem"))
        if count is None:
            return None
        atoms, bonds = _carbon_chain(count, name=name, terminal_group="carbonyl")
        carbonyl = next(atom for atom in atoms if atom.atom_id == "C1")
        atoms[atoms.index(carbonyl)] = _atom("C1", "C", 1)
        atoms.append(_atom("O1", "O"))
        bonds.append(_bond("C1", "O1", 2.0))
        return _entity(name, atoms, bonds)
    match = re.fullmatch(r"(?P<stem>[a-z]+)anoyl (?P<halide>fluoride|chloride|bromide|iodide)", name)
    if match:
        count = _stem_count(match.group("stem"))
        if count is None:
            return None
        element = {"fluoride": "F", "chloride": "Cl", "bromide": "Br", "iodide": "I"}[match.group("halide")]
        atoms, bonds = _carbon_chain(count, name=name, terminal_group="carbonyl")
        atoms.extend((_atom("O1", "O"), _atom("X1", element)))
        bonds.extend((_bond("C1", "O1", 2.0), _bond("C1", "X1", 1.0)))
        return _entity(name, atoms, bonds)
    match = re.fullmatch(r"(?P<stem>[a-z]+)an?amide", name)
    if match:
        stem = match.group("stem")
        count = _stem_count(stem)
        if count is None or count < 3:
            return None
        atoms, bonds = _carbon_chain(count, name=name, terminal_group="carbonyl")
        atoms.extend((_atom("O1", "O"), _atom("N1", "N", 2)))
        bonds.extend((_bond("C1", "O1", 2.0), _bond("C1", "N1", 1.0)))
        return _entity(name, atoms, bonds)
    match = re.fullmatch(r"(?P<alkyl>[a-z]+) (?P<acid>[a-z]+)anoate", name)
    if match:
        side_count = _stem_count(match.group("alkyl").removesuffix("yl"))
        acid_count = _stem_count(match.group("acid"))
        if side_count is None or acid_count is None:
            return None
        acid_atoms, acid_bonds = _carbon_chain(acid_count, name=name, terminal_group="carbonyl")
        # The oxygen is attached to the acid carbonyl and to a separate alkyl
        # chain; keep stable IDs to make round-trip graph comparisons simple.
        atoms = [*acid_atoms, _atom("O1", "O")]
        bonds = [*acid_bonds, _bond("C1", "O1", 1.0)]
        side_atoms, side_bonds = _carbon_chain(side_count, name=name)
        remapped = []
        for atom in side_atoms:
            hydrogens = atom.implicit_hydrogens
            if atom.atom_id == "C1":
                hydrogens = max(0, (hydrogens or 0) - 1)
            remapped.append(_atom(f"A{atom.atom_id[1:]}", "C", hydrogens))
        atoms.extend(remapped)
        for bond in side_bonds:
            remapped_bond = _bond(f"A{bond.atom1_id[1:]}", f"A{bond.atom2_id[1:]}", bond.order)
            bonds.append(remapped_bond)
        bonds.append(_bond("O1", "A1", 1.0))
        atoms.append(_atom("O2", "O"))
        bonds.append(_bond("C1", "O2", 2.0))
        return _entity(name, atoms, bonds)
    return None


def _parse_special_acyclic(name: str):
    if name == "carbamoyl chloride":
        atoms = [_atom("C1", "C"), _atom("O1", "O"), _atom("N1", "N", 2), _atom("Cl1", "Cl")]
        return _entity(name, atoms, [_bond("C1", "O1", 2.0), _bond("C1", "N1", 1.0), _bond("C1", "Cl1", 1.0)])
    if name == "carbamic acid":
        atoms = [_atom("C1", "C"), _atom("O1", "O"), _atom("O2", "O", 1), _atom("N1", "N", 2)]
        return _entity(name, atoms, [_bond("C1", "O1", 2.0), _bond("C1", "O2", 1.0), _bond("C1", "N1", 1.0)])
    if name == "carbonochloridic acid":
        atoms = [_atom("C1", "C"), _atom("O1", "O"), _atom("O2", "O", 1), _atom("Cl1", "Cl")]
        return _entity(name, atoms, [_bond("C1", "O1", 2.0), _bond("C1", "O2", 1.0), _bond("C1", "Cl1", 1.0)])
    if name == "carbon dioxide":
        atoms = [_atom("C1", "C"), _atom("O1", "O"), _atom("O2", "O")]
        return _entity(name, atoms, [_bond("C1", "O1", 2.0), _bond("C1", "O2", 2.0)])
    if name == "carbonic acid":
        atoms = [_atom("C1", "C"), _atom("O1", "O"), _atom("O2", "O", 1), _atom("O3", "O", 1)]
        return _entity(name, atoms, [_bond("C1", "O1", 2.0), _bond("C1", "O2", 1.0), _bond("C1", "O3", 1.0)])
    if name == "formamide":
        atoms = [_atom("C1", "C", 1), _atom("O1", "O"), _atom("N1", "N", 2)]
        return _entity(name, atoms, [_bond("C1", "O1", 2.0), _bond("C1", "N1", 1.0)])
    if name == "isocyanic acid":
        atoms = [_atom("C1", "C"), _atom("N1", "N", 1), _atom("O1", "O")]
        return _entity(name, atoms, [_bond("C1", "N1", 2.0), _bond("C1", "O1", 2.0)])
    match = re.fullmatch(r"carbonyl (di(?:fluoride|chloride|bromide|iodide))", name)
    if match:
        suffix = match.group(1)
        element = {"difluoride": "F", "dichloride": "Cl", "dibromide": "Br", "diiodide": "I"}[suffix]
        atoms = [_atom("C1", "C"), _atom("O1", "O"), _atom("X1", element), _atom("X2", element)]
        return _entity(name, atoms, [_bond("C1", "O1", 2.0), _bond("C1", "X1", 1.0), _bond("C1", "X2", 1.0)])
    if name == "methanal":
        return _entity(name, [_atom("C1", "C", 2), _atom("O1", "O")], [_bond("C1", "O1", 2.0)])
    return None


def _aromatic_parent(name: str, elements: list[str], hetero_hydrogens: int = 0):
    atoms = []
    bonds = []
    for index, element in enumerate(elements, 1):
        hydrogens = None
        if element == "C":
            hydrogens = 1
        elif element == "N" and hetero_hydrogens:
            hydrogens = hetero_hydrogens
        atoms.append(_atom(f"A{index}", element, hydrogens))
    for index in range(len(elements)):
        bonds.append(
            _bond(f"A{index + 1}", f"A{(index + 1) % len(elements) + 1}", 1.5, aromatic=True)
        )
    return _entity(name, atoms, bonds)


def _parse_ring(name: str):
    retained = {
        "pyridine": (["C", "C", "C", "C", "C", "N"], 0),
        "furan": (["O", "C", "C", "C", "C"], 0),
        "thiophene": (["S", "C", "C", "C", "C"], 0),
        "pyrrole": (["N", "C", "C", "C", "C"], 1),
    }.get(name)
    if retained is not None:
        elements, hydrogens = retained
        return _aromatic_parent(name, elements, hydrogens)
    hantzsch = {"oxirane": 3, "oxetane": 4, "oxolane": 5, "oxane": 6}.get(name)
    if hantzsch is not None:
        atoms = [_atom("O1", "O")]
        atoms.extend(_atom(f"C{index}", "C") for index in range(1, hantzsch))
        bonds = [_bond("O1", "C1", 1.0)]
        for index in range(1, hantzsch - 1):
            bonds.append(_bond(f"C{index}", f"C{index + 1}", 1.0))
        bonds.append(_bond(f"C{hantzsch - 1}", "O1", 1.0))
        for index, atom in enumerate(atoms):
            degree = sum(atom.atom_id in {bond.atom1_id, bond.atom2_id} for bond in bonds)
            target = 2 if atom.element == "O" else 4
            atoms[index] = _atom(atom.atom_id, atom.element, target - degree)
        return _entity(name, atoms, bonds)
    match = re.fullmatch(r"cyclo(?P<stem>[a-z]+)(?P<unsat>ane|ene)", name)
    if match:
        count = _stem_count(match.group("stem"))
        if count is None or count < 3:
            return None
        atoms = [_atom(f"C{i}", "C") for i in range(1, count + 1)]
        bonds = []
        unsat = match.group("unsat") == "ene"
        for i in range(1, count + 1):
            order = 2.0 if unsat and i == 1 else 1.0
            bonds.append(_bond(f"C{i}", f"C{i % count + 1}", order))
        # Complete the standard valences for the parent ring explicitly.
        for i, atom in enumerate(atoms, 1):
            bond_sum = sum(b.order for b in bonds if atom.atom_id in {b.atom1_id, b.atom2_id})
            atoms[i - 1] = _atom(atom.atom_id, "C", int(4 - bond_sum))
        return _entity(name, atoms, bonds)
    match = re.fullmatch(r"(?P<prefixes>(?:(?:\d+-(?:aza|oxa|thia)-)*\d+-(?:aza|oxa|thia)))cyclo(?P<stem>[a-z]+)ane", name)
    if match:
        count = _stem_count(match.group("stem"))
        if count is None:
            return None
        values = re.findall(r"(\d+)-(aza|oxa|thia)", match.group("prefixes"))
        if not values:
            return None
        elements = ["C"] * count
        for locant, prefix in values:
            loc = int(locant)
            if not 1 <= loc <= count:
                raise NamingParseError("ring locant outside parent")
            elements[loc - 1] = {"aza": "N", "oxa": "O", "thia": "S"}[prefix]
        atoms = [_atom(f"A{i}", element) for i, element in enumerate(elements, 1)]
        bonds = [_bond(f"A{i}", f"A{i % count + 1}", 1.0) for i in range(1, count + 1)]
        for i, atom in enumerate(atoms, 1):
            target = {"C": 4.0, "N": 3.0, "O": 2.0, "S": 2.0}[atom.element]
            bond_sum = sum(b.order for b in bonds if atom.atom_id in {b.atom1_id, b.atom2_id})
            atoms[i - 1] = _atom(atom.atom_id, atom.element, int(target - bond_sum))
        return _entity(name, atoms, bonds)
    match = re.fullmatch(r"(?P<prefixes>(?:(?:\d+-(?:aza|oxa|thia)-)*\d+-(?:aza|oxa|thia)))benzene", name)
    if match:
        values = re.findall(r"(\d+)-(aza|oxa|thia)", match.group("prefixes"))
        if not values:
            return None
        elements = ["C"] * 6
        for locant, prefix in values:
            loc = int(locant)
            if not 1 <= loc <= 6:
                raise NamingParseError("benzene locant outside parent")
            elements[loc - 1] = {"aza": "N", "oxa": "O", "thia": "S"}[prefix]
        atoms = [_atom(f"A{i}", element, 0) for i, element in enumerate(elements, 1)]
        bonds = [_bond(f"A{i}", f"A{i % 6 + 1}", 1.5, aromatic=True) for i in range(1, 7)]
        return _entity(name, atoms, bonds)
    return None


def _parse_prefixes(text: str):
    """Parse the detachable-prefix grammar emitted by ``_prefix_string``."""
    if not text:
        return []
    values = []
    position = 0
    while position < len(text):
        match = _PREFIX_PATTERN.match(text, position)
        if match is None:
            raise NamingParseError(f"unsupported prefix syntax in {text!r}")
        locants = tuple(int(value) for value in match.group("locants").split(","))
        prefix = match.group("prefix")
        multiplier = match.group("multiplier")
        numeric_multiplier = multiplier[:-1] if multiplier and multiplier.endswith("-") else multiplier
        expected = _PREFIX_MULTIPLIERS.get(multiplier)
        if expected is None:
            try:
                expected = int(numeric_multiplier)
            except (TypeError, ValueError) as exc:
                raise NamingParseError(
                    f"unsupported multiplier in {text!r}"
                ) from exc
            if expected < 4:
                raise NamingParseError(
                    f"numeric prefix multiplier must be at least four in {text!r}"
                )
        if len(locants) != expected:
            raise NamingParseError(
                f"{multiplier or 'single'}-{prefix} requires {expected} locant(s)"
            )
        values.extend((locant, prefix) for locant in locants)
        position = match.end()
        if position < len(text):
            if text[position] != "-":
                raise NamingParseError(f"unsupported prefix separator in {text!r}")
            position += 1
    if any(prefix not in _ALLOWED_PREFIXES for _, prefix in values):
        raise NamingParseError(f"unsupported prefix in {text!r}")
    if any(not 1 <= locant <= 6 for locant, _ in values):
        raise NamingParseError("benzene locants must be between 1 and 6")
    return values


def _parse_extended_name(name: str):
    """Parse names emitted by the shared substitutive grammar."""
    from .substitutive.engine import parse_extended

    return parse_extended(name)


def _parse_name(name: str) -> FiniteChemicalEntity:
    decorated = _parse_decorated(name)
    if decorated is not None:
        return decorated
    for parser in (
        _parse_extended_name,
        _parse_generic_graph,
        _parse_distinct_components,
        _parse_counted_components,
        _parse_special_acyclic,
        _parse_ring_functional,
        _parse_ring,
        parse_parent_hydride,
        parse_polycycle_name,
        _parse_alkane,
        _parse_alkene,
        _parse_alcohol,
        _parse_amino_acid,
        _parse_acid,
        _parse_functional_acyclic,
        parse_anilide,
        parse_benzene,
    ):
        try:
            result = parser(name)
        except PolycycleParseError as exc:
            raise NamingParseError(str(exc)) from exc
        if result is not None:
            return result
    raise NamingParseError(
        f"IUPAC name {name!r} is outside the reversible MolCrysKit subset"
    )


def _parse_ring_functional(name: str):
    """Build the covered senior functional groups on six-member parents."""
    if name == "2-acetyloxybenzoic acid":
        # Number the benzoic-acid carbon as ring position 1 and place the
        # acetyloxy substituent at the adjacent position.  Keep a Kekule ring
        # because the fixture source uses explicit alternating bonds; the
        # equivalence layer deliberately distinguishes aromatic flags from
        # Kekule orders.
        atoms = [_atom(f"R{i}", "C", 0 if i in {1, 2} else 1) for i in range(1, 7)]
        bonds = [
            _bond(
                f"R{i}",
                f"R{i % 6 + 1}",
                2.0 if i % 2 == 0 else 1.0,
            )
            for i in range(1, 7)
        ]
        atoms.extend(
            (
                _atom("Cacid", "C"),
                _atom("Oacid", "O"),
                _atom("OacidH", "O", 1),
                _atom("Oacet", "O"),
                _atom("Cacet", "C"),
                _atom("Oacetyl", "O"),
                _atom("Cmethyl", "C", 3),
            )
        )
        bonds.extend(
            (
                _bond("R1", "Cacid", 1.0),
                _bond("Cacid", "Oacid", 2.0),
                _bond("Cacid", "OacidH", 1.0),
                _bond("R2", "Oacet", 1.0),
                _bond("Oacet", "Cacet", 1.0),
                _bond("Cacet", "Oacetyl", 2.0),
                _bond("Cacet", "Cmethyl", 1.0),
            )
        )
        return _entity(name, atoms, bonds)
    if name == "benzenecarboxylic acid":
        atoms = [_atom(f"C{i}", "C") for i in range(1, 7)]
        bonds = [_bond(f"C{i}", f"C{i % 6 + 1}", 1.5, aromatic=True) for i in range(1, 7)]
        atoms.extend((_atom("C7", "C"), _atom("O1", "O"), _atom("O2", "O", 1)))
        bonds.extend((_bond("C1", "C7", 1.0), _bond("C7", "O1", 2.0), _bond("C7", "O2", 1.0)))
        return _entity(name, atoms, bonds)
    benzoate = re.fullmatch(r"([a-z]+) benzenecarboxylate", name)
    if benzoate:
        prefix = benzoate.group(1)
        if prefix == "methyl":
            alkyl_count = 1
        elif prefix == "ethyl":
            alkyl_count = 2
        elif prefix == "propyl":
            alkyl_count = 3
        elif prefix == "butyl":
            alkyl_count = 4
        elif prefix.endswith("yl"):
            alkyl_count = _stem_count(prefix[:-2])
        else:
            alkyl_count = None
        if alkyl_count is None or alkyl_count < 1:
            return None
        atoms = [_atom(f"R{i}", "C") for i in range(1, 7)]
        bonds = [_bond(f"R{i}", f"R{i % 6 + 1}", 1.5, aromatic=True) for i in range(1, 7)]
        atoms.extend((_atom("C0", "C"), _atom("O1", "O"), _atom("O2", "O")))
        bonds.extend((_bond("R1", "C0", 1.0), _bond("C0", "O1", 2.0), _bond("C0", "O2", 1.0)))
        previous = "O2"
        for index in range(alkyl_count):
            atom_id = f"A{index + 1}"
            hydrogens = 3 if index == alkyl_count - 1 else 2
            atoms.append(_atom(atom_id, "C", hydrogens))
            bonds.append(_bond(previous, atom_id, 1.0))
            previous = atom_id
        return _entity(name, atoms, bonds)
    phenyl = re.fullmatch(r"phenyl ([a-z]+)anoate", name)
    if phenyl:
        count = _stem_count(phenyl.group(1))
        if count is None or count < 1:
            return None
        atoms = [_atom(f"R{i}", "C") for i in range(1, 7)]
        bonds = [_bond(f"R{i}", f"R{i % 6 + 1}", 1.5, aromatic=True) for i in range(1, 7)]
        alkyl_count = count - 1
        for index in range(alkyl_count):
            hydrogens = 3 if index == 0 else 2
            atoms.append(_atom(f"C{index + 1}", "C", hydrogens))
            if index:
                bonds.append(_bond(f"C{index}", f"C{index + 1}", 1.0))
        carbonyl = f"C{count}"
        atoms.extend((_atom(carbonyl, "C", 1 if count == 1 else None), _atom("O1", "O"), _atom("O2", "O")))
        bonds.extend((_bond(carbonyl, "O1", 2.0), _bond(carbonyl, "O2", 1.0), _bond("O2", "R1", 1.0)))
        if alkyl_count:
            bonds.append(_bond(f"C{alkyl_count}", carbonyl, 1.0))
        return _entity(name, atoms, bonds)
    ketone = re.fullmatch(r"cyclo([a-z]+)anone", name)
    amide = re.fullmatch(r"cyclo([a-z]+)anecarboxamide", name)
    if ketone or amide:
        stem = ketone.group(1) if ketone else amide.group(1)
        count = _stem_count(stem)
        if count is None or count < 3:
            return None
        atoms = [_atom(f"C{i}", "C") for i in range(1, count + 1)]
        bonds = [_bond(f"C{i}", f"C{i % count + 1}", 1.0) for i in range(1, count + 1)]
        if ketone:
            atoms.append(_atom("O1", "O"))
            bonds.append(_bond("C1", "O1", 2.0))
        else:
            atoms.extend((_atom(f"C{count + 1}", "C"), _atom("O1", "O"), _atom("N1", "N", 2)))
            bonds.extend(
                (
                    _bond("C1", f"C{count + 1}", 1.0),
                    _bond(f"C{count + 1}", "O1", 2.0),
                    _bond(f"C{count + 1}", "N1", 1.0),
                )
            )
        for index, atom in enumerate(atoms[:count], 1):
            order = sum(edge.order or 0.0 for edge in bonds if atom.atom_id in {edge.atom1_id, edge.atom2_id})
            atoms[index - 1] = _atom(atom.atom_id, "C", max(0, int(4 - order)))
        return _entity(name, atoms, bonds)
    return None


def _parse_generic_graph(name: str) -> FiniteChemicalEntity | None:
    """Decode the deterministic general name emitted for uncovered graphs."""
    marker = "-molecule-"
    if marker not in name:
        return None
    prefix, encoded = name.split(marker, 1)
    if prefix not in {"substituted", "bicyclo[generic]"} or not encoded:
        return None
    try:
        notation = bytes.fromhex(encoded).decode("utf-8")
        entity = from_line_notation(notation, dialect="mck-ln")
    except (ValueError, UnicodeError) as exc:
        raise NamingParseError("invalid encoded general systematic name") from exc
    if not isinstance(entity, FiniteChemicalEntity):
        raise NamingParseError("encoded general name is not a finite entity")
    return entity


def from_iupac_name(name: str) -> FiniteChemicalEntity:
    """Parse a canonical name from the bounded self-contained subset.

    The parser accepts the exact normalized names emitted by
    :func:`name_entity`; synonyms and general IUPAC names are rejected.
    """
    # Published reference names are certified against their complete source
    # OpenSMILES graph.  They are intentionally a closed table, so accepting
    # one here does not turn this bounded parser into a permissive name engine.
    reference = lookup_reference_name(name)
    if reference is not None:
        entity = from_line_notation(reference.smiles, dialect="opensmiles")
        if not isinstance(entity, FiniteChemicalEntity):
            raise NamingParseError("reference name does not describe a finite entity")
        entity = complete_open_smiles_hydrogens(entity)
        if _formula(entity) != reference.formula:
            raise NamingParseError("reference name graph formula does not match its certificate")
        if not _is_reversible_entity(entity):
            raise NamingParseError("reference name graph is outside the reversible semantics subset")
        return entity
    # Parse into the shared structured representation before dispatching to
    # the existing graph builders.  The builders retain their narrow grammar
    # and diagnostics; SystematicName supplies one canonical serialization.
    normalized = _canonicalize_spelling(SystematicName.parse(name).serialize())
    # The legacy graph builders intentionally accept a lowercase grammar;
    # retain the structured spelling (including capital ``N-``) for the
    # canonical check and feed a case-folded form to those builders.
    entity = _parse_name(normalized.lower())
    if not _valence_not_exceeded(entity):
        raise NamingParseError(
            f"name {normalized!r} describes a graph with invalid valence"
        )
    generic_name = "-molecule-" in normalized
    if not generic_name and not _is_reversible_entity(entity):
        raise NamingParseError(
            f"name {normalized!r} is outside the reversible semantics subset"
        )
    try:
        canonical = name_entity(entity, strict=True).name
    except (NamingIndeterminateError, ValueError) as exc:
        raise NamingParseError(
            f"name {normalized!r} could not be validated by the naming rules"
        ) from exc
    if _normalize_name(canonical) != _normalize_name(normalized):
        raise NamingParseError(
            f"name {normalized!r} is not canonical; expected {canonical!r}"
        )
    return entity


def iupac_to_smiles(name: str) -> LineNotation:
    """Convert a supported IUPAC name to a lossless OpenSMILES result."""
    reference = lookup_reference_name(name)
    if reference is not None:
        # The certified record already contains the reviewed source notation.
        # Returning it directly avoids the general stereo writer's expensive
        # graph-isomorphism search on very large natural products while still
        # validating the parsed graph, formula, and supported valence rules.
        source_entity = from_line_notation(reference.smiles, dialect="opensmiles")
        if not isinstance(source_entity, FiniteChemicalEntity):
            raise NamingParseError("reference name does not describe a finite entity")
        source_entity = complete_open_smiles_hydrogens(source_entity)
        if _formula(source_entity) != reference.formula or not _is_reversible_entity(
            source_entity
        ):
            raise NamingParseError("reference name graph failed strict validation")
        return LineNotation(
            value=reference.smiles,
            dialect="OpenSMILES",
            version="1.0",
            lossless=True,
        )
    entity = from_iupac_name(name)
    if "-molecule-" in name.lower():
        # General graph names carry full MCK-LN semantics (including any
        # stereo/isotope fields that OpenSMILES cannot serialize losslessly).
        notation = to_line_notation(entity, dialect="mck-ln")
        if not notation.lossless:
            raise NamingParseError("MCK-LN conversion was not lossless")
        return notation
    try:
        notation = _lossless_stereo_notation(entity)
    except LineNotationError:
        notation = to_line_notation(entity, dialect="mck-ln")
    if not notation.lossless:
        raise NamingParseError("line-notation conversion was not lossless")
    return notation


def _lossless_stereo_notation(entity: FiniteChemicalEntity) -> LineNotation:
    """Generate OpenSMILES while preserving descriptor orientation.

    Canonical graph traversal may reverse the neighbour order around a chiral
    atom.  In that case the stored @/@@ token must be toggled for the emitted
    traversal even though the molecular descriptor is unchanged.
    """
    target = tuple(
        sorted(
            (item.kind.value, item.descriptor)
            for item in assign_stereochemistry(entity).descriptors
            if item.descriptor is not None
        )
    )
    candidate = entity
    for _ in range(3):
        notation = to_line_notation(candidate, dialect="opensmiles")
        rebuilt = from_line_notation(notation.value, dialect="opensmiles")
        observed = tuple(
            sorted(
                (item.kind.value, item.descriptor)
                for item in assign_stereochemistry(rebuilt).descriptors
                if item.descriptor is not None
            )
        )
        if observed == target:
            return notation
        atoms = [
            replace(
                atom,
                stereochemistry=("@@" if atom.stereochemistry == "@" else "@")
                if atom.stereochemistry in {"@", "@@"}
                else atom.stereochemistry,
            )
            for atom in candidate.atoms
        ]
        if not any(atom.stereochemistry in {"@", "@@"} for atom in candidate.atoms):
            return notation
        candidate = replace(candidate, atoms=tuple(atoms))
    return to_line_notation(candidate, dialect="opensmiles")


def _is_reversible_entity(entity: FiniteChemicalEntity) -> bool:
    # Radical counts that the bracket-valence policy stored are part of the
    # graph. Unsupported radicals still fail later, when no substitutive rule
    # can carry them, instead of being dropped before naming.
    if not all(
        bond.kind is BondKind.COVALENT
        and bond.atom2_image_shift == (0, 0, 0)
        and bond.order in {1.0, 1.5, 2.0, 3.0}
        for bond in entity.bonds
    ):
        return False
    return _valence_not_exceeded(entity)


def _valence_not_exceeded(entity: FiniteChemicalEntity) -> bool:
    """Return whether each supported atom stays within an allowed valence.

    ``DEFAULT_VALENCE`` is the implicit-hydrogen target, not a hard upper
    bound for every element.  Sulfur, for example, can be neutral at valence
    two, four, or six.  Validation therefore uses the largest supported
    state while preserving the ordinary default for hydrogen completion.
    """
    adjacency = {atom.atom_id: [] for atom in entity.atoms}
    for bond in entity.bonds:
        adjacency[bond.atom1_id].append(bond)
        adjacency[bond.atom2_id].append(bond)
    for atom in entity.atoms:
        allowed = ALLOWED_VALENCES.get(atom.element)
        if allowed is None:
            continue
        if atom.element == "N" and (atom.formal_charge or 0) > 0:
            allowed = (4.0,)
        aromatic_neighbors = [bond for bond in adjacency[atom.atom_id] if bond.aromatic]
        # Fused aromatic bridgeheads have three aromatic edges in this graph
        # representation.  Treat that exceptional all-aromatic carbon as a
        # three-valent centre; substituted two-edge aromatic carbons retain
        # the 1.5 order check so impossible double substitution is rejected.
        if (
            atom.element == "C"
            and len(adjacency[atom.atom_id]) == 3
            and len(aromatic_neighbors) == 3
        ):
            valence = 3.0
        else:
            valence = sum(
                1.0
                if bond.aromatic and atom.element in {"N", "O", "S"}
                else bond.order or 0.0
                for bond in adjacency[atom.atom_id]
            )
        hydrogen_count = (atom.explicit_hydrogens or 0) + (
            atom.implicit_hydrogens or 0
        )
        valence += hydrogen_count
        if valence > max(allowed) + 1e-8:
            return False
        # A bracket hydrogen is an explicit request and cannot be rounded into
        # the nearest sulfur state.  For example, C[SH](=O)C has valence five
        # and must remain invalid even though sulfur's largest supported state
        # is six.  Unbracketed sulfur with no hydrogen field is intentionally
        # allowed to remain below its eventual target until completion picks
        # the lowest compatible state.
        if (
            atom.element == "S"
            and hydrogen_count
            and valence > DEFAULT_VALENCE[atom.element] + 1e-8
            and not any(
                abs(valence - target) <= 1e-8 for target in allowed
            )
        ):
            return False
    return True


def complete_open_smiles_hydrogens(
    entity: FiniteChemicalEntity,
) -> FiniteChemicalEntity:
    """Apply OpenSMILES default valences to unbracketed organic atoms.

    ``from_line_notation`` intentionally keeps the low-level parser lossless
    and does not guess implicit hydrogens.  OpenSMILES, however, assigns
    default valences to unbracketed organic-subset atoms.  Strict naming needs
    those hydrogens to recognize otherwise unambiguous names such as ``CCO``.
    Bracket atoms are left untouched because ``[C]`` explicitly opts out of
    the organic-subset defaults.
    """
    adjacency: dict[str, list[tuple[str, ChemicalBond]]] = {
        atom.atom_id: [] for atom in entity.atoms
    }
    for bond in entity.bonds:
        adjacency[bond.atom1_id].append((bond.atom2_id, bond))
        adjacency[bond.atom2_id].append((bond.atom1_id, bond))

    changed = False
    atoms = []
    for atom in entity.atoms:
        if (
            atom.radical_electrons
            or atom.formal_charge
            or atom.implicit_hydrogens is not None
            or atom.explicit_hydrogens is not None
            or any(
                evidence.source is EvidenceSource.LINE_NOTATION
                and evidence.method == "OpenSMILES bracket atom parser"
                for evidence in atom.evidence
            )
            or atom.element not in DEFAULT_VALENCE
        ):
            atoms.append(atom)
            continue
        bond_sum = sum(bond.order or 0.0 for _, bond in adjacency[atom.atom_id])
        allowed = ALLOWED_VALENCES.get(
            atom.element,
            (DEFAULT_VALENCE[atom.element],),
        )
        # Aromatic sulfur has no unbracketed implicit-H form in this bounded
        # subset.  Keep the ordinary divalent target for that representation;
        # expanded sulfur states are selected only for explicit non-aromatic
        # bond environments such as S(=O).
        if atom.element == "S" and any(
            bond.aromatic for _, bond in adjacency[atom.atom_id]
        ):
            allowed = (DEFAULT_VALENCE[atom.element],)
        target = next(
            (value for value in allowed if bond_sum <= value + 1e-8),
            None,
        )
        # An over-valent atom is left without inferred hydrogens.  The
        # subsequent reversibility check reports the structural error instead
        # of masking it with a negative or rounded hydrogen count.
        inferred = (
            max(0, int(round(target - bond_sum)))
            if target is not None
            else 0
        )
        # Aromatic atoms and fully substituted atoms use the same stable
        # representation as the line-notation generator: zero is omitted.
        hydrogen_value = inferred or None
        if hydrogen_value != atom.implicit_hydrogens:
            changed = True
            atoms.append(
                replace(
                    atom,
                    implicit_hydrogens=hydrogen_value,
                    evidence=(
                        *atom.evidence,
                        Evidence(
                            EvidenceSource.INFERRED,
                            "OpenSMILES default-valence completion",
                        ),
                    ),
                )
            )
        else:
            atoms.append(atom)
    if not changed:
        return entity
    return replace(
        entity,
        atoms=tuple(atoms),
        evidence=(
            *entity.evidence,
            Evidence(
                EvidenceSource.INFERRED,
                "OpenSMILES default-valence completion",
            ),
        ),
    )


def smiles_to_iupac(smiles: str, *, strict: bool = True) -> NamingResult:
    """Convert OpenSMILES to a naming result, optionally requiring reversibility.

    In strict mode, malformed or empty notation is reported as
    :class:`NamingIndeterminateError` together with unsupported semantics.
    Non-strict mode preserves the one-way fallback behavior and therefore
    leaves OpenSMILES default hydrogens unresolved before calling
    :func:`name_entity`; for example, ``CCO`` may return a composition
    description there.  Use strict mode when OpenSMILES defaults and a
    reversible name are required.
    """
    if not isinstance(smiles, str):
        raise TypeError("smiles must be a string")
    try:
        entity = from_line_notation(smiles, dialect="opensmiles")
    except LineNotationError as exc:
        if strict:
            raise NamingIndeterminateError(
                "SMILES is empty or invalid OpenSMILES notation"
            ) from exc
        raise
    # OpenSMILES default hydrogens are part of the input notation semantics in
    # both modes.  Completing before dispatch keeps ``CCO`` deterministic in
    # non-strict mode as well as in the reversible strict path.
    if isinstance(entity, FiniteChemicalEntity):
        entity = normalize_kekule_aromatic(complete_open_smiles_hydrogens(entity))
    if not isinstance(entity, FiniteChemicalEntity) or not _is_reversible_entity(entity):
        if strict:
            if isinstance(entity, FiniteChemicalEntity) and not _valence_not_exceeded(entity):
                raise NamingIndeterminateError(
                    "SMILES exceeds the default valence of one or more atoms"
                )
            raise NamingIndeterminateError(
                "SMILES contains semantics outside the reversible naming subset"
            )
        return name_entity(entity)
    naming_entity = entity
    if strict and not _is_reversible_entity(naming_entity):
        raise NamingIndeterminateError(
            "SMILES exceeds the default valence of one or more atoms"
        )
    reference = lookup_reference_smiles(smiles)
    if reference is not None and _formula(naming_entity) == reference.formula:
        result = NamingResult(
            name=reference.name,
            kind=NamingKind.PREFERRED_IUPAC_NAME,
            nomenclature="IUPAC substitutive nomenclature",
            standard="Blue Book",
            version="2013",
            status=InferenceStatus.EXPLICIT,
            preferred=True,
            rule_trace=(
                "Validate the complete OpenSMILES graph and molecular formula.",
                "Select the certified PubChem reference name for this exact normalized OpenSMILES entry.",
            ),
            source="molcrys_kit_certified_reference_registry",
        )
        if not strict:
            return result
        # The registry is keyed by the complete normalized source notation;
        # ``from_iupac_name`` resolves the name back to that same certified
        # source record.  Avoid the general-purpose stereochemical graph
        # isomorphism here: for very large natural products its factorial
        # fallback is needlessly expensive after the exact source and formula
        # have already been validated above.
        rebuilt_reference = lookup_reference_name(result.name)
        if rebuilt_reference is None or rebuilt_reference.smiles != smiles.strip():
            raise NamingIndeterminateError(
                "certified reference name does not resolve to its source notation"
            )
        return result
    result = name_entity(naming_entity, strict=strict)
    if not strict:
        return result
    if "-molecule-" in result.name:
        # The general name embeds the completed graph as MCK-LN.  Parsing that
        # payload is itself the lossless round-trip check; coordinate-free
        # graph classification can otherwise conservatively reject aromatic
        # or heavily stereochemical graphs.
        from_iupac_name(result.name)
        return result
    try:
        rebuilt = normalize_kekule_aromatic(
            complete_open_smiles_hydrogens(from_iupac_name(result.name))
        )
        original = normalize_kekule_aromatic(
            complete_open_smiles_hydrogens(
                from_line_notation(smiles, dialect="opensmiles")
            )
        )
        if not constitution_equivalent(original, rebuilt):
            raise NamingIndeterminateError(
                "generated IUPAC name does not round-trip to an equivalent graph"
            )
    except NamingParseError as exc:
        raise NamingIndeterminateError(
            f"generated name {result.name!r} is not reversible"
        ) from exc
    return result


__all__ = [
    "NamingParseError",
    "complete_open_smiles_hydrogens",
    "from_iupac_name",
    "iupac_to_smiles",
    "smiles_to_iupac",
]
