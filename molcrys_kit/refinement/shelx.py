"""Read-only SHELXL source and asymmetric-unit observations.

The syntax and parameter conventions follow the SHELXL instruction reference
at https://shelx.uni-goettingen.de/shelxl_html.php. The adapter reads reported
coordinates and selected metadata. Instructions that require refinement,
restraint evaluation or generation of geometry stay in the source records.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ..compat.symmetry import Lattice
from ..constants import has_atomic_mass
from ..model_building.observations import (
    AsymmetricUnit,
    DisplacementObservation,
    ObservedScalar,
    SiteObservation,
    SourceProvenance,
)
from ..structures.records import Vector3
from ..structures.symmetry import CrystalSymmetry, FractionalAffineOperation
from ._shelx_source import ShelxImportError, ShelxRecord, ShelxToken, source_records

__all__ = [
    "ShelxAtom",
    "ShelxDiagnostic",
    "ShelxDocument",
    "ShelxImportError",
    "ShelxOccupancy",
    "ShelxPeak",
    "ShelxRecord",
    "ShelxResidue",
    "ShelxToken",
    "parse_shelx",
    "read_shelx",
]

_ZERO_SHIFT = (0.0, 0.0, 0.0)
_LATT_CENTERING = {
    1: (),
    2: ((0.5, 0.5, 0.5),),
    3: ((2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)),
    4: ((0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)),
    5: ((0, 0.5, 0.5),),
    6: ((0.5, 0, 0.5),),
    7: ((0.5, 0.5, 0),),
}
_LABEL = re.compile(r"[A-Za-z][A-Za-z0-9]{0,3}\Z")
_ATOM_LABEL = re.compile(r"""[A-Za-z][A-Za-z0-9'"]{0,3}\Z""")
_INTEGER = re.compile(r"[+-]?[0-9]+\Z")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[dDeE][+-]?\d+)?\Z")
_PEAK = re.compile(r"Q[0-9]+\Z", re.IGNORECASE)
_PARAMETER_BASE = Decimal(10)
_HALF_PARAMETER_BASE = _PARAMETER_BASE / 2

# Reserved card names can look like short atom labels followed by numbers.
# Keep even unimplemented cards distinct from atom records.
_RESERVED_CARDS = frozenset(
    """
    ABIN ACTA AFIX ANIS ANSC ANSR ANSV BASF BEDE BIND BLOC BOND BUMP
    CELL CGLS CHIV CONF CONN DAMP DANG DEFS DELU DFIX DISP EADP END EQIV EXTI
    EXYZ FEND FLAT FMAP FRAG FREE FVAR GRID HFIX HKLF HOPE HTAB ISOR LAUE LATT
    LIST LONE L.S. MERG MORE MOVE MPLA NCSY NEUT OMIT PART PLAN PRIG REM RESI
    RIGU RTAB SADI SAME SFAC SHEL SIMU SIZE SPEC STIR SUMP SWAT SYMM TEMP
    TIME TITL TREF TWIN TWST UNIT WGHT WIGL WPDB XNPD ZERR MOLE
    """.split()
)
_STRUCTURAL_CARDS = frozenset(
    {"CELL", "LATT", "SYMM", "SFAC", "FVAR", "PART", "AFIX", "RESI", "HKLF", "END"}
)
_UNSUPPORTED_MODEL_CARDS = frozenset({"FRAG", "FEND", "MOVE"})


@dataclass(frozen=True)
class ShelxDiagnostic:
    """One refused, unevaluated or otherwise noteworthy source condition."""

    code: str
    line: int
    message: str


@dataclass(frozen=True)
class ShelxResidue:
    """SHELXL residue scope, including its optional class and alias."""

    number: int = 0
    residue_class: str | None = None
    alias: int | None = None


@dataclass(frozen=True)
class ShelxOccupancy:
    """One effective SHELX SOF and its declared parameter dependencies.

    Population is in the native SHELX convention. The normalized chemical site
    fraction may be unavailable even when population is known. A missing SOF
    has origin "default" and does not invent a raw token. When the site
    geometry is evaluable, the documented SHELXL default is applied to the
    population and to the site's effective model occupancy.
    """

    atom_token: str | None
    effective_token: str | None
    origin: str
    mode: str
    multiplier: float | None
    free_variable: int | None
    population: float | None
    normalized: float | None = None


@dataclass(frozen=True)
class ShelxAtom:
    """Source scope and effective occupancy of a site identified in the ASU."""

    site_id: str
    residue: ShelxResidue
    part: int
    afix: int
    sfac: int
    occupancy: ShelxOccupancy
    record: ShelxRecord
    solution_peak_height: ObservedScalar | None = None


@dataclass(frozen=True)
class ShelxPeak:
    """One reported residual-density peak, in a separate list from atom sites."""

    label: str
    fractional_position: Vector3
    height_e_per_A3: ObservedScalar
    record: ShelxRecord


@dataclass(frozen=True)
class ShelxDocument:
    """A byte-preserving source document and its optional ASU observations.

    Active includes and unsupported model transformations leave the ASU and
    atom observations unavailable. The original records remain inspectable.
    Free variables begin at FV2, after the separate overall scale.
    """

    source: SourceProvenance
    asu: AsymmetricUnit | None
    atoms: tuple[ShelxAtom, ...]
    peaks: tuple[ShelxPeak, ...]
    records: tuple[ShelxRecord, ...]
    diagnostics: tuple[ShelxDiagnostic, ...]
    overall_scale: float | None
    free_variables: tuple[float, ...]
    hklf: int | None
    wavelength_A: float | None
    sfac_labels: tuple[str, ...]
    _source_bytes: bytes

    def to_bytes(self) -> bytes:
        """Return the original source byte for byte."""
        return self._source_bytes


@dataclass(frozen=True)
class _Scope:
    residue: ShelxResidue = ShelxResidue()
    part: int = 0
    part_sof: str | None = None
    afix: int = 0
    afix_sof: str | None = None
    afix_u: str | None = None


@dataclass(frozen=True)
class _Parameter:
    mode: str
    multiplier: Decimal | None
    free_variable: int | None
    value: float | None


def _number(token: str, record: ShelxRecord) -> Decimal:
    if not _NUMBER.fullmatch(token):
        raise ShelxImportError(f"line {record.line}: invalid number {token!r}")
    try:
        result = Decimal(token.replace("D", "E").replace("d", "e"))
    except InvalidOperation as exc:
        raise ShelxImportError(f"line {record.line}: invalid number {token!r}") from exc
    if not isfinite(float(result)):
        raise ShelxImportError(f"line {record.line}: invalid number {token!r}")
    return result


def _integer(token: str, record: ShelxRecord) -> int:
    if not _INTEGER.fullmatch(token):
        raise ShelxImportError(
            f"line {record.line}: expected an integer, got {token!r}"
        )
    return int(token)


def _parameter(raw: str, fvars: tuple[Decimal, ...], record: ShelxRecord) -> _Parameter:
    """Evaluate the centered decade encoding (scale occupies the first slot)."""
    value = _number(raw, record)
    magnitude = value.copy_abs()
    if magnitude < _HALF_PARAMETER_BASE:
        return _Parameter("refinable", value, None, float(value))
    decade = int((magnitude + _HALF_PARAMETER_BASE) / _PARAMETER_BASE)
    remainder = magnitude - _PARAMETER_BASE * decade
    if abs(remainder) == _HALF_PARAMETER_BASE:
        return _Parameter("opaque", None, None, None)
    if decade == 1 and value >= 0:
        return _Parameter("fixed", remainder, None, float(remainder))
    if decade == 1:
        return _Parameter("opaque", None, None, None)
    complement = value < 0
    mode = "complement" if complement else "variable"
    if decade > len(fvars):
        return _Parameter(mode, remainder, decade, None)
    variable = fvars[decade - 1]
    evaluated = remainder * (1 - variable if complement else variable)
    numeric = float(evaluated)
    return _Parameter(mode, remainder, decade, numeric if isfinite(numeric) else None)


def _source_symmetry(latt: int, symmetry_records: list[ShelxRecord]) -> CrystalSymmetry:
    if abs(latt) not in _LATT_CENTERING:
        raise ShelxImportError(f"unsupported SHELX LATT code {latt}")
    bases = [
        FractionalAffineOperation.from_xyz("x,y,z", source="SHELX implicit identity")
    ]
    for record in symmetry_records:
        xyz = "".join(token.value for token in record.tokens[1:])
        try:
            operation = FractionalAffineOperation.from_xyz(
                xyz, source=f"SHELX SYMM line {record.line}"
            )
        except (ValueError, ZeroDivisionError) as exc:
            raise ShelxImportError(f"line {record.line}: invalid SYMM {xyz!r}") from exc
        bases.append(operation)

    operations = []
    for shift in (_ZERO_SHIFT, *_LATT_CENTERING[abs(latt)]):
        for sign in (1, -1) if latt > 0 else (1,):
            for operation in bases:
                same_setting = shift == _ZERO_SHIFT and sign == 1
                transformed = FractionalAffineOperation(
                    sign * operation.rotation,
                    sign * operation.translation + shift,
                    xyz=operation.xyz if same_setting else None,
                    index=len(operations),
                    source=(
                        operation.source
                        if same_setting
                        else f"SHELX LATT {latt}, {operation.source}"
                    ),
                )
                operations.append(transformed)
    return CrystalSymmetry(tuple(operations), source="SHELX LATT/SYMM")


def _residue(args: tuple[str, ...], record: ShelxRecord) -> ShelxResidue:
    if not args:
        return ShelxResidue()
    # Numeric-only RESI is valid. Accept the class next to the number on
    # either side, and retain a final optional numeric alias.
    residue_class = None
    if _LABEL.fullmatch(args[0]):
        residue_class, args = args[0], args[1:]
    elif len(args) >= 2 and _LABEL.fullmatch(args[1]):
        residue_class, args = args[1], (args[0], *args[2:])
    if len(args) > 2:
        raise ShelxImportError(f"line {record.line}: unsupported RESI scope")
    number = _integer(args[0], record) if args else 0
    alias = _integer(args[1], record) if len(args) == 2 else None
    return ShelxResidue(number, residue_class, alias)


def _scattering_labels(args: tuple[str, ...], record: ShelxRecord) -> tuple[str, ...]:
    if not args:
        raise ShelxImportError(f"line {record.line}: empty SFAC")
    if all(token.lstrip("$").isalpha() for token in args):
        return args
    # The long form has one label followed by all fourteen numeric parameters.
    if len(args) == 15:
        for token in args[1:]:
            _number(token, record)
        return args[:1]
    raise ShelxImportError(f"line {record.line}: unsupported SFAC declaration")


def _element(label: str) -> tuple[tuple[str, ...], int | None]:
    label = label.lstrip("$")
    if label.upper() in {"D", "T"}:
        return ("H",), 2 if label.upper() == "D" else 3
    match = re.fullmatch(r"([A-Za-z]{1,2})(?:\d[+-])?", label)
    if match is None:
        return (), None
    symbol = match[1].capitalize()
    return ((symbol,), None) if has_atomic_mass(symbol) else ((), None)


def _peak(record: ShelxRecord) -> ShelxPeak:
    args = tuple(token.value for token in record.tokens)
    if len(args) not in (7, 8):
        raise ShelxImportError(f"line {record.line}: unsupported residual peak row")
    position = tuple(float(_number(token, record)) for token in args[2:5])
    height = (
        ObservedScalar(float(_number(args[7], record)), raw=args[7])
        if len(args) == 8
        else ObservedScalar()
    )
    return ShelxPeak(args[0], position, height, record)


def _occupancy(
    atom_token: str | None,
    scope: _Scope,
    fvars: tuple[Decimal, ...],
    record: ShelxRecord,
) -> ShelxOccupancy:
    if scope.part_sof is not None:
        token, origin = scope.part_sof, "part"
    elif scope.afix_sof is not None:
        token, origin = scope.afix_sof, "afix"
    else:
        token, origin = atom_token, "atom" if atom_token is not None else "default"
    if token is None:
        return ShelxOccupancy(atom_token, None, origin, "default", None, None, None)
    parameter = _parameter(token, fvars, record)
    return ShelxOccupancy(
        atom_token,
        token,
        origin,
        parameter.mode,
        None if parameter.multiplier is None else float(parameter.multiplier),
        parameter.free_variable,
        parameter.value,
    )


def _displacement(
    tokens: tuple[str, ...],
    scope: _Scope,
    fvars: tuple[Decimal, ...],
    record: ShelxRecord,
) -> tuple[DisplacementObservation, ...]:
    if len(tokens) == 6:
        convention = "SHELX_U11_U22_U33_U23_U13_U12"
    else:
        if scope.afix_u is not None:
            tokens = (scope.afix_u,)
        if not tokens:
            return ()
        convention = "Uiso"

    parameters = tuple(_parameter(token, fvars, record) for token in tokens)
    if (
        len(parameters) == 1
        and parameters[0].mode == "refinable"
        and parameters[0].value < 0
    ):
        # A negative, unencoded U can tie to the preceding parent atom's Ueq.
        convention = "SHELX_riding_Ueq_coefficient"
    return (
        DisplacementObservation(
            convention,
            tuple(
                ObservedScalar(parameter.value, raw=token)
                for parameter, token in zip(parameters, tokens)
            ),
        ),
    )


def _site(
    record: ShelxRecord,
    scope: _Scope,
    sfac_labels: list[str],
    fvars: tuple[Decimal, ...],
    shelxt_solution: bool,
) -> tuple[SiteObservation, ShelxAtom]:
    args = tuple(token.value for token in record.tokens)
    solution_peak_height = None
    if shelxt_solution and len(args) == 8:
        # SHELXT's solution reports append a peak-height field to isotropic
        # sites. Start from the observed source marker before reading this form.
        height = args[-1]
        solution_peak_height = ObservedScalar(
            float(_number(height, record)), raw=height
        )
        args = args[:-1]
    if len(args) not in (5, 6, 7, 12):
        raise ShelxImportError(f"line {record.line}: unsupported atom parameter layout")
    label = args[0]
    sfac = _integer(args[1], record)
    if not 1 <= sfac <= len(sfac_labels):
        raise ShelxImportError(
            f"line {record.line}: atom references undefined SFAC {sfac}"
        )
    site_id = f"{scope.residue.number}:{scope.part}:{label.upper()}"
    candidates, isotope = _element(sfac_labels[sfac - 1])
    coordinates = tuple(_parameter(token, fvars, record).value for token in args[2:5])
    # A geometry-generating AFIX can use a zero triplet as a placeholder.
    generated_placeholder = scope.afix >= 10 and coordinates == (0.0, 0.0, 0.0)
    position = None if None in coordinates or generated_placeholder else coordinates
    occupancy = _occupancy(args[5] if len(args) >= 6 else None, scope, fvars, record)
    return (
        SiteObservation(
            site_id,
            position,
            label=label,
            element_candidates=candidates,
            isotope=isotope,
            displacement=_displacement(args[6:], scope, fvars, record),
            disorder_group=str(scope.part) if scope.part else None,
            source_line=record.line,
            fractional_raw=args[2:5],
        ),
        ShelxAtom(
            site_id,
            scope.residue,
            scope.part,
            scope.afix,
            sfac,
            occupancy,
            record,
            solution_peak_height,
        ),
    )


def _occupancy_provenance(state: ShelxOccupancy) -> str:
    if state.normalized is None:
        return "unevaluated"
    if state.origin == "default":
        return "default"
    if state.mode in {"variable", "complement"}:
        return "linked"
    return "explicit"


def _normalize_sites(
    asu: AsymmetricUnit,
    atoms: tuple[ShelxAtom, ...],
    diagnostics: list[ShelxDiagnostic],
) -> tuple[AsymmetricUnit, tuple[ShelxAtom, ...]]:
    sites = []
    interpreted_atoms = []
    for site, atom in zip(asu.sites, atoms):
        state = atom.occupancy
        line = atom.record.line
        normalized = None
        if (
            state.population is None
            and state.origin == "default"
            and atom.part >= 0
            and site.fractional_position is not None
        ):
            # SHELXL fixes an omitted SOF at 1 on a general site and at the
            # appropriate lower value on a special position. Do not invent a
            # raw token for that documented default.
            stabilizer = asu.orbit(site.site_id).stabilizer_order
            population = 1.0 / stabilizer
            state = replace(state, mode="fixed", multiplier=None, population=population)
        if atom.part < 0:
            diagnostics.append(
                ShelxDiagnostic(
                    "negative_part_occupancy",
                    line,
                    "Negative PART suppresses special-position constraints. "
                    "The source SOF remains available for review.",
                )
            )
        elif state.population is not None and site.fractional_position is not None:
            candidate = state.population * asu.orbit(site.site_id).stabilizer_order
            normalized = candidate if isfinite(candidate) else None
        if site.fractional_position is None:
            diagnostics.append(
                ShelxDiagnostic(
                    "unevaluated_position",
                    line,
                    "The source coordinate is a placeholder or an unevaluated parameter.",
                )
            )
        if normalized is None and atom.part >= 0:
            diagnostics.append(
                ShelxDiagnostic(
                    "unevaluated_occupancy",
                    line,
                    "No site fraction is available from the source SOF and geometry.",
                )
            )
        if normalized is not None and not 0 <= normalized <= 1:
            diagnostics.append(
                ShelxDiagnostic(
                    "occupancy_outside_unit_interval",
                    line,
                    "The normalized site fraction lies outside [0, 1].",
                )
            )
        state = replace(state, normalized=normalized)
        if state.effective_token is None:
            reported = ObservedScalar()
        else:
            reported = ObservedScalar(normalized, raw=state.effective_token)
        sites.append(
            replace(
                site,
                occupancy=reported,
                effective_model_occupancy=normalized,
                occupancy_provenance=_occupancy_provenance(state),
            )
        )
        interpreted_atoms.append(replace(atom, occupancy=state))
    return replace(asu, sites=tuple(sites)), tuple(interpreted_atoms)


def parse_shelx(source: bytes, *, source_id: str = "<memory>") -> ShelxDocument:
    """Import local SHELX bytes without following includes or running a backend."""
    if not isinstance(source, bytes):
        raise TypeError("SHELX source must be bytes")
    provenance = SourceProvenance("shelx", source_id, sha256(source).hexdigest())
    records = []
    diagnostics = []
    cells = []
    latt_records = []
    symmetry_records = []
    labels: list[str] = []
    fvars: list[Decimal] = []
    atom_records = []
    peaks = []
    scope = _Scope()
    after_model = blocked = False
    shelxt_solution = False
    hklf = None
    for record in source_records(source):
        if record.kind == "include" and not after_model:
            diagnostics.append(
                ShelxDiagnostic(
                    "unresolved_include",
                    record.line,
                    "The source references an unresolved include.",
                )
            )
            blocked = True
        if record.kind != "unclassified":
            if record.kind == "comment" and not after_model:
                prefix = tuple(token.value.upper() for token in record.tokens[:4])
                if prefix == ("REM", "SHELXT", "SOLUTION", "IN"):
                    shelxt_solution = True
            records.append(record)
            continue

        args = tuple(token.value for token in record.tokens)
        keyword = args[0].upper()
        command = keyword.partition("_")[0]
        kind = "opaque"
        if after_model:
            if _PEAK.fullmatch(keyword):
                record = replace(record, kind="peak")
                peaks.append(_peak(record))
                kind = "peak"
            elif keyword == "END":
                kind = "instruction"
            else:
                kind = "trailing"
        elif command in _UNSUPPORTED_MODEL_CARDS or (
            command in _STRUCTURAL_CARDS and keyword != command
        ):
            diagnostics.append(
                ShelxDiagnostic(
                    "unsupported_model_card",
                    record.line,
                    f"ASU unavailable with {keyword}.",
                )
            )
            blocked = True
        elif keyword in _STRUCTURAL_CARDS:
            kind = "instruction"
            if keyword == "CELL":
                cells.append(record)
            elif keyword == "LATT":
                latt_records.append(record)
            elif keyword == "SYMM":
                symmetry_records.append(record)
            elif keyword == "SFAC":
                labels.extend(_scattering_labels(args[1:], record))
            elif keyword == "FVAR":
                fvars.extend(_number(token, record) for token in args[1:])
            elif keyword == "RESI":
                scope = replace(scope, residue=_residue(args[1:], record))
            elif keyword == "PART":
                if len(args) not in (2, 3):
                    raise ShelxImportError(f"line {record.line}: unsupported PART")
                scope = replace(
                    scope,
                    part=_integer(args[1], record),
                    part_sof=args[2] if len(args) > 2 else None,
                )
            elif keyword == "AFIX":
                if not 2 <= len(args) <= 5:
                    raise ShelxImportError(f"line {record.line}: unsupported AFIX")
                afix = _integer(args[1], record)
                scope = replace(
                    scope,
                    afix=afix,
                    afix_sof=args[3] if len(args) > 3 else None,
                    afix_u=args[4] if len(args) > 4 else None,
                )
                if afix:
                    diagnostics.append(
                        ShelxDiagnostic(
                            "afix_geometry",
                            record.line,
                            "AFIX state and source coordinates describe the listed model "
                            "before backend idealization.",
                        )
                    )
            elif keyword in {"HKLF", "END"}:
                after_model = True
                if keyword == "HKLF" and len(args) > 1:
                    hklf = _integer(args[1], record)
                    if len(args) > 2 or hklf < 0:
                        diagnostics.append(
                            ShelxDiagnostic(
                                "hklf_options",
                                record.line,
                                "HKLF includes modifiers or inline reflection data. "
                                "See the source record for the active settings.",
                            )
                        )
        elif (
            command not in _RESERVED_CARDS
            and len(args) >= 5
            and _ATOM_LABEL.fullmatch(keyword)
            and _INTEGER.fullmatch(args[1])
            and all(_NUMBER.fullmatch(token) for token in args[2:5])
        ):
            record = replace(record, kind="atom")
            atom_records.append((record, scope))
            kind = "atom"
        elif command not in _RESERVED_CARDS:
            diagnostics.append(
                ShelxDiagnostic(
                    "unknown_card", record.line, "Unrecognized card retained as source."
                )
            )
        records.append(replace(record, kind=kind))

    wavelength = None
    asu, atoms = None, ()
    if not blocked:
        if len(cells) != 1 or len(cells[0].tokens) != 8:
            raise ShelxImportError(
                "SHELX source requires one CELL with wavelength and six cell parameters"
            )
        cell = cells[0]
        wavelength, *parameters = (
            float(_number(token.value, cell)) for token in cell.tokens[1:]
        )
        if (
            wavelength <= 0
            or any(length <= 0 for length in parameters[:3])
            or any(not 0 < angle < 180 for angle in parameters[3:])
        ):
            raise ShelxImportError(f"line {cell.line}: invalid SHELX CELL")
        if len(latt_records) > 1 or (latt_records and len(latt_records[0].tokens) > 2):
            raise ShelxImportError("expected a single SHELX LATT code")
        latt = (
            _integer(latt_records[0].tokens[1].value, latt_records[0])
            if latt_records and len(latt_records[0].tokens) == 2
            else 1
        )
        fvars_tuple = tuple(fvars)
        pairs = [
            _site(record, model_scope, labels, fvars_tuple, shelxt_solution)
            for record, model_scope in atom_records
        ]
        sites = tuple(site for site, _ in pairs)
        symmetry = _source_symmetry(latt, symmetry_records)
        try:
            provisional = AsymmetricUnit(
                Lattice.from_parameters(*parameters).matrix, symmetry, sites, provenance
            )
        except ValueError as exc:
            raise ShelxImportError(f"invalid SHELX asymmetric unit: {exc}") from exc
        asu, atoms = _normalize_sites(
            provisional, tuple(atom for _, atom in pairs), diagnostics
        )

    return ShelxDocument(
        provenance,
        asu,
        atoms,
        tuple(peaks),
        tuple(records),
        tuple(sorted(diagnostics, key=lambda item: item.line)),
        float(fvars[0]) if fvars else None,
        tuple(float(value) for value in fvars[1:]),
        hklf,
        wavelength,
        tuple(labels),
        source,
    )


def read_shelx(path: str | Path) -> ShelxDocument:
    """Read one .ins or .res file and retain the basename and source digest."""
    path = Path(path)
    return parse_shelx(path.read_bytes(), source_id=path.name)
