"""
Utilities for parsing CIF ``_chemical_formula_moiety`` values.

The parser intentionally keeps moiety fragments unscaled: ``0.5(C3 H8 O1)``
represents a fragment whose stored element counts are still ``C3 H8 O1`` and
whose multiplier is ``0.5``.  Element counts may themselves be decimal for
disorder averages (for example ``Cl0.5``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple
import warnings


@dataclass(frozen=True)
class Fragment:
    """One fragment from a CIF ``_chemical_formula_moiety`` value."""

    multiplier: float
    # Counts may be fractional for disordered CIF moieties (e.g. ``Cl0.5``).
    # Integer values are kept as ``int`` for backwards compatibility, while
    # decimal values are represented as ``float``.
    composition: Dict[str, float]
    charge: int
    raw: str


# CIF formula counts are commonly decimal values (``Cl2.5``), and a few
# producers omit the leading zero (``.5``).  Keep the numeric grammar strict so
# malformed values still trigger the parser's existing warning/fallback path.
_DECIMAL_RE = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
_ELEMENT_RE = re.compile(rf"([A-Z][a-z]?)({_DECIMAL_RE})?")
_CHARGE = r"(?:(?:[0-9]*\.?[0-9]+)?[+-]|[+-][0-9]+)"
_CLOSING = {"(": ")", "[": "]", "{": "}"}


def parse_moiety_string(value: Optional[str]) -> Optional[List[Fragment]]:
    """
    Parse a CIF ``_chemical_formula_moiety`` value.

    Returns ``None`` for absent, unknown, or malformed values so callers can
    fall back to the geometric heuristic path.
    """
    if value is None:
        return None

    text = _normalise_moiety_text(str(value))
    if not text or text == "?":
        return None

    try:
        _check_brackets(text)
        fragments = [
            _parse_fragment(unit)
            for token in _split_top_level(text)
            for unit in _split_units(token)
        ]
    except ValueError as exc:
        warnings.warn(
            f"Could not parse _chemical_formula_moiety={value!r}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    return fragments or None


def heavy_signature(composition: Dict[str, float]) -> Tuple[Tuple[str, float], ...]:
    """Return a hashable composition signature with hydrogen removed."""
    return tuple(
        sorted((element, count) for element, count in composition.items() if element != "H")
    )


def match_molecule_to_fragment(
    symbols: List[str], fragments: List[Fragment]
) -> Optional[Fragment]:
    """
    Match a molecule to exactly one moiety fragment by heavy-atom composition.

    Ambiguous or missing matches return ``None`` with a warning, leaving the
    caller free to use the existing heuristic result.
    """
    target = heavy_signature(dict(Counter(s for s in symbols if s != "H")))
    matches = [
        fragment
        for fragment in fragments
        if heavy_signature(fragment.composition) == target
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        warnings.warn(
            "Ambiguous _chemical_formula_moiety fragment match for heavy "
            f"signature {target}: {[m.raw for m in matches]}",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        warnings.warn(
            "No _chemical_formula_moiety fragment matches heavy "
            f"signature {target}",
            RuntimeWarning,
            stacklevel=2,
        )
    return None


def _normalise_moiety_text(value: str) -> str:
    text = value.strip()

    # pymatgen usually strips CIF quoting, but tests and callers may pass the
    # literal field including CIF quotes or semicolon text-block delimiters.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()

    if text.startswith(";"):
        text = text[1:]
    if text.endswith(";"):
        text = text[:-1]

    # A superscript charge, ``N^+^``.
    text = re.sub(r"\^([0-9]*[+-])\^", r" \1", text)
    return " ".join(text.split())


def _check_brackets(text: str) -> None:
    opened = []
    for char in text:
        if char in _CLOSING:
            opened.append(_CLOSING[char])
        elif char in _CLOSING.values():
            if not opened or opened.pop() != char:
                raise ValueError("unbalanced bracket")
    if opened:
        raise ValueError("unbalanced bracket")


def _split_top_level(text: str) -> List[str]:
    """Split at the commas (or a ``.``) that separate moieties."""
    tokens = []
    current = []
    depth = 0

    for position, char in enumerate(text):
        if char in _CLOSING:
            depth += 1
        elif char in _CLOSING.values():
            depth -= 1

        # "H 1+. Cl O4": a full stop that no number continues.
        full_stop = (
            char == "."
            and text[position + 1 : position + 2] == " "
            and text[position - 1 : position] in (" ", "+", "-")
        )
        if (char == "," or full_stop) and depth == 0:
            token = "".join(current).strip()
            if token:
                tokens.append(token)
            current = []
        else:
            current.append(char)

    token = "".join(current).strip()
    if token:
        tokens.append(token)
    return tokens


def _group_end(text: str, start: int) -> int:
    """Index after the bracket that closes the one at ``start``."""
    depth = 0
    for position in range(start, len(text)):
        if text[position] in _CLOSING:
            depth += 1
        elif text[position] in _CLOSING.values():
            depth -= 1
            if not depth:
                return position + 1
    raise ValueError("unbalanced bracket")


def _split_units(token: str) -> List[str]:
    """Separate entities written side by side, ``[C22 H18 N10 Zn] 2[B F4]``.

    A comma separates moieties.  Without one, only a token that begins with a
    bracketed group and goes on with another one is read as several.
    """
    units = []
    rest = token
    while True:
        head = re.match(rf"(?:{_DECIMAL_RE})?\s*(?=[\[({{])", rest)
        if not head:
            break
        end = _group_end(rest, head.end())
        # A number or charge directly after the group belongs to it.
        tail = re.match(rf"(?:{_DECIMAL_RE})?(?:\s*{_CHARGE}(?![0-9]))?", rest[end:])
        end += tail.end()
        unit, after = rest[:end], rest[end:].strip()
        if not after:
            break
        if re.match(rf"(?:{_DECIMAL_RE})?[\[({{]", after):
            units.append(unit)
            rest = after
            continue
        # "[..][B F4]2 C H3 N O2": bare atoms after further square entities.
        # "(C H3)2 S O" alone is one molecule.
        if units and rest[head.end()] == "[" and not re.search(r"[\[({{]", after):
            units.append(unit)
            rest = after
        break
    return [*units, rest]


def _parse_fragment(token: str) -> Fragment:
    raw = token.strip()
    body = raw
    multiplier = 1.0
    charge = 0.0

    trailing = re.search(rf"(?:(?<=[\])}}])|\s)\s*({_CHARGE})$", body)
    if trailing:
        charge = _parse_charge(trailing.group(1))
        body = body[: trailing.start()].strip()

    prefix = re.match(rf"({_DECIMAL_RE})\s*(?=[A-Z\[({{])", body)
    if prefix:
        multiplier = float(prefix.group(1))
        body = body[prefix.end() :]

    # One group around everything, possibly followed by its number.
    if body[:1] in _CLOSING:
        end = _group_end(body, 0)
        number = body[end:]
        if re.fullmatch(rf"(?:{_DECIMAL_RE})?", number):
            multiplier *= float(number or 1)
            body = body[1 : end - 1].strip()
            inner = re.search(rf"\s({_CHARGE})$", body)
            if inner:
                charge = _parse_charge(inner.group(1))
                body = body[: inner.start()].strip()
        elif not prefix:
            # "(C H3)2 S O": part of the molecule or a second one.
            raise ValueError(f"unclear grouping in {raw!r}")

    composition = _parse_composition(body)
    if not composition:
        raise ValueError(f"empty fragment {raw!r}")

    return Fragment(
        multiplier=multiplier,
        composition=composition,
        charge=int(charge) if charge == int(charge) else 0,
        raw=raw,
    )


def _parse_charge(token: str) -> float:
    sign = -1.0 if "-" in token else 1.0
    return sign * float(token.strip("+-") or 1)


def _parse_composition(text: str) -> Dict[str, float]:
    """Element counts of one moiety, with its bracketed groups multiplied out."""
    composition: Dict[str, float] = {}
    position = 0
    while position < len(text):
        if text[position] == " ":
            position += 1
            continue
        factor = 1.0
        # "Fe 2(C7 H10 N12)": a number set apart and joined to its group.
        number = re.compile(rf"({_DECIMAL_RE})(?=[\[({{])").match(text, position)
        if number and text[position - 1 : position] in ("", " "):
            factor = float(number.group(1))
            position = number.end()
        if text[position] in _CLOSING:
            end = _group_end(text, position)
            inner = text[position + 1 : end - 1].strip()
            charge = re.search(rf"\s{_CHARGE}$", inner)
            found = _parse_composition(inner[: charge.start()] if charge else inner)
            position = end
            suffix = re.compile(rf"({_DECIMAL_RE})").match(text, position)
            if suffix:
                factor *= float(suffix.group(1))
                position = suffix.end()
            # A charge written after a group inside a complex.
            after = re.compile(rf"{_CHARGE}(?![0-9A-Za-z])").match(text, position)
            if after:
                position = after.end()
            if not found:
                raise ValueError(f"empty group in {text!r}")
        else:
            match = _ELEMENT_RE.match(text, position)
            if not match:
                raise ValueError(f"unexpected token near {text[position:]!r}")
            element, count_text = match.groups()
            position = match.end()
            if not count_text:
                found = {element: 1}
            elif "." in count_text:
                found = {element: float(count_text)}
            else:
                found = {element: int(count_text)}
        for element, count in found.items():
            if factor != 1.0:
                count *= factor
                count = int(count) if count == int(count) else count
            composition[element] = composition.get(element, 0) + count

    return composition
