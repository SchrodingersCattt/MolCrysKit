"""
CIF file parsing for molecular crystals.

This module provides functionality to parse CIF files into MolecularCrystal objects.
It includes tools for handling disorder information and identifying molecular units.
"""

from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple
import base64
import itertools
import copy
import json
import warnings
import re
import logging
import numpy as np
import networkx as nx
from dataclasses import dataclass

from ..utils._progress import monitored

try:
    from pymatgen.io.cif import CifParser
    from pymatgen.core.operations import SymmOp
    from pymatgen.core.lattice import Lattice
    from pymatgen.symmetry.groups import SpaceGroup
except ImportError:  # phone / minimal install
    from ..compat.cifparse import CifParser
    from ..compat.symmetry import Lattice, SpaceGroup, SymmOp

try:
    from ase import Atoms
    from ase.neighborlist import neighbor_list
except ImportError:  # phone / minimal install
    from ..compat.atoms import Atoms, neighbor_list

from ..structures.molecule import CrystalMolecule, _refresh_contiguous_bond_geometry
from ..structures.crystal import MolecularCrystal
from ..structures.symmetry import CrystalSymmetry, FractionalAffineOperation
from ..constants import (
    get_atomic_radius,
    has_atomic_radius,
    is_metal_element,
)
from ..constants.config import (
    CIF_LEGACY_COINCIDENCE_TOLERANCE_A,
    CIF_SYMMETRY_TOLERANCE,
    PARTIAL_OCCUPANCY_TOLERANCE,
)
from ..utils.geometry import unwrap_positions_along_bonds
from functools import wraps


logger = logging.getLogger(__name__)

# A CIF occupancy written to three decimal places can differ from an exact
# reciprocal site order by at most 0.0005 (for example, 1/24 written as 0.042).
_ASU_SHARED_H_OCCUPANCY_TOL = 5e-4


class SymmetryAutoExpandedWarning(UserWarning):
    """Warning emitted when CIF identity-only symops are expanded upstream."""


def _first_cif_value(value):
    """Return the first scalar from pymatgen CIF block values."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _clean_space_group_token(value) -> Optional[str]:
    value = _first_cif_value(value)
    if value in (None, "", ".", "?"):
        return None
    return str(value).strip().strip("'\"") or None


def _parse_space_group_number(data_block: dict) -> Optional[int]:
    for tag in ("_space_group_IT_number", "_symmetry_Int_Tables_number"):
        token = _clean_space_group_token(_cif_block_value(data_block, tag))
        if token is None:
            continue
        try:
            return int(float(token))
        except (TypeError, ValueError):
            continue
    return None


def _space_group_name_variants(name: str) -> List[str]:
    compact = re.sub(r"\s+", "", name)
    screw_normalized = re.sub(r"([2346])([123456])", r"\1_\2", compact)
    return [name, compact, screw_normalized]


def _declared_space_group(data_block: dict) -> Optional[SpaceGroup]:
    sg_number = _parse_space_group_number(data_block)
    if sg_number is not None:
        try:
            return SpaceGroup.from_int_number(sg_number)
        except Exception:
            pass

    for tag in ("_space_group_name_H-M_alt", "_symmetry_space_group_name_H-M"):
        name = _clean_space_group_token(_cif_block_value(data_block, tag))
        if name is None:
            continue
        for variant in _space_group_name_variants(name):
            try:
                return SpaceGroup(variant)
            except Exception:
                continue
    return None


_PYMATGEN_NUMERIC_MISSING_TAGS = {
    "_atom_site_attached_hydrogens",
}


def _sanitize_cif_text_for_pymatgen(text: str) -> Tuple[str, bool]:
    """Return CIF text with known pymatgen-hostile constructs fixed.

    SHELX-derived CIFs sometimes use ``?`` for numeric loop fields such as
    ``_atom_site_attached_hydrogens``. The CIF convention allows this as an
    unknown value, but pymatgen's numeric conversion raises before MolCrysKit
    can apply its own tolerant parsers. We only rewrite known numeric tags and
    leave coordinates / disorder labels untouched.

    Olex2 can also store an FCF data block inside a semicolon-delimited text
    field such as ``_iucr_refine_fcf_details``. Pymatgen splits CIF blocks on
    every line-initial lowercase ``data_`` before tokenising text fields, so an
    embedded header is incorrectly parsed as a real block. Uppercasing that
    keyword only in multiline text prevents the premature split; CIF text is
    case-insensitive and MolCrysKit retains the original text for metadata.
    """
    lines = text.splitlines(keepends=True)
    out = list(lines)
    changed = False
    in_multiline_text = False
    for line_index, line in enumerate(lines):
        # CIF multiline fields end at the next line-starting ';'; no escaping exists.
        if line.startswith(";"):
            in_multiline_text = not in_multiline_text
            continue
        if in_multiline_text and line.startswith("data_"):
            out[line_index] = "DATA_" + line[len("data_") :]
            changed = True

    i = 0
    while i < len(out):
        if out[i].strip().lower() != "loop_":
            i += 1
            continue
        j = i + 1
        tags: list[str] = []
        while j < len(out) and out[j].lstrip().startswith("_"):
            tags.append(out[j].strip().split()[0])
            j += 1
        if not tags:
            i = j
            continue
        numeric_cols = {
            col for col, tag in enumerate(tags) if tag in _PYMATGEN_NUMERIC_MISSING_TAGS
        }
        # A site flagged ``dum`` (a ring centroid, say) is not an atom and has
        # no element; every reader goes through here, so it is dropped once.
        calc_col = next(
            (
                col
                for col, tag in enumerate(tags)
                if tag.lower() == "_atom_site_calc_flag"
            ),
            None,
        )
        if not numeric_cols and calc_col is None:
            i = j
            continue
        k = j
        while k < len(out):
            stripped = out[k].strip()
            if not stripped:
                k += 1
                continue
            if (
                stripped.lower() == "loop_"
                or stripped.startswith("_")
                or stripped.startswith("data_")
            ):
                break
            tokens = stripped.split()
            if len(tokens) == len(tags):
                if calc_col is not None and tokens[calc_col].lower() == "dum":
                    out[k] = ""
                    changed = True
                    k += 1
                    continue
                row_changed = False
                for col in numeric_cols:
                    if tokens[col] == "?":
                        tokens[col] = "0"
                        changed = True
                        row_changed = True
                if row_changed:
                    newline = "\n" if out[k].endswith("\n") else ""
                    out[k] = " ".join(tokens) + newline
            k += 1
        i = k
    return "".join(out), changed


def _extract_custom_molcrys_provenance_rows(
    text: str,
) -> Dict[int, Tuple[int, int, int]]:
    """Parse optional `_molcrys_*` provenance side-table from raw CIF text.

    New-format CIFs write atom-site data using only standard `_atom_site_*`
    fields and place MolCrysKit provenance in a second loop keyed by atom
    index:

    - `_molcrys_atom_index`
    - `_molcrys_sym_op_index`
    - `_molcrys_asym_id`
    - `_molcrys_site_symmetry_order`

    Returns `{atom_index: (sym_op_index, asym_id, site_sym_order)}`.
    Malformed rows are skipped conservatively.
    """
    lines = text.splitlines()
    i = 0
    rows: Dict[int, Tuple[int, int, int]] = {}
    required = {
        "_molcrys_atom_index",
        "_molcrys_sym_op_index",
        "_molcrys_asym_id",
        "_molcrys_site_symmetry_order",
    }
    while i < len(lines):
        if lines[i].strip().lower() != "loop_":
            i += 1
            continue
        j = i + 1
        tags: list[str] = []
        while j < len(lines) and lines[j].lstrip().startswith("_"):
            tags.append(lines[j].strip().split()[0])
            j += 1
        if not tags or not required.issubset(tags):
            i = j
            continue
        tag_to_idx = {tag: idx for idx, tag in enumerate(tags)}
        k = j
        for tokens in _iter_cif_loop_rows(lines, k, len(tags)):
            try:
                atom_index = int(tokens[tag_to_idx["_molcrys_atom_index"]])
                sym_op_index = int(tokens[tag_to_idx["_molcrys_sym_op_index"]])
                asym_id = int(tokens[tag_to_idx["_molcrys_asym_id"]])
                site_sym_order = int(tokens[tag_to_idx["_molcrys_site_symmetry_order"]])
                rows[atom_index] = (sym_op_index, asym_id, site_sym_order)
            except (TypeError, ValueError, IndexError):
                pass
        # Advance to the next loop/header after the row iterator stopped.
        while k < len(lines):
            stripped = lines[k].strip()
            if stripped and (
                stripped.lower() == "loop_"
                or stripped.startswith("_")
                or stripped.startswith("data_")
            ):
                break
            k += 1
        i = k
    return rows


def _cif_line_tokens(line: str) -> list[str]:
    """Tokenize one CIF row while honoring CIF's quote termination rule."""
    tokens: list[str] = []
    index = 0
    length = len(line)
    while index < length:
        while index < length and line[index].isspace():
            index += 1
        if index >= length:
            break
        if line[index] in "'\"":
            quote = line[index]
            index += 1
            chars: list[str] = []
            while index < length:
                character = line[index]
                if character == quote and (
                    index + 1 == length or line[index + 1].isspace()
                ):
                    index += 1
                    break
                chars.append(character)
                index += 1
            tokens.append("".join(chars))
            continue
        start = index
        while index < length and not line[index].isspace():
            index += 1
        tokens.append(line[start:index])
    return tokens


def _iter_cif_loop_rows(
    lines: list[str], start: int, width: int
) -> Iterator[list[str]]:
    """Yield tokenized CIF loop rows, including semicolon text-field values."""
    pending: list[str] = []
    cursor = start
    while cursor < len(lines):
        raw = lines[cursor]
        stripped = raw.strip()
        if not stripped:
            cursor += 1
            continue
        if (
            stripped.lower() == "loop_"
            or stripped.startswith("_")
            or stripped.startswith("data_")
        ):
            break
        if raw.startswith(";"):
            text_lines: list[str] = [raw[1:]] if raw[1:] else []
            cursor += 1
            while cursor < len(lines) and not lines[cursor].startswith(";"):
                text_lines.append(lines[cursor])
                cursor += 1
            if cursor < len(lines):
                cursor += 1
            pending.append("\n".join(text_lines))
        else:
            pending.extend(_cif_line_tokens(stripped))
            cursor += 1
        while len(pending) >= width:
            yield pending[:width]
            pending = pending[width:]


def _extract_custom_molcrys_atom_ids(text: str) -> Dict[int, str]:
    """Read the optional atom-identity side table emitted by MolCrysKit."""
    lines = text.splitlines()
    result: Dict[int, str] = {}
    for index, line in enumerate(lines):
        if line.strip().lower() != "loop_":
            continue
        cursor = index + 1
        tags = []
        while cursor < len(lines) and lines[cursor].lstrip().startswith("_"):
            tags.append(lines[cursor].strip().split()[0])
            cursor += 1
        if "_molcrys_atom_index" not in tags or "_molcrys_atom_id" not in tags:
            continue
        tag_to_index = {tag: position for position, tag in enumerate(tags)}
        for tokens in _iter_cif_loop_rows(lines, cursor, len(tags)):
            try:
                atom_index = int(tokens[tag_to_index["_molcrys_atom_index"]])
                result[atom_index] = tokens[tag_to_index["_molcrys_atom_id"]]
            except (TypeError, ValueError, IndexError):
                pass
    return result


def _extract_molcrys_site_annotations(text: str) -> Dict[int, Dict[str, object]]:
    """Read optional isotope and mass columns from a MolCrysKit atom side table."""
    lines = text.splitlines()
    cursor = 0
    annotations: Dict[int, Dict[str, object]] = {}
    while cursor < len(lines):
        if lines[cursor].strip().lower() != "loop_":
            cursor += 1
            continue
        cursor += 1
        tags: list[str] = []
        while cursor < len(lines) and lines[cursor].lstrip().startswith("_"):
            tags.append(lines[cursor].strip().split()[0])
            cursor += 1
        if "_molcrys_atom_index" not in tags:
            continue
        if "_molcrys_isotope" not in tags and "_molcrys_atom_mass" not in tags:
            continue
        index_at = tags.index("_molcrys_atom_index")
        isotope_at = (
            tags.index("_molcrys_isotope") if "_molcrys_isotope" in tags else None
        )
        mass_at = (
            tags.index("_molcrys_atom_mass") if "_molcrys_atom_mass" in tags else None
        )
        for tokens in _iter_cif_loop_rows(lines, cursor, len(tags)):
            try:
                atom_index = int(tokens[index_at])
            except (TypeError, ValueError, IndexError):
                continue
            record: Dict[str, object] = {}
            if isotope_at is not None:
                token = tokens[isotope_at]
                if token not in {".", "?"}:
                    record["isotope"] = int(float(token))
            if mass_at is not None:
                token = tokens[mass_at]
                if token not in {".", "?"}:
                    record["mass"] = float(token)
            if record:
                annotations[atom_index] = record
    return annotations


def _bond_attributes_from_record(record: dict) -> dict:
    """Copy a published bond type onto a graph edge without inventing one."""
    from ..chemistry.source import parse_bond_type

    token = record.get("bond_type")
    if "order_known" in record:
        return {
            key: record.get(key)
            for key in ("order", "order_known", "bond_type", "bond_type_known", "kind")
        }
    parsed = parse_bond_type(None if token is None else str(token))
    if parsed is None:
        return {
            "bond_type": None,
            "bond_type_known": False,
            "order": None,
            "order_known": False,
            "kind": None,
        }
    bond_type = str(token).strip().lower()
    return {
        "bond_type": bond_type,
        "bond_type_known": True,
        "order": parsed.order,
        "order_known": parsed.order is not None,
        "kind": "covalent" if parsed.aromatic or parsed.order else None,
        "aromatic": bool(parsed.aromatic),
    }


def _pymatgen_cif_parser(
    filepath: Optional[str] = None,
    *,
    cif_text: Optional[str] = None,
    **kwargs,
) -> CifParser:
    """Create a CifParser after sanitising known incompatible CIF constructs.

    Either *filepath* (path to a CIF file) or *cif_text* (raw CIF string)
    must be provided.  When *cif_text* is given no file I/O occurs.
    """
    if cif_text is not None:
        text = cif_text
    elif filepath is not None:
        with open(filepath, encoding="utf-8") as handle:
            text = handle.read()
    else:
        raise ValueError("Either 'filepath' or 'cif_text' must be provided.")
    sanitized, changed = _sanitize_cif_text_for_pymatgen(text)
    if changed:
        return CifParser.from_str(sanitized, **kwargs)
    return CifParser.from_str(text, **kwargs)


def _canonical_contacts(first, second, shifts) -> list:
    """Sorted, unique ``(left, right, shift)`` of directed periodic contacts."""
    swap = first > second
    left, right = np.where(swap, second, first), np.where(swap, first, second)
    shifts = np.where(swap[:, None], -shifts, shifts)
    # A self-image keeps the shift whose first non-zero component is negative.
    leading = shifts[np.arange(len(shifts)), np.argmax(shifts != 0, axis=1)]
    shifts = np.where(((left == right) & (leading > 0))[:, None], -shifts, shifts)
    rows = np.unique(np.column_stack((left, right, shifts)), axis=0)
    return [(row[0], row[1], (row[2], row[3], row[4])) for row in rows.tolist()]


def _periodic_contacts(atoms, reach: float):
    """``(i, j, d, S)`` of all directed contacts below ``reach``, or ``None``.

    What ASE's ``neighbor_list`` returns, with the distance computed by the
    same expression, but in memory proportional to the contacts found: its bins
    are padded to the fullest one, which takes hundreds of MB where disorder
    images pile up.  ``None`` without SciPy.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    cell = np.asarray(atoms.get_cell(), dtype=float)
    periodic = np.asarray(atoms.pbc, dtype=bool)
    if not reach > 0 or abs(np.linalg.det(cell)) < 1e-8:
        return None
    positions = np.asarray(atoms.positions, dtype=float)
    inverse = np.linalg.inv(cell)
    fractional = positions @ inverse
    wrap = np.where(periodic, np.floor(fractional), 0).astype(int)
    home = fractional - wrap
    margin = (reach + 1e-5) * np.linalg.norm(inverse, axis=0)
    steps = [
        range(-int(m) - 1, int(m) + 2) if p else (0,)
        for p, m in zip(periodic, margin)
    ]
    tree = cKDTree(home @ cell)
    low, high = home.min(axis=0) - margin, home.max(axis=0) + margin
    parts = []
    for step in itertools.product(*steps):
        image = home + step
        near = np.flatnonzero(np.all((image >= low) & (image <= high), axis=1))
        if not len(near):
            continue
        hits = tree.query_ball_point(image[near] @ cell, reach + 1e-5)
        second = np.repeat(near, [len(row) for row in hits])
        first = np.fromiter(
            (i for row in hits for i in row), dtype=int, count=len(second)
        )
        shift = np.asarray(step) - wrap[second] + wrap[first]
        vector = positions[second] - positions[first] + shift.dot(cell)
        distance = np.sqrt(np.sum(vector * vector, axis=1))
        keep = (distance < reach) & ((first != second) | np.any(shift != 0, axis=1))
        parts.append((first[keep], second[keep], distance[keep], shift[keep]))
    if not parts:
        empty = np.zeros(0, dtype=int)
        return empty, empty, np.zeros(0), np.zeros((0, 3), dtype=int)
    return tuple(np.concatenate(column) for column in zip(*parts))


def _build_molecule_graph(
    atoms: Atoms,
    bond_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
    exclude_indices: Optional[set[int]] = None,
    bond_scale: float = 1.0,
    explicit_bonds: Optional[List[Tuple[int, int]]] = None,
    explicit_bonds_only: bool = False,
    bond_filter: Optional[Callable[[int, int], bool]] = None,
    contacts_only: bool = False,
) -> nx.Graph:
    """Build molecule membership and periodic-image bond provenance.

    The result is a simple graph with at most one edge per non-self atom
    pair. Its ``graph["bond_records"]`` payload retains every accepted
    periodic-image contact. Records use ``left < right``; self-image shifts
    are oriented with their first non-zero component negative. Each record
    carries a ``role`` of ``"covalent"`` or ``"coordination"``.

    With ``contacts_only`` the sorted ``(left, right, shift)`` of the records
    are returned instead: overlapping disorder images can make so many that
    the records and the graph take hundreds of MB.
    """
    from ..constants.config import KEY_DISORDER_GROUP, KEY_SYM_OP_INDEX

    crystal_graph = nx.Graph()
    crystal_graph.graph["bond_records"] = []
    symbols = atoms.get_chemical_symbols()

    excluded = {int(i) for i in (exclude_indices or set())}
    disorder_groups = atoms.arrays.get(KEY_DISORDER_GROUP)
    sym_op_indices = atoms.arrays.get(KEY_SYM_OP_INDEX)

    for i in range(len(atoms)):
        crystal_graph.add_node(i, symbol=symbols[i])

    if len(atoms) == 0 or bond_scale <= 0:
        return [] if contacts_only else crystal_graph

    from ..analysis.interactions.bonding import get_bonding_threshold
    from ..structures.connectivity import classify_bond_role

    unique_symbols = sorted(set(symbols))
    radii = {
        symbol: get_atomic_radius(symbol) if has_atomic_radius(symbol) else 0.5
        for symbol in unique_symbols
    }
    metal_flags = {symbol: is_metal_element(symbol) for symbol in unique_symbols}
    threshold_by_pair = {}
    for symbol_i in unique_symbols:
        for symbol_j in unique_symbols:
            pair_key1 = (symbol_i, symbol_j)
            pair_key2 = (symbol_j, symbol_i)
            if bond_thresholds and (
                pair_key1 in bond_thresholds or pair_key2 in bond_thresholds
            ):
                threshold = bond_thresholds.get(
                    pair_key1, bond_thresholds.get(pair_key2)
                )
            else:
                threshold = get_bonding_threshold(
                    radii[symbol_i],
                    radii[symbol_j],
                    metal_flags[symbol_i],
                    metal_flags[symbol_j],
                )
            threshold_by_pair[pair_key1] = threshold

    # ASE accepts exact element-pair cutoffs. Use the larger directed value
    # when callers supplied both pair orientations with different thresholds;
    # the final directed acceptance mask below preserves that legacy behavior.
    candidate_cutoffs = {}
    for index, symbol_i in enumerate(unique_symbols):
        for symbol_j in unique_symbols[index:]:
            candidate_cutoffs[(symbol_i, symbol_j)] = (
                max(
                    threshold_by_pair[(symbol_i, symbol_j)],
                    threshold_by_pair[(symbol_j, symbol_i)],
                )
                * bond_scale
            )

    # -------------------------------------------------------------------------
    # Request both the exact PBC vector and its signed lattice-image shift.
    # For an ASE row-vector cell ``M`` the returned values satisfy:
    # ``D_ij = r_j + S_ij @ M - r_i``.  Keeping ``S_ij`` lets callers
    # materialise an already perceived canonical edge on a particular
    # display image without re-running bond perception.
    # -------------------------------------------------------------------------
    found = None
    if contacts_only and not explicit_bonds_only:
        found = _periodic_contacts(atoms, max(candidate_cutoffs.values()))
    if found is not None:
        i_list, j_list, d_list, shifts = found
        D_vectors = np.empty((len(d_list), 0))  # no records to fill
    else:
        i_list, j_list, d_list, D_vectors, shifts = neighbor_list(
            "ijdDS", atoms, cutoff=candidate_cutoffs
        )

    # Periodic self-image contacts are real topology edges for one-site
    # primitive cells, although the simple membership graph cannot represent
    # them as ordinary pair connectivity.
    compatible = (i_list != j_list) | np.any(shifts != 0, axis=1)
    if excluded:
        excluded_indices = np.fromiter(excluded, dtype=int)
        compatible &= ~np.isin(i_list, excluded_indices)
        compatible &= ~np.isin(j_list, excluded_indices)
    if disorder_groups is not None:
        group_i = disorder_groups[i_list].astype(int, copy=False)
        group_j = disorder_groups[j_list].astype(int, copy=False)
        both_disordered = (group_i != 0) & (group_j != 0)
        incompatible = both_disordered & (group_i != group_j)
        if sym_op_indices is not None:
            incompatible |= both_disordered & (
                sym_op_indices[i_list].astype(int, copy=False)
                != sym_op_indices[j_list].astype(int, copy=False)
            )
        compatible &= ~incompatible
    # Forward/ASU CIFs carry complete explicit connectivity.  A geometric
    # contact between different symmetry images is not an additional bond: a
    # general-position atom close to a mirror plane can otherwise form a
    # spurious ultra-short self-image edge.  Keep ordinary geometry within one
    # image and add the authoritative cross-image edges below.
    if explicit_bonds and sym_op_indices is not None:
        compatible &= sym_op_indices[i_list].astype(int, copy=False) == sym_op_indices[
            j_list
        ].astype(int, copy=False)
    if explicit_bonds_only:
        compatible[:] = False

    i_list = i_list[compatible]
    j_list = j_list[compatible]
    d_list = d_list[compatible]
    D_vectors = D_vectors[compatible]
    shifts = shifts[compatible]

    code = {symbol: index for index, symbol in enumerate(unique_symbols)}
    codes = np.array([code[symbol] for symbol in symbols], dtype=int)
    table = np.array(
        [[threshold_by_pair[(a, b)] for b in unique_symbols] for a in unique_symbols],
        dtype=float,
    )
    thresholds = table[codes[i_list], codes[j_list]]
    accepted = d_list < thresholds * bond_scale
    if bond_filter is not None:
        accepted &= np.fromiter(
            (bool(bond_filter(int(i), int(j))) for i, j in zip(i_list, j_list)),
            dtype=bool,
            count=len(d_list),
        )

    canonical_records = {}
    if contacts_only:
        canonical_records = dict.fromkeys(
            _canonical_contacts(i_list[accepted], j_list[accepted], shifts[accepted])
        )
        accepted = np.zeros_like(accepted)
    for i, j, D_vec, shift in zip(
        i_list[accepted],
        j_list[accepted],
        D_vectors[accepted],
        shifts[accepted],
    ):
        # ``neighbor_list`` returns both directed orientations.  Keep one
        # deterministic orientation only after normalising the associated
        # signed image relation to ``left < right`` below.
        left, right = int(i), int(j)
        image_shift = np.asarray(shift, dtype=int)
        vector = np.asarray(D_vec, dtype=float)
        if left > right:
            left, right = right, left
            image_shift = -image_shift
            vector = -vector
        elif left == right:
            # Select one member of {s, -s} without inventing a new image:
            # the first non-zero lattice component is always negative.
            first_nonzero = next((value for value in image_shift if value), 0)
            if first_nonzero > 0:
                image_shift = -image_shift
                vector = -vector

        key = (left, right, tuple(int(value) for value in image_shift))
        # The second orientation of a contact adds neither record nor edge.
        if key in canonical_records:
            continue
        canonical_records[key] = {
            "left": left,
            "right": right,
            "right_image_shift": list(key[2]),
            "vector": [float(value) for value in vector],
            "role": classify_bond_role(
                symbols[left],
                symbols[right],
                float(np.linalg.norm(vector)),
            ),
        }

        # Keep the simple graph for molecule membership and unwrapping. The
        # renderer-ready record list preserves parallel periodic edges.
        if left != right and not crystal_graph.has_edge(left, right):
            crystal_graph.add_edge(
                left,
                right,
                vector=vector,
                image_shift=image_shift,
                role=canonical_records[key]["role"],
            )

    # Published/forward connectivity is authoritative when present.  It is
    # additive within each symmetry image, while a long or unusual template
    # bond cannot disappear merely because it exceeds the heuristic cutoff.
    if explicit_bonds:
        # The simple graph holds the first published contact of each pair; the
        # records keep them all.
        published_edges: set[Tuple[int, int]] = set()
        for raw_edge in explicit_bonds:
            try:
                left, right = int(raw_edge[0]), int(raw_edge[1])
            except (TypeError, ValueError, IndexError):
                continue
            edge_attributes = (
                dict(raw_edge[2])
                if len(raw_edge) >= 3 and isinstance(raw_edge[2], dict)
                else {}
            )
            if not (
                0 <= left < len(atoms)
                and 0 <= right < len(atoms)
                and left not in excluded
                and right not in excluded
                # An atom bonds itself only through another image.
                and (left != right or np.any(edge_attributes.get("image_shift", 0)))
                and (bond_filter is None or bond_filter(left, right))
            ):
                continue
            if left > right:
                left, right = right, left
                if "image_shift" in edge_attributes:
                    edge_attributes["image_shift"] = -np.asarray(
                        edge_attributes["image_shift"], dtype=int
                    )
            if disorder_groups is not None:
                group_left = int(disorder_groups[left])
                group_right = int(disorder_groups[right])
                if group_left and group_right and group_left != group_right:
                    continue
                if (
                    sym_op_indices is not None
                    and group_left
                    and group_right
                    and int(sym_op_indices[left]) != int(sym_op_indices[right])
                ):
                    continue
            raw_vector = np.asarray(
                atoms.positions[right] - atoms.positions[left], dtype=float
            )
            cell = np.asarray(atoms.get_cell(), dtype=float)
            if "image_shift" in edge_attributes:
                image_shift = np.asarray(edge_attributes["image_shift"], dtype=int)
                vector = raw_vector + image_shift @ cell
            else:
                vector = np.asarray(
                    atoms.get_distance(left, right, mic=True, vector=True), dtype=float
                )
            if (
                "image_shift" not in edge_attributes
                and cell.shape == (3, 3)
                and abs(float(np.linalg.det(cell))) > 1.0e-12
            ):
                image_shift = np.rint(
                    (vector - raw_vector) @ np.linalg.inv(cell)
                ).astype(int)
            elif "image_shift" not in edge_attributes:
                image_shift = np.zeros(3, dtype=int)
            role = classify_bond_role(
                symbols[left], symbols[right], float(np.linalg.norm(vector))
            )
            edge_payload = {
                "role": role,
                "vector": vector,
                "image_shift": image_shift,
                "bond_type": edge_attributes.get("bond_type"),
                "bond_type_known": bool(edge_attributes.get("bond_type_known")),
                "order": edge_attributes.get("order"),
                "order_known": bool(edge_attributes.get("order_known")),
                "kind": edge_attributes.get("kind"),
            }
            if left != right and (left, right) not in published_edges:
                published_edges.add((left, right))
                crystal_graph.add_edge(left, right, **edge_payload)
            key = (
                min(left, right),
                max(left, right),
                tuple(int(value) for value in image_shift),
            )
            canonical_records.setdefault(
                key,
                {
                    "left": key[0],
                    "right": key[1],
                    "right_image_shift": list(key[2]),
                    "vector": [float(value) for value in vector],
                    "role": role,
                    "bond_type": edge_attributes.get("bond_type"),
                    "bond_type_known": bool(edge_attributes.get("bond_type_known")),
                    "order": edge_attributes.get("order"),
                    "order_known": bool(edge_attributes.get("order_known")),
                },
            )

    if contacts_only:
        return sorted(canonical_records)

    crystal_graph.graph["bond_records"] = [
        canonical_records[key] for key in sorted(canonical_records)
    ]

    return crystal_graph


def _collapse_disorder_warnings(func):
    """One disorder warning for this call, even if each molecule warns."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        from ..analysis.disorder.policy import grouped_disorder_warnings

        with grouped_disorder_warnings():
            return func(*args, **kwargs)

    return wrapper


def _component_atom_indices(
    crystal_graph: nx.Graph,
    exclude_indices: Optional[set[int]] = None,
    include_excluded: bool = True,
) -> List[List[int]]:
    """Return sorted atom-index components from a molecule graph."""
    excluded = {int(i) for i in (exclude_indices or set())}
    components = []
    for component in nx.connected_components(crystal_graph):
        atom_indices = sorted(int(i) for i in component)
        if not include_excluded and excluded:
            atom_indices = [i for i in atom_indices if i not in excluded]
        if atom_indices:
            components.append(atom_indices)
    return components


@_collapse_disorder_warnings
def identify_molecule_indices(
    atoms: Atoms,
    bond_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
    exclude_indices: Optional[set[int]] = None,
    bond_scale: float = 1.0,
    explicit_bonds: Optional[List[Tuple[int, int]]] = None,
    *,
    disorder_policy: str = "as_refined",
) -> List[List[int]]:
    """
    Identify discrete molecular units and return their original atom indices.

    This is a lightweight companion to :func:`identify_molecules` for workflows
    that need molecule membership without constructing CrystalMolecule objects
    or changing the original ASE Atoms ordering. Bond perception is identical
    to ``identify_molecules``. Atoms in ``exclude_indices`` are removed from
    the returned groups. ``disorder_policy`` matches
    :func:`identify_molecules`. The default ``"as_refined"`` returns every
    bond-graph component and does not drop refined sites. ``"major"`` and
    ``"exclusive"`` are explicit.
    """
    crystal_graph = _build_molecule_graph(
        atoms,
        bond_thresholds=bond_thresholds,
        exclude_indices=exclude_indices,
        bond_scale=bond_scale,
        explicit_bonds=explicit_bonds,
    )
    components = _component_atom_indices(
        crystal_graph,
        exclude_indices=exclude_indices,
        include_excluded=False,
    )
    return _indices_under_disorder_policy(atoms, components, disorder_policy)


@_collapse_disorder_warnings
def identify_molecules(
    atoms: Atoms,
    bond_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
    max_atoms: Optional[int] = None,
    exclude_indices: Optional[set[int]] = None,
    bond_scale: float = 1.0,
    explicit_bonds: Optional[List[Tuple[int, int]]] = None,
    *,
    disorder_policy: str = "as_refined",
    explicit_bonds_only: bool = False,
    bond_filter: Optional[Callable[[int, int], bool]] = None,
) -> List[CrystalMolecule]:
    """
    Identify discrete molecular units using robust vector-based unwrapping.

    This implementation solves the "Large Beta Angle" problem by strictly using
    the bond vectors identified by ASE's neighbor list logic, rather than
    guessing nearest neighbors via Minimum Image Convention.

    When disorder group metadata is present, bonds between two atoms in
    different non-zero PART groups are skipped. This mirrors the disorder
    graph's bonding rule: ordered atoms (group 0) may bond to either
    orientation, but mutually exclusive disorder images must not fuse into one
    molecule. When symmetry-operation provenance is available, atoms in the
    same non-zero PART group must also come from the same generated image
    before they can bond. ``exclude_indices`` remains available for callers
    that need to remove atoms from bond perception entirely.

    ``disorder_policy`` decides what happens when those rules still leave
    alternative orientations inside one component (a shared ordered atom, or
    partial occupancies with no disorder group). The default is
    ``"as_refined"``: every refined atom stays in the result, so existing
    callers keep full atom coverage. ``"major"`` keeps the highest-occupancy
    orientation plus ordered atoms. ``"exclusive"`` emits one molecule per
    orientation, copying ordered atoms into each. Shell construction applies
    ``"major"`` itself; pass it here only when the molecules should already
    be occupied states. See :mod:`molcrys_kit.analysis.disorder.policy`.

    ``explicit_bonds_only=True`` skips distance-based perception, so only
    ``explicit_bonds`` connect atoms.

    ``bond_filter(i, j)`` may veto the bond between two atom indices, whether
    it was perceived or given in ``explicit_bonds``. It only removes bonds: the
    disorder-group rule above still applies.
    """
    from ..constants.config import (
        KEY_ASSEMBLY,
        KEY_DISORDER_GROUP,
        KEY_LABEL,
        KEY_OCCUPANCY,
        KEY_SYM_OP_INDEX,
        KEY_ATOM_ID,
    )

    crystal_graph = _build_molecule_graph(
        atoms,
        bond_thresholds=bond_thresholds,
        exclude_indices=exclude_indices,
        bond_scale=bond_scale,
        explicit_bonds=explicit_bonds,
        explicit_bonds_only=explicit_bonds_only,
        bond_filter=bond_filter,
    )
    components = _component_atom_indices(
        crystal_graph,
        exclude_indices=exclude_indices,
        include_excluded=True,
    )
    component_by_atom = {
        int(atom_index): component_index
        for component_index, atom_indices in enumerate(components)
        for atom_index in atom_indices
    }
    bond_records_by_component = [[] for _ in components]
    for record in crystal_graph.graph.get("bond_records", ()):
        left_component = component_by_atom.get(int(record["left"]))
        right_component = component_by_atom.get(int(record["right"]))
        if left_component is None or left_component != right_component:
            continue
        bond_records_by_component[left_component].append(dict(record))

    for bond_records in bond_records_by_component:
        bond_records.sort(
            key=lambda record: (
                record["left"],
                record["right"],
                tuple(record["right_image_shift"]),
            )
        )
    molecules = []

    for component_index, atom_indices in enumerate(components):
        mol_atoms = atoms[atom_indices]
        mol_atoms.info["atom_indices"] = list(atom_indices)

        # Reconstruct molecule topology
        if len(atom_indices) > 1:
            curr_positions, completed = unwrap_positions_along_bonds(
                crystal_graph,
                atom_indices,
                atoms.get_positions(),
                max_atoms=max_atoms,
            )
            mol_atoms.set_positions(curr_positions)
            mol_atoms.info["unwrap_completed"] = completed
        # Preserve disorder-related arrays when creating molecules
        # Copy over disorder metadata for the sliced atoms
        for key in [
            KEY_OCCUPANCY,
            KEY_DISORDER_GROUP,
            KEY_ASSEMBLY,
            KEY_LABEL,
            KEY_SYM_OP_INDEX,
            KEY_ATOM_ID,
            "mck_molecule_id",
        ]:
            if key in atoms.arrays:
                original_array = atoms.arrays[key]
                sliced_array = original_array[atom_indices]
                mol_atoms.set_array(key, sliced_array)

        # Create molecule, explicitly disabling internal PBC checks
        # because we have already unwrapped it perfectly.
        molecule = CrystalMolecule(mol_atoms, check_pbc=False)
        molecule.info["atom_indices"] = list(atom_indices)
        bond_records = bond_records_by_component[component_index]
        molecule.info["bond_pairs"] = [
            (int(min(u, v)), int(max(u, v)))
            for u, v in sorted(crystal_graph.subgraph(atom_indices).edges())
        ]
        # Additive provenance: retain the legacy pair-only contract while
        # exposing the signed PBC relation that was already computed by ASE.
        molecule.info["bond_records"] = bond_records
        global_to_local = {
            global_index: local_index
            for local_index, global_index in enumerate(atom_indices)
        }
        molecule._graph = nx.relabel_nodes(
            crystal_graph.subgraph(atom_indices).copy(),
            global_to_local,
            copy=True,
        )
        local_positions = molecule.get_positions()
        for local_i, local_j, edge_data in molecule._graph.edges(data=True):
            left, right = sorted((int(local_i), int(local_j)))
            vector = local_positions[right] - local_positions[left]
            edge_data["vector"] = np.asarray(vector, dtype=float).copy()
            edge_data["distance"] = float(np.linalg.norm(vector))
            edge_data["image_shift"] = np.zeros(3, dtype=int)
        molecules.append(molecule)

    return _molecules_under_disorder_policy(molecules, disorder_policy)


def _indices_under_disorder_policy(
    atoms: Atoms,
    components: List[List[int]],
    disorder_policy: str,
) -> List[List[int]]:
    """Apply a disorder policy to graph components without copying molecules."""
    from ..analysis.disorder.policy import (
        disorder_realizations,
        normalize_disorder_policy,
    )

    policy = normalize_disorder_policy(disorder_policy)
    if policy == "as_refined":
        return components
    selected: List[List[int]] = []
    for component in components:
        if not component:
            continue
        subset = atoms[component]
        realizations = disorder_realizations(subset, policy)
        if len(realizations) == 1 and not realizations[0].drops_atoms:
            selected.append(component)
            continue
        for realization in realizations:
            chosen = [
                component[int(local_index)]
                for local_index in np.flatnonzero(realization.mask)
            ]
            if chosen:
                selected.append(chosen)
    return selected


def _molecules_under_disorder_policy(
    molecules: List[CrystalMolecule],
    disorder_policy: str,
) -> List[CrystalMolecule]:
    """Split or trim identified molecules under ``disorder_policy``."""
    from ..analysis.disorder.policy import (
        disorder_realizations,
        normalize_disorder_policy,
    )

    policy = normalize_disorder_policy(disorder_policy)
    if policy == "as_refined":
        return molecules
    selected: List[CrystalMolecule] = []
    for molecule in molecules:
        realizations = disorder_realizations(molecule, policy)
        if len(realizations) == 1 and not realizations[0].drops_atoms:
            selected.append(molecule)
            continue
        for realization in realizations:
            selected.append(_subset_molecule_realization(molecule, realization, policy))
    return selected


def _subset_molecule_realization(
    molecule: CrystalMolecule,
    realization,
    disorder_policy: str,
) -> CrystalMolecule:
    """Return one orientation, preserving bonds among the atoms it keeps."""
    local_indices = [int(index) for index in np.flatnonzero(realization.mask)]
    sliced = molecule[local_indices]
    subset = CrystalMolecule(sliced, check_pbc=False)
    global_indices = list(molecule.info.get("atom_indices", range(len(molecule))))
    kept_global = [global_indices[index] for index in local_indices]
    kept_global_set = set(kept_global)
    subset.info["atom_indices"] = kept_global
    subset.info["unwrap_completed"] = molecule.info.get("unwrap_completed", True)
    subset.info["disorder_policy"] = disorder_policy
    subset.info["disorder_component_ids"] = list(realization.component_ids)
    subset.info["bond_pairs"] = [
        (int(left), int(right))
        for left, right in molecule.info.get("bond_pairs", [])
        if int(left) in kept_global_set and int(right) in kept_global_set
    ]
    subset.info["bond_records"] = [
        dict(record)
        for record in molecule.info.get("bond_records", [])
        if int(record.get("left", -1)) in kept_global_set
        and int(record.get("right", -1)) in kept_global_set
    ]
    graph = getattr(molecule, "_graph", None)
    if graph is not None:
        mapping = {old: new for new, old in enumerate(local_indices)}
        relabeled = nx.relabel_nodes(
            graph.subgraph(local_indices).copy(), mapping, copy=True
        )
        subset._graph = relabeled
    return subset


@dataclass
class DisorderInfo:
    """
    Data class to store raw extracted disorder data from CIF files.

    Fields:
    - labels: Original atom labels (e.g., "C1A", "H2'")
    - symbols: Element symbols
    - frac_coords: nx3 array of fractional coordinates
    - occupancies: Site occupancy (default to 1.0 if missing)
    - disorder_groups: Integer tags (default to 0 if missing or '.' in CIF)
    - assemblies: Assembly ID for each atom (default to empty string if missing)
    - sym_op_indices: Index of the generating symmetry operation for each atom
    - asym_id: Index of the parent atom in the asymmetric unit (for tracking
      which expanded copies share the same crystallographic site)
    - site_symmetry_order: Site symmetry order for each atom (from CIF field
      _atom_site_site_symmetry_order). Values > 1 indicate special positions.
    - uiso: Isotropic/equivalent displacement U in Angstrom squared; NaN when
      absent.
    - u_cart: Cartesian anisotropic displacement tensors, flattened to
      shape ``(n, 9)`` for ASE/ExtXYZ compatibility; all-NaN rows denote
      missing tensors.
    - pbc: Periodic boundary conditions as a 3-tuple of bools, e.g.
      ``(True, True, True)`` for fully periodic or ``(True, True, False)``
      for a slab.  Defaults to ``(True, True, True)``.
    """

    labels: List[str]
    symbols: List[str]
    frac_coords: np.ndarray  # shape (n, 3)
    occupancies: List[float]
    disorder_groups: List[int]
    assemblies: List[str] = None  # New field for assembly information
    sym_op_indices: List[int] = None  # New field for symmetry operation indices
    asym_id: List[int] = None  # Index of parent asymmetric-unit atom
    site_symmetry_order: List[int] = None  # Site symmetry order from CIF
    uiso: List[float] = None  # Isotropic/equivalent U in Angstrom^2
    u_cart: np.ndarray = None  # Cartesian U tensors, flattened shape (n, 9)
    lattice_matrix: np.ndarray = None  # 3x3 lattice matrix (Angstrom)
    formula_moiety: str = None  # _chemical_formula_moiety from CIF
    z_value: int = None  # _cell_formula_units_Z from CIF
    pbc: Tuple[bool, bool, bool] = None  # Periodic boundary conditions
    raw_type_symbols: List[str] = None  # Verbatim expanded _atom_site_type_symbol
    isotopes: List[int] = None  # Mass number; 0 means unspecified
    site_formal_charges: List[Optional[int]] = None  # Explicit per-site charge
    cif_chemistry: dict = None  # Names, absolute-structure evidence, bond table
    crystal_symmetry: CrystalSymmetry = None  # Validated affine operation set
    atom_ids: List[str] = None  # Stable MolCrysKit atom identities
    molecule_ids: List[int] = None  # Optional writer-side molecule provenance
    source_symmetry: CrystalSymmetry = (
        None  # Provenance symmetry for expanded-P1 output
    )
    source_asu_index: List[int] = None  # ASU row that generated each expanded atom
    source_asu_fractional: np.ndarray = None  # Unexpanded ASU fractional coordinate
    atomic_masses: List[Optional[float]] = None  # Explicit masses, None when absent
    formula_sum: str = None  # _chemical_formula_sum from CIF
    # Standard uncertainty of an occupancy, by ``asym_id``; rows without one absent.
    occupancy_su: dict = None

    def __post_init__(self):
        if self.assemblies is None:
            self.assemblies = []
        if self.sym_op_indices is None:
            self.sym_op_indices = []
        if self.asym_id is None:
            self.asym_id = []
        if self.site_symmetry_order is None:
            self.site_symmetry_order = []
        if self.uiso is None:
            self.uiso = [float("nan")] * len(self.labels)
        if self.u_cart is None:
            self.u_cart = np.full((len(self.labels), 9), np.nan, dtype=float)
        else:
            self.u_cart = np.asarray(self.u_cart, dtype=float).reshape(
                len(self.labels), 9
            )
        if self.pbc is None:
            self.pbc = (True, True, True)
        if self.raw_type_symbols is None:
            self.raw_type_symbols = list(self.symbols)
        if self.isotopes is None:
            self.isotopes = [0] * len(self.labels)
        if self.site_formal_charges is None:
            self.site_formal_charges = [None] * len(self.labels)
        if self.atom_ids is None:
            self.atom_ids = [""] * len(self.labels)
        if self.molecule_ids is None:
            self.molecule_ids = [-1] * len(self.labels)
        if self.cif_chemistry is None:
            self.cif_chemistry = {}
        if self.source_asu_index is None:
            self.source_asu_index = []
        if self.atomic_masses is None:
            self.atomic_masses = [None] * len(self.labels)
        # lattice_matrix stays None when not available (e.g. legacy callers);
        # from_crystal() and scan_cif_disorder() always set it.

    @property
    def has_disorder(self) -> bool:
        """Return *True* if the structure contains any positional disorder.

        Disorder is detected when at least one site has occupancy below
        ``1.0 - PARTIAL_OCCUPANCY_TOLERANCE`` or belongs to a non-zero
        disorder group. Assembly identifiers alone are not sufficient.
        """
        if any(occ < 1.0 - PARTIAL_OCCUPANCY_TOLERANCE for occ in self.occupancies):
            return True
        if any(g != 0 for g in self.disorder_groups):
            return True
        return False

    @staticmethod
    def count_partial_occupancies(occupancies: Iterable[float]) -> int:
        """Return the number of sites with subunit occupancy."""
        return sum(
            1
            for occupancy in occupancies
            if occupancy < 1.0 - PARTIAL_OCCUPANCY_TOLERANCE
        )

    @property
    def n_partial_occupancies(self) -> int:
        """Return the number of sites with subunit occupancy."""
        return self.count_partial_occupancies(self.occupancies)

    @classmethod
    def from_crystal(cls, crystal) -> "DisorderInfo":
        """Reconstruct a DisorderInfo from a MolecularCrystal's per-atom arrays.

        This allows disorder resolution to work from extxyz-loaded crystals
        without re-reading the original CIF file.

        Fractional coordinates are always recomputed from Cartesian positions
        and the crystal's current lattice.  Any stored CIF-origin
        ``frac_x``/``frac_y``/``frac_z`` arrays are deliberately ignored
        because they become stale after lattice-transforming operations
        (slab cutting, supercell, etc.).

        Parameters
        ----------
        crystal : MolecularCrystal
            Crystal loaded via ``read_extxyz`` or ``read_mol_crystal``,
            carrying disorder metadata in its per-atom arrays.

        Returns
        -------
        DisorderInfo
        """
        from ..constants.config import (
            KEY_OCCUPANCY,
            KEY_DISORDER_GROUP,
            KEY_ASSEMBLY,
            KEY_LABEL,
            KEY_SYM_OP_INDEX,
            KEY_ASYM_ID,
            KEY_SITE_SYMMETRY_ORDER,
            KEY_UISO,
            KEY_U_CART,
            KEY_FORMAL_CHARGE,
            KEY_FORMAL_CHARGE_KNOWN,
            KEY_ISOTOPE,
            KEY_ATOM_ID,
        )

        atoms = crystal.to_ase()
        n = len(atoms)

        symbols = atoms.get_chemical_symbols()

        labels_arr = atoms.arrays.get(KEY_LABEL)
        labels = list(labels_arr) if labels_arr is not None else list(symbols)
        atom_ids_arr = atoms.arrays.get(KEY_ATOM_ID)
        atom_ids = list(atom_ids_arr) if atom_ids_arr is not None else [""] * n
        molecule_ids_arr = atoms.arrays.get("mck_molecule_id")
        molecule_ids = (
            [int(value) for value in molecule_ids_arr]
            if molecule_ids_arr is not None
            else [-1] * n
        )

        # Always recompute fractional coordinates from Cartesian positions
        # and the current lattice.  Stored frac_x/y/z arrays are CIF-origin
        # values that become invalid after any lattice transformation (slab
        # cutting, supercell, perturbation, etc.).
        cell = atoms.get_cell()
        frac_coords = cell.scaled_positions(atoms.get_positions())

        occ_arr = atoms.arrays.get(KEY_OCCUPANCY)
        occupancies = list(occ_arr) if occ_arr is not None else [1.0] * n

        dg_arr = atoms.arrays.get(KEY_DISORDER_GROUP)
        disorder_groups = (
            list(int(x) for x in dg_arr) if dg_arr is not None else [0] * n
        )

        asm_arr = atoms.arrays.get(KEY_ASSEMBLY)
        assemblies = list(asm_arr) if asm_arr is not None else [""] * n

        soi_arr = atoms.arrays.get(KEY_SYM_OP_INDEX)
        sym_op_indices = (
            list(int(x) for x in soi_arr) if soi_arr is not None else list(range(n))
        )

        aid_arr = atoms.arrays.get(KEY_ASYM_ID)
        asym_id = (
            list(int(x) for x in aid_arr) if aid_arr is not None else list(range(n))
        )

        sso_arr = atoms.arrays.get(KEY_SITE_SYMMETRY_ORDER)
        site_symmetry_order = (
            list(int(x) for x in sso_arr) if sso_arr is not None else [1] * n
        )

        uiso_arr = atoms.arrays.get(KEY_UISO)
        uiso = (
            list(float(x) for x in uiso_arr)
            if uiso_arr is not None
            else [float("nan")] * n
        )

        u_cart_arr = atoms.arrays.get(KEY_U_CART)
        u_cart = (
            np.asarray(u_cart_arr, dtype=float).reshape(n, 9)
            if u_cart_arr is not None
            else np.full((n, 9), np.nan, dtype=float)
        )

        isotope_arr = atoms.arrays.get(KEY_ISOTOPE)
        isotopes = (
            list(int(x) for x in isotope_arr) if isotope_arr is not None else [0] * n
        )
        charge_arr = atoms.arrays.get(KEY_FORMAL_CHARGE)
        charge_known_arr = atoms.arrays.get(KEY_FORMAL_CHARGE_KNOWN)
        site_formal_charges = (
            [
                int(charge_arr[index])
                if charge_known_arr is None or bool(charge_known_arr[index])
                else None
                for index in range(n)
            ]
            if charge_arr is not None
            else [None] * n
        )

        lattice_matrix = np.array(crystal.lattice, dtype=float)

        pbc = tuple(crystal.pbc) if hasattr(crystal, "pbc") else (True, True, True)

        return cls(
            labels=labels,
            symbols=symbols,
            frac_coords=frac_coords,
            occupancies=occupancies,
            disorder_groups=disorder_groups,
            assemblies=assemblies,
            sym_op_indices=sym_op_indices,
            asym_id=asym_id,
            site_symmetry_order=site_symmetry_order,
            uiso=uiso,
            u_cart=u_cart,
            lattice_matrix=lattice_matrix,
            pbc=pbc,
            isotopes=isotopes,
            site_formal_charges=site_formal_charges,
            cif_chemistry=dict(crystal.metadata.get("cif_chemistry", {})),
            crystal_symmetry=crystal.metadata.get("crystal_symmetry"),
            atom_ids=atom_ids,
            molecule_ids=molecule_ids,
            source_symmetry=crystal.metadata.get("forward_context", None).symmetry
            if crystal.metadata.get("forward_context") is not None
            else None,
        )

    def summary(self) -> str:
        """Return a multi-line string with disorder statistics."""
        lines: List[str] = []
        lines.append("Disorder Summary:")
        lines.append(f"  Total atoms: {len(self.labels)}")
        lines.append(f"  Unique elements: {len(set(self.symbols))}")
        lines.append(
            f"  Atoms with occupancy < 1.0: {sum(1 for occ in self.occupancies if occ < 1.0)}"
        )
        lines.append(f"  Unique disorder groups: {len(set(self.disorder_groups))}")
        lines.append(
            f"  Disorder groups range: {min(self.disorder_groups)} to {max(self.disorder_groups)}"
        )
        if self.sym_op_indices:
            lines.append(f"  Unique sym op indices: {len(set(self.sym_op_indices))}")
        if self.asym_id:
            lines.append(f"  Unique asym unit parents: {len(set(self.asym_id))}")
        if self.site_symmetry_order:
            special = sum(1 for s in self.site_symmetry_order if s > 1)
            lines.append(f"  Atoms on special positions (site_sym_order>1): {special}")
        return "\n".join(lines)


def _clean_species_string(species_string: str) -> str:
    """
    Clean up species strings from CIF files.

    This function handles common issues with species strings in CIF files,
    such as charge indicators and isotopes.

    Parameters
    ----------
    species_string : str
        Raw species string from CIF.

    Returns
    -------
    str
        Cleaned species string with only the element symbol.
    """
    # Pre-compile regular expressions for better performance
    _CLEAN_PATTERN = re.compile(r":.*")
    _ELEMENT_PATTERN = re.compile(r"[A-Z][a-z]?")

    cleaned = _CLEAN_PATTERN.split(species_string, 1)[0]
    # Extract only the alphabetic part as the element symbol
    element_match = _ELEMENT_PATTERN.search(cleaned)
    return element_match.group(0) if element_match else cleaned


class _CaseInsensitiveBlock(dict):
    """CIF data block whose data-name lookups ignore case.

    CIF data names are case-insensitive.  Pymatgen keeps the spelling from the
    file while the lightweight parser lower-cases names, so equal files would
    expose different keys on desktop and phone.  Lookups (``[]``, ``get``,
    ``in``) therefore try the exact spelling first and then the first
    case-insensitive match; iteration still yields the stored names.
    """

    def _resolve(self, key):
        if dict.__contains__(self, key) or not isinstance(key, str):
            return key
        folded = key.casefold()
        for stored in dict.keys(self):
            if isinstance(stored, str) and stored.casefold() == folded:
                return stored
        return key

    def __getitem__(self, key):
        return dict.__getitem__(self, self._resolve(key))

    def __contains__(self, key):
        return dict.__contains__(self, self._resolve(key))

    def get(self, key, default=None):
        return dict.get(self, self._resolve(key), default)


def _first_data_block(parser) -> dict:
    """Return the first parsed data block with case-insensitive lookups."""
    cif_data = parser.as_dict()
    if not cif_data:
        raise ValueError("CIF contains no data blocks")
    return _CaseInsensitiveBlock(cif_data[next(iter(cif_data))])


def _cif_block_value(data_block, tag: str):
    """Return a data-block value by CIF data name, ignoring case.

    Works on plain dictionaries as well as :class:`_CaseInsensitiveBlock`.  An
    exact spelling wins; otherwise the first case-insensitive match is used.
    Returns ``None`` when the tag is absent.
    """
    try:
        if not isinstance(data_block, _CaseInsensitiveBlock):
            data_block = _CaseInsensitiveBlock(data_block)
        return data_block.get(tag)
    except (AttributeError, TypeError, ValueError):
        return None


def _extract_formula_moiety(data_block) -> Optional[str]:
    """Return ``_chemical_formula_moiety`` from an already parsed data block.

    Works on the dictionary produced by ``parser.as_dict()`` for either the
    pymatgen or the lightweight parser, so it never touches parser internals.
    Missing, empty, ``?`` and ``.`` values all mean "no moiety" (``None``).
    Whitespace (including line breaks of a semicolon text field) is normalized
    to single spaces here only, so the pymatgen and lightweight readers agree
    without the lightweight parser reformatting other text fields.
    """
    text = _clean_cif_text_value(
        _cif_block_value(data_block, "_chemical_formula_moiety")
    )
    return None if text is None else " ".join(text.split())


def _parse_cell_formula_units_z(raw_value) -> Optional[int]:
    """Parse ``_cell_formula_units_Z`` into a positive integer or ``None``.

    Accepts CIF numbers with a standard uncertainty (``4(1)``) and integral
    spellings such as ``4.0``.  Missing/unknown (``?``/``.``), non-numeric,
    non-integral (e.g. refinement artefacts such as ``0.99984``), zero and
    negative values are invalid and yield ``None`` so that formula-based
    stoichiometry filtering is skipped rather than driven by a bogus count.
    """
    value = _clean_cif_text_value(raw_value)
    if value is None:
        return None
    parsed = _parse_cif_number_with_su(value)
    if parsed is None or parsed["value"] is None:
        return None
    number = parsed["value"]
    if not np.isfinite(number) or number < 1 or not float(number).is_integer():
        return None
    return int(number)


def _extract_numeric_value(value_str: str) -> float:
    """
    Extract numeric value from CIF strings like '12.345(6)', '0.5', or '.'.
    Returns 0.0 for invalid/missing values.
    """
    if not isinstance(value_str, str):
        return float(value_str)
    if value_str.strip() in [".", "?", ""]:
        return 0.0
    # Remove parentheses and content inside: '1.23(4)' -> '1.23'
    cleaned = re.sub(r"\(.*?\)", "", value_str)
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _parse_cif_number_with_su(value) -> dict | None:
    """Parse a CIF number while preserving its standard uncertainty."""
    if value is None:
        return None
    raw = str(value).strip().strip("'\"")
    if raw in {"", ".", "?"}:
        return None
    match = re.fullmatch(
        r"(?P<number>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)"
        r"(?:\((?P<su>\d+)\))?",
        raw,
    )
    if match is None:
        return {"raw": raw, "value": None, "standard_uncertainty": None}
    number = match.group("number")
    parsed = float(number)
    su_digits = match.group("su")
    standard_uncertainty = None
    if su_digits is not None:
        mantissa, _, exponent_text = number.upper().partition("E")
        decimals = len(mantissa.partition(".")[2]) if "." in mantissa else 0
        exponent = int(exponent_text) if exponent_text else 0
        standard_uncertainty = int(su_digits) * (10.0 ** (exponent - decimals))
    return {
        "raw": raw,
        "value": parsed,
        "standard_uncertainty": standard_uncertainty,
    }


def _clean_cif_text_value(value) -> str | None:
    value = _first_cif_value(value)
    if value is None:
        return None
    text = str(value).strip()
    # Pymatgen removes CIF quote delimiters before returning a value.  Do not
    # strip quote characters here: they may be part of the actual value (for
    # example, a trailing apostrophe or a value enclosed in literal quotes).
    return None if text in {"", ".", "?"} else text


def _extract_cif_chemistry(data_block: dict) -> dict:
    """Preserve chemistry and absolute-structure fields from one CIF block."""
    metadata: dict = {}
    representation = _clean_cif_text_value(data_block.get("_molcrys_representation"))
    if representation is not None:
        metadata["molcrys_representation"] = representation
    bond_source = _clean_cif_text_value(data_block.get("_molcrys_bond_table_source"))
    if bond_source is not None:
        metadata["molcrys_bond_table_source"] = bond_source

    # Surface writers encode termination provenance as scalar CIF tags. Keep
    # these values together so a CIF round-trip does not silently discard the
    # selected termination (or its Tasker classification).
    termination_tags = {
        "shift": "_molcrys_termination_shift",
        "termination_index": "_molcrys_termination_index",
        "tasker_type": "_molcrys_tasker_type",
        "is_polar": "_molcrys_tasker_polar",
        "dipole_per_area": "_molcrys_tasker_dipole_per_area",
        "charge_source": "_molcrys_charge_source",
        "tasker2_corrected": "_molcrys_tasker2_corrected",
    }
    termination_info: dict = {}
    for key, tag in termination_tags.items():
        value = _clean_cif_text_value(data_block.get(tag))
        if value is None:
            continue
        if key in {"shift", "dipole_per_area"}:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
        elif key == "termination_index":
            try:
                value = int(float(value))
            except (TypeError, ValueError):
                continue
        elif key in {"is_polar", "tasker2_corrected"}:
            value = str(value).strip().casefold() in {"1", "true", "yes", "y"}
        termination_info[key] = value
    if termination_info:
        metadata["termination_info"] = termination_info
    text_tags = {
        "chemical_name_systematic": "_chemical_name_systematic",
        "chemical_name_common": "_chemical_name_common",
        "chemical_absolute_configuration": "_chemical_absolute_configuration",
    }
    for key, tag in text_tags.items():
        value = _clean_cif_text_value(data_block.get(tag))
        if value is not None:
            metadata[key] = value

    absolute: dict = {}
    for key, tag in {
        "flack": "_refine_ls_abs_structure_Flack",
        "hooft": "_refine_ls_abs_structure_Hooft",
        "rogers": "_refine_ls_abs_structure_Rogers",
    }.items():
        parsed = _parse_cif_number_with_su(_first_cif_value(data_block.get(tag)))
        if parsed is not None:
            absolute[key] = parsed
    details = _clean_cif_text_value(data_block.get("_refine_ls_abs_structure_details"))
    if details is not None:
        absolute["details"] = details
    if absolute:
        metadata["absolute_structure"] = absolute

    # ``write_cif`` stores transform provenance as URL-safe JSON so arbitrary
    # matrices, hashes, and mode strings survive a CIF round trip without
    # relying on a non-standard loop schema.  Malformed third-party fields are
    # ignored like other optional metadata.
    encoded_transform = _clean_cif_text_value(
        data_block.get("_molcrys_cell_transform_json")
    )
    if encoded_transform:
        try:
            padding = "=" * (-len(encoded_transform) % 4)
            decoded = base64.urlsafe_b64decode(
                (encoded_transform + padding).encode("ascii")
            ).decode("utf-8")
            transform = json.loads(decoded)
            if isinstance(transform, dict):
                metadata["cell_transform"] = transform
        except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
            logger.warning("Ignoring malformed _molcrys_cell_transform_json field")

    type_symbols = _as_cif_list(data_block.get("_atom_type_symbol"))
    oxidation = _as_cif_list(data_block.get("_atom_type_oxidation_number"))
    if type_symbols:
        metadata["atom_types"] = tuple(
            {
                "symbol": str(symbol),
                "oxidation_number": (
                    _parse_cif_number_with_su(oxidation[index])
                    if index < len(oxidation)
                    else None
                ),
            }
            for index, symbol in enumerate(type_symbols)
        )

    left = _as_cif_list(data_block.get("_geom_bond_atom_site_label_1"))
    right = _as_cif_list(data_block.get("_geom_bond_atom_site_label_2"))
    distances = _as_cif_list(data_block.get("_geom_bond_distance"))
    symmetries = _as_cif_list(data_block.get("_geom_bond_site_symmetry_2"))
    bond_types = _as_cif_list(
        data_block.get("_ccdc_geom_bond_type", data_block.get("_geom_bond_type"))
    )
    annotation_tags = {
        "order": "_molcrys_bond_order",
        "order_known": "_molcrys_bond_order_known",
        "bond_type_known": "_molcrys_bond_type_known",
        "kind": "_molcrys_bond_kind",
    }
    columns = {
        key: _as_cif_list(data_block.get(tag)) for key, tag in annotation_tags.items()
    }
    annotations = [{} for _ in left]
    if any(columns.values()):
        if any(len(column) != len(left) for column in columns.values()):
            raise ValueError("incomplete typed CIF bond annotation columns")
        for index in range(len(left)):
            order_known = str(columns["order_known"][index]) == "1"
            type_known = str(columns["bond_type_known"][index]) == "1"
            annotations[index] = {
                "order": float(columns["order"][index]) if order_known else None,
                "order_known": order_known,
                "bond_type": str(bond_types[index]) if type_known else None,
                "bond_type_known": type_known,
                "kind": None
                if str(columns["kind"][index]) in {".", "?"}
                else str(columns["kind"][index]),
            }
    if left and right:
        metadata["published_bonds"] = tuple(
            {
                "atom1_label": str(label),
                "atom2_label": str(right[index]),
                "distance_A": (
                    _parse_cif_number_with_su(distances[index])
                    if index < len(distances)
                    else None
                ),
                "site_symmetry_2": str(symmetries[index])
                if index < len(symmetries)
                else None,
                "bond_type": str(bond_types[index])
                if index < len(bond_types)
                else None,
                **annotations[index],
            }
            for index, label in enumerate(left[: len(right)])
        )
    return metadata


_ISOTOPE_ELEMENT_ALIASES = {"D": ("H", 2), "T": ("H", 3)}


def _parse_atom_type_symbol(value) -> tuple[str, int, Optional[int]]:
    """Return element, isotope, and explicit charge from a CIF type symbol.

    ``D`` and ``T`` are hydrogen aliases for isotopes 2 and 3.  A leading mass
    number that disagrees with the alias is a conflicting annotation and
    raises ``ValueError``.  The caller keeps the verbatim token separately.
    """
    raw = str(value).strip().strip("'\"").split(":", 1)[0]
    # An all-lowercase file writes cobalt "co"; "CO" keeps its reading.
    raw = raw[:1].upper() + raw[1:]
    match = re.match(r"^(?P<isotope>\d+)?(?P<element>[A-Z][a-z]?)(?P<tail>.*)$", raw)
    if match is None:
        token = _clean_species_string(raw)
        alias = _ISOTOPE_ELEMENT_ALIASES.get(token)
        if alias is None:
            return token, 0, None
        return alias[0], alias[1], None
    isotope = int(match.group("isotope")) if match.group("isotope") else 0
    element = match.group("element")
    tail = match.group("tail")
    charge = None
    charge_match = re.fullmatch(
        r"(?:(?P<mag1>\d+)(?P<sign1>[+-])|(?P<sign2>[+-])(?P<mag2>\d*))",
        tail,
    )
    if charge_match is not None:
        sign = charge_match.group("sign1") or charge_match.group("sign2")
        magnitude_text = charge_match.group("mag1") or charge_match.group("mag2") or "1"
        charge = int(magnitude_text) * (1 if sign == "+" else -1)
    alias = _ISOTOPE_ELEMENT_ALIASES.get(element)
    if alias is not None:
        alias_element, alias_isotope = alias
        if isotope and isotope != alias_isotope:
            raise ValueError(
                f"conflicting isotope annotation in atom type symbol {value!r}: "
                f"leading mass {isotope} disagrees with {element} (isotope {alias_isotope})"
            )
        element = alias_element
        isotope = alias_isotope
    return element, isotope, charge


def _as_cif_list(value) -> list:
    """Normalise a scalar or loop column from pymatgen's CIF dictionary."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _optional_cif_number(value) -> float:
    """Parse one optional CIF number, returning NaN for missing values."""
    if value is None or str(value).strip() in {"", ".", "?"}:
        return float("nan")
    cleaned = re.sub(r"\(.*?\)", "", str(value))
    try:
        return float(cleaned)
    except (TypeError, ValueError):
        return float("nan")


def _adp_from_cif_block(
    data_block: dict, labels: List[str], lattice: Lattice
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ASU ``(Uiso, Ucart)`` arrays from CIF U or B fields.

    ``Ucart`` is flattened to shape ``(n, 9)`` so ASE ExtXYZ can preserve it
    as a regular multi-column property.  CIF anisotropic components are
    expressed along the crystallographic axes; the returned tensors use an
    orthonormal Cartesian frame.
    """
    n_atoms = len(labels)
    uiso = np.full(n_atoms, np.nan, dtype=float)
    u_cart = np.full((n_atoms, 9), np.nan, dtype=float)
    tags = {str(tag).casefold(): value for tag, value in data_block.items()}

    raw_uiso = _as_cif_list(tags.get("_atom_site_u_iso_or_equiv"))
    raw_biso = _as_cif_list(tags.get("_atom_site_b_iso_or_equiv"))
    for index in range(n_atoms):
        value = (
            _optional_cif_number(raw_uiso[index]) if index < len(raw_uiso) else np.nan
        )
        if not np.isfinite(value) and index < len(raw_biso):
            b_value = _optional_cif_number(raw_biso[index])
            if np.isfinite(b_value):
                value = b_value / (8.0 * np.pi**2)
        uiso[index] = value

    aniso_labels = _as_cif_list(tags.get("_atom_site_aniso_label"))
    if not aniso_labels:
        return uiso, u_cart

    suffixes = ("11", "22", "33", "12", "13", "23")
    u_columns = [
        _as_cif_list(tags.get(f"_atom_site_aniso_u_{suffix}")) for suffix in suffixes
    ]
    b_columns = [
        _as_cif_list(tags.get(f"_atom_site_aniso_b_{suffix}")) for suffix in suffixes
    ]
    label_to_index = {str(label): index for index, label in enumerate(labels)}
    cart_basis = np.asarray(lattice.matrix, dtype=float).T
    reciprocal_lengths = np.linalg.norm(np.linalg.inv(cart_basis), axis=1)
    cif_to_cart = cart_basis @ np.diag(reciprocal_lengths)

    for row, raw_label in enumerate(aniso_labels):
        atom_index = label_to_index.get(str(raw_label))
        if atom_index is None:
            continue
        values = []
        for u_column, b_column in zip(u_columns, b_columns):
            value = (
                _optional_cif_number(u_column[row]) if row < len(u_column) else np.nan
            )
            if not np.isfinite(value) and row < len(b_column):
                b_value = _optional_cif_number(b_column[row])
                if np.isfinite(b_value):
                    value = b_value / (8.0 * np.pi**2)
            values.append(value)
        if not np.all(np.isfinite(values)):
            continue
        u_cif = np.array(
            [
                [values[0], values[3], values[4]],
                [values[3], values[1], values[5]],
                [values[4], values[5], values[2]],
            ],
            dtype=float,
        )
        matrix = cif_to_cart @ u_cif @ cif_to_cart.T
        matrix = 0.5 * (matrix + matrix.T)
        u_cart[atom_index] = matrix.reshape(9)
        if not np.isfinite(uiso[atom_index]):
            uiso[atom_index] = float(np.trace(matrix) / 3.0)

    return uiso, u_cart


def _transform_u_cart(
    u_cart_flat: np.ndarray, op: SymmOp, lattice: Lattice
) -> np.ndarray:
    """Apply a fractional symmetry rotation to one Cartesian ADP tensor."""
    values = np.asarray(u_cart_flat, dtype=float)
    if values.size != 9 or not np.all(np.isfinite(values)):
        return np.full(9, np.nan, dtype=float)
    cart_basis = np.asarray(lattice.matrix, dtype=float).T
    rotation_cart = (
        cart_basis
        @ np.asarray(op.rotation_matrix, dtype=float)
        @ np.linalg.inv(cart_basis)
    )
    transformed = rotation_cart @ values.reshape(3, 3) @ rotation_cart.T
    return (0.5 * (transformed + transformed.T)).reshape(9)


def _parse_symmetry_operations(
    data_block: dict, *, expand_symmetry: bool = True
) -> List[SymmOp]:
    """Parse symmetry operations from CIF data block.

    When a CIF declares a non-P1 space group but only provides the identity
    operation, optionally derive the full operation set from the declaration.
    """
    parsed = _crystal_symmetry_from_data_block(
        data_block, expand_symmetry=expand_symmetry, strict=False
    )
    return [
        SymmOp.from_rotation_and_translation(operation.rotation, operation.translation)
        for operation in parsed.operations
    ]


def _crystal_symmetry_from_data_block(
    data_block: dict,
    *,
    expand_symmetry: bool,
    strict: bool,
) -> CrystalSymmetry:
    """Build :class:`CrystalSymmetry` from one pymatgen CIF data block."""
    equiv_pos_list = data_block.get("_symmetry_equiv_pos_as_xyz", [])
    symop_list = data_block.get("_space_group_symop_operation_xyz", [])
    if equiv_pos_list:
        raw_operations = list(equiv_pos_list)
        source = "_symmetry_equiv_pos_as_xyz"
    elif symop_list:
        raw_operations = list(symop_list)
        source = "_space_group_symop_operation_xyz"
    else:
        raw_operations = ["x,y,z"]
        source = "default_identity"

    parsed_pairs = []
    errors = []
    for index, raw in enumerate(raw_operations):
        token = str(raw).strip().strip("'\"")
        try:
            parsed = SymmOp.from_xyz_str(token)
            validated = FractionalAffineOperation(
                parsed.rotation_matrix,
                parsed.translation_vector,
                xyz=token,
                index=index,
                source=source,
            )
            parsed_pairs.append((token, parsed, validated))
        except Exception as error:
            errors.append((index, token, error))
    if strict and errors:
        index, token, error = errors[0]
        raise ValueError(
            f"invalid symmetry operation at index {index}: {token!r}"
        ) from error
    if not parsed_pairs:
        identity = SymmOp.from_xyz_str("x,y,z")
        parsed_pairs = [
            (
                "x,y,z",
                identity,
                FractionalAffineOperation(
                    identity.rotation_matrix,
                    identity.translation_vector,
                    xyz="x,y,z",
                    index=0,
                    source="fallback_identity",
                ),
            )
        ]
        source = "fallback_identity"

    declared_sg = _declared_space_group(data_block)
    expanded = False
    if (
        strict
        and declared_sg is not None
        and declared_sg.int_number > 1
        and len(parsed_pairs) < len(declared_sg.symmetry_ops)
    ):
        raise ValueError(
            "incomplete non-P1 symmetry operation loop: CIF declares "
            f"space group #{declared_sg.int_number} ({declared_sg.symbol}) with "
            f"{len(declared_sg.symmetry_ops)} operations but provides "
            f"only {len(parsed_pairs)}"
        )
    if (
        expand_symmetry
        and declared_sg is not None
        and declared_sg.int_number > 1
        and len(parsed_pairs) <= 1
        and len(declared_sg.symmetry_ops) > len(parsed_pairs)
    ):
        warnings.warn(
            "CIF declares space group "
            f"#{declared_sg.int_number} ({declared_sg.symbol}) but provides "
            f"only {len(parsed_pairs)} symmetry operation(s); auto-expanded to "
            f"{len(declared_sg.symmetry_ops)} operations.",
            SymmetryAutoExpandedWarning,
            stacklevel=3,
        )
        parsed_pairs = [
            (
                operation.as_xyz_str(),
                operation,
                FractionalAffineOperation(
                    operation.rotation_matrix,
                    operation.translation_vector,
                    xyz=operation.as_xyz_str(),
                    index=index,
                    source="space_group_declaration",
                    space_group_number=int(declared_sg.int_number),
                ),
            )
            for index, operation in enumerate(declared_sg.symmetry_ops)
        ]
        source = "space_group_declaration"
        expanded = True

    space_group_number = (
        int(declared_sg.int_number) if declared_sg is not None else None
    )
    space_group_symbol = str(declared_sg.symbol) if declared_sg is not None else None
    hall_symbol = _clean_space_group_token(
        _cif_block_value(data_block, "_space_group_name_Hall")
    )
    operations = tuple(
        FractionalAffineOperation(
            validated.rotation,
            validated.translation,
            xyz=xyz,
            index=index,
            source=source,
            space_group_number=space_group_number,
        )
        for index, (xyz, _operation, validated) in enumerate(parsed_pairs)
    )
    return CrystalSymmetry(
        operations=operations,
        space_group_number=space_group_number,
        space_group_symbol=space_group_symbol,
        hall_symbol=hall_symbol,
        source=source,
        expanded_from_declaration=expanded,
    )


def read_cif_symmetry(
    filepath: Optional[str] = None,
    *,
    cif_text: Optional[str] = None,
    expand_symmetry: bool = True,
    strict: bool = False,
) -> CrystalSymmetry:
    """Read crystallographic affine operations without expanding atoms.

    Parameters use the same mutually exclusive file/text convention as
    :func:`scan_cif_disorder`.  With ``strict=True``, malformed explicit
    operation strings raise instead of being skipped.
    """
    parser = _pymatgen_cif_parser(filepath, cif_text=cif_text)
    first_block = _first_data_block(parser)
    return _crystal_symmetry_from_data_block(
        first_block, expand_symmetry=expand_symmetry, strict=strict
    )


def _minimum_image_squared(delta: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Squared minimum-image lengths of fractional displacements.

    Cartesian site coincidence uses this length. It is the general-lattice
    minimum image, not fractional rounding and not a fixed 27-image stencil.
    """
    from ..utils.lattice_mic import fractional_minimum_image

    matrix = np.asarray(lattice, dtype=float)
    cartesian = fractional_minimum_image(delta, matrix) @ matrix
    return np.einsum("...i,...i->...", cartesian, cartesian)


def _legacy_fractional_limit(lattice: np.ndarray) -> float:
    """Conservative fractional search radius for legacy CIF coincidences."""
    singular = np.linalg.svd(lattice, compute_uv=False)
    # Bypass pruning if the smallest singular value may lack relative
    # accuracy. Otherwise leave a factor of two for roundoff.
    if singular[-1] <= np.sqrt(np.finfo(float).eps) * singular[0]:
        return np.inf
    return 2 * CIF_LEGACY_COINCIDENCE_TOLERANCE_A / singular[-1]


def _legacy_coincidence_mask(
    deltas: np.ndarray, lattice: np.ndarray, fractional_limit: float
) -> np.ndarray:
    """Filter impossible site matches before the exact lattice search.

    For every integer shift n, ||(d+n)L|| >= sigma_min(L) ||d+n||.
    Rounding minimizes the fractional norm only. Its largest residual
    component is therefore a lower bound for every fractional image.
    """
    possible = np.all(np.abs(deltas - np.rint(deltas)) <= fractional_limit, axis=1)
    if np.any(possible):
        possible[possible] = (
            _minimum_image_squared(deltas[possible], lattice)
            < CIF_LEGACY_COINCIDENCE_TOLERANCE_A**2
        )
    return possible


def _fractional_sites_equivalent(
    coord1: np.ndarray,
    coord2: np.ndarray,
    tolerance: float = CIF_SYMMETRY_TOLERANCE,
) -> bool:
    """Return whether two fractional coordinates are the same site modulo PBC.

    Symmetry expansion may remove an image only when the coordinates agree in
    fractional space, up to an integer lattice translation.  A Cartesian
    distance cutoff would incorrectly turn a general-position site very close
    to a mirror or rotation axis into a special-position site.
    """
    delta = np.asarray(coord1, dtype=float) - np.asarray(coord2, dtype=float)
    return bool(np.allclose(delta, np.rint(delta), atol=tolerance, rtol=0.0))


def _keep_content_of_merged_images(
    occupancies, images_on_atom, row_of_atom, declared_orders
) -> None:
    """Add up images that rounding merged on a site the file calls more general.

    A refined coordinate just off a mirror or axis can print as lying on it
    (Cl1 of DAC-4, x = -0.00012 printed 0.000), so that two images of the atom
    are merged though ``_atom_site_site_symmetry_order`` says 1.  The content
    is kept by ``occupancy * images merged / declared order``.  Only a declared
    order, a partial site and a result of at most one qualify.
    """
    for atom, images in images_on_atom.items():
        row = row_of_atom[atom]
        if row >= len(declared_orders) or declared_orders[row] in (".", "?", None):
            continue
        try:
            order = int(_extract_numeric_value(declared_orders[row]))
        except (ValueError, TypeError):
            continue
        if 0 < order < images and occupancies[atom] < 1.0:
            content = occupancies[atom] * images / order
            if content <= 1.0 + 1e-3:
                occupancies[atom] = min(content, 1.0)


def _sum_coincident_rows(
    symbols, occupancies, rows_on_atom, row_occupancies, formula_sum, z_value
) -> None:
    """Add up the rows that symmetry puts on one site, where the formula asks.

    Some files list every image of a general position, each with a share of the
    occupancy (O3, O4, O5 of a threefold orbit at 1/3).  Keeping one of them
    loses the rest.  Others repeat equivalent rows with the full value of each,
    so the shares are added only for an element whose cell content then equals
    ``_chemical_formula_sum`` times Z and does not without.
    """
    if not rows_on_atom or not formula_sum or not z_value:
        return
    counts = {
        element: float(number or 1)
        for element, number in re.findall(
            r"([A-Z][a-z]?)\s*([0-9]*\.?[0-9]*)", str(formula_sum)
        )
    }
    for element in {symbols[atom] for atom in rows_on_atom}:
        summed = {
            atom: occupancies[atom] + sum(row_occupancies[row] for row in rows)
            for atom, rows in rows_on_atom.items()
            if symbols[atom] == element
        }
        if max(summed.values()) > 1.0 + 1e-3 or element not in counts:
            continue
        expected = counts[element] * float(z_value)
        listed = sum(o for o, s in zip(occupancies, symbols) if s == element)
        added = listed + sum(v - occupancies[a] for a, v in summed.items())
        tolerance = 2e-3 * expected
        if abs(added - expected) <= tolerance < abs(listed - expected):
            for atom, value in summed.items():
                occupancies[atom] = min(value, 1.0)


def _images_listed_under_another_group(
    symbols, frac_coords, occupancies, groups, sym_ops, coincide
) -> set[tuple[int, int]]:
    """``(row, operation)`` images whose site another row states directly.

    A molecule disordered about a symmetry element may be listed whole, so
    that an image of a PART 1 atom falls on a listed atom of PART 2 (IQUHUY:
    N on both ends of the molecule). Each such site belongs to the row that
    reaches it by the earliest operation: what is listed outranks what is
    generated, and one operation carries the whole listed molecule. Keeping
    the first row instead would give one PART the same atom at both ends.

    Rows are read this way only if each alternative lists one atom of the
    orbit; tags that repeat or are missing within it say nothing of the kind.
    """
    skipped: set[tuple[int, int]] = set()
    if len(sym_ops) < 2:
        return skipped
    images: dict[int, np.ndarray] = {}

    def expand(i):
        if i not in images:
            images[i] = np.array([op.operate(frac_coords[i]) for op in sym_ops])
        return images[i]

    rows = [i for i, group in enumerate(groups) if group > 0 and symbols[i]]
    for i in rows:
        # Without a rival row of another group there is nothing to compare.
        if not any(symbols[j] == symbols[i] and groups[j] != groups[i] for j in rows):
            continue
        orbit = [
            j
            for j in range(len(symbols))
            if symbols[j] == symbols[i]
            and abs(occupancies[j] - occupancies[i]) < 1e-6
            and (j == i or coincide(expand(i) - frac_coords[j]).any())
        ]
        listed = [groups[j] for j in orbit]
        if len(orbit) < 2 or min(listed) <= 0 or len(set(listed)) < len(listed):
            continue
        if any(
            j != i and coincide(frac_coords[i] - frac_coords[j]).any() for j in orbit
        ):
            continue
        for op_idx, site in enumerate(expand(i)):
            if op_idx and any(
                j != i and coincide(expand(j)[:op_idx] - site).any() for j in orbit
            ):
                skipped.add((i, op_idx))
    return skipped


def scan_cif_disorder(
    filepath: Optional[str] = None,
    *,
    cif_text: Optional[str] = None,
    expand_symmetry: bool = True,
) -> DisorderInfo:
    """
    Scan a CIF and extract raw disorder-related metadata.

    Either *filepath* (path to a CIF file) or *cif_text* (raw CIF string)
    must be provided.  When *cif_text* is given no file I/O occurs.

    Parameters
    ----------
    filepath : str, optional
        Path to the CIF file.
    cif_text : str, optional
        Raw CIF content as a string (mutually exclusive with *filepath*).

    Returns
    -------
    DisorderInfo
        Object containing raw extracted disorder data for the full unit cell.
    """
    # Parse the CIF using pymatgen to get the raw data dictionary
    parser = _pymatgen_cif_parser(
        filepath,
        cif_text=cif_text,
        occupancy_tolerance=1,
        site_tolerance=1e-2,
    )
    raw_text = cif_text
    if raw_text is None and filepath is not None:
        with open(filepath, encoding="utf-8") as handle:
            raw_text = handle.read()
    # We'll use the first data block for simplicity
    data_block = _first_data_block(parser)
    cif_chemistry = _extract_cif_chemistry(data_block)

    # Formula moiety and Z come from the same parsed block on every install
    # profile (pymatgen or lightweight parser), with case-insensitive names.
    formula_moiety = _extract_formula_moiety(data_block)
    formula_sum = _clean_cif_text_value(
        _cif_block_value(data_block, "_chemical_formula_sum")
    )
    z_value = _parse_cell_formula_units_z(
        _cif_block_value(data_block, "_cell_formula_units_Z")
    )

    # Parse symmetry operations from the CIF
    crystal_symmetry = _crystal_symmetry_from_data_block(
        data_block,
        expand_symmetry=expand_symmetry,
        strict=False,
    )
    representation = (
        str(_first_cif_value(data_block.get("_molcrys_representation")) or "")
        .strip()
        .casefold()
    )
    is_true_asu_export = representation == "ordered_asymmetric_unit"
    source_symmetry = None
    source_xyz = _as_cif_list(data_block.get("_molcrys_source_symop_xyz"))
    if source_xyz:
        source_block = _CaseInsensitiveBlock(data_block)
        source_block["_symmetry_equiv_pos_as_xyz"] = source_xyz
        if "_molcrys_source_space_group_number" in data_block:
            source_block["_symmetry_Int_Tables_number"] = data_block[
                "_molcrys_source_space_group_number"
            ]
        if "_molcrys_source_space_group_name_H-M" in data_block:
            source_block["_symmetry_space_group_name_H-M"] = data_block[
                "_molcrys_source_space_group_name_H-M"
            ]
        source_symmetry = _crystal_symmetry_from_data_block(
            source_block,
            expand_symmetry=False,
            strict=False,
        )
    sym_ops = [
        SymmOp.from_rotation_and_translation(
            operation.rotation,
            operation.translation,
        )
        for operation in crystal_symmetry.operations
    ]

    # Parse lattice for distance calculations
    try:
        # Extract lattice parameters using the robust numeric parser
        a = _extract_numeric_value(data_block.get("_cell_length_a", "10.0"))
        b = _extract_numeric_value(data_block.get("_cell_length_b", "10.0"))
        c = _extract_numeric_value(data_block.get("_cell_length_c", "10.0"))
        alpha = _extract_numeric_value(data_block.get("_cell_angle_alpha", "90.0"))
        beta = _extract_numeric_value(data_block.get("_cell_angle_beta", "90.0"))
        gamma = _extract_numeric_value(data_block.get("_cell_angle_gamma", "90.0"))

        lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    except (ValueError, TypeError):
        # If lattice parameters are not available, create a default lattice
        lattice = Lattice.cubic(10.0)

    # Extract raw data fields
    labels = _as_cif_list(data_block.get("_atom_site_label"))
    symbols = _as_cif_list(data_block.get("_atom_site_type_symbol"))
    raw_atom_ids = [
        str(value) for value in _as_cif_list(data_block.get("_molcrys_atom_id"))
    ]
    raw_molecule_ids = _as_cif_list(data_block.get("_molcrys_molecule_id"))
    side_atom_ids = _extract_custom_molcrys_atom_ids(raw_text or "")
    raw_type_symbols = list(symbols)

    # If type symbols are missing, try to extract them from labels
    if not symbols or all(s == "" for s in symbols):
        symbols = []
        for label in labels:
            # Extract element symbol from label (e.g., "C1A" -> "C")
            element_match = re.match(r"([A-Za-z]+)", label)
            if element_match:
                symbols.append(element_match.group(1))
            else:
                symbols.append("")
        raw_type_symbols = list(symbols)

    parsed_types = [_parse_atom_type_symbol(value) for value in raw_type_symbols]
    symbols = [parsed[0] for parsed in parsed_types]
    isotopes = [parsed[1] for parsed in parsed_types]
    type_charges = [parsed[2] for parsed in parsed_types]
    raw_site_charges = _as_cif_list(data_block.get("_atom_site_charge"))
    site_formal_charges: list[Optional[int]] = []
    for index in range(len(labels)):
        if index < len(raw_site_charges) and str(
            raw_site_charges[index]
        ).strip() not in {"", ".", "?"}:
            site_formal_charges.append(
                int(round(_extract_numeric_value(raw_site_charges[index])))
            )
        else:
            site_formal_charges.append(
                type_charges[index] if index < len(type_charges) else None
            )

    # Extract fractional coordinates
    frac_x = data_block.get("_atom_site_fract_x", [])
    frac_y = data_block.get("_atom_site_fract_y", [])
    frac_z = data_block.get("_atom_site_fract_z", [])

    # Convert fractional coordinates to numpy array
    n_atoms = len(labels)
    atom_ids = [
        (
            raw_atom_ids[index]
            if index < len(raw_atom_ids)
            else side_atom_ids.get(index, "")
        )
        for index in range(n_atoms)
    ]
    molecule_ids = []
    for index in range(n_atoms):
        try:
            molecule_ids.append(int(_extract_numeric_value(raw_molecule_ids[index])))
        except (IndexError, TypeError, ValueError):
            molecule_ids.append(-1)
    frac_coords = np.zeros((n_atoms, 3))

    for i in range(n_atoms):
        try:
            frac_coords[i, 0] = (
                _extract_numeric_value(frac_x[i]) if i < len(frac_x) else 0.0
            )
            frac_coords[i, 1] = (
                _extract_numeric_value(frac_y[i]) if i < len(frac_y) else 0.0
            )
            frac_coords[i, 2] = (
                _extract_numeric_value(frac_z[i]) if i < len(frac_z) else 0.0
            )
        except (ValueError, TypeError, IndexError):
            # If conversion fails, keep as 0.0 but log a warning
            warnings.warn(
                f"Failed to parse coordinates for atom {i}, defaulting to (0,0,0)"
            )
            continue

    # Extract occupancies - default to 1.0 if missing or invalid
    occupancies = []
    raw_occupancies = data_block.get("_atom_site_occupancy", [])

    for i in range(n_atoms):
        if i < len(raw_occupancies) and raw_occupancies[i] not in [".", "?", None]:
            occupancies.append(_extract_numeric_value(raw_occupancies[i]))
        else:
            occupancies.append(1.0)  # Default to 1.0 if missing

    # Extract disorder groups - default to 0 if missing or invalid
    disorder_groups = []
    raw_groups = data_block.get("_atom_site_disorder_group", [])

    for i in range(n_atoms):
        if i < len(raw_groups) and raw_groups[i] not in [".", "?", None]:
            try:
                disorder_groups.append(
                    int(_extract_numeric_value(raw_groups[i]))
                )  # Convert to int after extracting numeric value
            except (ValueError, TypeError):
                disorder_groups.append(0)  # Default to 0 if conversion fails
        else:
            disorder_groups.append(0)  # Default to 0 if missing

    # Extract assembly information - default to empty string if missing or invalid
    assemblies = []
    raw_assemblies = data_block.get("_atom_site_disorder_assembly", [])

    for i in range(n_atoms):
        if i < len(raw_assemblies) and raw_assemblies[i] not in [".", "?", None]:
            try:
                assembly_value = str(raw_assemblies[i]).strip()
                # Normalize: Treat ".", "?", or None as empty string ""
                if assembly_value in [".", "?", ""]:
                    assemblies.append("")
                else:
                    assemblies.append(assembly_value)
            except (ValueError, TypeError):
                assemblies.append("")  # Default to empty string if conversion fails
        else:
            assemblies.append("")  # Default to empty string if missing

    # Extract site symmetry order - default to 1 if missing (general position)
    # The field _atom_site_site_symmetry_order stores how many symmetry operations
    # map the atom back to itself (> 1 means it is on a special position).
    # Older CIF files use _atom_site_symmetry_multiplicity with the same meaning.
    site_sym_orders_raw = data_block.get(
        "_atom_site_site_symmetry_order",
        data_block.get("_atom_site_symmetry_multiplicity", []),
    )
    site_sym_orders = []
    for i in range(n_atoms):
        if i < len(site_sym_orders_raw) and site_sym_orders_raw[i] not in [
            ".",
            "?",
            None,
        ]:
            try:
                site_sym_orders.append(
                    int(_extract_numeric_value(site_sym_orders_raw[i]))
                )
            except (ValueError, TypeError):
                site_sym_orders.append(1)
        else:
            site_sym_orders.append(1)

    asu_uiso, asu_u_cart = _adp_from_cif_block(data_block, list(labels), lattice)

    # --- Read MolCrysKit custom CIF fields (for round-trip fidelity) ---
    # When a slab/supercell is written to CIF and later re-read, standard
    # CIF fields can't carry sym_op_index or asym_id (P1 slabs have only
    # the identity operation).  These custom _molcrys_* fields preserve the
    # disorder provenance through the CIF round-trip.

    _raw_molcrys_soi = data_block.get("_molcrys_sym_op_index", [])
    _raw_molcrys_aid = data_block.get("_molcrys_asym_id", [])
    _raw_molcrys_sso = data_block.get("_molcrys_site_symmetry_order", [])
    _side_table = _extract_custom_molcrys_provenance_rows(raw_text or "")
    # Only use the custom fields if their length matches n_atoms.
    # Warn when the raw field has more entries than expected — may
    # indicate a hand-edited or corrupted CIF.
    for label, raw, limit in [
        ("_molcrys_sym_op_index", _raw_molcrys_soi, n_atoms),
        ("_molcrys_asym_id", _raw_molcrys_aid, n_atoms),
        ("_molcrys_site_symmetry_order", _raw_molcrys_sso, n_atoms),
    ]:
        if len(raw) > limit:
            logging.warning(
                "CIF field %s has %d entries, expected %d; extra ignored.",
                label,
                len(raw),
                limit,
            )
    _have_custom_soi = len(_raw_molcrys_soi) >= n_atoms or bool(_side_table)
    _have_custom_aid = len(_raw_molcrys_aid) >= n_atoms or bool(_side_table)
    _have_custom_sso = len(_raw_molcrys_sso) >= n_atoms or bool(_side_table)
    # Standard CSD CIFs often contain a published ``_geom_bond`` table,
    # but those bonds are descriptive and must not override the caller's
    # bond-scale perception threshold.  MolCrysKit forward exports carry one
    # of the custom provenance tables above; mark that distinction so only
    # those authoritative connectivity records are re-applied on read-back.
    if _have_custom_soi or _have_custom_aid or _have_custom_sso:
        cif_chemistry["molcrys_provenance"] = True

    molcrys_sym_op_indices = []
    molcrys_asym_ids = []
    molcrys_site_sym_orders = []

    for i in range(n_atoms):
        if i in _side_table:
            soi, aid, sso = _side_table[i]
            molcrys_sym_op_indices.append(soi)
            molcrys_asym_ids.append(aid)
            molcrys_site_sym_orders.append(sso)
            continue
        if _have_custom_soi:
            try:
                molcrys_sym_op_indices.append(
                    int(_extract_numeric_value(_raw_molcrys_soi[i]))
                )
            except (ValueError, TypeError, IndexError):
                molcrys_sym_op_indices.append(0)
        if _have_custom_aid:
            try:
                molcrys_asym_ids.append(
                    int(_extract_numeric_value(_raw_molcrys_aid[i]))
                )
            except (ValueError, TypeError, IndexError):
                molcrys_asym_ids.append(-1)
        if _have_custom_sso:
            try:
                molcrys_site_sym_orders.append(
                    int(_extract_numeric_value(_raw_molcrys_sso[i]))
                )
            except (ValueError, TypeError, IndexError):
                molcrys_site_sym_orders.append(1)

    # Ensure all arrays have the same length by padding if necessary
    min_len = n_atoms
    labels = (
        labels[:min_len]
        if len(labels) >= min_len
        else labels + [""] * (min_len - len(labels))
    )
    symbols = (
        symbols[:min_len]
        if len(symbols) >= min_len
        else symbols + [""] * (min_len - len(symbols))
    )
    assemblies = (
        assemblies[:min_len]
        if len(assemblies) >= min_len
        else assemblies + [""] * (min_len - len(assemblies))
    )

    # Expand the asymmetric unit to the full unit cell using symmetry operations
    all_labels = []
    all_symbols = []
    all_frac_coords = []
    all_occupancies = []
    all_disorder_groups = []
    all_assemblies = []  # New list for assemblies
    all_sym_op_indices = []  # New list for symmetry operation indices
    all_asym_ids = []  # NEW: index of parent asymmetric-unit atom
    all_site_sym_orders = []  # NEW: site symmetry order for each expanded atom
    all_uiso = []
    all_u_cart = []
    all_raw_type_symbols = []
    all_isotopes = []
    all_site_formal_charges = []
    all_atom_ids = []
    all_molecule_ids = []
    all_source_asu_indices = []
    all_source_asu_fractional = []
    all_atomic_masses = []
    asu_annotations = _extract_molcrys_site_annotations(raw_text or "")

    # Per-element buckets canonicalise symmetry-equivalent ASU rows (some CSD
    # exports contain multiple labelled rows from the same orbit).  Distinct
    # labelled sources that are already coincident in the ASU are the important
    # exception: they represent separate provenance/disorder alternatives and
    # must both survive, including in P1.  Equivalence is tested in fractional
    # space below; a Cartesian distance cutoff would collapse valid sites just
    # off a special-position plane.
    # Coordinates and source rows of the atoms placed so far, one growing
    # (coords, sources, count) array pair per element.
    placed_by_symbol: dict[str, list] = {}
    atoms_by_symbol: dict[str, list[int]] = {}
    # Other rows whose images fell on an atom already placed.
    rows_on_atom: dict[int, set[int]] = {}
    # Images of an atom's own row that fell on it, the atom itself included.
    images_on_atom: dict[int, int] = {}
    lattice_matrix = lattice.matrix
    if not is_true_asu_export:
        fractional_limit = _legacy_fractional_limit(lattice_matrix)

    protected_source_mask = np.zeros((len(labels), len(labels)), dtype=bool)
    for left in range(len(labels)):
        others = [
            right
            for right in range(left + 1, len(labels))
            if symbols[left] == symbols[right] and labels[left] != labels[right]
        ]
        if not others:
            continue
        if is_true_asu_export:
            protected = [
                _fractional_sites_equivalent(frac_coords[left], frac_coords[right])
                for right in others
            ]
        else:
            protected = _legacy_coincidence_mask(
                frac_coords[left] - frac_coords[others], lattice_matrix, fractional_limit
            )
        protected_source_mask[left, others] = protected
        protected_source_mask[others, left] = protected

    listed_elsewhere: set[tuple[int, int]] = set()
    if not is_true_asu_export:
        listed_elsewhere = _images_listed_under_another_group(
            symbols,
            frac_coords,
            occupancies,
            disorder_groups,
            sym_ops,
            lambda delta: _legacy_coincidence_mask(
                np.atleast_2d(delta), lattice_matrix, fractional_limit
            ),
        )

    # For each original atom, apply each symmetry operation
    for i in range(len(labels)):
        if not labels[i] or not symbols[i]:  # Skip empty labels or symbols
            continue

        original_coord = frac_coords[i]
        sym_i = symbols[i]
        placed = placed_by_symbol.get(sym_i)
        if placed is None:
            capacity = max(1, symbols.count(sym_i) * len(sym_ops))
            placed = placed_by_symbol[sym_i] = [
                np.empty((capacity, 3)),
                np.empty(capacity, dtype=int),
                0,
            ]
        bucket, bucket_sources, _ = placed
        bucket_atoms = atoms_by_symbol.setdefault(sym_i, [])

        # Apply each symmetry operation with its index
        for op_idx, op in enumerate(sym_ops):
            if (i, op_idx) in listed_elsewhere:
                continue
            # Calculate new coordinate by applying the symmetry operation
            new_coord = op.operate(original_coord)

            # Wrap to unit cell (between 0 and 1)
            new_coord = np.mod(new_coord, 1.0)

            # Vectorised dedup against every existing image of this element.
            # Only fractional-coordinate equivalence is a crystallographic
            # coincidence; nearby Cartesian positions remain distinct sites.
            n_placed = placed[2]
            if n_placed:
                deltas = bucket[:n_placed] - new_coord
                if is_true_asu_export:
                    coincident = np.all(
                        np.isclose(
                            deltas,
                            np.rint(deltas),
                            atol=CIF_SYMMETRY_TOLERANCE,
                            rtol=0.0,
                        ),
                        axis=1,
                    )
                else:
                    coincident = _legacy_coincidence_mask(
                        deltas, lattice_matrix, fractional_limit
                    )
                protected = protected_source_mask[i, bucket_sources[:n_placed]]
                if np.any(coincident & ~protected):
                    first = int(np.argmax(coincident & ~protected))
                    if bucket_sources[first] != i:
                        rows_on_atom.setdefault(bucket_atoms[first], set()).add(i)
                    else:
                        images_on_atom[bucket_atoms[first]] += 1
                    continue

            # Add the new atom with its expanded coordinates and metadata
            all_labels.append(labels[i])
            all_symbols.append(sym_i)
            all_frac_coords.append(new_coord)
            all_occupancies.append(occupancies[i])
            all_disorder_groups.append(disorder_groups[i])
            all_assemblies.append(assemblies[i])  # Copy the assembly ID to the new atom
            all_uiso.append(float(asu_uiso[i]))
            all_u_cart.append(_transform_u_cart(asu_u_cart[i], op, lattice))
            all_raw_type_symbols.append(str(raw_type_symbols[i]))
            annotation = asu_annotations.get(i, {})
            annotation_isotope = annotation.get("isotope")
            if (
                annotation_isotope is not None
                and int(annotation_isotope) != int(isotopes[i])
                and int(isotopes[i]) > 0
            ):
                raise ValueError(
                    f"conflicting isotope annotation for atom {i}: "
                    f"type symbol gives {int(isotopes[i])}, side table gives {int(annotation_isotope)}"
                )
            if annotation_isotope is not None and int(isotopes[i]) == 0:
                isotopes[i] = int(annotation_isotope)
            all_isotopes.append(int(isotopes[i]))
            all_site_formal_charges.append(site_formal_charges[i])
            all_atomic_masses.append(annotation.get("mass"))
            source_atom_id = atom_ids[i] if i < len(atom_ids) else ""
            if source_atom_id and len(sym_ops) > 1 and op_idx:
                source_atom_id = f"{source_atom_id}@op{op_idx}"
            all_atom_ids.append(source_atom_id)
            all_molecule_ids.append(molecule_ids[i] if i < len(molecule_ids) else -1)
            all_source_asu_indices.append(i)
            all_source_asu_fractional.append(
                np.asarray(original_coord, dtype=float).copy()
            )

            # Use custom _molcrys_* provenance when available (CIF round-trip
            # for slabs/supercells where symmetry expansion is P1 identity).
            # Otherwise fall back to symmetry-expansion-based defaults.
            # (Bounds checks are safe because the lists are built for n_atoms;
            # this is defense-in-depth against edge-case CIF corruption.)
            if _have_custom_soi and not is_true_asu_export:
                all_sym_op_indices.append(molcrys_sym_op_indices[i])
            else:
                all_sym_op_indices.append(op_idx)

            if _have_custom_aid:
                all_asym_ids.append(molcrys_asym_ids[i])
            else:
                all_asym_ids.append(i)

            if _have_custom_sso:
                all_site_sym_orders.append(molcrys_site_sym_orders[i])
            else:
                all_site_sym_orders.append(site_sym_orders[i])

            bucket[placed[2]] = new_coord
            bucket_sources[placed[2]] = i
            placed[2] += 1
            bucket_atoms.append(len(all_labels) - 1)
            images_on_atom[len(all_labels) - 1] = 1

    _keep_content_of_merged_images(
        all_occupancies,
        images_on_atom,
        all_source_asu_indices,
        data_block.get("_atom_site_site_symmetry_order", []),
    )
    _sum_coincident_rows(
        all_symbols,
        all_occupancies,
        rows_on_atom,
        occupancies,
        formula_sum,
        z_value,
    )

    # Convert lists to appropriate formats
    all_frac_coords = np.array(all_frac_coords)

    return DisorderInfo(
        labels=all_labels,
        symbols=all_symbols,
        frac_coords=all_frac_coords,
        occupancies=all_occupancies,
        disorder_groups=all_disorder_groups,
        assemblies=all_assemblies,
        sym_op_indices=all_sym_op_indices,
        asym_id=all_asym_ids,
        site_symmetry_order=all_site_sym_orders,
        uiso=all_uiso,
        u_cart=np.asarray(all_u_cart, dtype=float).reshape(-1, 9),
        lattice_matrix=lattice_matrix,
        formula_moiety=formula_moiety,
        formula_sum=formula_sum,
        z_value=z_value,
        raw_type_symbols=all_raw_type_symbols,
        occupancy_su={
            row: su
            for row, value in enumerate(data_block.get("_atom_site_occupancy", []))
            if (su := (_parse_cif_number_with_su(value) or {}).get("standard_uncertainty"))
        },
        isotopes=all_isotopes,
        site_formal_charges=all_site_formal_charges,
        atom_ids=all_atom_ids,
        molecule_ids=all_molecule_ids,
        cif_chemistry=cif_chemistry,
        crystal_symmetry=crystal_symmetry,
        source_symmetry=source_symmetry,
        source_asu_index=all_source_asu_indices,
        source_asu_fractional=np.asarray(
            all_source_asu_fractional, dtype=float
        ).reshape(-1, 3)
        if all_source_asu_fractional
        else np.zeros((0, 3)),
        atomic_masses=all_atomic_masses,
    )


@monitored("Reading crystal and identifying molecules")
@_collapse_disorder_warnings
def read_mol_crystal(
    filepath: Optional[str] = None,
    bond_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
    max_atoms: Optional[int] = None,
    bond_scale: float = 1.0,
    resolve_disorder: bool = False,
    *,
    cif_text: Optional[str] = None,
    attach_chemistry: bool = True,
    disorder_policy: str = "as_refined",
    strict_formula: bool = False,
    independent_assemblies: bool = False,
) -> MolecularCrystal:
    """
    Parse a CIF with advanced molecular grouping.

    Either *filepath* (path to a CIF file) or *cif_text* (raw CIF string)
    must be provided.  When *cif_text* is given no file I/O occurs.

    Parameters
    ----------
    filepath : str, optional
        Path to the CIF file.
    bond_thresholds : dict, optional
        Custom dictionary with atom pairs as keys and bonding thresholds as values.
        A CIF written from a ``rigid_fractional_com`` transform is normally read
        with its own bond table; passing a dictionary, even an empty one, or a
        ``bond_scale`` other than 1 perceives bonds from distances instead.
        Without either, such a file is refused when its table does not reproduce
        the molecules it declares.
    max_atoms : int, optional
        Optional maximum molecule size passed to molecule identification.
    bond_scale : float
        Scale factor for bonding thresholds.
    resolve_disorder : bool
        Resolve crystallographic disorder before molecule identification.
    strict_formula : bool, optional
        Keyword-only. When resolving disorder, require a parseable formula
        moiety and Z and reject candidates that do not match. Default false
        warns on mismatch and keeps legacy best-effort output. Ignored unless
        ``resolve_disorder`` is true.
    independent_assemblies : bool, optional
        Keyword-only. When resolving disorder, treat distinct multi-group
        assemblies as independent. Enable only when the source confirms that
        convention. Default false preserves legacy geometry heuristics.
        Ignored unless ``resolve_disorder`` is true.
    cif_text : str, optional
        Raw CIF content as a string (mutually exclusive with *filepath*).
    attach_chemistry : bool
        Attach the default inferred chemistry snapshot. Set to ``False`` for
        geometry-only callers that need to avoid the perception pass.
    disorder_policy : str
        ``"as_refined"`` (default) keeps every refined site, including
        alternative orientations that share an ordered atom. ``"major"``
        keeps the highest-occupancy orientation of each exclusive family.
        ``"exclusive"`` returns one molecule per orientation. Shell searches
        apply ``"major"`` themselves, so a default read can still be used
        with :func:`molcrys_kit.analysis.packing_shell.find_polyhedra`.

    Returns
    -------
    MolecularCrystal
        Parsed crystal structure with identified molecular units.
    """
    from ..constants.config import (
        KEY_OCCUPANCY,
        KEY_DISORDER_GROUP,
        KEY_ASSEMBLY,
        KEY_LABEL,
        KEY_SYM_OP_INDEX,
        KEY_ASYM_ID,
        KEY_SITE_SYMMETRY_ORDER,
        KEY_FRAC_X,
        KEY_FRAC_Y,
        KEY_FRAC_Z,
        KEY_UISO,
        KEY_U_CART,
        KEY_FORMAL_CHARGE,
        KEY_FORMAL_CHARGE_KNOWN,
        KEY_ISOTOPE,
        KEY_ATOM_ID,
    )

    # A full molecular-crystal read must never silently expand an identity-only
    # loop from a non-P1 declaration.  That fallback is retained for the
    # explicitly permissive ``scan_cif_disorder`` compatibility API, while the
    # structure reader rejects the incomplete source before any atoms are
    # materialized with a wrong multiplicity.
    read_cif_symmetry(
        filepath,
        cif_text=cif_text,
        expand_symmetry=False,
        strict=True,
    )

    def _published_bond_pairs(
        atoms_obj: Atoms,
        records,
        *,
        operations=(),
        lattice_matrix=None,
    ) -> list[tuple[int, int]]:
        """Map CIF bond-loop labels back to the expanded atom indices.

        ``_geom_bond_site_symmetry_2`` is essential for ASU rows whose bond
        endpoint is exchanged by a site stabilizer.  In that case both CIF
        labels are intentionally the same and a distance-only label match
        would either discard the edge or select the wrong image.
        """
        if not records:
            return []
        labels_arr = np.asarray(atoms_obj.arrays.get(KEY_LABEL, []), dtype=str)
        by_label: dict[str, list[int]] = {}
        for index, label in enumerate(labels_arr):
            by_label.setdefault(str(label), []).append(index)
        fractional = np.asarray(atoms_obj.get_scaled_positions(wrap=False), dtype=float)
        sym_op_indices = np.asarray(
            atoms_obj.arrays.get(KEY_SYM_OP_INDEX, ()), dtype=int
        )

        def _identity_operation_index() -> int | None:
            for index, operation in enumerate(operations):
                if np.allclose(
                    operation.rotation,
                    np.eye(3),
                    atol=CIF_SYMMETRY_TOLERANCE,
                    rtol=0.0,
                ) and np.allclose(
                    operation.translation,
                    np.rint(operation.translation),
                    atol=CIF_SYMMETRY_TOLERANCE,
                    rtol=0.0,
                ):
                    return index
            return None

        identity_index = _identity_operation_index()

        def _matching_candidates(expected, candidates):
            matches = []
            expected = np.asarray(expected, dtype=float)
            for candidate in candidates:
                delta = fractional[int(candidate)] - expected
                delta -= np.rint(delta)
                cartesian_delta = delta @ np.asarray(lattice_matrix, dtype=float)
                if float(np.linalg.norm(cartesian_delta)) <= 1.0e-4:
                    matches.append(int(candidate))
            return matches

        from ..constants.config import KEY_SOURCE_ASU_FRAC, KEY_SOURCE_ASU_INDEX

        source_indices = np.asarray(
            atoms_obj.arrays.get(KEY_SOURCE_ASU_INDEX, []), dtype=int
        )
        source_fractional = atoms_obj.arrays.get(KEY_SOURCE_ASU_FRAC)
        has_source = (
            source_fractional is not None
            and len(source_indices) == len(fractional)
            and len(np.asarray(source_fractional)) == len(fractional)
        )
        disorder_groups = np.asarray(
            atoms_obj.arrays.get(
                KEY_DISORDER_GROUP, np.zeros(len(fractional), dtype=int)
            ),
            dtype=int,
        )

        def _sources_for(candidates) -> list[int]:
            if not has_source:
                return []
            found = []
            for index in candidates:
                source = int(source_indices[int(index)])
                if source not in found:
                    found.append(source)
            return found

        def _source_coordinate(source: int) -> np.ndarray:
            matches = np.flatnonzero(source_indices == int(source))
            return np.asarray(source_fractional[int(matches[0])], dtype=float)

        def _source_images(source: int) -> list[int]:
            return [
                int(index) for index in np.flatnonzero(source_indices == int(source))
            ]

        def _sources_compatible(left_source: int, right_source: int) -> bool:
            left_images = _source_images(left_source)
            right_images = _source_images(right_source)
            if not left_images or not right_images:
                return False
            left_group = int(disorder_groups[left_images[0]])
            right_group = int(disorder_groups[right_images[0]])
            return not (left_group and right_group and left_group != right_group)

        pairs: list[tuple] = []
        # One entry per contact: two atoms may meet through several images.
        seen_contacts: set[tuple] = set()

        def _append_image_pair(left, right, expected_left, expected_right, attributes):
            # Retained sites may be wrapped independently by expansion, but the
            # published edge has one directed, authoritative endpoint image.
            # Do not replace that vector by the shortest periodic distance.
            shift = np.rint(
                (expected_right - expected_left)
                - (fractional[right] - fractional[left])
            ).astype(int)
            if left > right:
                left, right, shift = right, left, -shift
            elif left == right:
                # An atom bonded to its own image. Of ``s`` and ``-s``, the one
                # whose first non-zero component is negative is kept.
                first = next((value for value in shift if value), 0)
                if first == 0:
                    return
                if first > 0:
                    shift = -shift
            key = (int(left), int(right), tuple(int(value) for value in shift))
            if key not in seen_contacts:
                seen_contacts.add(key)
                pairs.append((key[0], key[1], {**attributes, "image_shift": shift}))

        for record in records:
            bond_attributes = _bond_attributes_from_record(record)
            left_candidates = by_label.get(str(record.get("atom1_label", "")), ())
            right_candidates = by_label.get(str(record.get("atom2_label", "")), ())
            if not left_candidates or not right_candidates:
                continue
            site_symmetry = (
                str(record.get("site_symmetry_2") or "").strip().strip("'\"")
            )
            symmetry_match = re.fullmatch(
                r"(?P<index>\d+)(?:_(?P<shift>[1-9]{3}))?", site_symmetry
            )
            if symmetry_match is not None and operations and lattice_matrix is not None:
                operation_index = int(symmetry_match.group("index")) - 1
                if 0 <= operation_index < len(operations):
                    shift_token = symmetry_match.group("shift")
                    image_shift = np.zeros(3, dtype=int)
                    if shift_token is not None:
                        image_shift = np.asarray(
                            [int(value) - 5 for value in shift_token], dtype=int
                        )
                    operation = operations[operation_index]
                    # CIF's site-symmetry code describes atom site 2.  Both
                    # endpoints of one bond image are transformed by the same
                    # group operation, starting from the original ASU
                    # coordinates.  Identity images that symmetry expansion
                    # deduplicated are not replaced by every mate of the label:
                    # that Cartesian product creates cross-molecule edges.
                    if has_source:
                        left_sources = _sources_for(left_candidates)
                        right_sources = _sources_for(right_candidates)
                        for left_source in left_sources:
                            for right_source in right_sources:
                                if not _sources_compatible(left_source, right_source):
                                    continue
                                asu_left = _source_coordinate(left_source)
                                asu_right = _source_coordinate(right_source)
                                transformed_right = (
                                    np.asarray(
                                        operation.apply(asu_right, wrap=False),
                                        dtype=float,
                                    )
                                    + image_shift
                                )
                                left_images = _source_images(left_source)
                                right_images = _source_images(right_source)
                                for group_operation in operations:
                                    expected_left = group_operation.apply(
                                        asu_left, wrap=False
                                    )
                                    expected_right = group_operation.apply(
                                        transformed_right, wrap=False
                                    )
                                    for left in _matching_candidates(
                                        expected_left, left_images
                                    ):
                                        for right in _matching_candidates(
                                            expected_right, right_images
                                        ):
                                            _append_image_pair(
                                                left,
                                                right,
                                                expected_left,
                                                expected_right,
                                                bond_attributes,
                                            )
                        continue
                    if identity_index is not None and len(sym_op_indices) == len(
                        fractional
                    ):
                        asu_left_candidates = [
                            int(index)
                            for index in left_candidates
                            if int(sym_op_indices[int(index)]) == identity_index
                        ]
                        asu_right_candidates = [
                            int(index)
                            for index in right_candidates
                            if int(sym_op_indices[int(index)]) == identity_index
                        ]
                    else:
                        asu_left_candidates = list(map(int, left_candidates))
                        asu_right_candidates = list(map(int, right_candidates))
                    if not asu_left_candidates or not asu_right_candidates:
                        continue
                    for asu_left in asu_left_candidates:
                        for asu_right in asu_right_candidates:
                            transformed_right = (
                                np.asarray(
                                    operation.apply(fractional[asu_right], wrap=False),
                                    dtype=float,
                                )
                                + image_shift
                            )
                            for group_operation in operations:
                                expected_left = group_operation.apply(
                                    fractional[asu_left], wrap=False
                                )
                                expected_right = group_operation.apply(
                                    transformed_right, wrap=False
                                )
                                for left in _matching_candidates(
                                    expected_left, left_candidates
                                ):
                                    for right in _matching_candidates(
                                        expected_right, right_candidates
                                    ):
                                        _append_image_pair(
                                            left,
                                            right,
                                            expected_left,
                                            expected_right,
                                            bond_attributes,
                                        )
                    continue
            try:
                raw_expected = record.get("distance_A")
                if isinstance(raw_expected, dict):
                    raw_expected = raw_expected.get("value")
                expected = float(raw_expected)
            except (TypeError, ValueError):
                expected = float("nan")
            candidates = []
            for left in left_candidates:
                for right in right_candidates:
                    if left == right:
                        continue
                    distance = float(atoms_obj.get_distance(left, right, mic=True))
                    error = abs(distance - expected) if np.isfinite(expected) else 0.0
                    candidates.append((error, left, right))
            if not candidates:
                continue
            # A P1 forward export has unique labels.  For an ASU export with
            # repeated labels, retain every symmetry image at the published
            # distance so connectivity is replicated along with the atoms.
            best_error = min(item[0] for item in candidates)
            cutoff = max(0.15, best_error + 1.0e-6)
            for error, left, right in candidates:
                if error <= cutoff:
                    pair = tuple(sorted((int(left), int(right))))
                    if pair not in {(item[0], item[1]) for item in pairs}:
                        pairs.append((*pair, bond_attributes))
        return pairs

    # Extract disorder info — this is now the SOLE authority for atomic
    # positions, elements, and all disorder metadata.  We no longer use
    # pymatgen parse_structures() for the Structure, eliminating the
    # misalignment bug where two independent CIF expansion engines
    # produced different atom counts/ordering.
    disorder_info = scan_cif_disorder(filepath, cif_text=cif_text)

    if disorder_info.has_disorder:
        if resolve_disorder:
            from ..analysis.disorder.process import (
                generate_ordered_replicas_from_disordered_sites,
            )

            crystals = generate_ordered_replicas_from_disordered_sites(
                filepath,
                generate_count=1,
                method="optimal",
                strict_formula=strict_formula,
                independent_assemblies=independent_assemblies,
            )
            resolved = crystals[0]
            cif_chemistry = dict(disorder_info.cif_chemistry)
            cell_transform = cif_chemistry.pop("cell_transform", None)
            termination_info = cif_chemistry.pop("termination_info", None)
            resolved.metadata["cif_chemistry"] = cif_chemistry
            resolved.metadata["crystal_symmetry"] = disorder_info.crystal_symmetry
            if cell_transform is not None:
                resolved.metadata["cell_transform"] = cell_transform
            if termination_info is not None:
                resolved.metadata["termination_info"] = termination_info
            if attach_chemistry:
                from ..chemistry import infer_chemistry

                infer_chemistry(resolved)
            return resolved
        else:
            n_partial = sum(1 for o in disorder_info.occupancies if o < 1.0)
            warnings.warn(
                f"Structure contains disorder ({n_partial} atoms with occupancy < 1.0). "
                "Molecule identification keeps every refined site "
                f"(disorder_policy={disorder_policy!r}). "
                "Pass disorder_policy='major' to keep the highest-occupancy "
                "orientation, or use find_polyhedra, which applies that policy "
                "when it builds a ligand shell. "
                "Use resolve_disorder=True or 'mck operate disorder' for a "
                "fully ordered replica.",
                stacklevel=2,
            )

    # Build Cartesian coordinates from scan_cif_disorder's fractional coords
    # and lattice matrix — both come from the same CIF parse, so they are
    # guaranteed consistent.
    lattice = disorder_info.lattice_matrix
    symbols = disorder_info.symbols
    frac_coords = disorder_info.frac_coords
    positions = frac_coords @ lattice  # fractional → Cartesian

    atoms = Atoms(symbols=symbols, positions=positions, cell=lattice, pbc=True)

    # All disorder metadata comes from the same DisorderInfo — no alignment
    # issue since everything is from a single CIF expansion pass.
    n = len(symbols)
    assert len(disorder_info.occupancies) == n, (
        f"DisorderInfo/symbols length mismatch: {len(disorder_info.occupancies)} != {n}"
    )
    atoms.set_array(KEY_OCCUPANCY, np.array(disorder_info.occupancies))
    atoms.set_array(
        KEY_DISORDER_GROUP, np.array(disorder_info.disorder_groups, dtype=int)
    )
    atoms.set_array(KEY_ASSEMBLY, np.array(disorder_info.assemblies))
    atoms.set_array(KEY_LABEL, np.array(disorder_info.labels))
    if disorder_info.atom_ids:
        atoms.set_array(KEY_ATOM_ID, np.asarray(disorder_info.atom_ids, dtype=str))
    if disorder_info.molecule_ids and len(disorder_info.molecule_ids) == n:
        atoms.set_array(
            "mck_molecule_id", np.asarray(disorder_info.molecule_ids, dtype=int)
        )
    if disorder_info.sym_op_indices:
        atoms.set_array(
            KEY_SYM_OP_INDEX, np.array(disorder_info.sym_op_indices, dtype=int)
        )
    if disorder_info.asym_id:
        atoms.set_array(KEY_ASYM_ID, np.array(disorder_info.asym_id, dtype=int))
    if disorder_info.site_symmetry_order:
        atoms.set_array(
            KEY_SITE_SYMMETRY_ORDER,
            np.array(disorder_info.site_symmetry_order, dtype=int),
        )
    atoms.set_array(KEY_UISO, np.asarray(disorder_info.uiso, dtype=float))
    atoms.set_array(
        KEY_U_CART, np.asarray(disorder_info.u_cart, dtype=float).reshape(n, 9)
    )
    if any(value > 0 for value in disorder_info.isotopes):
        atoms.set_array(KEY_ISOTOPE, np.asarray(disorder_info.isotopes, dtype=int))
    if disorder_info.source_asu_index and len(disorder_info.source_asu_index) == n:
        from ..constants.config import KEY_SOURCE_ASU_FRAC, KEY_SOURCE_ASU_INDEX

        atoms.set_array(
            KEY_SOURCE_ASU_INDEX,
            np.asarray(disorder_info.source_asu_index, dtype=int),
        )
        atoms.set_array(
            KEY_SOURCE_ASU_FRAC,
            np.asarray(disorder_info.source_asu_fractional, dtype=float).reshape(n, 3),
        )
    if disorder_info.atomic_masses and any(
        value is not None for value in disorder_info.atomic_masses
    ):
        masses = np.asarray(atoms.get_masses(), dtype=float)
        for index, mass in enumerate(disorder_info.atomic_masses):
            if mass is not None and np.isfinite(float(mass)):
                masses[index] = float(mass)
        atoms.set_masses(masses)
    if any(value is not None for value in disorder_info.site_formal_charges):
        atoms.set_array(
            KEY_FORMAL_CHARGE,
            np.asarray(
                [
                    0 if value is None else value
                    for value in disorder_info.site_formal_charges
                ],
                dtype=int,
            ),
        )
        atoms.set_array(
            KEY_FORMAL_CHARGE_KNOWN,
            np.asarray(
                [value is not None for value in disorder_info.site_formal_charges],
                dtype=bool,
            ),
        )
    # Store CIF fractional coordinates for exact round-trip via from_crystal()
    atoms.set_array(KEY_FRAC_X, frac_coords[:, 0].copy())
    atoms.set_array(KEY_FRAC_Y, frac_coords[:, 1].copy())
    atoms.set_array(KEY_FRAC_Z, frac_coords[:, 2].copy())

    # formula_moiety is extracted inside scan_cif_disorder from the same
    # pymatgen CIF data dict — no second parse needed.
    formula_moiety = disorder_info.formula_moiety

    # Identify molecular units using graph-based approach
    explicit_bonds = _published_bond_pairs(
        atoms,
        disorder_info.cif_chemistry.get("published_bonds", ())
        if disorder_info.cif_chemistry.get("molcrys_provenance")
        else (),
        operations=disorder_info.crystal_symmetry.operations
        if disorder_info.crystal_symmetry is not None
        else (),
        lattice_matrix=disorder_info.lattice_matrix,
    )
    perception = {
        "bond_thresholds": bond_thresholds,
        "max_atoms": max_atoms,
        "bond_scale": bond_scale,
        "explicit_bonds": explicit_bonds,
        "disorder_policy": disorder_policy,
    }
    # A rigid cell transform keeps the molecules it was given however close the
    # new cell packs them, and writes their full bond table.  Perceiving bonds
    # from distances again would turn those contacts into chemistry, so a table
    # that does not reproduce the declared molecules is refused.  Files without
    # that record, and callers who ask for their own perception, keep the
    # ordinary path.
    transform = disorder_info.cif_chemistry.get("cell_transform") or {}
    declared = list(disorder_info.molecule_ids)
    authoritative = (
        transform.get("position_mode") == "rigid_fractional_com"
        and bool(disorder_info.cif_chemistry.get("molcrys_provenance"))
        and bond_thresholds is None
        and bond_scale == 1.0
        and len(declared) == len(atoms)
        and all(value >= 0 for value in declared)
    )
    if authoritative:
        molecules = identify_molecules(atoms, explicit_bonds_only=True, **perception)
        found = [
            {declared[index] for index in molecule.info["atom_indices"]}
            for molecule in molecules
        ]
        if len(found) != len(set(declared)) or any(len(ids) != 1 for ids in found):
            raise ValueError(
                "The CIF bond table does not reproduce the molecules the file "
                "declares. To perceive bonds from distances instead, pass "
                "bond_thresholds={} to read_mol_crystal."
            )
    else:
        molecules = identify_molecules(atoms, **perception)

    pbc = (True, True, True)
    cif_chemistry = dict(disorder_info.cif_chemistry)
    cell_transform = cif_chemistry.pop("cell_transform", None)
    termination_info = cif_chemistry.pop("termination_info", None)
    metadata = {
        "cif_chemistry": cif_chemistry,
        "crystal_symmetry": disorder_info.crystal_symmetry,
        "cif_molecule_ids": tuple(disorder_info.molecule_ids),
    }
    if cell_transform is not None:
        metadata["cell_transform"] = cell_transform
    if termination_info is not None:
        metadata["termination_info"] = termination_info
    # Reconstruct the validated forward context written by expanded-P1
    # exports.  ASU exports use their declared operation loop directly;
    # expanded-P1 exports carry the physical source operation loop in the
    # provenance fields above the atom table.
    source_symmetry = disorder_info.source_symmetry or disorder_info.crystal_symmetry
    if source_symmetry is not None and (
        disorder_info.source_symmetry is not None
        or any(str(value) for value in disorder_info.atom_ids)
    ):
        try:
            from ..operations.forward import prepare_construction_context

            metadata["forward_context"] = prepare_construction_context(
                lattice,
                source_symmetry,
                chemistry_policy="unspecified",
            )
            metadata["source_symmetry"] = metadata["forward_context"].to_metadata()
        except Exception as error:
            metadata["source_symmetry_error"] = str(error)
    crystal = MolecularCrystal(
        lattice,
        molecules,
        pbc,
        formula_moiety=formula_moiety,
        metadata=metadata,
        _take_ownership=True,  # Freshly identified molecules are local to this read.
    )
    if attach_chemistry:
        from ..chemistry import infer_chemistry

        infer_chemistry(crystal)
    return crystal


def parse_cif_advanced(
    filepath: str,
    bond_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
    max_atoms: Optional[int] = None,
) -> MolecularCrystal:
    """
    Parse a CIF file with advanced molecular grouping.

    This function attempts to identify discrete molecular units within the crystal.

    Parameters
    ----------
    filepath : str
        Path to the CIF file.
    bond_thresholds : dict, optional
        Custom dictionary with atom pairs as keys and bonding thresholds as values.
        Keys should be tuples of element symbols (e.g., ('H', 'O')), and values should
        be the distance thresholds for bonding in Angstroms.

    Returns
    -------
    MolecularCrystal
        Parsed crystal structure with identified molecular units.  Delegates to
        `read_mol_crystal`, including any `formula_moiety` metadata read from
        `_chemical_formula_moiety`.

    Raises
    ------
    DeprecationWarning
        This function is deprecated and will be removed in a future version.
        Use read_mol_crystal() instead.
    """
    warnings.warn(
        "parse_cif_advanced is deprecated and will be removed in a future version. "
        "Use read_mol_crystal instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return read_mol_crystal(
        filepath,
        bond_thresholds,
        max_atoms=max_atoms,
        bond_scale=1.0,
        resolve_disorder=False,
    )


def _parse_cif_asu(
    filepath: Optional[str] = None,
    *,
    cif_text: Optional[str] = None,
) -> Tuple[Atoms, List[SymmOp], Lattice]:
    """
    Parse a CIF file and return only the atoms in the asymmetric unit plus symmetry operations.

    Unlike scan_cif_disorder, this function does NOT expand symmetry operations,
    returning only the atoms explicitly specified in the CIF file.

    Parameters
    ----------
    filepath : str, optional
        Path to the CIF file.
    cif_text : str, optional
        Raw CIF content as a string (mutually exclusive with *filepath*).

    Returns
    -------
    Tuple[Atoms, List[SymmOp], Lattice]
        - ase.Atoms object containing only atoms in the asymmetric unit
        - List of symmetry operations
        - pymatgen Lattice object
    """
    from ..constants.config import (
        KEY_OCCUPANCY,
        KEY_DISORDER_GROUP,
        KEY_ASSEMBLY,
        KEY_LABEL,
        KEY_ASYM_ID,
        KEY_SITE_SYMMETRY_ORDER,
        KEY_UISO,
        KEY_U_CART,
    )

    # Parse the CIF using pymatgen to get the raw data dictionary
    parser = _pymatgen_cif_parser(
        filepath,
        cif_text=cif_text,
        occupancy_tolerance=1,
        site_tolerance=1e-2,
    )
    # We'll use the first data block for simplicity
    data_block = _first_data_block(parser)

    # Parse symmetry operations — use expand_symmetry=True so that the
    # symmetry-source policy is identical to scan_cif_disorder().
    sym_ops = _parse_symmetry_operations(data_block, expand_symmetry=True)

    # Parse lattice for distance calculations
    try:
        # Extract lattice parameters using the robust numeric parser
        a = _extract_numeric_value(data_block.get("_cell_length_a", "10.0"))
        b = _extract_numeric_value(data_block.get("_cell_length_b", "10.0"))
        c = _extract_numeric_value(data_block.get("_cell_length_c", "10.0"))
        alpha = _extract_numeric_value(data_block.get("_cell_angle_alpha", "90.0"))
        beta = _extract_numeric_value(data_block.get("_cell_angle_beta", "90.0"))
        gamma = _extract_numeric_value(data_block.get("_cell_angle_gamma", "90.0"))

        lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    except (ValueError, TypeError):
        # If lattice parameters are not available, create a default lattice
        lattice = Lattice.cubic(10.0)

    # Extract raw data fields
    labels = data_block.get("_atom_site_label", [])
    symbols = data_block.get("_atom_site_type_symbol", [])

    # If type symbols are missing, try to extract them from labels
    if not symbols or all(s == "" for s in symbols):
        symbols = []
        for label in labels:
            # Extract element symbol from label (e.g., "C1A" -> "C")
            element_match = re.match(r"([A-Za-z]+)", label)
            if element_match:
                symbols.append(element_match.group(1))
            else:
                symbols.append("")

    # Extract fractional coordinates
    frac_x = data_block.get("_atom_site_fract_x", [])
    frac_y = data_block.get("_atom_site_fract_y", [])
    frac_z = data_block.get("_atom_site_fract_z", [])

    # Convert fractional coordinates to numpy array
    n_atoms = len(labels)
    frac_coords = np.zeros((n_atoms, 3))

    for i in range(n_atoms):
        try:
            frac_coords[i, 0] = (
                _extract_numeric_value(frac_x[i]) if i < len(frac_x) else 0.0
            )
            frac_coords[i, 1] = (
                _extract_numeric_value(frac_y[i]) if i < len(frac_y) else 0.0
            )
            frac_coords[i, 2] = (
                _extract_numeric_value(frac_z[i]) if i < len(frac_z) else 0.0
            )
        except (ValueError, TypeError, IndexError):
            warnings.warn(
                f"Failed to parse coordinates for atom {i}, defaulting to (0,0,0)"
            )
            continue

    # Extract occupancies - default to 1.0 if missing or invalid
    occupancies = []
    raw_occupancies = data_block.get("_atom_site_occupancy", [])

    for i in range(n_atoms):
        if i < len(raw_occupancies) and raw_occupancies[i] not in [".", "?", None]:
            occupancies.append(_extract_numeric_value(raw_occupancies[i]))
        else:
            occupancies.append(1.0)

    # Extract disorder groups - default to 0 if missing or invalid
    disorder_groups = []
    raw_groups = data_block.get("_atom_site_disorder_group", [])

    for i in range(n_atoms):
        if i < len(raw_groups) and raw_groups[i] not in [".", "?", None]:
            try:
                disorder_groups.append(int(_extract_numeric_value(raw_groups[i])))
            except (ValueError, TypeError):
                disorder_groups.append(0)
        else:
            disorder_groups.append(0)

    # Extract assembly information - default to empty string if missing
    assemblies = []
    raw_assemblies = data_block.get("_atom_site_disorder_assembly", [])

    for i in range(n_atoms):
        if i < len(raw_assemblies):
            assemblies.append(
                str(raw_assemblies[i])
                if raw_assemblies[i] not in [".", "?", None]
                else ""
            )
        else:
            assemblies.append("")

    # Extract site symmetry order — same logic as scan_cif_disorder()
    site_sym_orders_raw = data_block.get(
        "_atom_site_site_symmetry_order",
        data_block.get("_atom_site_symmetry_multiplicity", []),
    )
    site_sym_orders = []
    for i in range(n_atoms):
        if i < len(site_sym_orders_raw) and site_sym_orders_raw[i] not in [
            ".",
            "?",
            None,
        ]:
            try:
                site_sym_orders.append(
                    int(_extract_numeric_value(site_sym_orders_raw[i]))
                )
            except (ValueError, TypeError):
                site_sym_orders.append(1)
        else:
            site_sym_orders.append(1)

    asu_uiso, asu_u_cart = _adp_from_cif_block(data_block, list(labels), lattice)

    # Build Cartesian coordinates from fractional coords
    positions = frac_coords @ lattice.matrix  # fractional → Cartesian

    # Build ASE Atoms object (only the asymmetric unit)
    atoms = Atoms(symbols=symbols, positions=positions, cell=lattice.matrix, pbc=True)

    # All disorder metadata comes from the same CIF parse
    n = len(symbols)
    atoms.set_array(KEY_OCCUPANCY, np.array(occupancies))
    atoms.set_array(KEY_DISORDER_GROUP, np.array(disorder_groups, dtype=int))
    atoms.set_array(KEY_ASSEMBLY, np.array(assemblies))
    atoms.set_array(KEY_LABEL, np.array(labels))
    atoms.set_array(KEY_ASYM_ID, np.arange(n, dtype=int))
    atoms.set_array(KEY_SITE_SYMMETRY_ORDER, np.array(site_sym_orders, dtype=int))
    atoms.set_array(KEY_UISO, asu_uiso)
    atoms.set_array(KEY_U_CART, asu_u_cart)
    transform = _extract_cif_chemistry(data_block).get("cell_transform")
    if transform:
        atoms.info["cell_transform"] = transform

    return atoms, sym_ops, lattice


def _identify_molecules_asu_first(
    filepath: Optional[str] = None,
    *,
    cif_text: Optional[str] = None,
    bond_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
    max_atoms: Optional[int] = None,
    bond_scale: float = 1.0,
    special_position_tol: float = 0.5,
    disorder_policy: str = "as_refined",
) -> MolecularCrystal:
    """
    ASU-first molecule identification: identify molecules on the asymmetric unit,
    then generate all molecular instances using symmetry operations.

    This is more efficient than the standard path (expand first, then identify),
    especially for high-symmetry crystals, as it avoids redundant computation on
    symmetry-equivalent atoms.

    Parameters
    ----------
    filepath : str, optional
        Path to the CIF file.
    cif_text : str, optional
        Raw CIF content as a string (mutually exclusive with *filepath*).
    bond_thresholds : dict, optional
        Custom dictionary with atom pairs as keys and bonding thresholds as values.
    max_atoms : int, optional
        Optional maximum molecule size passed to molecule identification.
    bond_scale : float
        Scale factor for bonding thresholds.
    special_position_tol : float
        Tolerance for deduplicating molecules at special positions (in Angstroms).

    Returns
    -------
    MolecularCrystal
        Parsed crystal structure with identified molecular units.
    """
    from ..constants.config import (
        KEY_OCCUPANCY,
        KEY_DISORDER_GROUP,
        KEY_SYM_OP_INDEX,
        KEY_ASYM_ID,
        KEY_SITE_SYMMETRY_ORDER,
        KEY_U_CART,
    )

    # Parse CIF to get only the asymmetric unit atoms
    asu_atoms, sym_ops, lattice = _parse_cif_asu(filepath, cif_text=cif_text)

    transform = asu_atoms.info.get("cell_transform") or {}
    if transform.get("position_mode") == "rigid_fractional_com":
        # Only the standard reader applies the bond table such a file carries.
        return read_mol_crystal(
            filepath,
            cif_text=cif_text,
            bond_thresholds=bond_thresholds,
            max_atoms=max_atoms,
            bond_scale=bond_scale,
            disorder_policy=disorder_policy,
        )

    # Identify molecules on the asymmetric unit
    asu_molecules = identify_molecules(
        asu_atoms,
        bond_thresholds=bond_thresholds,
        max_atoms=max_atoms,
        bond_scale=bond_scale,
        disorder_policy=disorder_policy,
    )

    def _complete_shared_h_center(mol: CrystalMolecule) -> Optional[int]:
        """Return the centre of a complete special-position H orientation."""
        symbols = mol.get_chemical_symbols()
        occupancies = mol.arrays.get(KEY_OCCUPANCY)
        disorder_groups = mol.arrays.get(KEY_DISORDER_GROUP)
        asym_ids = mol.arrays.get(KEY_ASYM_ID)
        site_orders = mol.arrays.get(KEY_SITE_SYMMETRY_ORDER)
        if any(
            values is None
            for values in (occupancies, disorder_groups, asym_ids, site_orders)
        ):
            return None

        centres = [
            i
            for i, symbol in enumerate(symbols)
            if symbol != "H"
            and int(disorder_groups[i]) == 0
            and int(site_orders[i]) > 1
        ]
        if len(centres) != 1:
            return None

        centre = centres[0]
        hydrogens = [i for i in range(len(mol)) if i != centre]
        hydrogen_groups = {int(disorder_groups[i]) for i in hydrogens}
        hydrogen_asym_ids = {int(asym_ids[i]) for i in hydrogens}
        # A hydrogen with its own site stabilizer contributes
        # occupancy * centre_order / hydrogen_order to each centre image.
        expected_occupancies = site_orders[hydrogens].astype(float) / int(
            site_orders[centre]
        )
        if (
            not hydrogens
            or any(symbols[i] != "H" for i in hydrogens)
            or not np.isclose(
                occupancies[centre],
                1.0,
                rtol=0.0,
                atol=_ASU_SHARED_H_OCCUPANCY_TOL,
            )
            or len(hydrogen_groups) != 1
            or next(iter(hydrogen_groups)) == 0
            or len(hydrogen_asym_ids) != len(hydrogens)
            or not np.allclose(
                occupancies[hydrogens],
                expected_occupancies,
                rtol=0.0,
                atol=_ASU_SHARED_H_OCCUPANCY_TOL,
            )
        ):
            return None
        return centre

    # These ASU components already contain one complete hydrogen orientation.
    # Their symmetry images are alternatives around the same physical centre,
    # unlike true fragments such as ClO that require post-expansion merging.
    complete_h_centres = {
        asu_idx: centre
        for asu_idx, mol in enumerate(asu_molecules)
        if (centre := _complete_shared_h_center(mol)) is not None
    }

    # --- Giant-molecule fallback ---
    # Only fall back when the ASU is a *single connected component* AND the
    # space group has multiplicity > 1 AND we can compare the expected atom
    # count from |G| * |ASU| against the unit-cell volume heuristic.
    # A single-molecule ASU is perfectly valid for e.g. P1, molecular
    # crystals with Z'=1, or network solids (NaCl, Diamond, SiO2).
    if len(asu_molecules) == 1 and len(asu_molecules[0]) == len(asu_atoms):
        n_ops = len(sym_ops)
        expected_atoms = n_ops * len(asu_atoms)
        vol = abs(np.linalg.det(lattice.matrix))
        # Heuristic: if the expected total exceeds ~50 atoms per Å³ of cell
        # volume, the ASU is likely a network solid that was erroneously
        # merged or cross-disorder bonding happened.  For legitimate
        # structures (NaCl: 8 atoms in 179 ų) this ratio is always tiny.
        atoms_per_vol = expected_atoms / max(vol, 1.0)
        if atoms_per_vol > 0.5:
            raise ValueError(
                f"ASU-first: {expected_atoms} atoms in {vol:.0f} ų "
                f"({atoms_per_vol:.2f} atoms/ų) suggests network/cross-disorder; "
                "falling back to standard path"
            )

    # --- Replicate each ASU molecule through all symmetry operations ---
    all_molecules: list = []
    lattice_matrix = lattice.matrix
    inv_lattice = np.linalg.inv(lattice_matrix)

    # Build a set of wrapped fractional "fingerprints" for fast O(1)
    # duplicate lookup.  Key = (asu_mol_idx, rounded anchor frac coord).
    # After the cheap hash check, an expensive atom-wise PBC comparison
    # confirms duplicates so that hash collisions are harmless.
    _seen_keys: set = set()

    def _frac_fingerprint(frac_coords: np.ndarray, anchor_index: int) -> tuple:
        """Round the wrapped anchor atom to a grid for hashing."""
        anchor = np.mod(frac_coords[anchor_index], 1.0)
        return tuple(np.round(anchor, decimals=3))

    def _is_duplicate(
        new_frac: np.ndarray, asu_mol_idx: int, existing_mols: list
    ) -> bool:
        """Check if the molecule is a special-position duplicate.

        Uses a two-stage test:
        1. Hash on (asu_mol_idx, anchor grid) for O(1) reject.
        2. Atom-wise minimum-image comparison within the hash bucket.
        """
        anchor_index = complete_h_centres.get(asu_mol_idx, 0)
        key = (asu_mol_idx, _frac_fingerprint(new_frac, anchor_index))
        if key not in _seen_keys:
            _seen_keys.add(key)
            return False

        # Expensive confirmation: compare all atoms PBC-wise
        for existing_mol in existing_mols:
            if existing_mol.info.get("asu_molecule_index") != asu_mol_idx:
                continue
            ex_frac = existing_mol.positions @ inv_lattice
            if len(ex_frac) != len(new_frac):
                continue
            # Complete H shells are alternative orientations around the same
            # special-position centre, so compare their centre only.  Other
            # ASU molecules still require the original atom-wise comparison.
            compare = (
                [anchor_index] if asu_mol_idx in complete_h_centres else slice(None)
            )
            deltas = ex_frac[compare] - new_frac[compare]
            squared = _minimum_image_squared(deltas, lattice_matrix)
            if np.max(squared) < special_position_tol ** 2:
                return True
        return False

    for asu_mol_idx, asu_mol in enumerate(asu_molecules):
        asu_frac_coords = asu_mol.positions @ inv_lattice

        for op_idx, op in enumerate(sym_ops):
            # Apply symmetry operation per atom (SymmOp.operate expects a
            # single 3-vector; the vectorized form uses the rotation matrix
            # and translation directly).
            rot = op.rotation_matrix
            tau = op.translation_vector
            new_frac_coords = (rot @ asu_frac_coords.T).T + tau

            # Place one anchor in the primary cell without independently
            # wrapping atoms and breaking the molecule's contiguous geometry.
            new_frac_coords -= np.floor(new_frac_coords[0])

            # Duplicate detection (special positions)
            if _is_duplicate(new_frac_coords, asu_mol_idx, all_molecules):
                continue

            # Convert back to Cartesian coordinates
            new_positions = new_frac_coords @ lattice_matrix

            # Create the replicated molecule
            new_mol = CrystalMolecule(
                Atoms(
                    symbols=asu_mol.get_chemical_symbols(),
                    positions=new_positions,
                    cell=lattice_matrix,
                    pbc=True,
                ),
                check_pbc=False,
            )

            # Preserve generic metadata arrays (skip symop/asym which we set below)
            for key in asu_mol.arrays.keys():
                if key in ("numbers", "positions", KEY_SYM_OP_INDEX, KEY_ASYM_ID):
                    continue
                arr = asu_mol.arrays[key]
                if arr is not None and len(arr) == len(asu_mol):
                    values = arr.copy()
                    if key == KEY_U_CART:
                        values = np.vstack(
                            [_transform_u_cart(value, op, lattice) for value in values]
                        )
                    new_mol.set_array(key, values)

            # Set symmetry operation index (same for all atoms in this replica)
            new_mol.set_array(
                KEY_SYM_OP_INDEX, np.full(len(asu_mol), op_idx, dtype=int)
            )
            # Preserve the original ASU atom IDs
            if KEY_ASYM_ID in asu_mol.arrays:
                new_mol.set_array(KEY_ASYM_ID, asu_mol.arrays[KEY_ASYM_ID].copy())
            else:
                new_mol.set_array(KEY_ASYM_ID, np.arange(len(asu_mol), dtype=int))
            new_mol.info["sym_op_index"] = op_idx
            new_mol.info["asu_molecule_index"] = asu_mol_idx

            # Preserve the authoritative ASU topology. Recompute only the
            # geometry-dependent edge attributes after the symmetry transform.
            new_mol._graph = copy.deepcopy(asu_mol.get_graph())
            _refresh_contiguous_bond_geometry(new_mol)
            new_mol.info["bond_pairs"] = [
                (int(min(atom_i, atom_j)), int(max(atom_i, atom_j)))
                for atom_i, atom_j in sorted(new_mol._graph.edges())
            ]

            all_molecules.append(new_mol)

    # --- Post-replication merge for special-position fragments ---
    # When an ASU molecule sits on a special position (e.g. Cl on a 4-fold
    # axis of ClO4), the ASU only contains a *fragment* of the physical
    # molecule.  After replication, fragments from different symops that
    # overlap spatially need to be merged.
    #
    # Strategy: collect all replicated atoms into one Atoms object, run
    # identify_molecules to re-detect bonds, then rebuild.  This is only
    # needed when there are ASU molecules with atoms on special positions
    # (site_symmetry_order > 1), otherwise skip the expensive re-merge.
    has_special = False
    for mol in all_molecules:
        sso = mol.arrays.get(KEY_SITE_SYMMETRY_ORDER)
        if sso is not None and np.any(sso > 1):
            has_special = True
            break

    if has_special:
        from ase import Atoms as _Atoms

        # Identify which ASU molecules have atoms on special positions
        special_asu_indices = set()
        normal_mols = []
        special_mols = []
        for mol in all_molecules:
            sso = mol.arrays.get(KEY_SITE_SYMMETRY_ORDER)
            asu_idx = mol.info.get("asu_molecule_index", -1)
            if asu_idx in complete_h_centres:
                normal_mols.append(mol)
            elif sso is not None and np.any(sso > 1):
                special_asu_indices.add(asu_idx)
                special_mols.append(mol)
            else:
                # Check if this molecule's ASU type was already flagged
                if asu_idx in special_asu_indices:
                    special_mols.append(mol)
                else:
                    normal_mols.append(mol)

        # Re-check: some normal_mols might belong to special ASU types
        # (the flag is set lazily as we encounter them)
        final_normal = []
        for mol in normal_mols:
            asu_idx = mol.info.get("asu_molecule_index", -1)
            if asu_idx in special_asu_indices:
                special_mols.append(mol)
            else:
                final_normal.append(mol)

        if special_mols:
            # Collect all atoms from special-position molecules
            sp_symbols = []
            sp_positions = []
            sp_asym_ids = []
            for mol in special_mols:
                sp_symbols.extend(mol.get_chemical_symbols())
                sp_positions.extend(mol.positions.tolist())
                aid = mol.arrays.get(KEY_ASYM_ID)
                if aid is not None:
                    sp_asym_ids.extend(aid.tolist())
                else:
                    sp_asym_ids.extend([-1] * len(mol))

            # Deduplicate only same-asym_id same-element overlapping atoms
            inv_lat = np.linalg.inv(lattice_matrix)
            frac_sp = np.array(sp_positions) @ inv_lat
            n_sp = len(sp_symbols)
            keep_mask = np.ones(n_sp, dtype=bool)

            # Group by (element, asym_id) for efficient dedup
            from collections import defaultdict

            groups: dict = defaultdict(list)
            for idx in range(n_sp):
                key = (sp_symbols[idx], sp_asym_ids[idx])
                if key[1] >= 0:
                    groups[key].append(idx)

            for key, indices in groups.items():
                if len(indices) <= 1:
                    continue
                for ii in range(len(indices)):
                    i = indices[ii]
                    if not keep_mask[i]:
                        continue
                    for jj in range(ii + 1, len(indices)):
                        j = indices[jj]
                        if not keep_mask[j]:
                            continue
                        delta = frac_sp[i] - frac_sp[j]
                        if (
                            _minimum_image_squared(delta, lattice_matrix)
                            < special_position_tol ** 2
                        ):
                            keep_mask[j] = False

            keep_idx = np.where(keep_mask)[0]
            dedup_atoms = _Atoms(
                symbols=[sp_symbols[i] for i in keep_idx],
                positions=[sp_positions[i] for i in keep_idx],
                cell=lattice_matrix,
                pbc=True,
            )

            merged_special = identify_molecules(
                dedup_atoms,
                bond_thresholds=bond_thresholds,
                max_atoms=max_atoms,
                bond_scale=bond_scale,
                disorder_policy="as_refined",
            )
            all_molecules = final_normal + merged_special
        else:
            all_molecules = final_normal

    # Build the final MolecularCrystal
    pbc = (True, True, True)
    return MolecularCrystal(lattice_matrix, all_molecules, pbc)
