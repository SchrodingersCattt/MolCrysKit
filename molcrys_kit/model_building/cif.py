"""Project CIF source columns into observations before molecular interpretation."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ..compat.cifparse import CifParser
from ..compat.symmetry import Lattice
from ..constants import has_atomic_radius
from ..io.cif import (
    _as_cif_list,
    _CaseInsensitiveBlock,
    _clean_cif_text_value,
    _crystal_symmetry_from_data_block,
    _parse_atom_type_symbol,
    _parse_cif_number_with_su,
)
from ..structures.symmetry import FractionalAffineOperation
from .observations import (
    AsymmetricUnit,
    DisplacementObservation,
    ObservedScalar,
    SiteObservation,
    SourceProvenance,
)


def _scalar(token) -> ObservedScalar:
    raw = None if token is None else str(token)
    try:
        parsed = _parse_cif_number_with_su(token)
    except OverflowError:
        return ObservedScalar(raw=raw)
    if parsed is None or parsed["value"] is None or not isfinite(parsed["value"]):
        return ObservedScalar(raw=raw)
    uncertainty = parsed["standard_uncertainty"]
    if uncertainty is not None and not isfinite(uncertainty):
        uncertainty = None
    return ObservedScalar(parsed["value"], uncertainty, raw)


def _column(block, tag: str, length: int) -> list:
    if tag not in block:
        return [None] * length
    values = _as_cif_list(block[tag])
    if len(values) != length:
        raise ValueError(f"{tag} has {len(values)} values for {length} source rows")
    return values


def _displacements(block, labels: list[str | None]):
    u_iso = _column(block, "_atom_site_u_iso_or_equiv", len(labels))
    b_iso = _column(block, "_atom_site_b_iso_or_equiv", len(labels))
    aniso_labels = _as_cif_list(block.get("_atom_site_aniso_label"))
    tensors = {}
    if aniso_labels:
        label_counts = Counter(labels)
        if len(set(aniso_labels)) != len(aniso_labels) or any(
            label_counts[label] != 1 for label in aniso_labels
        ):
            raise ValueError(
                "anisotropic displacement rows require unique source labels"
            )
        for kind, convention in (("u", "CIF_Uij"), ("b", "CIF_Bij")):
            tags = [
                f"_atom_site_aniso_{kind}_{ij}"
                for ij in ("11", "22", "33", "12", "13", "23")
            ]
            if any(tag in block for tag in tags):
                columns = [_column(block, tag, len(aniso_labels)) for tag in tags]
                for label, row in zip(aniso_labels, zip(*columns)):
                    values = tuple(map(_scalar, row))
                    tensors.setdefault(label, []).append(
                        DisplacementObservation(convention, values)
                    )
    for label, u_value, b_value in zip(labels, u_iso, b_iso):
        scalars = tuple(
            DisplacementObservation(convention, (_scalar(value),))
            for convention, value in (
                ("CIF_Uiso_or_Ueq", u_value),
                ("CIF_Biso_or_Beq", b_value),
            )
            if value is not None
        )
        yield scalars + tuple(tensors.get(label, ()))


def _read_sites(block) -> tuple[SiteObservation, ...]:
    fields = {
        "label": "_atom_site_label",
        "element": "_atom_site_type_symbol",
        "x": "_atom_site_fract_x",
        "y": "_atom_site_fract_y",
        "z": "_atom_site_fract_z",
        "occupancy": "_atom_site_occupancy",
        "assembly": "_atom_site_disorder_assembly",
        "group": "_atom_site_disorder_group",
        "molcrys_id": "_molcrys_atom_id",
    }
    count = max(len(_as_cif_list(block.get(tag))) for tag in fields.values())
    columns = {key: _column(block, tag, count) for key, tag in fields.items()}
    labels = [_clean_cif_text_value(label) for label in columns["label"]]
    ids = [_clean_cif_text_value(value) for value in columns["molcrys_id"]]
    label_counts = Counter(labels)
    occupancy_records = map(_scalar, columns["occupancy"])
    adps = _displacements(block, labels)
    sites = []
    for index, (occupancy, displacement) in enumerate(zip(occupancy_records, adps)):
        label = labels[index]
        if ids[index] is not None:
            site_id = f"id:{ids[index]}"
        elif label is not None and label_counts[label] == 1:
            site_id = f"label:{label}"
        else:
            site_id = f"row:{index + 1}"
        coordinates = tuple(_scalar(columns[axis][index]) for axis in "xyz")
        values = tuple(component.value for component in coordinates)
        element_raw = columns["element"][index]
        symbol = None
        isotope = None
        charge = None
        if _clean_cif_text_value(element_raw) is not None:
            symbol, isotope, charge = _parse_atom_type_symbol(element_raw)
        sites.append(
            SiteObservation(
                site_id=site_id,
                label=label,
                fractional_position=None if None in values else values,
                fractional_su=tuple(
                    component.standard_uncertainty for component in coordinates
                ),
                fractional_raw=tuple(component.raw for component in coordinates),
                occupancy=occupancy,
                element_candidates=(symbol,)
                if symbol and has_atomic_radius(symbol)
                else (),
                element_raw=element_raw,
                isotope=isotope or None,
                formal_charge=charge,
                displacement=displacement,
                disorder_assembly=_clean_cif_text_value(columns["assembly"][index]),
                disorder_group=_clean_cif_text_value(columns["group"][index]),
            )
        )
    return tuple(sites)


def read_cif_observations(
    path: str | Path, *, block: str | None = None
) -> AsymmetricUnit:
    """Read ASU rows and raw observations from a UTF-8 structural CIF.

    Multi-block input requires an explicit block. A nontrivial space group
    requires its written operation loop, in the coordinate setting of the rows.
    A missing occupancy is kept missing. No chemistry or packing is inferred.
    """
    path = Path(path)
    source = path.read_bytes()
    blocks = CifParser.from_str(source.decode("utf-8-sig")).as_dict()
    if not blocks:
        raise ValueError("CIF contains no data blocks")
    if block is None:
        if len(blocks) != 1:
            raise ValueError("CIF has multiple data blocks; supply block explicitly")
        block = next(iter(blocks))
    key = block if block.lower().startswith("data_") else f"data_{block}"
    matches = [name for name in blocks if name.casefold() == key.casefold()]
    if len(matches) != 1:
        raise ValueError(f"CIF block {block!r} was not found uniquely")
    key = matches[0]
    data = _CaseInsensitiveBlock(blocks[key])
    parameters = [
        _scalar(data.get(f"_cell_{tag}")).value
        for tag in (
            "length_a",
            "length_b",
            "length_c",
            "angle_alpha",
            "angle_beta",
            "angle_gamma",
        )
    ]
    if (
        None in parameters
        or any(length <= 0 for length in parameters[:3])
        or any(not 0 < angle < 180 for angle in parameters[3:])
    ):
        raise ValueError("CIF requires six valid cell lengths and angles")
    for tag in ("_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz"):
        if tag in data:
            data[tag] = _as_cif_list(data[tag])
    symmetry = _crystal_symmetry_from_data_block(
        data, expand_symmetry=False, strict=True
    )
    if symmetry.source == "default_identity" and symmetry.space_group_number != 1:
        raise ValueError(
            "CIF requires explicit symmetry operations or a P1 declaration"
        )
    symmetry = replace(
        symmetry,
        operations=tuple(
            FractionalAffineOperation.from_xyz(
                op.xyz,
                index=op.index,
                source=op.source,
                space_group_number=op.space_group_number,
            )
            for op in symmetry.operations
        ),
    )
    return AsymmetricUnit(
        lattice=Lattice.from_parameters(*parameters).matrix,
        symmetry=symmetry,
        sites=_read_sites(data),
        source=SourceProvenance("cif", path.name, sha256(source).hexdigest(), key),
        setting=_clean_cif_text_value(
            data.get("_space_group_it_coordinate_system_code")
        ),
    )
