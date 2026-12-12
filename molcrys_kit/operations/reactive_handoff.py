"""Versioned ASE handoff contract for reactive initial paths.

MolCrysKit generates and validates geometric initial paths. It does not run a
calculator and does not implement a nudged elastic band optimizer. This module
is the boundary between the two: it turns a :class:`ReactivePathResult` into
plain ASE ``Atoms`` images that carry everything an external path optimizer
needs, and it reads such images back without losing the atom mapping, the
declared bond changes, the endpoint correspondence, the path parameter, the
provenance or the declared total charge and spin multiplicity.

The contract is engine neutral. It names ``Atoms.info`` and ``Atoms.arrays``
keys only; an input writer for a particular code consumes the same images
through :mod:`molcrys_kit.io.neb_input` and adds nothing to the contract.

Contract, version ``1.0`` (see ``docs/reactive-handoff.md``):

* every image has the same atom order, elements, cell and ``pbc``;
* ``info['mck_handoff_schema']`` and ``info['mck_handoff_version']`` identify
  the contract; a reader refuses another major version;
* ``info['path_image_index']``, ``info['path_lambda']`` and
  ``info['path_image_count']`` place the image on the path;
* ``info['charge']`` and ``info['multiplicity']`` are the declared total charge
  of the cell and the spin multiplicity ``2S + 1``;
* ``info['mck_handoff_payload']`` is a percent-encoded JSON object shared by
  all images: atom mapping, bond changes, electron bookkeeping, generator
  metadata and provenance;
* ``info['mck_handoff_image']`` holds the generator diagnostics of that image;
* ``arrays['reactant_index']``, ``arrays['product_index']`` and
  ``arrays['product_image_shift']`` repeat the mapping per atom for formats
  that keep custom arrays.

Several facts are stored more than once so that a plain ASE consumer finds
them without decoding JSON. The payload is authoritative. The reader compares
every copy on every image (``info`` scalars, per-atom arrays, the per-image
diagnostics and the payload's own sections) and raises
:class:`ReactiveHandoffFormatError` naming the field that disagrees.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote, unquote

import numpy as np
from ase import Atoms

from ..constants.reactive_handoff import (
    HANDOFF_ARRAY_PRODUCT_IMAGE_SHIFT,
    HANDOFF_ARRAY_PRODUCT_INDEX,
    HANDOFF_ARRAY_REACTANT_INDEX,
    HANDOFF_INFO_CHARGE,
    HANDOFF_INFO_IMAGE,
    HANDOFF_INFO_IMAGE_COUNT,
    HANDOFF_INFO_IMAGE_INDEX,
    HANDOFF_INFO_KIND,
    HANDOFF_INFO_LAMBDA,
    HANDOFF_INFO_MULTIPLICITY,
    HANDOFF_INFO_PAYLOAD,
    HANDOFF_INFO_SCHEMA,
    HANDOFF_INFO_VERSION,
    REACTIVE_FIXED_CELL_TOLERANCE_A,
    REACTIVE_HANDOFF_LAMBDA_MATCH_TOLERANCE,
    REACTIVE_HANDOFF_LAMBDA_TOLERANCE,
    REACTIVE_HANDOFF_SCHEMA,
    REACTIVE_HANDOFF_VERSION,
    REACTIVE_NEB_MIN_IMAGES,
    REACTIVE_PROVENANCE_DIGEST_DECIMALS,
)
from ._path_core import materialize_atoms_frame, validate_path_frames
from .reactive_path import (
    BondChange,
    ReactivePathResult,
    _json_ready,
    _reactant_bonded_pairs,
)

_GENERATOR = "molcrys_kit.operations.interpolate_reactive_path"
_PAYLOAD_KEYS = (
    "schema",
    "version",
    "image_count",
    "charge",
    "multiplicity",
    "electronic_state",
    "atom_mapping",
    "bond_changes",
    "bond_scale",
    "path",
    "provenance",
)
_TRAJECTORY_FORMATS = {".traj": "traj", ".extxyz": "extxyz", ".xyz": "extxyz"}


class ReactiveHandoffError(ValueError):
    """A reactive path cannot be exported or read under the handoff contract."""


class ReactiveHandoffVersionError(ReactiveHandoffError):
    """The images declare another schema or an unsupported major version."""


class ReactiveHandoffFormatError(ReactiveHandoffError):
    """The images carry a missing, malformed or inconsistent handoff payload."""


@dataclass
class ReactiveHandoff:
    """A reactive path as read from contract images.

    ``result`` is the reconstructed generator result. ``images`` are the same
    frames with the contract keys still attached, so they can be written again
    or handed to an input writer. ``charge`` is the declared total charge of
    the cell and ``multiplicity`` is ``2S + 1``. ``electronic_state`` holds the
    full bookkeeping record when an endpoint builder produced one.
    """

    images: list[Atoms]
    result: ReactivePathResult
    bond_changes: tuple[BondChange, ...]
    charge: int
    multiplicity: int
    electronic_state: dict[str, Any]
    provenance: dict[str, Any]
    version: str
    lambdas: tuple[float, ...]
    bond_scale: float

    @property
    def geometry_sha256(self) -> str:
        """Hash the current image geometry independently of export provenance."""
        return _path_digest(self.images)


def electron_count(numbers: Sequence[int], charge: int) -> int:
    """Number of electrons of a cell with the given total charge."""
    return int(np.sum(np.asarray(numbers, dtype=int))) - int(charge)


def spin_parity_problem(
    numbers: Sequence[int], charge: int, multiplicity: int
) -> str | None:
    """Explain why a charge and multiplicity cannot belong together.

    ``None`` means the pair is consistent: the multiplicity is a positive
    integer, the electron count is not negative, there are at least
    ``multiplicity - 1`` electrons, and the count of unpaired electrons has
    the parity of the electron count.
    """
    if isinstance(multiplicity, bool) or int(multiplicity) != multiplicity:
        return "multiplicity must be an integer"
    if isinstance(charge, bool) or int(charge) != charge:
        return "charge must be an integer"
    if int(multiplicity) < 1:
        return "multiplicity must be at least 1"
    electrons = electron_count(numbers, int(charge))
    unpaired = int(multiplicity) - 1
    if electrons < 0:
        return f"charge {int(charge)} leaves a negative electron count"
    if unpaired > electrons:
        return f"multiplicity {int(multiplicity)} needs more than {electrons} electrons"
    if (electrons - unpaired) % 2:
        return (
            f"{electrons} electrons cannot have multiplicity {int(multiplicity)}; "
            "the electron count and the unpaired-electron count differ in parity"
        )
    return None


def _encode(value: Any) -> str:
    text = json.dumps(_json_ready(value), sort_keys=True, separators=(",", ":"))
    return quote(text, safe="")


def _decode(value: Any, *, label: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str):
        raise ReactiveHandoffFormatError(f"{label} must be an encoded JSON object")
    try:
        decoded = json.loads(unquote(value))
    except (ValueError, TypeError) as error:
        raise ReactiveHandoffFormatError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(decoded, dict):
        raise ReactiveHandoffFormatError(f"{label} must decode to a JSON object")
    return decoded


def _path_digest(images: Sequence[Atoms]) -> str:
    """Deterministic hash of the geometry an external engine receives."""
    digest = hashlib.sha256()
    decimals = REACTIVE_PROVENANCE_DIGEST_DECIMALS
    for frame in images:
        record = {
            "numbers": [int(value) for value in frame.numbers],
            "pbc": [bool(value) for value in frame.pbc],
            # Adding zero turns a rounded negative zero into a plain zero.
            "cell": (np.round(np.asarray(frame.cell, dtype=float), decimals) + 0.0).tolist(),
            "positions": (np.round(frame.positions, decimals) + 0.0).tolist(),
        }
        digest.update(json.dumps(record, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ReactiveHandoffFormatError(f"{name} must be an integer")
    try:
        if float(value) != int(value):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ReactiveHandoffFormatError(f"{name} must be an integer") from None
    return int(value)


def _validate_electron_count(
    state: Mapping[str, Any], numbers: Sequence[int], charge: int
) -> None:
    field = "electronic_state.n_electrons"
    expected = electron_count(numbers, charge)
    if _as_int(state.get("n_electrons"), field) != expected:
        raise ReactiveHandoffFormatError(
            f"{field} disagrees with the atomic numbers and charge (expected {expected})"
        )


def _decode_image_shifts(
    records: Any, count: int, pbc: Sequence[bool]
) -> tuple[tuple[int, ...], ...]:
    try:
        shifts = tuple(
            tuple(_as_int(value, "product_image_shifts") for value in row)
            for row in records
        )
    except TypeError:
        raise ReactiveHandoffFormatError("product_image_shifts must be one triple per atom") from None
    if len(shifts) != count or any(len(row) != 3 for row in shifts):
        raise ReactiveHandoffFormatError("product_image_shifts must be one triple per atom")
    for axis, periodic in enumerate(pbc):
        if not periodic and any(row[axis] != 0 for row in shifts):
            raise ReactiveHandoffFormatError(
                f"product_image_shifts must be zero along non-periodic axis {axis}"
            )
    return shifts


def _require_fixed_cell(images: Sequence[Atoms], error: type[Exception]) -> None:
    reference = np.asarray(images[0].cell, dtype=float)
    for index, frame in enumerate(images):
        if not np.allclose(
            np.asarray(frame.cell, dtype=float),
            reference,
            atol=REACTIVE_FIXED_CELL_TOLERANCE_A,
            rtol=0.0,
        ):
            raise error(
                f"image {index} has another cell; the handoff contract is fixed-cell"
            )


def _resolve_electronic_state(
    result: ReactivePathResult,
    charge: int | None,
    multiplicity: int | None,
) -> dict[str, Any]:
    recorded = result.metadata.get("electronic_state")
    state: dict[str, Any] = dict(recorded) if isinstance(recorded, Mapping) else {}
    for name, value in (("charge", charge), ("multiplicity", multiplicity)):
        if value is None:
            continue
        if name in state and int(state[name]) != int(value):
            raise ReactiveHandoffError(
                f"{name}={value} contradicts the {name} recorded on the path result "
                f"({state[name]})"
            )
        state[name] = value
    missing = [name for name in ("charge", "multiplicity") if name not in state]
    if missing:
        raise ReactiveHandoffError(
            "the total charge and the spin multiplicity must be declared before "
            f"export; missing {missing}. Pass them explicitly or build the path "
            "from endpoints that record them"
        )
    problem = spin_parity_problem(
        result.images[0].numbers, state["charge"], state["multiplicity"]
    )
    if problem:
        raise ReactiveHandoffError(f"inconsistent charge and multiplicity: {problem}")
    state["charge"] = int(state["charge"])
    state["multiplicity"] = int(state["multiplicity"])
    state.setdefault(
        "n_electrons", electron_count(result.images[0].numbers, state["charge"])
    )
    _validate_electron_count(state, result.images[0].numbers, state["charge"])
    return state


def reactive_path_to_ase_images(
    result: ReactivePathResult,
    *,
    charge: int | None = None,
    multiplicity: int | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> list[Atoms]:
    """Export a reactive path as ASE images that follow the handoff contract.

    ``charge`` is the total charge of the periodic cell and ``multiplicity`` is
    ``2S + 1``. They may be omitted only when the result already records an
    electronic state, as paths built by ``interpolate_reactive_endpoints`` do.
    An export without a declared state is refused, and so is a state whose
    multiplicity cannot belong to the electron count.

    ``provenance`` adds caller metadata (for example a source label) under
    ``payload['provenance']['user']``. It must be JSON serializable. The export
    adds no time stamp and no host detail, so equal inputs give equal images.
    The frames are fresh copies; ``result`` is not modified.
    """
    if not isinstance(result, ReactivePathResult):
        raise ReactiveHandoffError("expected a ReactivePathResult")
    try:
        validate_path_frames(result.images, label="reactive path")
    except ValueError as error:
        raise ReactiveHandoffError(str(error)) from None
    _require_fixed_cell(result.images, ReactiveHandoffError)
    count = len(result.images[0])
    mapping = [int(index) for index in result.product_index_by_reactant]
    if sorted(mapping) != list(range(count)):
        raise ReactiveHandoffError("the path result has no complete atom mapping")
    shifts = _decode_image_shifts(result.product_image_shifts, count, result.images[0].pbc)

    state = _resolve_electronic_state(result, charge, multiplicity)
    metadata = dict(result.metadata)
    diagnostics = metadata.pop("images", None)
    metadata.pop("electronic_state", None)
    endpoint_provenance = metadata.pop("endpoint_provenance", None)
    if not isinstance(diagnostics, list) or len(diagnostics) != len(result.images):
        diagnostics = [{} for _ in result.images]

    bond_changes = _json_ready(metadata.get("bond_changes", []))
    _decode_bond_changes(bond_changes, count)
    payload = {
        "schema": REACTIVE_HANDOFF_SCHEMA,
        "version": REACTIVE_HANDOFF_VERSION,
        "image_count": len(result.images),
        "charge": state["charge"],
        "multiplicity": state["multiplicity"],
        "electronic_state": state,
        "atom_mapping": {
            "identity": "row order is the reactant atom order in every image",
            "product_index_by_reactant": mapping,
            "product_image_shifts": shifts,
        },
        "bond_changes": bond_changes,
        "bond_scale": float(metadata.get("bond_scale", 1.0)),
        "path": metadata,
        "provenance": {
            "generator": _GENERATOR,
            "generator_schema": metadata.get("schema"),
            "path_sha256": _path_digest(result.images),
            "endpoints": endpoint_provenance,
            "user": dict(provenance) if provenance is not None else None,
        },
    }
    try:
        encoded_payload = _encode(payload)
    except TypeError as error:
        raise ReactiveHandoffError(str(error)) from None

    images: list[Atoms] = []
    for image_index, (frame, record) in enumerate(zip(result.images, diagnostics)):
        if "path_lambda" not in frame.info:
            raise ReactiveHandoffError(f"image {image_index} has no path_lambda")
        image = materialize_atoms_frame(
            frame,
            frame.positions,
            info_updates={
                HANDOFF_INFO_SCHEMA: REACTIVE_HANDOFF_SCHEMA,
                HANDOFF_INFO_VERSION: REACTIVE_HANDOFF_VERSION,
                HANDOFF_INFO_KIND: "reactive",
                HANDOFF_INFO_IMAGE_INDEX: int(image_index),
                HANDOFF_INFO_IMAGE_COUNT: len(result.images),
                HANDOFF_INFO_LAMBDA: float(frame.info["path_lambda"]),
                HANDOFF_INFO_CHARGE: state["charge"],
                HANDOFF_INFO_MULTIPLICITY: state["multiplicity"],
                HANDOFF_INFO_PAYLOAD: encoded_payload,
                HANDOFF_INFO_IMAGE: _encode(record),
            },
        )
        image.info = {key: value for key, value in image.info.items() if value is not None}
        image.set_array(HANDOFF_ARRAY_REACTANT_INDEX, np.arange(count, dtype=int))
        image.set_array(HANDOFF_ARRAY_PRODUCT_INDEX, np.asarray(mapping, dtype=int))
        image.set_array(
            HANDOFF_ARRAY_PRODUCT_IMAGE_SHIFT,
            np.asarray(shifts, dtype=int).reshape(count, 3),
        )
        images.append(image)
    return images


def _check_version(frame: Atoms) -> str:
    schema = frame.info.get(HANDOFF_INFO_SCHEMA)
    version = frame.info.get(HANDOFF_INFO_VERSION)
    if schema is None or version is None:
        raise ReactiveHandoffFormatError(
            "images carry no reactive handoff schema; export them with "
            "reactive_path_to_ase_images"
        )
    if str(schema) != REACTIVE_HANDOFF_SCHEMA:
        raise ReactiveHandoffVersionError(f"unknown handoff schema {schema!r}")
    text = str(version)
    parts = text.split(".")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ReactiveHandoffFormatError(
            f"handoff version {text!r} is not of the form MAJOR.MINOR"
        )
    supported_major = REACTIVE_HANDOFF_VERSION.split(".")[0]
    if parts[0] != supported_major:
        raise ReactiveHandoffVersionError(
            f"handoff version {text} is not supported; this reader understands "
            f"major version {supported_major}"
        )
    return text


def _decode_bond_changes(records: Any, n_atoms: int) -> tuple[BondChange, ...]:
    if not isinstance(records, list):
        raise ReactiveHandoffFormatError("bond_changes must be a list")
    changes: list[BondChange] = []
    seen: dict[tuple[int, int], tuple[bool, bool]] = {}
    for record in records:
        try:
            atom_i, atom_j = (_as_int(value, "bond change atom") for value in record["atoms"])
            before = record["reactant_bonded"]
            after = record["product_bonded"]
        except (KeyError, TypeError, ValueError) as error:
            if isinstance(error, ReactiveHandoffFormatError):
                raise
            raise ReactiveHandoffFormatError(f"malformed bond change record: {record!r}") from None
        if not isinstance(before, bool) or not isinstance(after, bool) or before == after:
            raise ReactiveHandoffFormatError(f"malformed bond change record: {record!r}")
        if atom_i == atom_j or min(atom_i, atom_j) < 0 or max(atom_i, atom_j) >= n_atoms:
            raise ReactiveHandoffFormatError(f"bond change atoms out of range: {record!r}")
        pair = (min(atom_i, atom_j), max(atom_i, atom_j))
        if pair in seen:
            problem = "duplicate" if seen[pair] == (before, after) else "contradictory"
            raise ReactiveHandoffFormatError(f"bond_changes has {problem} declarations for {pair}")
        seen[pair] = (before, after)
        changes.append(BondChange(atom_i, atom_j, before, after))
    return tuple(changes)


def reactive_path_from_ase_images(images: Sequence[Atoms]) -> ReactiveHandoff:
    """Read contract images back into a path result and its declarations.

    Raises :class:`ReactiveHandoffVersionError` for another schema or major
    version and :class:`ReactiveHandoffFormatError` for a missing or malformed
    payload, a broken image sequence, a changed cell, an incomplete atom
    mapping or an impossible charge and multiplicity. Nothing is repaired.
    """
    frames = list(images) if not isinstance(images, Atoms) else [images]
    if not frames or any(not isinstance(frame, Atoms) for frame in frames):
        raise ReactiveHandoffFormatError("expected a sequence of ASE Atoms images")
    version = _check_version(frames[0])
    for frame in frames[1:]:
        if _check_version(frame) != version:
            raise ReactiveHandoffFormatError("images mix handoff versions")
    try:
        validate_path_frames(frames, label="handoff")
    except ValueError as error:
        raise ReactiveHandoffFormatError(str(error)) from None
    _require_fixed_cell(frames, ReactiveHandoffFormatError)

    payload = _decode(frames[0].info.get(HANDOFF_INFO_PAYLOAD), label="handoff payload")
    for index, frame in enumerate(frames[1:], start=1):
        other = _decode(frame.info.get(HANDOFF_INFO_PAYLOAD), label="handoff payload")
        if other != payload:
            raise ReactiveHandoffFormatError(
                f"image {index} carries a different handoff payload"
            )
    missing = [key for key in _PAYLOAD_KEYS if key not in payload]
    if missing:
        raise ReactiveHandoffFormatError(f"handoff payload lacks {missing}")
    if payload["schema"] != REACTIVE_HANDOFF_SCHEMA or str(payload["version"]) != version:
        raise ReactiveHandoffFormatError("payload schema disagrees with the image keys")
    if _as_int(payload["image_count"], "image_count") != len(frames):
        raise ReactiveHandoffFormatError(
            f"payload declares {payload['image_count']} images; got {len(frames)}"
        )

    count = len(frames[0])
    charge = _as_int(payload["charge"], "charge")
    multiplicity = _as_int(payload["multiplicity"], "multiplicity")
    problem = spin_parity_problem(frames[0].numbers, charge, multiplicity)
    if problem:
        raise ReactiveHandoffFormatError(f"inconsistent charge and multiplicity: {problem}")
    state = payload["electronic_state"]
    mapping_record = payload["atom_mapping"]
    path_metadata = payload["path"]
    provenance = payload["provenance"]
    if not all(isinstance(item, dict) for item in (state, mapping_record, path_metadata, provenance)):
        raise ReactiveHandoffFormatError("handoff payload sections must be JSON objects")
    try:
        mapping = tuple(
            _as_int(value, "atom mapping") for value in mapping_record["product_index_by_reactant"]
        )
        shift_records = mapping_record["product_image_shifts"]
    except (KeyError, TypeError):
        raise ReactiveHandoffFormatError("handoff payload has no atom mapping") from None
    if sorted(mapping) != list(range(count)):
        raise ReactiveHandoffFormatError(
            "atom mapping is not a permutation of all atom indices"
        )
    shifts = _decode_image_shifts(shift_records, count, frames[0].pbc)
    bond_changes = _decode_bond_changes(payload["bond_changes"], count)
    try:
        bond_scale = float(payload["bond_scale"])
    except (TypeError, ValueError):
        raise ReactiveHandoffFormatError("bond_scale must be a number") from None
    if not np.isfinite(bond_scale) or bond_scale <= 0:
        raise ReactiveHandoffFormatError("bond_scale must be positive and finite")

    # The payload repeats some facts in its own sections. Each copy must agree
    # with the top-level payload value, which is the authoritative one.
    for name, expected in (("charge", charge), ("multiplicity", multiplicity)):
        if name not in state or _as_int(state[name], f"electronic_state.{name}") != expected:
            raise ReactiveHandoffFormatError(
                f"payload electronic_state.{name} = {state.get(name)!r} disagrees "
                f"with payload {name} = {expected}"
            )
    _validate_electron_count(state, frames[0].numbers, charge)
    duplicated_in_path = (
        ("product_index_by_reactant", [int(value) for value in mapping]),
        ("product_image_shifts", [list(row) for row in shifts]),
        ("bond_changes", payload["bond_changes"]),
        ("bond_scale", payload["bond_scale"]),
    )
    for name, expected in duplicated_in_path:
        if name in path_metadata and path_metadata[name] != expected:
            raise ReactiveHandoffFormatError(
                f"payload path.{name} disagrees with the payload's own {name}"
            )

    lambdas: list[float] = []
    diagnostics: list[dict[str, Any]] = []
    copies: list[Atoms] = []
    for index, frame in enumerate(frames):
        info = frame.info
        for key in (
            HANDOFF_INFO_IMAGE_INDEX,
            HANDOFF_INFO_IMAGE_COUNT,
            HANDOFF_INFO_LAMBDA,
            HANDOFF_INFO_CHARGE,
            HANDOFF_INFO_MULTIPLICITY,
            HANDOFF_INFO_KIND,
        ):
            if key not in info:
                raise ReactiveHandoffFormatError(f"image {index} lacks info[{key!r}]")
        if str(info[HANDOFF_INFO_KIND]) != "reactive":
            raise ReactiveHandoffFormatError(
                f"image {index}: info[{HANDOFF_INFO_KIND!r}] = {info[HANDOFF_INFO_KIND]!r} "
                "disagrees with the reactive handoff schema"
            )
        for key, expected in (
            (HANDOFF_INFO_IMAGE_INDEX, index),
            (HANDOFF_INFO_IMAGE_COUNT, len(frames)),
            (HANDOFF_INFO_CHARGE, charge),
            (HANDOFF_INFO_MULTIPLICITY, multiplicity),
        ):
            if _as_int(info[key], key) != expected:
                raise ReactiveHandoffFormatError(
                    f"image {index}: info[{key!r}] = {info[key]} disagrees with "
                    f"the payload and image order ({expected})"
                )
        try:
            lam = float(info[HANDOFF_INFO_LAMBDA])
        except (TypeError, ValueError):
            raise ReactiveHandoffFormatError(f"image {index} has a non-numeric path_lambda") from None
        if not np.isfinite(lam) or lam < 0.0 or lam > 1.0:
            raise ReactiveHandoffFormatError(f"image {index} path_lambda is outside [0, 1]")
        if lambdas and lam <= lambdas[-1] + REACTIVE_HANDOFF_LAMBDA_TOLERANCE:
            raise ReactiveHandoffFormatError("path_lambda must increase from image to image")
        lambdas.append(lam)
        for key, expected in (
            (HANDOFF_ARRAY_REACTANT_INDEX, np.arange(count, dtype=int)),
            (HANDOFF_ARRAY_PRODUCT_INDEX, np.asarray(mapping, dtype=int)),
            (HANDOFF_ARRAY_PRODUCT_IMAGE_SHIFT, np.asarray(shifts, dtype=int).reshape(count, 3)),
        ):
            stored = frame.arrays.get(key)
            if stored is not None and not np.array_equal(np.asarray(stored), expected):
                raise ReactiveHandoffFormatError(
                    f"image {index}: arrays[{key!r}] disagrees with the payload mapping"
                )
        record = _decode(info.get(HANDOFF_INFO_IMAGE, "%7B%7D"), label="image diagnostics")
        if "image_index" in record and record["image_index"] != index:
            raise ReactiveHandoffFormatError(
                f"image {index}: {HANDOFF_INFO_IMAGE} image_index = "
                f"{record['image_index']!r} disagrees with info[{HANDOFF_INFO_IMAGE_INDEX!r}]"
            )
        if "lambda" in record:
            try:
                recorded = float(record["lambda"])
            except (TypeError, ValueError):
                recorded = float("nan")
            if not abs(recorded - lam) <= REACTIVE_HANDOFF_LAMBDA_MATCH_TOLERANCE:
                raise ReactiveHandoffFormatError(
                    f"image {index}: {HANDOFF_INFO_IMAGE} lambda = {record['lambda']!r} "
                    f"disagrees with info[{HANDOFF_INFO_LAMBDA!r}] = {lam}"
                )
        diagnostics.append(record)
        copies.append(frame.copy())

    metadata = dict(path_metadata)
    metadata["images"] = diagnostics
    metadata["electronic_state"] = dict(state)
    if provenance.get("endpoints") is not None:
        metadata["endpoint_provenance"] = provenance["endpoints"]
    result = ReactivePathResult(
        images=[frame.copy() for frame in copies],
        product_index_by_reactant=mapping,
        product_image_shifts=shifts,
        metadata=metadata,
    )
    return ReactiveHandoff(
        images=copies,
        result=result,
        bond_changes=bond_changes,
        charge=charge,
        multiplicity=multiplicity,
        electronic_state=dict(state),
        provenance=dict(provenance),
        version=version,
        lambdas=tuple(lambdas),
        bond_scale=bond_scale,
    )


def _trajectory_format(path: Path, format: str | None) -> str:
    if format is not None:
        if format not in {"traj", "extxyz"}:
            raise ReactiveHandoffError("format must be 'traj' or 'extxyz'")
        return format
    try:
        return _TRAJECTORY_FORMATS[path.suffix.lower()]
    except KeyError:
        raise ReactiveHandoffError(
            f"cannot infer the trajectory format from {path.suffix!r}; "
            "use .extxyz or .traj, or pass format"
        ) from None


def write_reactive_path_trajectory(
    path_result: ReactivePathResult | Sequence[Atoms],
    path: str | Path,
    *,
    format: str | None = None,
    charge: int | None = None,
    multiplicity: int | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Write contract images to an extxyz or ASE ``.traj`` file.

    A :class:`ReactivePathResult` is exported first, with the same arguments
    as :func:`reactive_path_to_ase_images`. A sequence of images must already
    follow the contract; it is validated and written as it is, which is how
    an external driver stores an optimized band for a restart. ASE ``.traj``
    files keep ``info`` but drop custom per-atom arrays; the payload repeats
    the mapping, so nothing is lost.
    """
    import ase.io

    target = Path(path)
    resolved = _trajectory_format(target, format)
    if isinstance(path_result, ReactivePathResult):
        images = reactive_path_to_ase_images(
            path_result, charge=charge, multiplicity=multiplicity, provenance=provenance
        )
    else:
        if charge is not None or multiplicity is not None or provenance is not None:
            raise ReactiveHandoffError(
                "contract images already declare their state; charge, multiplicity "
                "and provenance apply only to a ReactivePathResult"
            )
        images = list(path_result)
        reactive_path_from_ase_images(images)
    target.parent.mkdir(parents=True, exist_ok=True)
    ase.io.write(target, images, format=resolved)
    return target


def read_reactive_path_trajectory(
    path: str | Path, *, format: str | None = None
) -> ReactiveHandoff:
    """Read all images of a handoff trajectory and validate the contract."""
    import ase.io

    source = Path(path)
    resolved = _trajectory_format(source, format)
    try:
        frames = ase.io.read(source, index=":", format=resolved)
    except FileNotFoundError:
        raise
    except Exception as error:  # ASE raises format-specific parser errors
        raise ReactiveHandoffFormatError(f"cannot read {source.name}: {error}") from None
    return reactive_path_from_ase_images(frames)


def check_reactive_bond_invariant(
    images: Sequence[Atoms],
    bond_changes: Sequence[BondChange] | None = None,
    *,
    bond_scale: float | None = None,
) -> dict[str, Any]:
    """Check that only the declared atom pairs change their bonded state.

    Bonds are perceived per image with the covalent-radius rule used by the
    reactive interpolator. The first image is the reference. An image passes
    when every pair that gained or lost a bond relative to the reference is a
    declared pair. When the sequence starts at ``path_lambda == 0`` and ends at
    ``path_lambda == 1``, the declared pairs must also be in their declared
    reactant and product states at those two images.

    ``bond_changes`` and ``bond_scale`` default to the values recorded in the
    handoff payload. The report is a plain dictionary with ``satisfied``, one
    record per image and a list of readable ``violations``. The check is
    geometric: it does not assess energies or electronic structure.
    """
    frames = list(images)
    if not frames or any(not isinstance(frame, Atoms) for frame in frames):
        raise ReactiveHandoffError("expected a sequence of ASE Atoms images")
    if bond_changes is None or bond_scale is None:
        handoff = reactive_path_from_ase_images(frames)
        if bond_changes is None:
            bond_changes = handoff.bond_changes
        if bond_scale is None:
            bond_scale = handoff.bond_scale
    scale = float(bond_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ReactiveHandoffError("bond_scale must be positive and finite")
    declared: dict[tuple[int, int], BondChange] = {}
    for change in bond_changes:
        if not isinstance(change, BondChange):
            raise ReactiveHandoffError("bond_changes must contain BondChange objects")
        declared[tuple(sorted((int(change.atom_i), int(change.atom_j))))] = change

    symbols = frames[0].get_chemical_symbols()
    bonded_by_image = []
    for frame in frames:
        if frame.get_chemical_symbols() != symbols:
            raise ReactiveHandoffError("images must share one atom order")
        bonded_by_image.append(
            _reactant_bonded_pairs(
                symbols, frame.positions, np.asarray(frame.cell, dtype=float), frame.pbc, scale
            )
        )
    reference = bonded_by_image[0]
    violations: list[str] = []
    records: list[dict[str, Any]] = []
    for index, bonded in enumerate(bonded_by_image):
        formed = sorted((bonded - reference) - set(declared))
        broken = sorted((reference - bonded) - set(declared))
        for label, pairs in (("formed", formed), ("broken", broken)):
            if pairs:
                violations.append(
                    f"image {index}: undeclared bonds {label}: {[list(pair) for pair in pairs]}"
                )
        records.append(
            {
                "image_index": index,
                "undeclared_formed": [list(pair) for pair in formed],
                "undeclared_broken": [list(pair) for pair in broken],
                "declared_bonded": {
                    f"{pair[0]}-{pair[1]}": pair in bonded for pair in sorted(declared)
                },
            }
        )

    first = frames[0].info.get(HANDOFF_INFO_LAMBDA)
    last = frames[-1].info.get(HANDOFF_INFO_LAMBDA)
    endpoints_checked = bool(
        len(frames) > 1 and first is not None and last is not None
        and float(first) == 0.0 and float(last) == 1.0
    )
    endpoint_violations: list[str] = []
    if endpoints_checked:
        for pair, change in sorted(declared.items()):
            if (pair in bonded_by_image[0]) != bool(change.reactant_bonded):
                endpoint_violations.append(
                    f"image 0: declared pair {list(pair)} is not in its reactant state"
                )
            if (pair in bonded_by_image[-1]) != bool(change.product_bonded):
                endpoint_violations.append(
                    f"image {len(frames) - 1}: declared pair {list(pair)} is not in its product state"
                )
    return {
        "satisfied": not (violations or endpoint_violations),
        "bond_scale": scale,
        "declared_pairs": [list(pair) for pair in sorted(declared)],
        "endpoint_states_checked": endpoints_checked,
        "images": records,
        "violations": violations + endpoint_violations,
        "endpoint_violations": endpoint_violations,
    }


def check_reactive_neb_band(handoff: ReactiveHandoff) -> dict[str, Any]:
    """Require endpoints and an interior image, then report bond violations.

    Raises :class:`ReactiveHandoffFormatError` for fewer than three images or
    missing lambda 0 and 1 endpoints. Consumers must reject any
    ``endpoint_violations`` in the returned invariant report. Generic handoffs
    may carry paths without both endpoints.
    """
    if len(handoff.images) < REACTIVE_NEB_MIN_IMAGES:
        raise ReactiveHandoffFormatError("a NEB band needs at least three images")
    if handoff.lambdas[0] != 0.0 or handoff.lambdas[-1] != 1.0:
        raise ReactiveHandoffFormatError(
            f"the band runs from path_lambda {handoff.lambdas[0]} to {handoff.lambdas[-1]}; "
            "NEB requires the declared endpoints at 0 and 1"
        )
    return check_reactive_bond_invariant(
        handoff.images, handoff.bond_changes, bond_scale=handoff.bond_scale
    )


__all__ = [
    "ReactiveHandoff",
    "ReactiveHandoffError",
    "ReactiveHandoffFormatError",
    "ReactiveHandoffVersionError",
    "check_reactive_bond_invariant",
    "check_reactive_neb_band",
    "reactive_path_from_ase_images",
    "reactive_path_to_ase_images",
    "read_reactive_path_trajectory",
    "write_reactive_path_trajectory",
]
