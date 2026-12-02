"""Read ordinary HKLF 4 observations and compare predictions on a fixed dataset.

The scoring functions accept calculated intensities already in the experiment's
indexing and intensity scale. They use the supplied sigmas and preserve repeated
measurements and negative measured intensities. Scores describe residuals on
these data and make no assumption about the joint measurement errors.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType

__all__ = [
    "CandidatePrediction",
    "ReflectionComparison",
    "ReflectionDataset",
    "ReflectionObservation",
    "ReflectionScore",
    "compare_predictions",
    "parse_hklf4",
    "read_hklf4",
]

HKL = tuple[int, int, int]

_HKL_INDEX_WIDTH = 4
_INTENSITY_FIELD_WIDTH = 8
_IMPLIED_DECIMAL_SCALE = 100
_INDEX_END = 3 * _HKL_INDEX_WIDTH
_INTENSITY_END = _INDEX_END + _INTENSITY_FIELD_WIDTH
_SIGMA_END = _INTENSITY_END + _INTENSITY_FIELD_WIDTH
_BATCH_END = _SIGMA_END + _HKL_INDEX_WIDTH
_INTEGER = re.compile(rb"[+-]?[0-9]+")
_REAL = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[EeDd][+-]?[0-9]+)?")


def _hkl(value: HKL) -> HKL:
    if (
        not isinstance(value, tuple)
        or len(value) != 3
        or any(
            not isinstance(index, Integral) or isinstance(index, bool)
            for index in value
        )
    ):
        raise ValueError(f"expected a tuple of three integer indices, got {value!r}")
    if value == (0, 0, 0):
        raise ValueError("the origin is not an observed reflection")
    h, k, ell = value
    return int(h), int(k), int(ell)


def _finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _require_label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class ReflectionObservation:
    """One measurement of F² and its supplied standard uncertainty."""

    hkl: HKL
    intensity: float
    sigma: float
    source_line: int | None = None
    batch: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "hkl", _hkl(self.hkl))
        object.__setattr__(self, "intensity", _finite(self.intensity, "intensity"))
        object.__setattr__(self, "sigma", _finite(self.sigma, "sigma"))
        if self.source_line is not None and (
            type(self.source_line) is not int or self.source_line < 1
        ):
            raise ValueError("source_line must be a positive integer")
        if self.batch is not None and (type(self.batch) is not int or self.batch < 0):
            raise ValueError("batch must be a nonnegative integer")


@dataclass(frozen=True)
class ReflectionDataset:
    """One immutable observation set with row and source provenance.

    The dataset ID identifies the multiset of numerical observations. Full
    source bytes have a separate SHA-256 set by the HKLF 4 reader.
    """

    observations: tuple[ReflectionObservation, ...]
    source_id: str
    source_sha256: str | None = None
    dialect: str = "provided-f-squared"
    trailing_line_count: int = 0
    dataset_id: str = field(init=False)

    def __post_init__(self) -> None:
        _require_label(self.source_id, "observation source ID")
        observations = tuple(self.observations)
        if not observations:
            raise ValueError("the reflection dataset is empty")
        if any(not isinstance(row, ReflectionObservation) for row in observations):
            raise TypeError("observations must contain ReflectionObservation records")
        # The digest covers duplicate observations and their batch codes.
        keys = sorted(
            f"{row.hkl},{row.intensity.hex()},{row.sigma.hex()},{row.batch}\n"
            for row in observations
        )
        digest = hashlib.sha256(b"molcrys-kit-reflections-f-squared-v1\n")
        for key in keys:
            digest.update(key.encode("ascii"))
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "dataset_id", digest.hexdigest())

    @property
    def unique_hkls(self) -> tuple[HKL, ...]:
        """Return the exact indices for which a candidate must supply values."""
        return tuple(sorted({row.hkl for row in self.observations}))


def _fixed_integer(field: bytes) -> int:
    token = field.strip()
    if not _INTEGER.fullmatch(token):
        raise ValueError("invalid fixed-width integer")
    return int(token)


def _fixed_real(field: bytes) -> float:
    token = field.strip()
    if not _REAL.fullmatch(token):
        raise ValueError("invalid fixed-width F8.2 value")
    value = float(token.replace(b"D", b"E").replace(b"d", b"e"))
    return value if b"." in token else value / _IMPLIED_DECIMAL_SCALE


def parse_hklf4(data: bytes, *, source_id: str) -> ReflectionDataset:
    """Parse the declared SHELX HKLF 4 dialect, including optional batch codes.

    Read fixed-width 3I4, 2F8.2, I4 fields until EOF, a blank line, or 0,0,0.
    Trailing audit text contributes to the original source hash. An HKL file
    has no independent dialect marker, so confirm the project declares HKLF 4
    before calling. The reader does not apply project cards or merge data.
    """
    lines = data.splitlines()
    observations = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            break
        try:
            hkl = (
                _fixed_integer(line[:_HKL_INDEX_WIDTH]),
                _fixed_integer(line[_HKL_INDEX_WIDTH : 2 * _HKL_INDEX_WIDTH]),
                _fixed_integer(line[2 * _HKL_INDEX_WIDTH : _INDEX_END]),
            )
            if hkl == (0, 0, 0):
                break
            if len(line) < _SIGMA_END or line[_BATCH_END:].strip():
                raise ValueError("expected 3I4, 2F8.2 and an optional I4 batch field")
            batch_field = line[_SIGMA_END:_BATCH_END].strip()
            batch = _fixed_integer(batch_field) if batch_field else None
            if batch is not None and batch < 0:
                raise ValueError("negative component codes are unsupported in HKLF 4")
            observation = ReflectionObservation(
                hkl=hkl,
                intensity=_fixed_real(line[_INDEX_END:_INTENSITY_END]),
                sigma=_fixed_real(line[_INTENSITY_END:_SIGMA_END]),
                source_line=line_number,
                batch=batch,
            )
        except ValueError as error:
            raise ValueError(f"HKLF 4 line {line_number}: {error}") from error
        observations.append(observation)
    else:
        line_number = len(lines)
    return ReflectionDataset(
        tuple(observations),
        source_id=source_id,
        source_sha256=hashlib.sha256(data).hexdigest(),
        dialect="shelx-hklf4",
        trailing_line_count=len(lines) - line_number,
    )


def read_hklf4(path: str | Path, *, source_id: str | None = None) -> ReflectionDataset:
    """Read a local HKLF 4 file without modifying it."""
    path = Path(path)
    return parse_hklf4(
        path.read_bytes(), source_id=path.name if source_id is None else source_id
    )


@dataclass(frozen=True)
class CandidatePrediction:
    """Calculated F² for every distinct index on a declared observation set.

    The source identifies the model and calculation that produced the values.
    The caller supplies intensities in the observed scale and indexing.
    """

    name: str
    dataset_id: str
    intensities: Mapping[HKL, float]
    source: str

    def __post_init__(self) -> None:
        _require_label(self.name, "model name")
        _require_label(self.dataset_id, "prediction dataset ID")
        _require_label(self.source, "prediction source")
        normalized = {}
        for key, intensity in self.intensities.items():
            intensity = _finite(intensity, "predicted intensity")
            if intensity < 0:
                raise ValueError("predicted intensity must be nonnegative")
            normalized[_hkl(key)] = intensity
        object.__setattr__(self, "intensities", MappingProxyType(normalized))


@dataclass(frozen=True)
class ReflectionScore:
    """Residual metrics and rank for one candidate on the shared observations."""

    name: str
    source: str
    rank: int
    rms_z: float
    mean_z: float
    sigma_weighted_residual_ratio: float | None
    delta_rms_z: float


@dataclass(frozen=True)
class ReflectionComparison:
    """Auditable ranking with a baseline and every tied best candidate."""

    dataset_id: str
    source_id: str
    source_sha256: str | None
    dialect: str
    observation_count: int
    unique_hkl_count: int
    negative_intensity_count: int
    baseline: str
    tie_tolerance: float
    scores: tuple[ReflectionScore, ...]

    @property
    def best_names(self) -> tuple[str, ...]:
        return tuple(score.name for score in self.scores if score.rank == 1)

    @property
    def status(self) -> str:
        if len(self.best_names) > 1:
            return "ambiguous"
        if self.best_names == (self.baseline,):
            return "baseline_retained"
        return "lower_residual"


def _rms(values: Iterable[float], count: int) -> float:
    root_count = math.sqrt(count)
    result = math.hypot(*(value / root_count for value in values))
    if not math.isfinite(result):
        raise ValueError("standardized reflection values exceed the numerical range")
    return result


def compare_predictions(
    dataset: ReflectionDataset,
    candidates: Iterable[CandidatePrediction],
    *,
    baseline: str,
    tie_tolerance: float = 0.0,
) -> ReflectionComparison:
    """Rank fixed predictions by RMS of (observed minus calculated F²) / sigma.

    Every model must cover the exact HKLs of the supplied dataset. Repeated
    observations of an index share its prediction and retain distinct sigmas.
    Ranks within an absolute tolerance of each group's best score are tied.
    """
    tolerance = _finite(tie_tolerance, "tie_tolerance")
    if tolerance < 0:
        raise ValueError("tie_tolerance must be nonnegative")
    observations = dataset.observations
    for row in observations:
        if row.sigma <= 0:
            raise ValueError(
                f"nonpositive sigma at reflection {row.hkl}, line {row.source_line}"
            )
        if row.batch not in (None, 0, 1):
            raise ValueError(
                f"batch-dependent comparison is unsupported (batch {row.batch})"
            )
    count = len(observations)
    hkls = set(dataset.unique_hkls)
    observed_rms = _rms((row.intensity / row.sigma for row in observations), count)

    fits = {}
    for candidate in candidates:
        if candidate.name in fits:
            raise ValueError(f"duplicate model name {candidate.name!r}")
        if candidate.dataset_id != dataset.dataset_id:
            raise ValueError(
                f"{candidate.name!r} refers to a different observation set"
            )
        predicted_hkls = candidate.intensities.keys()
        if predicted_hkls != hkls:
            missing = len(hkls - predicted_hkls)
            extra = len(predicted_hkls - hkls)
            raise ValueError(
                f"{candidate.name!r} has {missing} missing and {extra} extra HKLs"
            )
        residuals = [
            (row.intensity - candidate.intensities[row.hkl]) / row.sigma
            for row in observations
        ]
        rms_z = _rms(residuals, count)
        mean_z = math.fsum(value / count for value in residuals)
        ratio = (
            _finite(rms_z / observed_rms, "residual ratio") if observed_rms else None
        )
        fits[candidate.name] = (rms_z, mean_z, ratio, candidate.source)
    if baseline not in fits:
        raise ValueError(f"baseline {baseline!r} must be one of the candidates")

    baseline_rms = fits[baseline][0]
    scores = []
    rank = 0
    group_best = -math.inf
    for name, (rms_z, mean_z, ratio, source) in sorted(
        fits.items(), key=lambda item: (item[1][0], item[0])
    ):
        if rms_z - group_best > tolerance:
            rank += 1
            group_best = rms_z
        scores.append(
            ReflectionScore(
                name, source, rank, rms_z, mean_z, ratio, rms_z - baseline_rms
            )
        )

    return ReflectionComparison(
        dataset_id=dataset.dataset_id,
        source_id=dataset.source_id,
        source_sha256=dataset.source_sha256,
        dialect=dataset.dialect,
        observation_count=count,
        unique_hkl_count=len(hkls),
        negative_intensity_count=sum(row.intensity < 0.0 for row in observations),
        baseline=baseline,
        tie_tolerance=tolerance,
        scores=tuple(scores),
    )
