"""Synthetic oracles for reflection import and paired model scoring."""

import cmath
import hashlib
import math
from dataclasses import replace

import pytest

from benchmarks.model_building.reflections import (
    CandidatePrediction,
    ReflectionDataset,
    ReflectionObservation,
    compare_predictions,
    parse_hklf4,
    read_hklf4,
)


def _record(hkl, intensity, sigma, batch=None):
    fields = "".join(f"{index:4d}" for index in hkl)
    fields += f"{intensity:8.2f}{sigma:8.2f}"
    if batch is not None:
        fields += f"{batch:4d}"
    return fields.encode("ascii")


def _prediction(dataset, name, intensities):
    return CandidatePrediction(
        name, dataset.dataset_id, intensities, "synthetic test oracle"
    )


@pytest.mark.parametrize("terminator", [b"   0   0   0", b"", None])
def test_fixed_width_hklf4_preserves_measurements_and_source(tmp_path, terminator):
    path = tmp_path / "experiment.hkl"
    rows = [
        _record((-100, -200, -300), 5.0, 4.0),
        _record((-100, -200, -300), -1.0, 2.0, 0),
        _record((1, 2, 3), 8.0, 1.0, 1),
    ]
    tail = [b"_audit_example 'ignored comment'"] if terminator is not None else []
    if terminator is not None:
        rows.append(terminator)
    original = b"\r\n".join([*rows, *tail]) + b"\r\n"
    path.write_bytes(original)
    parsed = read_hklf4(path, source_id="experiment")

    assert path.read_bytes() == original
    assert parsed.source_id == "experiment"
    assert parsed.source_sha256 == hashlib.sha256(original).hexdigest()
    assert parsed.dialect == "shelx-hklf4"
    assert parsed.trailing_line_count == len(tail)
    assert parsed.unique_hkls == ((-100, -200, -300), (1, 2, 3))
    assert parsed.observations == (
        ReflectionObservation((-100, -200, -300), 5.0, 4.0, source_line=1),
        ReflectionObservation((-100, -200, -300), -1.0, 2.0, source_line=2, batch=0),
        ReflectionObservation((1, 2, 3), 8.0, 1.0, source_line=3, batch=1),
    )


def test_hklf4_reads_fortran_implied_decimal_and_exponent():
    record = b"   1  -1   2    -123  2.5D+1"
    parsed = parse_hklf4(record, source_id="implied")
    assert parsed.observations == (ReflectionObservation((1, -1, 2), -1.23, 25.0, 1),)


@pytest.mark.parametrize(
    ("record", "match"),
    [
        (b"1 2 3 4.0 0.5", "fixed-width integer"),
        (b"   1   0   0   *****    1.00", "F8.2"),
        (_record((1, 0, 0), 1.0, 1.0) + b"        1.234", "optional I4 batch"),
        (_record((1, 0, 0), 1.0, 1.0, -2), "negative component codes"),
    ],
)
def test_hklf4_refuses_unsupported_records_with_line_number(record, match):
    valid = _record((2, 0, 0), 1.0, 1.0)
    with pytest.raises(ValueError, match=f"line 2: .*{match}"):
        parse_hklf4(valid + b"\n" + record, source_id="malformed")


def test_repeat_measurements_and_negative_f_squared_keep_their_source_sigmas():
    first, second = (1, 0, 0), (-1, 0, 0)
    rows = (
        ReflectionObservation(first, 2.0, 1.0),
        ReflectionObservation(second, -2.0, 2.0),
        ReflectionObservation(first, 6.0, 2.0),
    )
    observations = ReflectionDataset(rows, source_id="fixed observations")
    candidates = [
        _prediction(observations, "candidate", {first: 2.0, second: 0.0}),
        _prediction(observations, "baseline", {first: 0.0, second: 0.0}),
    ]
    report = compare_predictions(observations, candidates, baseline="baseline")

    assert report.status == "lower_residual"
    assert report.best_names == ("candidate",)
    assert report.observation_count == 3
    assert report.unique_hkl_count == 2
    assert report.negative_intensity_count == 1
    best, baseline = report.scores
    assert best.rms_z == pytest.approx(math.sqrt(5 / 3))
    assert best.mean_z == pytest.approx(1 / 3)
    assert best.sigma_weighted_residual_ratio == pytest.approx(math.sqrt(5 / 14))
    assert best.delta_rms_z == pytest.approx(math.sqrt(5 / 3) - math.sqrt(14 / 3))
    assert baseline.delta_rms_z == 0.0
    assert baseline.sigma_weighted_residual_ratio == 1.0

    permuted = ReflectionDataset(
        tuple(reversed(rows)), source_id=observations.source_id
    )
    assert permuted.dataset_id == observations.dataset_id
    assert (
        compare_predictions(permuted, reversed(candidates), baseline="baseline")
        == report
    )
    assert (
        ReflectionDataset(rows[:2], source_id="subset").dataset_id
        != observations.dataset_id
    )


def test_recovers_synthetic_partial_occupancy_from_shared_bragg_predictions():
    def calculate(hkl, occupied_fraction):
        h, _, _ = hkl
        shared_atom = 6.0
        first_site = occupied_fraction * cmath.exp(2j * math.pi * h * 0.19)
        second_site = (1 - occupied_fraction) * cmath.exp(2j * math.pi * h * 0.36)
        return abs(shared_atom + 8 * (first_site + second_site)) ** 2

    hkls = tuple((h, 0, 0) for h in range(1, 9))
    dataset = ReflectionDataset(
        tuple(ReflectionObservation(hkl, calculate(hkl, 0.7), 5.0) for hkl in hkls),
        source_id="synthetic split site",
    )
    candidates = [
        _prediction(dataset, name, {hkl: calculate(hkl, fraction) for hkl in hkls})
        for name, fraction in (
            ("baseline", 1.0),
            ("equal split", 0.5),
            ("asymmetric split", 0.7),
        )
    ]
    comparison = compare_predictions(dataset, candidates, baseline="baseline")
    assert comparison.best_names == ("asymmetric split",)
    assert comparison.scores[0].rms_z == 0.0
    assert [score.name for score in comparison.scores] == [
        "asymmetric split",
        "equal split",
        "baseline",
    ]


def test_baseline_ties_and_relative_metrics_at_zero_signal():
    hkl = (1, 0, 0)
    dataset = ReflectionDataset((ReflectionObservation(hkl, 0.0, 1.0),), "zero signal")
    candidates = [
        _prediction(dataset, name, {hkl: value})
        for name, value in (
            ("z_baseline", 0.0),
            ("a_equal", 0.0),
            ("b_close", 0.05),
            ("far", 0.1),
        )
    ]
    comparison = compare_predictions(
        dataset, candidates, baseline="z_baseline", tie_tolerance=0.06
    )
    assert comparison.status == "ambiguous"
    assert comparison.best_names == ("a_equal", "z_baseline", "b_close")
    assert [score.rank for score in comparison.scores] == [1, 1, 1, 2]
    assert all(
        score.sigma_weighted_residual_ratio is None for score in comparison.scores
    )
    retained = compare_predictions(
        dataset, (candidates[0], candidates[-1]), baseline="z_baseline"
    )
    assert retained.status == "baseline_retained"


def test_rejects_unfair_model_comparisons():
    row = ReflectionObservation((1, 0, 0), 2.0, 1.0, source_line=4)
    dataset = ReflectionDataset((row,), "observations")
    candidate = _prediction(dataset, "baseline", {row.hkl: 2.0})
    wrong_set = replace(candidate, dataset_id="different")
    wrong_indices = _prediction(dataset, "wrong", {(0, 1, 0): 2.0})
    with pytest.raises(ValueError, match="different observation set"):
        compare_predictions(dataset, (wrong_set,), baseline="baseline")
    with pytest.raises(ValueError, match="1 missing and 1 extra HKLs"):
        compare_predictions(dataset, (candidate, wrong_indices), baseline="baseline")
    with pytest.raises(ValueError, match="duplicate model name"):
        compare_predictions(dataset, (candidate, candidate), baseline="baseline")
    with pytest.raises(ValueError, match="baseline.*must be one"):
        compare_predictions(dataset, (candidate,), baseline="missing")
    with pytest.raises(ValueError, match="tie_tolerance"):
        compare_predictions(
            dataset, (candidate,), baseline="baseline", tie_tolerance=-1.0
        )

    invalid_sigma = ReflectionDataset((replace(row, sigma=0.0),), dataset.source_id)
    with pytest.raises(ValueError, match="nonpositive sigma.*line 4"):
        compare_predictions(invalid_sigma, (), baseline="baseline")
    different_batch = ReflectionDataset((replace(row, batch=2),), dataset.source_id)
    with pytest.raises(ValueError, match="batch-dependent"):
        compare_predictions(different_batch, (), baseline="baseline")


def test_prediction_snapshot_is_detached_and_immutable():
    hkl = (1, 0, 0)
    original = {hkl: 3.0}
    candidate = CandidatePrediction(
        "baseline", "fixed observations", original, "calculation"
    )
    original[hkl] = 8.0
    assert candidate.intensities[hkl] == 3.0
    with pytest.raises(TypeError):
        candidate.intensities[hkl] = 9.0
    with pytest.raises(ValueError, match="predicted intensity must be nonnegative"):
        CandidatePrediction("baseline", "fixed observations", {hkl: -1.0}, "invalid")
