"""Exercise the public read-only review path with synthetic observations."""

import pytest

from benchmarks.model_building.reflections import (
    CandidatePrediction,
    compare_predictions,
    read_hklf4,
)
from molcrys_kit.model_building import SiteAlternatives, infer_site_hypotheses
from molcrys_kit.refinement.shelx import read_shelx


def test_review_one_refinement_project_keeps_source_observations(tmp_path):
    project = tmp_path / "split.res"
    source = b"""TITL synthetic split site
CELL 0.71073 10 10 10 90 90 90
LATT -1
SFAC C
UNIT 1
FVAR 1.0 0.75
PART 1
C1 1 0.12 0.20 0.25 21 0.03
PART 2
C1A 1 0.62 0.20 0.25 -21 0.035
PART 0
HKLF 4
END
"""
    project.write_bytes(source)
    reflections = project.with_suffix(".hkl")
    intensity = 0.25  # |0.75*exp(2πi*0.12) + 0.25*exp(2πi*0.62)|²
    hkl_source = (
        f"{1:4d}{0:4d}{0:4d}{intensity:8.2f}{0.25:8.2f}\n"
        f"{0:4d}{0:4d}{0:4d}{0:8.2f}{0:8.2f}\n"
    ).encode("ascii")
    reflections.write_bytes(hkl_source)

    document = read_shelx(project)
    assert document.hklf == 4
    assert document.asu is not None
    first, second = (site.site_id for site in document.asu.sites)
    fit = infer_site_hypotheses(
        document.asu,
        (first, second),
        families=(SiteAlternatives(((first,), (second,))),),
    )
    assert fit.status == "unique"
    weights = {
        row.configuration.site_ids: row.witness_weight for row in fit.configurations
    }
    assert weights == pytest.approx({(first,): 0.75, (second,): 0.25})

    measured = read_hklf4(reflections)
    hkl = (1, 0, 0)
    baseline = CandidatePrediction(
        "ordered", measured.dataset_id, {hkl: 1.0}, "unit scatterer"
    )
    calculated = (weights[(first,)] - weights[(second,)]) ** 2
    candidate = CandidatePrediction(
        "split",
        measured.dataset_id,
        {hkl: calculated},
        "synthetic opposite-phase sites",
    )
    score = compare_predictions(measured, (baseline, candidate), baseline="ordered")
    assert score.best_names == ("split",)
    assert score.scores[0].rms_z == 0
    assert document.to_bytes() == project.read_bytes() == source
    assert reflections.read_bytes() == hkl_source
