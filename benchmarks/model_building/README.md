# Comparing crystallographic model predictions

The benchmark compares calculated and measured squared structure factors on a
fixed set of reflections. The baseline can be the starting structure. Supply
predictions for each candidate from a calculation that used the same indexing,
scattering conventions, corrections, and observation scale. Record the model
and calculation provenance in `CandidatePrediction.source`.

## Read observed intensities

`read_hklf4(path, source_id=...)` reads a local SHELX reflection file when the
associated project declares ordinary `HKLF 4`. It accepts the fixed-width
`3I4, 2F8.2, I4` record with an optional batch code. Every measurement retains
its source line and signed measured intensity, including negative values.
Repeated indices and Friedel opposites stay in separate rows. EOF, a blank
record, or the origin ends the reflection list. The source SHA-256 includes
any audit text after the terminator. The dataset ID identifies the numerical
observations, including repeat measurements, independently of row order.
[SHELXL manual](https://shelx.uni-goettingen.de/shelxl_html.php#HKLF)

The reader leaves the indices, intensities, and sigmas in the source frame.
`HKLF` transformations, scales, and project instructions such as `OMIT`,
`MERG`, `TWIN`, and `BASF` require an explicit comparison protocol. Confirm
these semantics against the associated refinement state. This reader handles
the ordinary fields. It rejects extra reflection columns and negative
component codes. The comparison rejects batch codes other than absent, zero,
or one, as well as zero or negative sigmas.

## Score the same reflections

```python
from benchmarks.model_building.reflections import (
    CandidatePrediction,
    ReflectionDataset,
    ReflectionObservation,
    compare_predictions,
)

first = (1, 0, 0)
second = (0, 1, 0)
dataset = ReflectionDataset(
    (
        ReflectionObservation(first, 4.0, 1.0),
        ReflectionObservation(first, 6.0, 2.0),
        ReflectionObservation(second, -1.0, 1.0),
    ),
    source_id="synthetic example",
)
baseline = CandidatePrediction(
    "starting", dataset.dataset_id, {first: 2.0, second: 0.5}, "synthetic baseline"
)
alternative = CandidatePrediction(
    "candidate", dataset.dataset_id, {first: 4.0, second: 0.5}, "synthetic candidate"
)
report = compare_predictions(dataset, (baseline, alternative), baseline="starting")
print(report.status, report.best_names)
for score in report.scores:
    print(score.name, score.rms_z, score.delta_rms_z)
```

Every prediction must bind to the same dataset ID and supply exactly one F²
value per distinct source index. For repeated measurements of an index the
score reuses that prediction and retains each source sigma. The standardized
residual is `z = (F²_obs - F²_calc) / sigma`. Candidate rank uses the RMS of
`z`. The report includes mean `z`, the residual RMS divided by the RMS of
`F²_obs / sigma` when its denominator is positive, and the RMS change from
the baseline. The same sigma-derived weights apply to every candidate. The
absolute `tie_tolerance` is measured in RMS standardized residual units.
Models within that tolerance of the best score share first rank.

These are descriptive residual measures on the chosen observations.
Correlations, effective degrees of freedom, and parameter fitting can affect
model selection. The report leaves significance and generalization claims to
an experimental design that supports them. Use a predeclared common mask and
evaluation partition for a predictive benchmark, keep symmetry-equivalent
reflections and repeated measurements together, and keep the evaluation
observations out of map generation, model selection, and scale fitting.
[Research protocol #262](https://github.com/SchrodingersCattt/MolCrysKit/issues/262)

## Validate on local datasets

Choose a partially solved ordered reference and a disordered refinement
state with explicit alternatives. Record the stage of each structure, the
reflection format, the number of rows and unique indices, and the source
checksums. For each case keep the same observations for the starting model
and every candidate. Use paired model predictions only when their provenance
establishes a common reflection selection and scale. An FCF export may have
merged or rescaled intensities, applied omissions, or recorded amplitudes.
Inspect its measured fields and provenance before treating it as evidence
about an HKL dataset.

The included tests use hand-authored reflection records and a synthetic
partial-occupancy Bragg model with known generating occupancies. They cover
matching and incompatible datasets, baseline retention, ties, repeated
observations, and negative measured intensities. Real refinements and
reflection files can be evaluated locally with the same API.
