# Reviewing incomplete crystallographic models

The model-building API separates source observations, candidate coordinates,
and statistical fits. It supports the read-only milestone of
[#261](https://github.com/SchrodingersCattt/MolCrysKit/issues/261).

## Inspect source sites and images

Use `read_cif_observations(path)` for a structural CIF and `read_shelx(path)`
for SHELX `.ins` or `.res`. Both expose an `AsymmetricUnit` with a source SHA-256,
fractional site coordinates, available occupancy and displacement observations,
and a `CrystalSymmetry` in source operation order. CIF input with several data
blocks requires the `block` argument. Declared space-group labels are checked
against the explicit operation loop; a different closed group is rejected, and
an unlabelled origin shift of the declared group is accepted without replacing
the written operations. The CIF reader retains missing tokens and
standard uncertainties and keeps co-located source rows separate. It retains the
reported U or B convention. Six CIF tensor components use the order 11, 22, 33,
12, 13, 23. A coordinate proposal links back to the original observations.

```python
from molcrys_kit.model_building import (
    CoordinateEdit,
    propose_coordinate_edits,
    read_cif_observations,
)

asu = read_cif_observations("structure.cif")
site = asu.sites[0]  # select a located source site for this example
orbit = asu.orbit(site.site_id)
image = orbit.images[0]
position = asu.fractional(image)
print(site.site_id, position, orbit.multiplicity, orbit.stabilizer_order)
proposal = propose_coordinate_edits(asu, [CoordinateEdit(image, position)])
print(proposal.fractional(image), proposal.asu.source)
```

In an image reference, the operation ordinal selects an entry in the source
operation list. The mapping is `R x + t + n` for the declared operation and
integer shift. Each reference is bound to the immutable snapshot identity of
the asymmetric unit that minted it, including the source identity, cell,
operation order, setting or basis, and site identity. A reference from another
snapshot is rejected before mapping or proposing a coordinate edit.
`source_fractional` inverts that mapping without wrapping. A finite fractional
tolerance of `1e-7` is used to identify coincident symmetry images. Fully
occupied special positions have normalized chemical occupancy 1. The observed
cell population is the site multiplicity times a usable effective model
occupancy. Reported occupancy evidence stays separate from
`SiteObservation.effective_model_occupancy`, which records provenance
`default`, `explicit`, `linked`, or `unevaluated`. Review missing or
out-of-range reported values through `SiteObservation.occupancy_issue`.
[IUCr occupancy definition](https://www.iucr.org/__data/iucr/cifdic_html/3/CORE_DIC/Iatom_site.occupancy.html)

Coordinate edits use the unwrapped fractional coordinates of each supplied
image. They must agree in the source frame and preserve the original site
stabilizer and orbit. With `symmetry_policy="project"` and an explicit
`max_projection_A`, the proposal can project a target to the original affine
stabilizer subspace using Cartesian distance. The report retains the projection
distance. The original snapshot stays accessible through `proposal.asu`.
Coordinates are evaluated in that snapshot's immutable cell. This API covers
fixed-cell proposals. Subgroup changes, split-orbit construction, cell changes,
and application to refinement instructions belong to later milestones.

## Inspect a local SHELX project

```python
from pathlib import Path

from benchmarks.model_building.reflections import read_hklf4
from molcrys_kit.refinement.shelx import read_shelx

project = Path("ordered.ins")
document = read_shelx(project)
assert document.to_bytes() == project.read_bytes()
for diagnostic in document.diagnostics:
    print(diagnostic.line, diagnostic.code, diagnostic.message)

if document.asu is not None:
    for site in document.asu.sites:
        print(site.site_id, site.label, site.occupancy.value, site.occupancy.raw)

# Also review project-level merging, exclusion and twinning instructions.
if document.hklf == 4 and all(item.code != "hklf_options" for item in document.diagnostics):
    observations = read_hklf4(project.with_suffix(".hkl"))
    print(len(observations.observations), len(observations.unique_hkls))
```

The SHELX document retains records and byte spans for source review. Residue
and PART scopes distinguish site IDs. Q peaks remain separate from atom sites.
The adapter reports the effective SOF token and its free-variable dependence
where available, then converts its population to chemical occupancy by
multiplying by the site stabilizer order. A population of 0.5 on a twofold
special position therefore corresponds to chemical occupancy 1. If SOF is
omitted and the site geometry is evaluable, the documented SHELXL default is
applied: 1 for a general position and the appropriate value less than 1 for a
special position. That default is recorded as effective model occupancy with
provenance `default`. It does not invent a raw observation such as `11.0`.
AFIX placeholders that are not yet evaluable, and CIF occupancy `?`, stay
unevaluated and do not inherit SHELX defaults. Reported and effective
occupancies remain distinguishable. Model-changing external includes
or unsupported operations can make the ASU unavailable. Inspect the source
diagnostics before using a project as inference input.
[SHELXL instruction reference](https://shelx.uni-goettingen.de/shelxl_html.php)

## Fit allowed site choices

`infer_site_hypotheses` is a conditional occupancy feasibility solver over
explicitly selected source IDs and caller-supplied alternative families. It
does not discover disorder candidates or generate missing alternatives
automatically; that work is left to a later milestone. An ordered control
with fully occupied, labelled sites can be reviewed as follows.

```python
from molcrys_kit.model_building import infer_site_hypotheses

assert document.asu is not None and document.asu.sites
report = infer_site_hypotheses(document.asu, (site.site_id for site in document.asu.sites))
print(report.status)
```

For a disordered project, identify related sets of sites from the source or
chemical evidence. Directory and backend conventions vary, so verify the
alternative families for the project under review. This example assumes two
reviewed pairs and uses placeholder IDs from one residue.

```python
from molcrys_kit.model_building import SiteAlternatives, infer_site_hypotheses
from molcrys_kit.refinement.shelx import read_shelx

disordered = read_shelx("disordered.res").asu
assert disordered is not None
families = (
    SiteAlternatives((("0:1:C1",), ("0:2:C1A",))),
    SiteAlternatives((("0:1:C2",), ("0:2:C2A",))),
)
ids = sorted({site_id for family in families for row in family.alternatives for site_id in row})
report = infer_site_hypotheses(disordered, ids, families=families)
print(report.status)
for row in report.configurations:
    print(row.configuration.site_ids, row.attainable_range)
```

An empty choice represents a vacancy. A site included in every choice is shared.
Optional forbidden choices and target cell composition restrict the feasible
mixtures. The fit uses each site's effective model occupancy unless the caller
requests evidence-only fitting. Missing occupancies leave a marginal
unconstrained. Supplied values without a standard uncertainty are treated as
exact for the fit. For a reported
standard uncertainty, the fit uses the simultaneous intervals set by
`uncertainty_scale`. The report gives feasible weight ranges and one witness.
For an ambiguous fit, the witness is one member of the set of compatible
mixtures. Separate families can remain correlated. Configurations appear in a
deterministic order, with statistical ambiguity reported separately. General mixture
fits require the `desktop` extra for SciPy.

The [reflection benchmark](../benchmarks/model_building/README.md) compares
externally calculated intensities with measured intensities on a common
reflection set. Independently verifiable evidence for this milestone is the
official synthetic tests together with the existing pinned CIF
(`tests/data/cif/forward/IQUHUY.cif`), which checks multiplicity and occupancy
accounting. Those official tests are reproducible from the repository.

The following local teaching and laboratory controls were used during
development. They are not in the repository and are not independently
verifiable evidence for this work.

| Local control (not in the repository) | ASU sites | Observed reflections | Site-choice report |
| --- | ---: | ---: | --- |
| Unfinished ordered | 14 | 6,119 | `no_change` for reported occupancies |
| Disordered | 24 | 14,205 | `ambiguous` over four allowed joint choices |

Those project files were reported to pass byte-identical import and export
locally. The associated reflection files stay local because their
redistribution terms are unverified. This work does not implement automatic disorder-candidate generation and does
not by itself close the
[#261](https://github.com/SchrodingersCattt/MolCrysKit/issues/261) Phase 1
exit gate or complete SC-XRD automodeling. Running a new refinement,
recovering missing fragments, generating disorder candidates, and ranking
refined real-data predictions are separate milestones.
