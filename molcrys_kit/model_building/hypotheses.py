"""Infer occupancy ensembles over explicitly selected ASU sites.

The forward disorder model takes complete molecular poses and joint weights.
This inverse fit starts with incomplete site observations and reports the
range of joint weights compatible with them at the ASU choice level.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from itertools import chain, product
from math import isfinite, prod
from numbers import Integral
from typing import Literal

import numpy as np

from ..constants import has_atomic_mass
from ..constants.occupancy_fit import (
    DEFAULT_MAX_SITE_CONFIGURATIONS,
    OCCUPANCY_FIT_FEASIBILITY_TOLERANCE,
)
from .observations import AsymmetricUnit, ObservedScalar, SourceProvenance

__all__ = [
    "SiteAlternatives",
    "SiteConfiguration",
    "ConfigurationWeight",
    "SiteMarginal",
    "OccupancyHypothesisReport",
    "infer_site_hypotheses",
]

_Interval = tuple[float, float]
_Status = Literal[
    "no_change",
    "unique",
    "ambiguous",
    "infeasible",
    "truncated",
    "unassessable",
    "solver_failure",
]


def _site_ids(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str):
        raise ValueError("supply site IDs as a collection")
    ids = tuple(values)
    if any(not isinstance(site_id, str) or not site_id.strip() for site_id in ids):
        raise ValueError("each site ID must be a nonempty string")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate site IDs in one selection")
    return tuple(sorted(ids))


@dataclass(frozen=True)
class SiteAlternatives:
    """Exactly one listed ASU site subset is present in each configuration.

    Supply an empty subset for an explicit vacancy. IDs present in every
    subset are shared. Separate families must name disjoint site IDs.
    """

    alternatives: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        alternatives = tuple(sorted(_site_ids(row) for row in self.alternatives))
        if not alternatives or alternatives == ((),):
            raise ValueError("a family must name at least one site")
        if len(set(alternatives)) != len(alternatives):
            raise ValueError("a family cannot repeat an alternative")
        object.__setattr__(self, "alternatives", alternatives)


@dataclass(frozen=True)
class SiteConfiguration:
    """One ASU choice as sorted (site ID, element) pairs for present sites.

    Element labels come from the selected observations. None denotes a site
    with no label candidate. An omitted site is vacant in this configuration.
    """

    assignments: tuple[tuple[str, str | None], ...]

    @property
    def site_ids(self) -> tuple[str, ...]:
        return tuple(site_id for site_id, _ in self.assignments)


@dataclass(frozen=True)
class ConfigurationWeight:
    """One feasible witness weight and the attainable interval for that weight."""

    configuration: SiteConfiguration
    witness_weight: float
    attainable_range: _Interval


@dataclass(frozen=True)
class SiteMarginal:
    """Source observation and its modelled marginal in the chemical convention."""

    site_id: str
    observed: ObservedScalar
    multiplicity: int | None
    predicted: float | None = None
    attainable_range: _Interval | None = None
    residual: float | None = None


@dataclass(frozen=True)
class OccupancyHypothesisReport:
    """Feasibility and ambiguity over the supplied site-model choices.

    Weight intervals describe one polytope. Their endpoints need not be
    jointly attainable, and the witness is only one feasible point.
    Composition, when available, describes the selected sites at the witness
    and is reported in atoms per unit cell.
    """

    status: _Status
    marginals: tuple[SiteMarginal, ...]
    uncertainty_scale: float
    feasibility_tolerance: float
    max_configurations: int
    search_size: int
    source: SourceProvenance | None = None
    families: tuple[SiteAlternatives, ...] = ()
    forbidden: tuple[tuple[str, ...], ...] = ()
    expected_composition: tuple[tuple[str, float], ...] = ()
    configurations: tuple[ConfigurationWeight, ...] = ()
    cell_composition: tuple[tuple[str, float], ...] | None = None
    diagnostics: tuple[str, ...] = ()


def _observation_interval(obs: ObservedScalar, scale: float) -> _Interval | None:
    if obs.value is None:
        return None
    radius = scale * (obs.standard_uncertainty or 0.0)
    interval = (obs.value - radius, obs.value + radius)
    if not all(map(isfinite, interval)):
        raise ValueError("occupancy interval endpoints must be finite")
    return interval


def _family_options(ids, families, intervals):
    """Propagate observed endpoints to shrink the discrete choice space."""
    selected = set(ids)
    grouped = set()
    options = []
    fixed_on = {site_id for site_id, (low, _) in intervals.items() if low >= 1.0}
    fixed_off = {site_id for site_id, (_, high) in intervals.items() if high <= 0.0}
    for family in families:
        family_ids = set(chain.from_iterable(family.alternatives))
        if not family_ids <= selected:
            raise ValueError("families must contain selected site IDs")
        if grouped & family_ids:
            raise ValueError("families cannot share site IDs")
        grouped.update(family_ids)
        required = fixed_on & family_ids
        options.append(
            tuple(
                row
                for row in family.alternatives
                if required <= set(row) and fixed_off.isdisjoint(row)
            )
        )
    for site_id in ids:
        if site_id in grouped:
            continue
        if site_id in fixed_on:
            options.append(((site_id,),))
        elif site_id in fixed_off:
            options.append(((),))
        else:
            options.append(((), (site_id,)))
    return options


def _count_choices(options, elements):
    return prod(
        sum(prod(len(elements[site_id]) for site_id in row) for row in family)
        for family in options
    )


def _configurations(options, elements, forbidden):
    configurations = []
    for rows in product(*options):
        present = tuple(sorted(chain.from_iterable(rows)))
        if any(ban.issubset(present) for ban in forbidden):
            continue
        configurations.extend(
            SiteConfiguration(tuple(zip(present, labels)))
            for labels in product(*(elements[site_id] for site_id in present))
        )
    return tuple(sorted(configurations, key=lambda config: config.assignments))


def _composition_rows(configurations, multiplicities):
    if any(
        symbol is None or not has_atomic_mass(symbol) or multiplicities[site_id] is None
        for config in configurations
        for site_id, symbol in config.assignments
    ):
        return None
    symbols = sorted(
        {symbol for config in configurations for _, symbol in config.assignments}
    )
    return {
        symbol: np.array(
            [
                sum(
                    multiplicities[site_id]
                    for site_id, element in config.assignments
                    if element == symbol
                )
                for config in configurations
            ],
            dtype=float,
        )
        for symbol in symbols
    }


def _fit_weights(incidence, intervals, composition, targets, tolerance):
    count = incidence.shape[1]
    equalities = [np.ones(count)]
    exact = [1.0]
    inequalities = []
    limits = []
    for row, interval in zip(incidence, intervals):
        if interval is None:
            continue
        low, high = interval
        if low == high:
            equalities.append(row)
            exact.append(low)
        else:
            inequalities.extend((row, -row))
            limits.extend((high, -low))
    for symbol, target in sorted(targets.items()):
        equalities.append(composition.get(symbol, np.zeros(count)))
        exact.append(target)

    if count == 1:
        # Ordered controls and forced choices need no optional solver.
        if not np.allclose(np.ravel(equalities), exact, atol=tolerance, rtol=0.0):
            return None
        if inequalities and np.any(
            np.ravel(inequalities) > np.array(limits) + tolerance
        ):
            return None
        return (
            np.ones(1),
            ((1.0, 1.0),),
            tuple((float(i), float(i)) for i in incidence[:, 0]),
        )

    try:
        from scipy.optimize import linprog
    except ImportError as exc:
        raise ImportError(
            "occupancy ensemble fitting requires molcrys-kit[desktop]"
        ) from exc

    solve = partial(
        linprog,
        A_eq=equalities,
        b_eq=exact,
        A_ub=inequalities or None,
        b_ub=limits or None,
        method="highs",
        options={
            "primal_feasibility_tolerance": tolerance,
            "dual_feasibility_tolerance": tolerance,
        },
    )
    witness = solve(np.zeros(count))
    if witness.status == 2:
        return None
    if not witness.success:
        raise RuntimeError(witness.message)

    def attainable(row):
        if np.all(row == row[0]):
            return float(row[0]), float(row[0])
        minimum, maximum = solve(row), solve(-row)
        if not minimum.success or not maximum.success:
            raise RuntimeError("could not compute an attainable interval")
        # Incidence rows and one-hot weights are probabilities by construction.
        low, high = np.clip([minimum.fun, -maximum.fun], 0.0, 1.0)
        return float(low), float(high)

    return (
        witness.x,
        tuple(attainable(row) for row in np.eye(count)),
        tuple(attainable(row) for row in incidence),
    )


def _fit_occupancy(site, *, evidence_only: bool) -> ObservedScalar:
    if evidence_only or site.effective_model_occupancy is None:
        return site.occupancy
    if (
        site.occupancy.value == site.effective_model_occupancy
        and site.occupancy.standard_uncertainty is not None
    ):
        return site.occupancy
    return ObservedScalar(site.effective_model_occupancy, raw=site.occupancy.raw)


def infer_site_hypotheses(
    asu: AsymmetricUnit,
    site_ids: Iterable[str],
    *,
    families: Iterable[SiteAlternatives] = (),
    forbidden: Iterable[Iterable[str]] = (),
    expected_composition: Mapping[str, float] | None = None,
    uncertainty_scale: float = 1.0,
    max_configurations: int = DEFAULT_MAX_SITE_CONFIGURATIONS,
    evidence_only: bool = False,
) -> OccupancyHypothesisReport:
    """Fit occupancy marginals over the specified, chemically reviewable choices.

    Site IDs are explicitly selected. Outside a family, a site can be present
    or vacant as permitted by its occupancy observation. A forbidden subset
    rules out configurations containing every named site. Candidate elements
    are taken from each source observation.

    Missing occupancies impose no constraint. The fit uses each site's
    effective model occupancy unless ``evidence_only`` is true, in which case
    only the reported observation is used. Values with a standard
    uncertainty constrain the marginal to value ± scale × uncertainty.
    Other supplied values are equality constraints for this fit. The joint
    model uses simultaneous marginal intervals with dependence unspecified.
    Targets for the selected sites'
    full-cell elemental counts are exact and require known identities and
    multiplicities for all eligible assignments.

    The search budget bounds the number of combinations after applying
    individual occupancy endpoints and before checking forbidden subsets.
    Search beyond this bound returns a truncation diagnostic and no partial
    fit. Unique and ambiguous results are conditional on the supplied family
    and exclusion evidence. For ambiguity the report keeps all attainable
    weights instead of choosing a joint distribution from marginal data.
    """
    ids = _site_ids(site_ids)
    if not ids:
        raise ValueError("select at least one observed site")
    if isinstance(max_configurations, bool) or not isinstance(
        max_configurations, Integral
    ):
        raise ValueError("max_configurations must be a positive integer")
    if max_configurations < 1:
        raise ValueError("max_configurations must be a positive integer")
    if not isfinite(uncertainty_scale) or uncertainty_scale < 0.0:
        raise ValueError("uncertainty_scale must be finite and nonnegative")
    max_configurations = int(max_configurations)
    uncertainty_scale = float(uncertainty_scale)
    family_rows = tuple(sorted(families, key=lambda family: family.alternatives))
    forbidden_rows = tuple(sorted({_site_ids(row) for row in forbidden}))
    bans = tuple(map(frozenset, forbidden_rows))
    if any(not row or not row.issubset(ids) for row in bans):
        raise ValueError("forbidden subsets must contain selected site IDs")
    targets = dict(expected_composition or {})
    if any(
        not isinstance(key, str)
        or not has_atomic_mass(key)
        or not isfinite(value)
        or value < 0.0
        for key, value in targets.items()
    ):
        raise ValueError("expected composition must map elements to nonnegative counts")

    sites = tuple(asu.site(site_id) for site_id in ids)
    elements = {
        site.site_id: tuple(sorted(set(site.element_candidates))) or (None,)
        for site in sites
    }
    multiplicities = {
        site.site_id: (
            None
            if site.fractional_position is None
            else asu.orbit(site.site_id).multiplicity
        )
        for site in sites
    }
    observed = tuple(
        SiteMarginal(
            site.site_id,
            _fit_occupancy(site, evidence_only=evidence_only),
            multiplicities[site.site_id],
        )
        for site in sites
    )
    bounds = tuple(
        _observation_interval(row.observed, uncertainty_scale) for row in observed
    )
    intervals = {
        site_id: bound for site_id, bound in zip(ids, bounds) if bound is not None
    }
    tolerance = OCCUPANCY_FIT_FEASIBILITY_TOLERANCE
    options = _family_options(ids, family_rows, intervals)
    count = _count_choices(options, elements)
    report = OccupancyHypothesisReport(
        "infeasible",
        observed,
        uncertainty_scale,
        tolerance,
        max_configurations,
        count,
        source=asu.source,
        families=family_rows,
        forbidden=forbidden_rows,
        expected_composition=tuple(
            (key, float(value)) for key, value in sorted(targets.items())
        ),
    )
    invalid = tuple(
        site_id for site_id, (low, high) in intervals.items() if high < 0.0 or low > 1.0
    )
    if invalid:
        return replace(
            report,
            diagnostics=(f"occupancy intervals outside [0, 1]: {', '.join(invalid)}",),
        )
    if count > max_configurations:
        return replace(
            report,
            status="truncated",
            diagnostics=("configuration search budget exceeded",),
        )
    configurations = _configurations(options, elements, bans)
    if not configurations:
        return replace(
            report, diagnostics=("no configuration satisfies the supplied choices",)
        )

    composition = _composition_rows(configurations, multiplicities)
    if targets and composition is None:
        return replace(
            report,
            status="unassessable",
            diagnostics=("composition needs elements and orbit multiplicities",),
        )
    present = [set(config.site_ids) for config in configurations]
    incidence = np.array(
        [[site_id in subset for subset in present] for site_id in ids], dtype=float
    )
    try:
        fit = _fit_weights(incidence, bounds, composition, targets, tolerance)
    except RuntimeError as exc:
        return replace(report, status="solver_failure", diagnostics=(str(exc),))
    if fit is None:
        return replace(
            report,
            diagnostics=(
                "no normalized mixture satisfies the occupancy and composition constraints",
            ),
        )

    witness, weight_ranges, site_ranges = fit
    assessed = tuple(
        replace(
            marginal,
            predicted=float(value),
            attainable_range=interval,
            residual=None
            if marginal.observed.value is None
            else float(value) - marginal.observed.value,
        )
        for marginal, value, interval in zip(observed, incidence @ witness, site_ranges)
    )
    weights = tuple(
        ConfigurationWeight(config, float(weight), interval)
        for config, weight, interval in zip(configurations, witness, weight_ranges)
        if interval[1] > 0.0
    )
    status: _Status = "unique"
    if any(high - low > tolerance for low, high in weight_ranges):
        status = "ambiguous"
    elif (
        len(weights) == 1
        and weights[0].configuration.site_ids == ids
        and all(row.observed.value == 1.0 for row in observed)
        and all(
            len(elements[site_id]) == 1
            and elements[site_id][0] is not None
            and has_atomic_mass(elements[site_id][0])
            for site_id in ids
        )
    ):
        status = "no_change"
    return replace(
        report,
        status=status,
        marginals=assessed,
        configurations=weights,
        cell_composition=None
        if composition is None
        else tuple(
            (symbol, float(row @ witness)) for symbol, row in composition.items()
        ),
    )
