"""Experimental decision-level view of the disorder solver.

The solver resolves disorder on an atom-level exclusion graph and returns
finished replicas.  This module names the local choices behind those replicas
and lets a caller restrict them before any replica is built.

Status: experimental.  Names, identifier format and the serialised layout may
change; nothing here alters ``optimal``, ``random`` or ``enumerate``.

Design constraints
------------------
* One source of truth.  A model is read from a live ``DisorderSolver`` run:
  its decisions are the components returned by
  ``DisorderSolver._build_decision_alternatives`` and its alternatives are the
  lists that ``method='enumerate'`` multiplies out.  Nothing is re-derived
  from the exclusion graph here.
* Crystallographic provenance only.  A decision, an alternative and an orbit
  are described by source-site labels, disorder groups and assemblies,
  occupancies, element counts and symmetry-operation indices.  No chemical
  interpretation is attached, so the same records describe conformer
  disorder, solvent or ion substitution and coordination disorder.
* No graph identity in the API.  Identifiers are built from source-site
  labels and symmetry-operation indices.  Group numbers of the solver graph
  and its iteration order never appear in an identifier.
* Exactly-one semantics.  Each decision takes exactly one alternative.  A
  component with a single alternative is not a decision; its sites are listed
  in ``DisorderModel.fixed_site_indices``.
* Constraints act on the per-decision domains before the product is formed.
  A homogeneous orbit contributes one factor per shared alternative key in
  place of one factor per decision.
* Enumeration goes through ``DisorderSolver.solve``.  Motif repair,
  special-position completion, orphan-hydrogen removal, the formula filter and
  the composition check against the first replica all still apply.  An
  assignment removed by one of those steps is reported in
  ``DisorderEnumeration.rejected``; it is never dropped silently and never
  replaced by a copy of another replica.

Orbits and equivalent alternatives
----------------------------------
Two decisions belong to one orbit when they are built from the same
asymmetric-unit sites (same labels with the same multiplicity) and split
those sites into alternatives the same way.  This reads the per-site
symmetry-operation index recorded by ``scan_cif_disorder``; no geometry is
compared.  When that record is missing or does not match the symmetry
operations of the input, every decision is its own orbit and the model says
so.

Alternatives of two decisions in one orbit are equivalent when they keep the
same asymmetric-unit sites.  That label set is the alternative ``key``.  A
decision in which two alternatives keep the same labels (possible when images
of one site under several operations compete) has no keys, and constraints
that need equivalence raise ``OrbitEquivalenceError`` for its orbit.

Ordering
--------
Replica order is the order of ``method='enumerate'``: the solver reference
first when it satisfies the constraints, then decreasing joint occupancy
weight, ties broken by total site count and then by source-site index.  The
order is reproducible for a given input.  Because the last tie-break reads
source-site indices, reordering the atom-site loop of a CIF may reorder
replicas of equal weight; identifiers and the set of assignments do not
change.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from dataclasses import dataclass, field, replace
from hashlib import sha1
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from ...constants.disorder_decisions import (
    DISORDER_DECISION_ID_DIGEST_CHARS,
    DISORDER_DECISION_ID_HEAD_LABELS,
    DISORDER_DECISION_ID_MAX_LABEL_CHARS,
    DISORDER_DECISION_MODEL_SCHEMA,
)
from ...structures.crystal import MolecularCrystal
from .graph import DisorderGraphBuilder
from .info import DisorderInfo
from .solver import DisorderSolver

logger = logging.getLogger(__name__)

__all__ = [
    "AllowedAlternatives",
    "CoupleDecisions",
    "DisorderAlternative",
    "DisorderConstraintError",
    "DisorderCount",
    "DisorderDecision",
    "DisorderEnumeration",
    "DisorderModel",
    "DisorderOrbit",
    "DisorderReplicaRecord",
    "EmptyAllowedSetError",
    "ExcludedAlternatives",
    "HomogeneousOrbit",
    "InconsistentConstraintsError",
    "NoFeasibleAssignmentError",
    "OrbitEquivalenceError",
    "RejectedAssignment",
    "UnknownDisorderIdError",
    "build_disorder_model",
]

SYMMETRY_RECORDED = "recorded"
SYMMETRY_UNAVAILABLE = "unavailable"
EQUIVALENCE_BY_SITE_LABELS = "asymmetric_unit_site_labels"
EQUIVALENCE_UNAVAILABLE = "unavailable"

REJECTED_FORMULA = "formula_filter"
REJECTED_SYMMETRY = "symmetry_filter"
REJECTED_COMPOSITION = "composition_differs_from_first_replica"

TRUNCATED_BY_LIMIT = "limit"
TRUNCATED_BY_CAP = "enumeration_cap"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DisorderConstraintError(ValueError):
    """A constraint is malformed or cannot be applied to this model."""


class UnknownDisorderIdError(DisorderConstraintError):
    """A decision, orbit or alternative identifier is not part of the model."""


class EmptyAllowedSetError(DisorderConstraintError):
    """An ``AllowedAlternatives`` constraint admits nothing for a decision."""


class OrbitEquivalenceError(DisorderConstraintError):
    """Equivalent alternatives cannot be established for the named decisions."""


class NoFeasibleAssignmentError(DisorderConstraintError):
    """The constraints leave some decision without an admissible alternative."""


class InconsistentConstraintsError(NoFeasibleAssignmentError):
    """Each constraint is satisfiable alone but the combination is not."""


class _Infeasible(Exception):
    def __init__(self, detail: str, involved: Sequence[object]):
        super().__init__(detail)
        self.detail = detail
        self.involved = tuple(involved)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DisorderAlternative:
    """One locally coherent site selection of a decision.

    ``source_indices`` index the symmetry-expanded site list of the
    ``DisorderInfo`` the model was built from and are valid for that build
    only; ``site_labels``, ``sym_op_indices`` and ``asym_ids`` are aligned
    with them.  ``key`` is the label set shared with the equivalent
    alternative of every other decision in the orbit, or ``None`` when
    equivalence cannot be established.  ``occupancy_weight`` is the solver
    weight (sum of the site occupancies).  All fields are input metadata;
    nothing is inferred about chemistry.
    """

    id: str
    decision_id: str
    key: Optional[str]
    source_indices: tuple[int, ...]
    site_labels: tuple[str, ...]
    site_occupancies: tuple[float, ...]
    sym_op_indices: tuple[int, ...]
    asym_ids: tuple[int, ...]
    disorder_groups: tuple[int, ...]
    assemblies: tuple[str, ...]
    occupancy_weight: float
    composition: tuple[tuple[str, int], ...]
    is_reference: bool = False

    @property
    def formula(self) -> str:
        return "".join(f"{element}{count}" for element, count in self.composition)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "decision_id": self.decision_id,
            "key": self.key,
            "source_indices": list(self.source_indices),
            "site_labels": list(self.site_labels),
            "site_occupancies": list(self.site_occupancies),
            "sym_op_indices": list(self.sym_op_indices),
            "asym_ids": list(self.asym_ids),
            "disorder_groups": list(self.disorder_groups),
            "assemblies": list(self.assemblies),
            "occupancy_weight": self.occupancy_weight,
            "composition": {element: count for element, count in self.composition},
            "is_reference": self.is_reference,
        }


@dataclass(frozen=True)
class DisorderDecision:
    """One independent local choice: exactly one alternative is selected.

    ``sym_op_index`` is set when every site of the decision was generated by
    one symmetry operation.  ``alternatives_capped`` is true when the list
    reached the solver's per-component limit and may therefore be incomplete.
    """

    id: str
    orbit_id: str
    alternatives: tuple[DisorderAlternative, ...]
    site_labels: tuple[str, ...]
    source_indices: tuple[int, ...]
    sym_op_indices: tuple[int, ...]
    sym_op_index: Optional[int]
    alternatives_capped: bool = False

    def alternative(self, token: str) -> DisorderAlternative:
        """Return the alternative with this identifier or orbit-local key."""
        for alternative in self.alternatives:
            if token in (alternative.id, alternative.key):
                return alternative
        raise UnknownDisorderIdError(
            f"decision {self.id!r} has no alternative {token!r}; known keys: "
            f"{[alt.key or alt.id for alt in self.alternatives]}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "orbit_id": self.orbit_id,
            "site_labels": list(self.site_labels),
            "source_indices": list(self.source_indices),
            "sym_op_indices": list(self.sym_op_indices),
            "sym_op_index": self.sym_op_index,
            "alternatives_capped": self.alternatives_capped,
            "alternatives": [alt.to_dict() for alt in self.alternatives],
        }


@dataclass(frozen=True)
class DisorderOrbit:
    """Decisions built from the same asymmetric-unit disorder component.

    ``alternative_keys`` lists the keys shared by every decision when
    ``equivalence`` is ``'asymmetric_unit_site_labels'``.  With
    ``symmetry_provenance == 'unavailable'`` the orbit holds one decision and
    states nothing about symmetry.
    """

    id: str
    decision_ids: tuple[str, ...]
    site_labels: tuple[str, ...]
    alternative_keys: tuple[str, ...]
    symmetry_provenance: str
    equivalence: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "decision_ids": list(self.decision_ids),
            "site_labels": list(self.site_labels),
            "alternative_keys": list(self.alternative_keys),
            "symmetry_provenance": self.symmetry_provenance,
            "equivalence": self.equivalence,
        }


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


def _token_tuple(values: Iterable[str]) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        return (values,)
    return tuple(values)


@dataclass(frozen=True)
class AllowedAlternatives:
    """Restrict decisions to the selected alternatives.

    Select either by ``alternatives`` (alternative identifiers; orbit-local
    keys are accepted when ``decision`` or ``orbit`` names the scope) or by
    ``where``, a predicate over ``DisorderAlternative`` records.  Without a
    scope, identifiers restrict the decisions they belong to and ``where``
    applies to every decision.  A predicate is Python-only and is not
    serialised.
    """

    alternatives: tuple[str, ...] = ()
    decision: Optional[str] = None
    orbit: Optional[str] = None
    where: Optional[Callable[[DisorderAlternative], bool]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "alternatives", _token_tuple(self.alternatives))


@dataclass(frozen=True)
class ExcludedAlternatives:
    """Remove the selected alternatives; selection works as in ``AllowedAlternatives``."""

    alternatives: tuple[str, ...] = ()
    decision: Optional[str] = None
    orbit: Optional[str] = None
    where: Optional[Callable[[DisorderAlternative], bool]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "alternatives", _token_tuple(self.alternatives))


@dataclass(frozen=True)
class HomogeneousOrbit:
    """Every decision of the orbit selects the equivalent alternative."""

    orbit: str


@dataclass(frozen=True)
class CoupleDecisions:
    """The named decisions of one orbit select the equivalent alternative."""

    decisions: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "decisions", _token_tuple(self.decisions))


_CONSTRAINT_TYPES = (
    AllowedAlternatives,
    ExcludedAlternatives,
    HomogeneousOrbit,
    CoupleDecisions,
)


def _constraint_to_dict(constraint: object) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": type(constraint).__name__}
    if isinstance(constraint, (AllowedAlternatives, ExcludedAlternatives)):
        payload["alternatives"] = list(constraint.alternatives)
        payload["decision"] = constraint.decision
        payload["orbit"] = constraint.orbit
        payload["predicate"] = constraint.where is not None
    elif isinstance(constraint, HomogeneousOrbit):
        payload["orbit"] = constraint.orbit
    elif isinstance(constraint, CoupleDecisions):
        payload["decisions"] = list(constraint.decisions)
    return payload


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DisorderCount:
    """Number of decision assignments admitted by a set of constraints.

    ``assignments`` counts assignments over the alternatives the model
    holds.  ``assignments_exact`` is false when a decision reached the
    solver's per-component alternative limit, so further alternatives may
    exist.  As a number of replicas the count is always an upper bound:
    ``enumerate`` merges assignments that select the same sites, stops at
    ``limit`` or at ``enumeration_cap``, and reports assignments removed by
    solver post-processing.
    """

    assignments: int
    assignments_exact: bool
    enumeration_cap: int
    replica_bound: str = "upper_bound"

    @property
    def exceeds_enumeration_cap(self) -> bool:
        return self.assignments > self.enumeration_cap

    def to_dict(self) -> dict[str, Any]:
        return {
            "assignments": self.assignments,
            "assignments_exact": self.assignments_exact,
            "replica_bound": self.replica_bound,
            "enumeration_cap": self.enumeration_cap,
            "exceeds_enumeration_cap": self.exceeds_enumeration_cap,
        }


@dataclass(frozen=True)
class DisorderReplicaRecord:
    """Decision assignment of one returned replica.

    ``selected_site_indices`` is what the assignment selects (fixed sites
    plus the chosen alternatives).  ``kept_site_indices`` is what the replica
    keeps after solver post-processing.  ``reproduces_kept_sites`` is true
    when the two sets are equal; otherwise ``added_site_indices`` and
    ``removed_site_indices`` hold the difference made by post-processing.
    ``assignment`` is ``None`` only for a solver reference that cannot be
    written as one alternative per decision.
    """

    assignment: Optional[tuple[tuple[str, str], ...]]
    selected_site_indices: tuple[int, ...]
    kept_site_indices: tuple[int, ...]
    added_site_indices: tuple[int, ...] = ()
    removed_site_indices: tuple[int, ...] = ()

    @property
    def reproduces_kept_sites(self) -> bool:
        return not self.added_site_indices and not self.removed_site_indices

    def to_dict(self) -> dict[str, Any]:
        return {
            "assignment": None if self.assignment is None else dict(self.assignment),
            "selected_site_indices": list(self.selected_site_indices),
            "kept_site_indices": list(self.kept_site_indices),
            "added_site_indices": list(self.added_site_indices),
            "removed_site_indices": list(self.removed_site_indices),
            "reproduces_kept_sites": self.reproduces_kept_sites,
        }


@dataclass(frozen=True)
class RejectedAssignment:
    """A feasible assignment that solver post-processing did not return."""

    assignment: Optional[tuple[tuple[str, str], ...]]
    selected_site_indices: tuple[int, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "assignment": None if self.assignment is None else dict(self.assignment),
            "selected_site_indices": list(self.selected_site_indices),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DisorderEnumeration(Sequence):
    """Ordered replicas of one ``DisorderModel.enumerate`` call with metadata.

    The object is a sequence of ``MolecularCrystal`` replicas; ``records[i]``
    describes ``replicas[i]``.  ``truncated`` is true when feasible
    assignments were left out because of ``limit`` or the solver enumeration
    cap, and ``truncation_reason`` says which.  ``assignments_expanded``
    counts every partial assignment formed while ranking, which shows how
    much of the product was materialised.
    """

    replicas: tuple[MolecularCrystal, ...]
    records: tuple[DisorderReplicaRecord, ...]
    rejected: tuple[RejectedAssignment, ...]
    assignment_count: DisorderCount
    limit: Optional[int]
    truncated: bool
    truncation_reason: Optional[str]
    candidates: int
    merged_assignments: int
    assignments_expanded: int
    constraints: tuple[object, ...] = ()
    notes: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.replicas)

    def __getitem__(self, index):
        return self.replicas[index]

    def __iter__(self) -> Iterator[MolecularCrystal]:
        return iter(self.replicas)

    @property
    def assignments(self) -> tuple[Optional[dict[str, str]], ...]:
        return tuple(
            None if record.assignment is None else dict(record.assignment)
            for record in self.records
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable metadata (replica coordinates excluded)."""
        return {
            "schema": DISORDER_DECISION_MODEL_SCHEMA,
            "kind": "enumeration",
            "experimental": True,
            "count": self.assignment_count.to_dict(),
            "limit": self.limit,
            "truncated": self.truncated,
            "truncation_reason": self.truncation_reason,
            "candidates": self.candidates,
            "merged_assignments": self.merged_assignments,
            "assignments_expanded": self.assignments_expanded,
            "constraints": [_constraint_to_dict(c) for c in self.constraints],
            "replicas": [record.to_dict() for record in self.records],
            "rejected": [record.to_dict() for record in self.rejected],
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class _Component:
    """One solver component in solver order (private)."""

    decision_id: Optional[str]
    atom_sets: tuple[tuple[int, ...], ...]
    alternative_ids: tuple[Optional[str], ...]
    reference_position: Optional[int]


@dataclass
class _Runtime:
    """Pristine solver input and the solver-order layout (private)."""

    info: DisorderInfo
    coupled: bool
    independent_assemblies: bool
    components: list[_Component]


@dataclass
class _Plan:
    domains: dict[str, frozenset[str]]
    class_of: dict[str, int]
    n_assignments: int


@dataclass(frozen=True)
class DisorderModel:
    """Decisions, orbits and fixed sites inferred for one disordered input.

    Build with :func:`build_disorder_model`.  ``decisions`` and ``orbits``
    are sorted by identifier content, not by solver order.
    ``reference_assignment`` is the solver's occupancy-favoured choice, the
    first replica of ``enumerate`` when it satisfies the constraints.
    ``excluded_site_indices`` are sites no alternative keeps.
    """

    schema: str
    source: Optional[str]
    coupled: bool
    independent_assemblies: bool
    n_sites: int
    decisions: tuple[DisorderDecision, ...]
    orbits: tuple[DisorderOrbit, ...]
    fixed_site_indices: tuple[int, ...]
    excluded_site_indices: tuple[int, ...]
    symmetry_provenance: str
    reference_assignment: Optional[tuple[tuple[str, str], ...]]
    enumeration_cap: int
    alternatives_cap: int
    notes: tuple[str, ...] = ()
    _runtime: Optional[_Runtime] = field(default=None, repr=False, compare=False)

    # -- lookup ------------------------------------------------------------

    def decision(self, decision_id: str) -> DisorderDecision:
        for decision in self.decisions:
            if decision.id == decision_id:
                return decision
        raise UnknownDisorderIdError(
            f"unknown decision {decision_id!r}; known decisions: "
            f"{[decision.id for decision in self.decisions]}"
        )

    def orbit(self, orbit_id: str) -> DisorderOrbit:
        for orbit in self.orbits:
            if orbit.id == orbit_id:
                return orbit
        raise UnknownDisorderIdError(
            f"unknown orbit {orbit_id!r}; known orbits: "
            f"{[orbit.id for orbit in self.orbits]}"
        )

    def alternative(self, alternative_id: str) -> DisorderAlternative:
        found = self._alternatives_by_id().get(alternative_id)
        if found is None:
            raise UnknownDisorderIdError(
                f"unknown alternative {alternative_id!r}; an orbit-local key "
                "needs a decision or orbit scope"
            )
        return found

    def _alternatives_by_id(self) -> dict[str, DisorderAlternative]:
        return {
            alternative.id: alternative
            for decision in self.decisions
            for alternative in decision.alternatives
        }

    # -- assignments -------------------------------------------------------

    def selected_site_indices(self, assignment: Mapping[str, str]) -> tuple[int, ...]:
        """Return the source sites a complete assignment selects."""
        by_id = self._alternatives_by_id()
        selected = set(self.fixed_site_indices)
        for decision in self.decisions:
            if decision.id not in assignment:
                raise DisorderConstraintError(
                    f"assignment does not cover decision {decision.id!r}"
                )
            alternative = by_id.get(assignment[decision.id])
            if alternative is None or alternative.decision_id != decision.id:
                raise UnknownDisorderIdError(
                    f"{assignment[decision.id]!r} is not an alternative of "
                    f"decision {decision.id!r}"
                )
            selected.update(alternative.source_indices)
        unknown = set(assignment) - {decision.id for decision in self.decisions}
        if unknown:
            raise UnknownDisorderIdError(f"unknown decisions {sorted(unknown)}")
        return tuple(sorted(selected))

    def match_assignment(self, site_indices: Iterable[int]) -> dict[str, Optional[str]]:
        """Read an assignment back from kept source-site indices.

        A decision maps to the alternative whose sites are exactly the kept
        sites of that decision, or to ``None`` when no alternative matches
        (for example after post-processing removed or added sites).
        """
        kept = {int(index) for index in site_indices}
        matched: dict[str, Optional[str]] = {}
        for decision in self.decisions:
            present = kept & set(decision.source_indices)
            hits = [
                alternative.id
                for alternative in decision.alternatives
                if set(alternative.source_indices) == present
            ]
            matched[decision.id] = hits[0] if len(hits) == 1 else None
        return matched

    # -- reporting ---------------------------------------------------------

    def describe(self) -> str:
        """Return a plain-text summary of orbits, decisions and alternatives."""
        lines = [
            f"Disorder decision model (experimental, {self.schema})",
            f"source: {self.source or 'in-memory crystal'}",
            f"coupled: {self.coupled}; independent_assemblies: "
            f"{self.independent_assemblies}",
            f"sites: {self.n_sites} (fixed {len(self.fixed_site_indices)}, "
            f"never kept {len(self.excluded_site_indices)})",
            f"symmetry provenance: {self.symmetry_provenance}",
            f"orbits: {len(self.orbits)}; decisions: {len(self.decisions)}",
        ]
        for orbit in self.orbits:
            decisions = [self.decision(item) for item in orbit.decision_ids]
            lines.append(f"{orbit.id}")
            lines.append(
                f"  decisions: {len(decisions)}; equivalence: {orbit.equivalence}"
            )
            for decision in decisions:
                capped = " (alternative list capped)" if decision.alternatives_capped else ""
                lines.append(f"  {decision.id}{capped}")
            for alternative in decisions[0].alternatives:
                groups = ",".join(str(group) for group in alternative.disorder_groups)
                assemblies = ",".join(alternative.assemblies) or "-"
                reference = " [reference]" if alternative.is_reference else ""
                lines.append(
                    f"    {alternative.key or alternative.id}: "
                    f"weight {alternative.occupancy_weight:.4g}, "
                    f"groups {groups}, assemblies {assemblies}, "
                    f"composition {alternative.formula}{reference}"
                )
        count = self.count()
        qualifier = "exact" if count.assignments_exact else "lower bound"
        lines.append(
            f"unconstrained assignments: {count.assignments} ({qualifier}); "
            f"enumeration cap {count.enumeration_cap}"
        )
        lines.extend(f"note: {note}" for note in self.notes)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description with a schema tag."""
        return {
            "schema": self.schema,
            "kind": "model",
            "experimental": True,
            "source": self.source,
            "coupled": self.coupled,
            "independent_assemblies": self.independent_assemblies,
            "n_sites": self.n_sites,
            "symmetry_provenance": self.symmetry_provenance,
            "fixed_site_indices": list(self.fixed_site_indices),
            "excluded_site_indices": list(self.excluded_site_indices),
            "reference_assignment": (
                None
                if self.reference_assignment is None
                else dict(self.reference_assignment)
            ),
            "enumeration_cap": self.enumeration_cap,
            "alternatives_cap": self.alternatives_cap,
            "orbits": [orbit.to_dict() for orbit in self.orbits],
            "decisions": [decision.to_dict() for decision in self.decisions],
            "notes": list(self.notes),
        }

    # -- constraints -------------------------------------------------------

    def _select(self, constraint) -> dict[str, set[str]]:
        if constraint.decision is not None and constraint.orbit is not None:
            raise DisorderConstraintError(
                f"{constraint!r}: give decision or orbit as scope, not both"
            )
        if constraint.alternatives and constraint.where is not None:
            raise DisorderConstraintError(
                f"{constraint!r}: give alternatives or a predicate, not both"
            )
        scope: Optional[list[DisorderDecision]] = None
        if constraint.decision is not None:
            scope = [self.decision(constraint.decision)]
        elif constraint.orbit is not None:
            scope = [
                self.decision(item)
                for item in self.orbit(constraint.orbit).decision_ids
            ]

        if constraint.where is not None:
            return {
                decision.id: {
                    alternative.id
                    for alternative in decision.alternatives
                    if constraint.where(alternative)
                }
                for decision in (scope if scope is not None else self.decisions)
            }

        selected: dict[str, set[str]] = (
            {} if scope is None else {decision.id: set() for decision in scope}
        )
        by_id = self._alternatives_by_id()
        for token in constraint.alternatives:
            alternative = by_id.get(token)
            if alternative is not None:
                if scope is not None and alternative.decision_id not in selected:
                    raise UnknownDisorderIdError(
                        f"{constraint!r}: alternative {token!r} is outside the "
                        "named scope"
                    )
                selected.setdefault(alternative.decision_id, set()).add(token)
                continue
            if scope is None:
                raise UnknownDisorderIdError(
                    f"{constraint!r}: unknown alternative {token!r}; an "
                    "orbit-local key needs a decision or orbit scope"
                )
            matched = False
            for decision in scope:
                for candidate in decision.alternatives:
                    if candidate.key is not None and candidate.key == token:
                        selected[decision.id].add(candidate.id)
                        matched = True
            if not matched:
                known = sorted(
                    {
                        candidate.key or candidate.id
                        for decision in scope
                        for candidate in decision.alternatives
                    }
                )
                raise UnknownDisorderIdError(
                    f"{constraint!r}: unknown alternative {token!r}; known in "
                    f"scope: {known}"
                )
        return selected

    def _coupled_decisions(self, constraint) -> tuple[str, ...]:
        if isinstance(constraint, HomogeneousOrbit):
            orbit = self.orbit(constraint.orbit)
            decision_ids = orbit.decision_ids
        else:
            if len(set(constraint.decisions)) < 2:
                raise DisorderConstraintError(
                    f"{constraint!r}: name at least two distinct decisions"
                )
            decisions = [self.decision(item) for item in constraint.decisions]
            orbit_ids = {decision.orbit_id for decision in decisions}
            if len(orbit_ids) != 1:
                raise OrbitEquivalenceError(
                    f"{constraint!r}: the decisions belong to different orbits "
                    f"{sorted(orbit_ids)}; equivalent alternatives are defined "
                    "only inside one orbit"
                )
            orbit = self.orbit(decisions[0].orbit_id)
            decision_ids = tuple(decision.id for decision in decisions)
        if orbit.symmetry_provenance != SYMMETRY_RECORDED:
            raise OrbitEquivalenceError(
                f"{constraint!r}: symmetry-operation provenance is not recorded "
                f"for orbit {orbit.id!r}, so its symmetry copies are unknown"
            )
        if orbit.equivalence != EQUIVALENCE_BY_SITE_LABELS:
            raise OrbitEquivalenceError(
                f"{constraint!r}: alternatives of orbit {orbit.id!r} cannot be "
                "matched by asymmetric-unit site labels"
            )
        return tuple(decision_ids)

    def _apply(self, constraints: Sequence[object]) -> _Plan:
        domains: dict[str, set[str]] = {
            decision.id: {alternative.id for alternative in decision.alternatives}
            for decision in self.decisions
        }
        touched: dict[str, list[object]] = {decision.id: [] for decision in self.decisions}
        couplings: list[tuple[tuple[str, ...], object]] = []

        for constraint in constraints:
            if isinstance(constraint, AllowedAlternatives):
                selected = self._select(constraint)
                if not selected:
                    raise EmptyAllowedSetError(
                        f"{constraint!r} names no alternative"
                    )
                for decision_id, allowed in selected.items():
                    if not allowed:
                        raise EmptyAllowedSetError(
                            f"{constraint!r} admits no alternative of decision "
                            f"{decision_id!r}"
                        )
                    domains[decision_id] &= allowed
                    touched[decision_id].append(constraint)
            elif isinstance(constraint, ExcludedAlternatives):
                for decision_id, excluded in self._select(constraint).items():
                    if excluded:
                        domains[decision_id] -= excluded
                        touched[decision_id].append(constraint)
            else:
                couplings.append((self._coupled_decisions(constraint), constraint))

        for decision_id, domain in domains.items():
            if not domain:
                raise _Infeasible(
                    f"decision {decision_id!r} has no admissible alternative",
                    touched[decision_id],
                )

        # Union the coupled decision sets, then keep only keys every member
        # still admits.  After this step any choice for one member can be
        # completed for the others, so ranking never meets a dead end.
        parent = {decision.id: decision.id for decision in self.decisions}

        def find(item: str) -> str:
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        for decision_ids, constraint in couplings:
            for decision_id in decision_ids:
                touched[decision_id].append(constraint)
            for other in decision_ids[1:]:
                parent[find(other)] = find(decision_ids[0])

        by_id = self._alternatives_by_id()
        members: dict[str, list[str]] = {}
        for decision in self.decisions:
            members.setdefault(find(decision.id), []).append(decision.id)

        class_of: dict[str, int] = {}
        n_assignments = 1
        for class_index, decision_ids in enumerate(
            sorted(members.values(), key=lambda ids: ids[0])
        ):
            if len(decision_ids) == 1:
                n_assignments *= len(domains[decision_ids[0]])
                continue
            common: Optional[set[str]] = None
            for decision_id in decision_ids:
                keys = {by_id[item].key for item in domains[decision_id]}
                common = keys if common is None else common & keys
            if not common:
                involved: list[object] = []
                for decision_id in decision_ids:
                    for constraint in touched[decision_id]:
                        if constraint not in involved:
                            involved.append(constraint)
                raise _Infeasible(
                    f"coupled decisions {decision_ids} share no admissible "
                    "alternative",
                    involved,
                )
            for decision_id in decision_ids:
                domains[decision_id] = {
                    item for item in domains[decision_id] if by_id[item].key in common
                }
                class_of[decision_id] = class_index
            n_assignments *= len(common)

        return _Plan(
            domains={key: frozenset(value) for key, value in domains.items()},
            class_of=class_of,
            n_assignments=n_assignments,
        )

    def _plan(self, constraints: Optional[Iterable[object]]) -> tuple[tuple[object, ...], _Plan]:
        normalised = tuple(constraints or ())
        for constraint in normalised:
            if not isinstance(constraint, _CONSTRAINT_TYPES):
                raise DisorderConstraintError(
                    f"unsupported constraint {constraint!r}; use "
                    f"{[kind.__name__ for kind in _CONSTRAINT_TYPES]}"
                )
        try:
            return normalised, self._apply(normalised)
        except _Infeasible as failure:
            for constraint in normalised:
                try:
                    self._apply((constraint,))
                except _Infeasible:
                    raise NoFeasibleAssignmentError(
                        f"{failure.detail}: {constraint!r} alone admits no "
                        "assignment"
                    ) from None
            raise InconsistentConstraintsError(
                f"{failure.detail}: each constraint is satisfiable alone, "
                f"the combination is not: {list(failure.involved)}"
            ) from None

    def count(self, constraints: Optional[Iterable[object]] = None) -> DisorderCount:
        """Count the assignments admitted by ``constraints`` without enumerating."""
        _constraints, plan = self._plan(constraints)
        return DisorderCount(
            assignments=plan.n_assignments,
            assignments_exact=not any(
                decision.alternatives_capped for decision in self.decisions
            ),
            enumeration_cap=self.enumeration_cap,
        )

    # -- enumeration -------------------------------------------------------

    def enumerate(
        self,
        constraints: Optional[Iterable[object]] = None,
        limit: Optional[int] = None,
        *,
        strict_formula: bool = False,
        symmetry_audit: bool = True,
        symmetry_consistent: bool = False,
    ) -> DisorderEnumeration:
        """Build the replicas admitted by ``constraints``.

        ``limit`` is a top-N cap with the meaning of a positive
        ``generate_count`` in ``method='enumerate'``; ``None`` enumerates
        every admitted assignment up to the solver enumeration cap.  The
        keyword-only flags are forwarded to ``DisorderSolver.solve``.  With
        no constraints the replicas and their order are those of
        ``generate_ordered_replicas_from_disordered_sites(method='enumerate')``,
        except that an entry the solver fills with a copy of its first
        replica (element totals differ) is listed in ``rejected`` instead.
        Assignments that post-processing reduces to the same kept sites are
        returned separately, as ``enumerate`` returns them.
        """
        if limit is not None and (isinstance(limit, bool) or int(limit) <= 0):
            raise ValueError("limit must be a positive integer or None")
        runtime = self._require_runtime()
        normalised, plan = self._plan(constraints)
        count = DisorderCount(
            assignments=plan.n_assignments,
            assignments_exact=not any(
                decision.alternatives_capped for decision in self.decisions
            ),
            enumeration_cap=self.enumeration_cap,
        )
        state: dict[str, Any] = {}

        def enumerator(solver: DisorderSolver, num_structures: Optional[int]):
            return self._candidates(solver, num_structures, normalised, plan, state)

        results, solver = _run_solver(
            runtime,
            enumerator,
            num_structures=None if limit is None else int(limit),
            strict_formula=strict_formula,
            symmetry_audit=symmetry_audit,
            symmetry_consistent=symmetry_consistent,
        )
        return self._collect(results, solver, state, normalised, count)

    def _require_runtime(self) -> _Runtime:
        if self._runtime is None:
            raise RuntimeError(
                "this DisorderModel carries no solver input; build it with "
                "build_disorder_model"
            )
        return self._runtime

    def _candidates(
        self,
        solver: DisorderSolver,
        num_structures: Optional[int],
        constraints: tuple[object, ...],
        plan: _Plan,
        state: dict[str, Any],
    ) -> list[list[int]]:
        """Form candidate site sets inside ``DisorderSolver.solve``.

        Mirrors ``DisorderSolver._solve_enumerate`` (reference first, sorted
        site lists, duplicates merged, top-N cut) with the ranking restricted
        to admissible alternatives.
        """
        runtime = self._require_runtime()
        component_alternatives = solver._build_decision_alternatives()
        layout = runtime.components
        live = [
            tuple(tuple(atoms) for atoms, _weight in alternatives)
            for alternatives in component_alternatives
        ]
        if live != [component.atom_sets for component in layout]:
            raise RuntimeError(
                "solver decisions differ from the ones this DisorderModel was "
                "built from; rebuild the model"
            )

        by_id = self._alternatives_by_id()
        alternative_id_of: dict[int, Optional[str]] = {}
        for component, alternatives in zip(layout, component_alternatives):
            for alternative, alternative_id in zip(alternatives, component.alternative_ids):
                alternative_id_of[id(alternative)] = alternative_id
        class_positions: dict[int, list[int]] = {}
        for position, component in enumerate(layout):
            class_index = plan.class_of.get(component.decision_id)
            if class_index is not None:
                class_positions.setdefault(class_index, []).append(position)
        counter = {"expanded": 0, "counting": True}

        def admissible(position, picked, alternatives):
            component = layout[position]
            options = alternatives
            if component.decision_id is not None:
                domain = plan.domains[component.decision_id]
                options = [
                    alternative
                    for alternative, alternative_id in zip(
                        alternatives, component.alternative_ids
                    )
                    if alternative_id in domain
                ]
                class_index = plan.class_of.get(component.decision_id)
                if class_index is not None:
                    first = class_positions[class_index][0]
                    if first < position:
                        key = by_id[alternative_id_of[id(picked[first])]].key
                        options = [
                            alternative
                            for alternative in options
                            if by_id[alternative_id_of[id(alternative)]].key == key
                        ]
            if counter["counting"]:
                counter["expanded"] += len(options)
            return options

        limit = num_structures if num_structures and num_structures > 0 else None
        truncation = None
        cap = solver._MAX_ENUMERATED_STRUCTURES
        if limit is None and plan.n_assignments > cap:
            limit = cap
            truncation = TRUNCATED_BY_CAP
            logger.warning(
                "Decision model admits %d assignments; returning the top %d "
                "by occupancy",
                plan.n_assignments,
                cap,
            )
        elif limit is not None and plan.n_assignments > limit:
            truncation = TRUNCATED_BY_LIMIT

        ranked = solver._rank_weighted_picks(
            component_alternatives, limit=limit, admissible=admissible
        )

        def assignment_of(picked) -> tuple[tuple[str, str], ...]:
            pairs = [
                (component.decision_id, alternative_id_of[id(alternative)])
                for component, alternative in zip(layout, picked)
                if component.decision_id is not None
            ]
            return tuple(sorted(pairs))

        reference = getattr(solver, "_reference_independent_set", None)
        candidates: list[tuple[list[int], Optional[tuple[tuple[str, str], ...]]]] = []
        merged = 0
        if not reference:
            for _weight, picked in ranked:
                candidates.append(
                    (solver._combine_alternatives(picked), assignment_of(picked))
                )
        else:
            sequence: list[tuple[list[int], Optional[tuple[tuple[str, str], ...]]]] = []
            reference_picks = self._reference_picks(component_alternatives)
            counter["counting"] = False
            if reference_picks is not None:
                feasible = all(
                    any(
                        option is reference_picks[position]
                        for option in admissible(
                            position, reference_picks[:position], alternatives
                        )
                    )
                    for position, alternatives in enumerate(component_alternatives)
                )
                if feasible:
                    sequence.append((list(reference), assignment_of(reference_picks)))
            elif not constraints:
                sequence.append((list(reference), None))
            counter["counting"] = True
            for _weight, picked in ranked:
                sequence.append(
                    (solver._combine_alternatives(picked), assignment_of(picked))
                )
            seen: set[tuple[int, ...]] = set()
            kept_assignments: set[tuple[tuple[str, str], ...]] = set()
            for solution, assignment in sequence:
                solution_tuple = tuple(sorted(solution))
                if solution_tuple in seen:
                    # A different assignment that selects the same sites.
                    if assignment is not None and assignment not in kept_assignments:
                        merged += 1
                    continue
                seen.add(solution_tuple)
                if assignment is not None:
                    kept_assignments.add(assignment)
                candidates.append((list(solution_tuple), assignment))
                if limit is not None and len(candidates) >= limit:
                    break

        state["candidates"] = candidates
        state["limit"] = limit
        state["truncation"] = truncation
        state["merged"] = merged
        state["expanded"] = counter["expanded"]
        return [solution for solution, _assignment in candidates]

    def _reference_picks(self, component_alternatives) -> Optional[list]:
        picks = []
        for component, alternatives in zip(
            self._require_runtime().components, component_alternatives
        ):
            if component.reference_position is None:
                return None
            picks.append(alternatives[component.reference_position])
        return picks

    def _collect(
        self,
        results,
        solver: DisorderSolver,
        state: dict[str, Any],
        constraints: tuple[object, ...],
        count: DisorderCount,
    ) -> DisorderEnumeration:
        candidates = state.get("candidates", [])
        trace = getattr(solver, "_decision_trace", None) or {}
        postprocessed = trace.get("postprocessed", [])
        formula_kept = {id(item) for item in trace.get("formula_filtered", [])}
        symmetry_kept = trace.get("symmetry_filtered", [])
        symmetry_ids = {id(item) for item in symmetry_kept}
        final = trace.get("final", [])
        position_of = {id(item): index for index, item in enumerate(postprocessed)}

        rejected: list[RejectedAssignment] = []

        def reject(index: int, reason: str) -> None:
            solution, assignment = candidates[index]
            rejected.append(
                RejectedAssignment(
                    assignment=assignment,
                    selected_site_indices=tuple(sorted(solution)),
                    reason=reason,
                )
            )

        for index, item in enumerate(postprocessed):
            if id(item) not in formula_kept:
                reject(index, REJECTED_FORMULA)
            elif id(item) not in symmetry_ids:
                reject(index, REJECTED_SYMMETRY)

        replicas: list[MolecularCrystal] = []
        records: list[DisorderReplicaRecord] = []
        for item, final_item, result in zip(symmetry_kept, final, results):
            index = position_of[id(item)]
            if final_item is not item:
                # The solver substituted its first replica for this one.
                reject(index, REJECTED_COMPOSITION)
                continue
            crystal, kept = result
            solution, assignment = candidates[index]
            selected = set(solution)
            kept_set = {int(site) for site in kept}
            if assignment is not None and crystal.disorder_provenance is not None:
                crystal.disorder_provenance = replace(
                    crystal.disorder_provenance, assignment=dict(assignment)
                )
            replicas.append(crystal)
            records.append(
                DisorderReplicaRecord(
                    assignment=assignment,
                    selected_site_indices=tuple(sorted(selected)),
                    kept_site_indices=tuple(int(site) for site in kept),
                    added_site_indices=tuple(sorted(kept_set - selected)),
                    removed_site_indices=tuple(sorted(selected - kept_set)),
                )
            )

        notes = []
        distinct_kept = {tuple(sorted(record.kept_site_indices)) for record in records}
        if len(distinct_kept) < len(records):
            notes.append(
                f"{len(records)} replicas keep {len(distinct_kept)} distinct site "
                "sets: post-processing reduced different assignments to the "
                "same sites"
            )
        if rejected:
            notes.append(
                f"{len(rejected)} admitted assignment(s) were removed by solver "
                "post-processing; see rejected"
            )
        if state.get("truncation") is not None:
            notes.append(
                f"{count.assignments} assignments are admitted; the ranking "
                f"stopped at {state.get('limit')} ({state.get('truncation')})"
            )
        return DisorderEnumeration(
            replicas=tuple(replicas),
            records=tuple(records),
            rejected=tuple(rejected),
            assignment_count=count,
            limit=state.get("limit"),
            truncated=state.get("truncation") is not None,
            truncation_reason=state.get("truncation"),
            candidates=len(candidates),
            merged_assignments=state.get("merged", 0),
            assignments_expanded=state.get("expanded", 0),
            constraints=constraints,
            notes=tuple(notes),
        )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def _run_solver(
    runtime: _Runtime,
    enumerator,
    *,
    num_structures: Optional[int],
    strict_formula: bool,
    symmetry_audit: bool,
    symmetry_consistent: bool,
):
    """Run the standard pipeline on a private copy of the pristine input.

    The solver may move sites while completing special-position fragments,
    so every run starts from a fresh copy and rebuilds the exclusion graph,
    as ``generate_ordered_replicas_from_disordered_sites`` does per call.
    """
    info = copy.deepcopy(runtime.info)
    lattice = info.lattice_matrix
    graph = DisorderGraphBuilder(
        info,
        lattice,
        coupled=runtime.coupled,
        independent_assemblies=runtime.independent_assemblies,
    ).build()
    solver = DisorderSolver(info, graph, lattice, coupled=runtime.coupled)
    results = solver.solve(
        num_structures=num_structures,
        method="enumerate",
        return_kept_indices=True,
        strict_formula=strict_formula,
        symmetry_audit=symmetry_audit,
        symmetry_consistent=symmetry_consistent,
        _decision_enumerator=enumerator,
    )
    return results, solver


def _digest(payload: object) -> str:
    return sha1(repr(payload).encode("utf-8")).hexdigest()[
        :DISORDER_DECISION_ID_DIGEST_CHARS
    ]


def _labels_token(labels: Iterable[str]) -> str:
    """Spell a label multiset as ``A+B*2``; long lists end in a digest."""
    counts = Counter(labels)
    parts = [
        label if count == 1 else f"{label}*{count}"
        for label, count in sorted(counts.items())
    ]
    token = "+".join(parts)
    if len(token) <= DISORDER_DECISION_ID_MAX_LABEL_CHARS:
        return token
    head = "+".join(parts[:DISORDER_DECISION_ID_HEAD_LABELS])
    return f"{head}+..{len(parts)}labels~{_digest(token)}"


def _symmetry_provenance_recorded(info: DisorderInfo) -> bool:
    """Return whether every site names one operation of the input symmetry."""
    n_sites = len(info.labels)
    operations = info.sym_op_indices
    if not operations or len(operations) < n_sites:
        return False
    if not info.asym_id or len(info.asym_id) < n_sites:
        return False
    symmetry = info.crystal_symmetry
    if symmetry is None:
        return False
    n_operations = len(symmetry.operations)
    if any(not 0 <= int(operations[i]) < n_operations for i in range(n_sites)):
        return False
    images = {(info.labels[i], int(operations[i])) for i in range(n_sites)}
    return len(images) == n_sites


def _disambiguate(names: list[str], payloads: list[object]) -> list[str]:
    """Append a digest of the payload to every name that is not unique."""
    counts = Counter(names)
    return [
        name if counts[name] == 1 else f"{name}~{_digest(payload)}"
        for name, payload in zip(names, payloads)
    ]


def _model_from_solver(
    solver: DisorderSolver,
    component_alternatives,
    *,
    source: Optional[str],
    coupled: bool,
    independent_assemblies: bool,
    pristine: DisorderInfo,
) -> DisorderModel:
    info = solver.info
    n_sites = len(info.labels)
    recorded = _symmetry_provenance_recorded(info)
    notes: list[str] = []
    if not recorded:
        notes.append(
            "symmetry-operation provenance is not recorded for this input; "
            "every decision is its own orbit and orbit constraints are refused"
        )

    def site_key(index: int):
        if recorded:
            return (info.labels[index], int(info.sym_op_indices[index]))
        return (info.labels[index], int(index))

    reference = set(getattr(solver, "_reference_independent_set", None) or [])
    alternatives_cap = solver._MAX_ALTERNATIVES_PER_COMPONENT

    # Pass 1: one draft per solver component.
    drafts = []
    components: list[_Component] = []
    fixed: set[int] = set()
    covered: set[int] = set()
    reference_expressible = bool(reference)
    reference_union: set[int] = set()
    for alternatives in component_alternatives:
        atom_sets = tuple(tuple(atoms) for atoms, _weight in alternatives)
        sites = sorted({atom for atoms in atom_sets for atom in atoms})
        covered.update(sites)
        wanted = reference & set(sites)
        reference_position = next(
            (
                position
                for position, atoms in enumerate(atom_sets)
                if set(atoms) == wanted
            ),
            None,
        )
        if reference_position is None:
            reference_expressible = False
        else:
            reference_union.update(atom_sets[reference_position])
        component = _Component(
            decision_id=None,
            atom_sets=atom_sets,
            alternative_ids=(None,) * len(atom_sets),
            reference_position=reference_position,
        )
        components.append(component)
        if len(atom_sets) < 2:
            fixed.update(sites)
            continue
        alternative_tokens = [
            _labels_token(info.labels[atom] for atom in atoms) for atoms in atom_sets
        ]
        token = _labels_token(info.labels[site] for site in sites)
        drafts.append(
            {
                "component": component,
                "alternatives": alternatives,
                "sites": sites,
                "token": token,
                "alternative_tokens": alternative_tokens,
                "signature": (token, tuple(sorted(alternative_tokens))),
                "site_keys": tuple(sorted(site_key(site) for site in sites)),
                "operations": (
                    tuple(sorted({int(info.sym_op_indices[site]) for site in sites}))
                    if recorded
                    else ()
                ),
            }
        )
    if reference_union != reference:
        reference_expressible = False
    if reference and not reference_expressible:
        notes.append(
            "the solver reference selection is not one alternative per "
            "decision; reference_assignment is unset"
        )

    # Pass 2: orbits.  Without recorded symmetry every draft stands alone.
    if recorded:
        orbit_payloads = [draft["signature"] for draft in drafts]
        orbit_names = [f"orbit:{draft['token']}" for draft in drafts]
        distinct = {}
        for name, payload in zip(orbit_names, orbit_payloads):
            distinct.setdefault(name, set()).add(payload)
        orbit_names = [
            name if len(distinct[name]) == 1 else f"{name}~{_digest(payload)}"
            for name, payload in zip(orbit_names, orbit_payloads)
        ]
    else:
        orbit_names = [
            f"orbit:{draft['token']}@src{_digest(draft['site_keys'])}"
            for draft in drafts
        ]
    for draft, orbit_name in zip(drafts, orbit_names):
        draft["orbit_id"] = orbit_name

    # Pass 3: decision identifiers inside each orbit.
    by_orbit: dict[str, list[dict]] = {}
    for draft in drafts:
        by_orbit.setdefault(draft["orbit_id"], []).append(draft)
    for orbit_id, members in by_orbit.items():
        stem = "decision:" + orbit_id[len("orbit:") :]
        if recorded:
            names = [
                f"{stem}@op" + ".".join(str(op) for op in draft["operations"])
                for draft in members
            ]
            names = _disambiguate(names, [draft["site_keys"] for draft in members])
        else:
            names = [stem for _draft in members]
        for draft, name in zip(members, names):
            draft["decision_id"] = name

    # Pass 4: alternatives.
    decisions: list[DisorderDecision] = []
    keyed: dict[str, bool] = {}
    for draft in drafts:
        decision_id = draft["decision_id"]
        tokens = draft["alternative_tokens"]
        unique = len(set(tokens)) == len(tokens)
        keyed[decision_id] = unique
        alternative_ids = _disambiguate(
            [f"{decision_id}/{token}" for token in tokens],
            [
                tuple(sorted(site_key(atom) for atom in atoms))
                for atoms in draft["component"].atom_sets
            ],
        )
        component = draft["component"]
        component.decision_id = decision_id
        component.alternative_ids = tuple(alternative_ids)
        records = []
        for position, ((atoms, weight), token, alternative_id) in enumerate(
            zip(draft["alternatives"], tokens, alternative_ids)
        ):
            ordered = sorted(int(atom) for atom in atoms)
            composition = Counter(info.symbols[atom] for atom in ordered)
            records.append(
                DisorderAlternative(
                    id=alternative_id,
                    decision_id=decision_id,
                    key=token if unique else None,
                    source_indices=tuple(ordered),
                    site_labels=tuple(info.labels[atom] for atom in ordered),
                    site_occupancies=tuple(
                        float(info.occupancies[atom]) for atom in ordered
                    ),
                    sym_op_indices=(
                        tuple(int(info.sym_op_indices[atom]) for atom in ordered)
                        if recorded
                        else ()
                    ),
                    asym_ids=(
                        tuple(int(info.asym_id[atom]) for atom in ordered)
                        if recorded
                        else ()
                    ),
                    disorder_groups=tuple(
                        sorted({int(info.disorder_groups[atom]) for atom in ordered})
                    ),
                    assemblies=tuple(
                        sorted(
                            {
                                str(info.assemblies[atom])
                                for atom in ordered
                                if atom < len(info.assemblies) and info.assemblies[atom]
                            }
                        )
                    ),
                    occupancy_weight=float(weight),
                    composition=tuple(sorted(composition.items())),
                    is_reference=(
                        reference_expressible
                        and position == component.reference_position
                    ),
                )
            )
        records.sort(key=lambda item: (-item.occupancy_weight, item.id))
        operations = draft["operations"]
        capped = len(records) >= alternatives_cap
        if capped:
            notes.append(
                f"decision {decision_id} reached the solver limit of "
                f"{alternatives_cap} alternatives; its list may be incomplete"
            )
        decisions.append(
            DisorderDecision(
                id=decision_id,
                orbit_id=draft["orbit_id"],
                alternatives=tuple(records),
                site_labels=tuple(sorted({info.labels[site] for site in draft["sites"]})),
                source_indices=tuple(int(site) for site in draft["sites"]),
                sym_op_indices=operations,
                sym_op_index=operations[0] if len(operations) == 1 else None,
                alternatives_capped=capped,
            )
        )
    decisions.sort(key=lambda item: (item.orbit_id, item.sym_op_indices, item.id))

    identifiers = [decision.id for decision in decisions] + [
        alternative.id for decision in decisions for alternative in decision.alternatives
    ]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(
            "source-site labels do not give unique decision identifiers; "
            "check the atom-site labels of the input"
        )

    orbits: list[DisorderOrbit] = []
    for orbit_id in sorted(by_orbit):
        members = [decision for decision in decisions if decision.orbit_id == orbit_id]
        equivalent = recorded and all(keyed[decision.id] for decision in members)
        if recorded and not equivalent:
            notes.append(
                f"alternatives of {orbit_id} cannot be matched by "
                "asymmetric-unit site labels; orbit constraints are refused"
            )
        orbits.append(
            DisorderOrbit(
                id=orbit_id,
                decision_ids=tuple(decision.id for decision in members),
                site_labels=members[0].site_labels,
                alternative_keys=(
                    tuple(alternative.key for alternative in members[0].alternatives)
                    if equivalent
                    else ()
                ),
                symmetry_provenance=(
                    SYMMETRY_RECORDED if recorded else SYMMETRY_UNAVAILABLE
                ),
                equivalence=(
                    EQUIVALENCE_BY_SITE_LABELS
                    if equivalent
                    else EQUIVALENCE_UNAVAILABLE
                ),
            )
        )

    reference_assignment = None
    if reference_expressible:
        reference_assignment = tuple(
            sorted(
                (decision.id, alternative.id)
                for decision in decisions
                for alternative in decision.alternatives
                if alternative.is_reference
            )
        )

    return DisorderModel(
        schema=DISORDER_DECISION_MODEL_SCHEMA,
        source=source,
        coupled=bool(coupled),
        independent_assemblies=bool(independent_assemblies),
        n_sites=n_sites,
        decisions=tuple(decisions),
        orbits=tuple(orbits),
        fixed_site_indices=tuple(sorted(int(site) for site in fixed)),
        excluded_site_indices=tuple(
            site for site in range(n_sites) if site not in covered
        ),
        symmetry_provenance=SYMMETRY_RECORDED if recorded else SYMMETRY_UNAVAILABLE,
        reference_assignment=reference_assignment,
        enumeration_cap=solver._MAX_ENUMERATED_STRUCTURES,
        alternatives_cap=alternatives_cap,
        notes=tuple(dict.fromkeys(notes)),
        _runtime=_Runtime(
            info=pristine,
            coupled=bool(coupled),
            independent_assemblies=bool(independent_assemblies),
            components=components,
        ),
    )


def build_disorder_model(
    filepath: Optional[str] = None,
    *,
    crystal: Optional[MolecularCrystal] = None,
    coupled: bool = False,
    independent_assemblies: bool = False,
) -> DisorderModel:
    """Expose the decisions the disorder solver enumerates (experimental).

    Give exactly one of ``filepath`` (CIF) and ``crystal`` (a
    ``MolecularCrystal`` carrying disorder metadata).  ``coupled`` and
    ``independent_assemblies`` have the meaning they have in
    ``generate_ordered_replicas_from_disordered_sites``; the model describes
    the decisions of that configuration.

    The model is read from one ``DisorderSolver`` run that builds no
    replica.  It keeps a private copy of the parsed input, so later calls to
    ``DisorderModel.enumerate`` do not read the file again.
    """
    if crystal is not None and filepath is not None:
        raise ValueError(
            "'filepath' and 'crystal' are mutually exclusive; provide one."
        )
    if crystal is not None:
        pristine = DisorderInfo.from_crystal(crystal)
        source = None
    elif filepath is not None:
        from ...io.cif import scan_cif_disorder

        pristine = scan_cif_disorder(filepath)
        source = str(filepath).replace("\\", "/").rsplit("/", 1)[-1]
    else:
        raise ValueError(
            "Either 'filepath' (CIF path) or 'crystal' (MolecularCrystal) "
            "must be provided."
        )
    if pristine.lattice_matrix is None:
        raise ValueError("the disorder input carries no lattice")

    runtime = _Runtime(
        info=pristine,
        coupled=bool(coupled),
        independent_assemblies=bool(independent_assemblies),
        components=[],
    )
    captured: dict[str, Any] = {}

    def capture(solver: DisorderSolver, _num_structures):
        captured["alternatives"] = solver._build_decision_alternatives()
        return []

    _results, solver = _run_solver(
        runtime,
        capture,
        num_structures=None,
        strict_formula=False,
        symmetry_audit=False,
        symmetry_consistent=False,
    )
    return _model_from_solver(
        solver,
        captured.get("alternatives", []),
        source=source,
        coupled=coupled,
        independent_assemblies=independent_assemblies,
        pristine=pristine,
    )
