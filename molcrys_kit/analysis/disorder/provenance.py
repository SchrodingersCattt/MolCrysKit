"""Provenance records for ordered replicas generated from disorder."""

from __future__ import annotations

import operator
import secrets
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .symmetry_audit import ParentSymmetryAudit


def resolve_random_seed(random_seed: Any) -> Any:
    """Return the seed a ``method='random'`` call uses.

    ``None`` becomes a 32-bit integer from the operating system's entropy
    source, so that the run can be recorded and repeated; the global
    ``random`` state is not read or changed.  Integer-like seeds are returned
    as ``int``; any other seed accepted by ``random.Random`` is kept as is.
    """
    if random_seed is None:
        return secrets.randbits(32)
    try:
        return operator.index(random_seed)
    except TypeError:
        return random_seed


def _package_version() -> str:
    from ... import __version__

    return __version__


@dataclass(frozen=True)
class DisorderProvenance:
    """Source-site audit trail for one ordered disorder replica.

    ``kept_indices`` identifies the structure exactly: they are the source
    sites of this replica.  ``random_seed`` only reproduces the draw, and only
    with the same input, the same options and the same molcrys_kit version.

    ``random_seed``, ``replica_index`` and ``requested_count`` are set for
    ``method='random'`` and are ``None`` otherwise.  Calling the generator
    again with ``generate_count=requested_count`` and
    ``random_seed=random_seed`` returns this structure at position
    ``replica_index`` (0-based position in the returned list, counted after
    all filtering).
    """

    kept_indices: List[int]
    dropped_indices: List[int]
    method: str
    coupled: bool
    sym_op_indices: Optional[List[int]] = None
    symmetry_audit: Optional[ParentSymmetryAudit] = None
    parent_space_group_number: Optional[int] = None
    parent_space_group_symbol: Optional[str] = None
    respects_parent_group: Optional[bool] = None
    notes: tuple[str, ...] = field(default_factory=tuple)
    # Experimental, set only on replicas made through
    # ``DisorderModel.enumerate``; ``None`` / empty everywhere else.
    # requested_assignment: decision id -> alternative id that enumeration
    #   selected before solver post-processing.
    # realized_assignment: decision id -> alternative id read back from
    #   ``kept_indices``, or ``None`` for a decision whose kept sites equal
    #   no alternative.
    # constraint_status: "satisfied", "violated" or "not_assessed", judged
    #   on the realized assignment; violated_constraints lists the
    #   constraints that fail.
    requested_assignment: Optional[dict[str, str]] = None
    realized_assignment: Optional[dict[str, Optional[str]]] = None
    constraint_status: Optional[str] = None
    violated_constraints: tuple[dict[str, Any], ...] = ()
    # Where this replica differs from the neighbour counts, element sums or
    # formula of the input; empty when it agrees with all that can be checked.
    composition_findings: tuple[dict[str, Any], ...] = ()
    # Where partly occupied atoms of one molecule are not at the distances the
    # file lists for it (orientations mixed, or distorted by a clean-up).
    geometry_findings: tuple[dict[str, Any], ...] = ()
    # Kept sites still written with an occupancy below one, by CIF row: the
    # file does not tell whether this cell has them.  Each entry holds the
    # label, element, occupancy, site indices, fractional positions and reason.
    partial_sites: tuple[dict[str, Any], ...] = ()
    random_seed: Optional[int] = None
    replica_index: Optional[int] = None
    requested_count: Optional[int] = None
    molcrys_kit_version: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "kept_indices": list(self.kept_indices),
            "dropped_indices": list(self.dropped_indices),
            "method": self.method,
            "coupled": bool(self.coupled),
            "sym_op_indices": (
                None if self.sym_op_indices is None else list(self.sym_op_indices)
            ),
            "parent_space_group_number": self.parent_space_group_number,
            "parent_space_group_symbol": self.parent_space_group_symbol,
            "respects_parent_group": self.respects_parent_group,
            "notes": list(self.notes),
            "symmetry_audit": (
                None if self.symmetry_audit is None else self.symmetry_audit.to_dict()
            ),
            "random_seed": self.random_seed,
            "replica_index": self.replica_index,
            "requested_count": self.requested_count,
            "molcrys_kit_version": self.molcrys_kit_version,
        }
        if self.realized_assignment is not None:
            payload["requested_assignment"] = (
                None
                if self.requested_assignment is None
                else dict(self.requested_assignment)
            )
            payload["realized_assignment"] = dict(self.realized_assignment)
            payload["constraint_status"] = self.constraint_status
            payload["violated_constraints"] = [
                dict(item) for item in self.violated_constraints
            ]
        if self.composition_findings:
            payload["composition_findings"] = [
                dict(item) for item in self.composition_findings
            ]
        if self.geometry_findings:
            payload["geometry_findings"] = [
                dict(item) for item in self.geometry_findings
            ]
        if self.partial_sites:
            payload["partial_sites"] = [dict(item) for item in self.partial_sites]
        return payload


__all__ = ["DisorderProvenance"]
