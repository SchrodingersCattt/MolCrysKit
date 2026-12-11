"""Provenance records for ordered replicas generated from disorder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from .symmetry_audit import ParentSymmetryAudit


@dataclass(frozen=True)
class DisorderProvenance:
    """Source-site audit trail for one ordered disorder replica."""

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
        return payload


__all__ = ["DisorderProvenance"]
