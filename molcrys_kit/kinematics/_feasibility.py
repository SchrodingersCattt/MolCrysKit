"""One state-bound contract shared by fitting, optimization and validation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

if TYPE_CHECKING:
    from .coordinates import KinematicState
    from .model import KinematicModel

BOUND_TOLERANCE = 1e-12


def merge_model_constraints(
    model: KinematicModel, *groups: Sequence[Any]
) -> tuple[Any, ...]:
    """Keep model invariants and additional constraints, deduplicated by identity."""
    result: list[Any] = []
    for group in (tuple(getattr(model, "invariants", ()) or ()), *groups):
        for constraint in group:
            if not any(constraint is existing for existing in result):
                result.append(constraint)
    return tuple(result)


def declared_bounds(model: KinematicModel) -> dict[str, tuple[float, float]]:
    """Return necessary component-wise bounds; cell strain also has a norm bound."""
    bounds: dict[str, tuple[float, float]] = {}
    for slot in model.layout.joints:
        if slot.bounds is not None:
            bounds[f"joint:{slot.joint_id}"] = tuple(map(float, slot.bounds))
    for slot in model.layout.local_modes:
        if slot.bounds is not None:
            bounds[f"mode:{slot.mode_id}"] = tuple(map(float, slot.bounds))
    if model.cell_chart is not None:
        limit = float(model.cell_chart.max_strain)
        # Engineering shears are twice the off-diagonal tensor entries.  A
        # Frobenius ball permits each shear up to sqrt(2) times its radius.
        # This shared scalar box is only a necessary bound; the full ball is
        # independently enforced by the optimizer, IK and validator.
        component_limit = np.sqrt(2.0) * limit
        bounds["cell"] = (-component_limit, component_limit)
    return bounds


def state_bound_violations(
    model: KinematicModel, state: KinematicState
) -> list[tuple[str, float]]:
    """Return declared excesses, including the Cartesian strain Frobenius norm."""
    violations: list[tuple[str, float]] = []
    for key, (low, high) in declared_bounds(model).items():
        if key == "cell":
            continue  # The norm bound implies all component bounds.
        for index, value in enumerate(state.values[model.layout.slice_for(key)]):
            excess = max(low - float(value), float(value) - high, 0.0)
            if not np.isfinite(excess) or excess > BOUND_TOLERANCE:
                violations.append((f"{key}[{index}]", excess))
    if model.cell_chart is not None:
        strain = state.values[model.layout.slice_for("cell")]
        excess = model.cell_chart.strain_norm(strain) - float(
            model.cell_chart.max_strain
        )
        if not np.isfinite(excess) or excess > BOUND_TOLERANCE:
            violations.append(("cell strain norm", max(excess, 0.0)))
    return violations
