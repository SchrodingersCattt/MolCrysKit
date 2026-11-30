"""Use a geometry observable as a model or problem constraint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from ._observable_derivatives import residual_jvp
from .constraints import ConstraintKind
from .errors import ConstraintError
from .forward import current_lattice, jvp, tangent_size, tangent_slices

if TYPE_CHECKING:
    from .coordinates import KinematicState
    from .model import KinematicModel


@dataclass(frozen=True, eq=False)
class ObservableConstraint:
    """Equality or signed inequality on an existing geometry observable.

    An inequality requires ``sign * (value - target) >= 0`` per component.
    ``units`` and ``tolerance`` are explicit, so a mixed-dimensional geometry
    task never relies on an implicit shared scale.
    """

    observable: Any
    target: np.ndarray
    tolerance: float
    units: tuple[str, ...]
    kind: ConstraintKind = ConstraintKind.EQUALITY
    signs: np.ndarray | None = None
    name: str = "observable_constraint"

    def __post_init__(self) -> None:
        target = np.array(self.target, dtype=float, copy=True).reshape(-1)
        if not target.size or not np.isfinite(target).all():
            raise ConstraintError(
                "observable constraint target must be nonempty and finite"
            )
        if len(self.units) != target.size:
            raise ConstraintError(
                "observable constraint units must match its target size"
            )
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ConstraintError(
                "observable constraint tolerance must be finite and non-negative"
            )
        if self.kind not in (ConstraintKind.EQUALITY, ConstraintKind.INEQUALITY):
            raise ConstraintError(
                "observable constraint must be equality or inequality"
            )
        if self.signs is None:
            signs = np.ones(target.size)
        else:
            signs = np.asarray(self.signs, dtype=float).reshape(-1).copy()
            if signs.shape != target.shape or not np.all(np.isin(signs, (-1.0, 1.0))):
                raise ConstraintError(
                    "observable inequality signs must be +1 or -1 per component"
                )
        target.setflags(write=False)
        signs.setflags(write=False)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "signs", signs)

    @property
    def tolerances(self) -> tuple[float, ...]:
        return (float(self.tolerance),) * self.target.size

    def labels(self) -> Sequence[str]:
        return tuple(f"{self.name}[{index}]" for index in range(self.target.size))

    def _geometry(self, model: "KinematicModel", state: "KinematicState") -> Any:
        from .observables import GeometrySnapshot

        return GeometrySnapshot(
            atom_ids=model.atom_ids,
            positions=model.forward(state),
            lattice=current_lattice(model, state),
            pbc=model.pbc,
        )

    def residual(self, model: "KinematicModel", state: "KinematicState") -> np.ndarray:
        value = np.asarray(
            self.observable.value(self._geometry(model, state)), dtype=float
        ).reshape(-1)
        if value.shape != self.target.shape:
            raise ConstraintError("observable constraint value has changed dimension")
        if self.kind is ConstraintKind.EQUALITY:
            return np.asarray(
                self.observable.residual(value, self.target), dtype=float
            ).reshape(-1)
        return np.asarray(self.signs) * (value - self.target)

    def jacobian(
        self, model: "KinematicModel", state: "KinematicState"
    ) -> np.ndarray | None:
        from .observables import GeometryTangent

        derivative = getattr(self.observable, "jvp", None)
        if not callable(derivative):
            return None
        snapshot = self._geometry(model, state)
        observed = np.asarray(self.observable.value(snapshot), dtype=float).reshape(-1)
        size = tangent_size(model)
        columns = []
        for index in range(size):
            direction = np.zeros(size)
            direction[index] = 1.0
            lattice_direction = None
            if model.layout.cell is not None:
                strain = state.values[model.layout.slice_for("cell")]
                lattice_direction = model.cell_chart.jvp(
                    strain, direction[tangent_slices(model)["cell"]]
                )
            value = np.asarray(
                derivative(
                    snapshot,
                    GeometryTangent(
                        positions=jvp(model, state, direction),
                        lattice=lattice_direction,
                    ),
                ),
                dtype=float,
            ).reshape(-1)
            if self.kind is ConstraintKind.INEQUALITY:
                value = np.asarray(self.signs) * value
            else:
                value = residual_jvp(self.observable, observed, self.target, value)
            columns.append(value)
        return np.column_stack(columns) if columns else np.zeros((self.target.size, 0))

    def describe(self) -> str:
        return f"{self.name}: {self.kind.value} on {type(self.observable).__name__}"
