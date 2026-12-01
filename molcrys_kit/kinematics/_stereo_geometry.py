"""Scale-independent stereochemical geometry used by ring invariants.

The values guard reference handedness without assigning CIP descriptors. A
four-neighbour centre can be tested against each ligand as an anchor, which is
conservative when ligand priorities are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .observables import (
    DegenerateObservableError,
    GeometryTangent,
    _cotangent,
    _difference,
    _index,
    _tangent_positions,
    _zero_lattice,
)


@dataclass(frozen=True)
class _NormalizedStereoVolume:
    """Signed triple product of three unit vectors from one anchor."""

    atom_ids: tuple[str, str, str, str]

    def __post_init__(self) -> None:
        atom_ids = tuple(str(value) for value in self.atom_ids)
        if len(atom_ids) != 4 or len(set(atom_ids)) != 4:
            raise ValueError("a stereo volume requires four distinct atom IDs")
        object.__setattr__(self, "atom_ids", atom_ids)

    @property
    def units(self) -> tuple[str, ...]:
        return ("dimensionless",)

    def _parts(self, geometry):
        indices = tuple(_index(geometry, atom_id) for atom_id in self.atom_ids)
        positions = np.asarray(geometry.positions, dtype=float)[list(indices)]
        vectors = positions[1:] - positions[0]
        lengths = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths == 0.0):
            raise DegenerateObservableError(
                "normalized stereo volume requires distinct finite positions"
            )
        return indices, vectors / lengths[:, None], lengths

    def value(self, geometry):
        _, unit, _ = self._parts(geometry)
        return np.array([np.dot(unit[0], np.cross(unit[1], unit[2]))])

    def residual(self, value, target):
        return _difference(value, target)

    def _gradient(self, geometry):
        indices, unit, lengths = self._parts(geometry)
        raw = np.stack(
            (
                np.cross(unit[1], unit[2]),
                np.cross(unit[2], unit[0]),
                np.cross(unit[0], unit[1]),
            )
        )
        directions = (raw - np.sum(raw * unit, axis=1)[:, None] * unit) / lengths[
            :, None
        ]
        gradient = np.zeros_like(geometry.positions, dtype=float)
        for index, direction in zip(indices[1:], directions):
            gradient[index] += direction
        gradient[indices[0]] -= directions.sum(axis=0)
        return gradient

    def jvp(self, geometry, tangent):
        return np.array(
            [np.sum(self._gradient(geometry) * _tangent_positions(geometry, tangent))]
        )

    def vjp(self, geometry, cotangent):
        return GeometryTangent(
            self._gradient(geometry) * float(_cotangent(cotangent, 1)[0]),
            _zero_lattice(geometry),
        )
