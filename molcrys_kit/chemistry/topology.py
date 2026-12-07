"""Compatibility adapter for exact periodic-rank analysis of chemical bonds."""

from __future__ import annotations

from dataclasses import dataclass

from ..periodic._connectivity import component_rows, cycle_translations
from ..periodic._translation import independent_translations, integer_translation_basis
from .models import ChemicalBond, ImageShift


@dataclass(frozen=True)
class PeriodicTopology:
    """Periodicity witnesses for one connected quotient graph.

    ``rank`` is its periodic dimension; ``translation_generators`` contains
    the same number of independent cycle translations. They span the correct
    real dimension but are not necessarily a basis of the full integer
    translation subgroup. In general, the selected witnesses alone do not
    determine that subgroup; see :func:`integer_translation_basis`.
    """

    rank: int
    translation_generators: tuple[ImageShift, ...]

    def __post_init__(self) -> None:
        if self.rank not in {0, 1, 2, 3}:
            raise ValueError("periodic rank must be between zero and three")
        if len(self.translation_generators) != self.rank:
            raise ValueError("generator count must equal periodic rank")


def analyze_periodic_topology(
    atom_ids: tuple[str, ...],
    bonds: tuple[ChemicalBond, ...],
    *,
    periodic_axes: tuple[bool, bool, bool] = (True, True, True),
) -> PeriodicTopology:
    """Return the largest connected-component rank and its cycle witnesses.

    The bond image shifts are masked by ``periodic_axes``. In a disconnected
    quotient, the first component of maximal rank in input order supplies the
    witnesses. Each component generates its own subgroup.
    """
    known = set(atom_ids)
    if any(bond.atom1_id not in known or bond.atom2_id not in known for bond in bonds):
        raise ValueError("bond endpoint is absent from atom_ids")
    if len(periodic_axes) != 3:
        raise ValueError("periodic_axes must contain three booleans")

    mask = tuple(int(value) for value in periodic_axes)
    edges = [
        (
            bond.atom1_id, bond.atom2_id,
            tuple(int(value) * flag for value, flag in zip(bond.atom2_image_shift, mask)),
        )
        for bond in bonds
    ]
    groups = component_rows(atom_ids, ((left, right) for left, right, _ in edges))
    best: tuple[ImageShift, ...] = ()
    for nodes, indices in groups:
        if len(indices) < len(nodes):
            continue
        witnesses = independent_translations(
            translation for _, translation in cycle_translations(nodes, [edges[i] for i in indices])
        )
        if len(witnesses) > len(best):
            best = witnesses
        if len(best) == 3:
            break
    return PeriodicTopology(len(best), best)


__all__ = [
    "PeriodicTopology",
    "analyze_periodic_topology",
    "integer_translation_basis",
]
