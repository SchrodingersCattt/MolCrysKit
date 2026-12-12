"""Shared validation of complete endpoint atom mappings."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .errors import KinematicError


def validate_endpoint_mapping(
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_symbols: Sequence[str],
    target_symbols: Sequence[str],
    mapping: Mapping[str, str],
    *,
    positional_only: bool = False,
    source_view: Any = None,
    target_view: Any = None,
) -> None:
    """Require a bijection and, for structure targets, matching chemistry.

    Structure graphs are compared after mapping; where no graph is stored the
    structure view derives one with the package's covalent-distance rules. A
    positional-only target has no independent chemical information.
    """
    sources, targets = set(source_ids), set(target_ids)
    if (
        set(mapping) != sources
        or set(mapping.values()) != targets
        or len(mapping) != len(target_ids)
    ):
        raise KinematicError(
            "endpoint atom mapping must be a complete bijection over both structures"
        )
    if positional_only:
        return
    source_elements = dict(zip(source_ids, source_symbols))
    target_elements = dict(zip(target_ids, target_symbols))
    for source, target in mapping.items():
        if source_elements[source] != target_elements[target]:
            raise KinematicError(
                f"element mismatch: model atom {source_elements[source]}{source} "
                f"would map to {target_elements[target]}{target}"
            )
    if source_view is None or target_view is None:
        return

    # Every entry point (pair decomposition, complete IK and explicit mapping)
    # uses one topology/identity contract, including periodic target wrapping.
    from types import SimpleNamespace
    import numpy as np

    from ._target_lifting import (
        lift_target_geometry,
        validate_declared_target,
        validate_target_graph,
    )
    from .tolerances import DEFAULT_TOLERANCES

    model = SimpleNamespace(
        view=source_view,
        atom_ids=tuple(source_view.atom_ids),
        positions=source_view.positions,
        pbc=tuple(source_view.pbc),
        tolerances=DEFAULT_TOLERANCES,
    )
    source_pbc = tuple(bool(value) for value in source_view.pbc)
    target_pbc = tuple(bool(value) for value in target_view.pbc)
    finite = np.isfinite(target_view.positions).all()
    if (
        source_pbc != target_pbc
        or not finite
        or (any(target_pbc) and target_view.lattice is None)
    ):
        # Endpoint fitting reports incompatible PBC/cell or nonfinite coordinates
        # with its established typed status. Explicit chemistry must still agree.
        validate_declared_target(model, target_view, mapping)
        return
    validate_target_graph(model, target_view, mapping, target_view.lattice, target_pbc)
    if any(target_pbc) and not (getattr(source_view, "preserve_image_branches", False)
                                and getattr(target_view, "preserve_image_branches", False)):
        lookup = target_view.index_of
        mapped = np.asarray(
            [
                target_view.positions[lookup[mapping[atom]]]
                for atom in source_view.atom_ids
            ]
        )
        lift_target_geometry(
            model,
            mapped,
            target_view.lattice,
            target_pbc,
            DEFAULT_TOLERANCES.fit_position_A,
        )
