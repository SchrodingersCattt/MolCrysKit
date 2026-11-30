"""Adversarial-review regressions: mapping, pair order and endpoint data (P1-7).

Three related defects are pinned here:

* element consistency and a complete bijection were only enforced on *some*
  paths of ``_resolve_mapping`` - the ``atom_id`` and explicit ``mapping=``
  paths trusted the caller;
* ``pair_targets`` were stored in each endpoint's own atom order, so
  ``pair_targets["final"]`` could describe a different atom order than the model
  view the diagnostics compare it with;
* the endpoint data the diagnostics check consumes must be reconstructable for
  a ``bounded_flexibility`` model through ``fit_state(..., strict=True)``.

The fixtures are hand-built: one four-atom chain with stable atom ids, listed in
a permuted order in the second endpoint, and one pair that additionally needs a
bounded shape mode.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.kinematics import (
    EndpointPolicy,
    FitStatus,
    KinematicError,
    KinematicModel,
    fit_state,
    resolve_atom_mapping,
)
from molcrys_kit.kinematics.decomposition import DecompositionPolicy


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


ATOM_IDS = ("p0", "p1", "p2", "p3")
#: A permutation of the atom *order*; ids travel with their atom.
ORDER = (2, 0, 3, 1)


def with_atom_ids(structure: Atoms, ids: list[str]) -> Atoms:
    target = structure.copy()
    target.set_array(KEY_ATOM_ID, np.asarray(ids, dtype=str))
    return target


def permuted_endpoint(positions: np.ndarray) -> Atoms:
    """The same atoms listed in :data:`ORDER` order (ids and positions permuted)."""
    endpoint = Atoms("C4", positions=np.asarray(positions, dtype=float)[list(ORDER)])
    endpoint.set_array(KEY_ATOM_ID, np.asarray([ATOM_IDS[index] for index in ORDER]))
    return endpoint


def permuted_pair_model(*, displacement: float = 0.0) -> tuple[KinematicModel, Atoms]:
    """Pair model whose second endpoint lists the atoms in a permuted order."""
    initial = with_atom_ids(Atoms("C4", positions=zigzag(4)), list(ATOM_IDS))
    positions = np.array(initial.get_positions(), dtype=float, copy=True)
    if displacement:
        positions[3] += np.array([0.0, 0.0, displacement])
    final = permuted_endpoint(positions)
    model = KinematicModel.from_structure_pair(
        initial,
        final,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    return model, final


def model_order_positions(endpoint: Atoms) -> np.ndarray:
    """Endpoint positions in model atom order, read back through the atom ids."""
    ids = np.asarray(endpoint.arrays[KEY_ATOM_ID], dtype=str)
    positions = np.asarray(endpoint.get_positions(), dtype=float)
    lookup = {str(atom_id): positions[index] for index, atom_id in enumerate(ids)}
    return np.asarray([lookup[atom_id] for atom_id in ATOM_IDS], dtype=float)


def rigid_model() -> KinematicModel:
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag(4)),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


# ── pair targets are stored in model atom order ──────────────────────


def test_pair_targets_are_permuted_into_model_atom_order():
    model, final = permuted_pair_model()

    stored = np.asarray(model.pair_targets["final"], dtype=float)

    assert stored.shape == (model.view.n_atoms, 3)
    assert np.allclose(stored, model_order_positions(final), atol=1e-12)
    # The raw endpoint order is *not* the model order, so the old storage would
    # have described a different atom order than the one the model evaluates.
    assert not np.allclose(stored, final.get_positions(), atol=1e-12)
    assert np.allclose(
        np.asarray(model.pair_targets["initial"], dtype=float),
        model.positions,
        atol=1e-12,
    )
    assert model.pair_mapping == {atom_id: atom_id for atom_id in ATOM_IDS}
    assert model.provenance["pair_mapping"] == {
        atom_id: atom_id for atom_id in ATOM_IDS
    }


def test_pair_targets_agree_with_forward_kinematics_of_the_fitted_endpoint():
    model, final = permuted_pair_model()

    result = fit_state(model, final, strict=True)

    assert result.accepted is True
    assert np.allclose(
        result.reconstructed,
        np.asarray(model.pair_targets["final"], dtype=float),
        atol=model.tolerances.fit_position_A,
    )
    assert np.abs(result.positions() - model_order_positions(final)).max() <= (
        model.tolerances.fit_position_A
    )


def test_raw_endpoint_order_would_misdescribe_the_same_endpoint():
    """The defect is visible: the raw order is a different description."""
    model, final = permuted_pair_model()

    stored = fit_state(
        model,
        (tuple(model.atom_ids), np.asarray(model.pair_targets["final"], dtype=float)),
    )
    raw = fit_state(model, (tuple(model.atom_ids), final.get_positions()))

    assert stored.status is FitStatus.REPRESENTABLE
    assert stored.residuals.max_atom_A <= model.tolerances.fit_position_A
    assert raw.status is FitStatus.RESIDUAL_EXCEEDS_TOLERANCE
    assert raw.residuals.max_atom_A > 1.0


def test_model_order_pair_targets_reconstruct_without_a_mapping_argument():
    """``fit_state(target, mapping=None)`` reuses the pairing the model stored."""
    model, final = permuted_pair_model()

    direct = fit_state(model, final)
    explicit = fit_state(model, final, mapping=model.pair_mapping)

    assert direct.diagnostics["mapping_source"] == "pair"
    assert direct.diagnostics["mapping_info"]["pair_mapping_reused"] is True
    assert direct.mapping == explicit.mapping == model.pair_mapping
    assert direct.status is FitStatus.REPRESENTABLE
    assert direct.residuals.max_atom_A <= model.tolerances.fit_position_A


def test_bounded_flexibility_pair_targets_reconstruct_strictly():
    """The data the ``endpoints`` path check consumes is representable."""
    model, _ = permuted_pair_model(displacement=0.02)

    assert model.endpoint_policy is EndpointPolicy.BOUNDED_FLEXIBILITY
    assert len(model.modes) == 1
    for key in ("initial", "final"):
        stored = np.asarray(model.pair_targets[key], dtype=float)
        assert stored.shape == (model.view.n_atoms, 3)
        result = fit_state(model, (tuple(model.atom_ids), stored), strict=True)
        assert result.status is FitStatus.REPRESENTABLE
        assert result.accepted is True
        assert result.residuals.max_atom_A <= model.tolerances.fit_position_A
        assert np.abs(result.positions() - stored).max() <= (
            model.tolerances.fit_position_A
        )


def test_bounded_flexibility_endpoints_fit_as_structures_strictly():
    model, final = permuted_pair_model(displacement=0.02)
    initial = with_atom_ids(Atoms("C4", positions=zigzag(4)), list(ATOM_IDS))

    for structure in (initial, final):
        result = fit_state(model, structure, strict=True)
        assert result.status is FitStatus.REPRESENTABLE
        assert result.residuals.max_atom_A <= model.tolerances.fit_position_A


def test_pair_mapping_is_not_reused_when_the_target_cannot_honour_it():
    model, _ = permuted_pair_model()
    other = Atoms("C4", positions=zigzag(4))

    result = fit_state(model, other)

    assert result.diagnostics["mapping_source"] != "pair"
    assert result.status is FitStatus.REPRESENTABLE


def test_explicit_mapping_still_wins_over_the_stored_pair_mapping():
    model, final = permuted_pair_model()
    final_ids = np.asarray(final.arrays[KEY_ATOM_ID], dtype=str)
    # Pair model atom ``i`` with the endpoint atom listed at index ``i``: that
    # is deliberately *not* the pairing the model resolved at construction.
    declared = {
        model.atom_ids[index]: str(final_ids[index])
        for index in range(model.view.n_atoms)
    }
    assert declared != model.pair_mapping

    direct = fit_state(model, final)
    explicit = fit_state(model, final, mapping=declared)

    assert direct.diagnostics["mapping_source"] == "pair"
    assert direct.mapping == model.pair_mapping
    assert explicit.diagnostics["mapping_source"] == "explicit"
    assert explicit.mapping == declared
    assert explicit.diagnostics["mapping_info"].get("pair_mapping_reused") is None


# ── element consistency and bijection on every mapping path ──────────


def test_atom_id_path_enforces_element_consistency():
    model = rigid_model()
    wrong = with_atom_ids(Atoms("N4", positions=zigzag(4)), list(model.atom_ids))

    with pytest.raises(KinematicError, match="element mismatch"):
        resolve_atom_mapping(model, wrong)
    with pytest.raises(KinematicError, match="element mismatch"):
        fit_state(model, wrong)


def test_explicit_mapping_cannot_pair_two_different_elements():
    model = rigid_model()
    target = with_atom_ids(Atoms("N4", positions=zigzag(4)), list(model.atom_ids))
    mapping = {atom_id: atom_id for atom_id in model.atom_ids}

    with pytest.raises(KinematicError, match="element mismatch"):
        resolve_atom_mapping(model, target, mapping)
    with pytest.raises(KinematicError, match="element mismatch"):
        fit_state(model, target, mapping=mapping)


def test_explicit_mapping_entry_is_element_checked_in_a_partial_mapping():
    model = rigid_model()
    target = with_atom_ids(
        Atoms("CNNN", positions=zigzag(4)), [f"q{index}" for index in range(4)]
    )

    with pytest.raises(KinematicError, match="element mismatch"):
        fit_state(model, target, mapping={model.atom_ids[0]: "q1"})


def test_order_mapping_path_still_enforces_element_consistency():
    model = rigid_model()
    target = with_atom_ids(
        Atoms("N4", positions=zigzag(4)), [f"q{index}" for index in range(4)]
    )

    with pytest.raises(KinematicError, match="element mismatch"):
        resolve_atom_mapping(model, target)


def test_explicit_pair_target_must_still_cover_every_model_atom():
    model = rigid_model()
    short = (tuple(model.atom_ids[:3]), np.array(model.positions[:3], dtype=float))

    with pytest.raises(KinematicError, match="every model atom|missing"):
        fit_state(model, short)


def test_mapping_is_a_bijection_onto_the_covered_target_atoms():
    model = rigid_model()
    target = with_atom_ids(Atoms("C4", positions=zigzag(4)), list(model.atom_ids))
    mapping = {model.atom_ids[0]: model.atom_ids[0]}

    resolved = resolve_atom_mapping(model, target, mapping)

    assert resolved[model.atom_ids[0]] == model.atom_ids[0]
    assert len(set(resolved.values())) == len(resolved) == len(model.atom_ids)
    assert set(resolved) == set(model.atom_ids)
