"""End-to-end checks for the generic-IK ring operation adapters."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.analysis.path_diagnostics import validate_kinematic_path
from molcrys_kit.constants.config import KEY_ATOM_ID
from molcrys_kit.kinematics.contact_policy import ContactPolicy
from molcrys_kit.kinematics.continuation import resample_continuation
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.observables import GeometrySnapshot
from molcrys_kit.kinematics.ring import RingPolicy, build_ring_model
from molcrys_kit.operations.kinematic_bridge import path_to_ase_images
from molcrys_kit.operations.ring_conformation import (
    RingConformationSolveError,
    RingEndpointMismatchError,
    interpolate_ring_conformation,
    set_ring_conformation,
)
from molcrys_kit.structures.crystal import MolecularCrystal
from molcrys_kit.structures.molecule import CrystalMolecule
from molcrys_kit.utils.puckering import cp_to_polar


def ring_structure(n: int, *, branch: bool = False) -> Atoms:
    angles = np.arange(n) * 2.0 * np.pi / n
    radius = 1.5 / (2.0 * np.sin(np.pi / n))
    z = 0.12 * np.cos(2 * angles)
    if n == 7:
        z += 0.05 * np.sin(3 * angles)
    points = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), z))
    if branch:
        points = np.vstack((points, points[0] + [1.45, 0.0, 0.0]))
    return Atoms("C" * len(points), positions=points)


def reference_cp(structure: Atoms, n: int) -> np.ndarray:
    ring = build_ring_model(structure, RingPolicy(range(n)))
    return ring.observable.value(
        GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    )


def bonds(positions: np.ndarray, n: int) -> np.ndarray:
    points = np.asarray(positions)[:n]
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)


def close_contact_ring() -> CrystalMolecule:
    """C5 ring plus a graph-distance-4 tip 1.35 A from ring atom a2.

    The covalent graph is cached before the tip is moved, so the approach is a
    contact rather than a bond. The 1.35 A distance is below the 1.6 A default
    contact cutoff and above the C-C severe-overlap limit.
    """
    ring = ring_structure(5)
    positions = ring.get_positions()
    a5 = positions[0] + np.array([1.45, 0.0, 0.0])
    a6 = a5 + np.array([1.45, 0.0, 0.0])
    atoms = Atoms("C7", positions=np.vstack((positions, a5, a6)))
    atoms.set_array(KEY_ATOM_ID, np.asarray([f"a{i}" for i in range(7)], dtype=str))
    molecule = CrystalMolecule(atoms, check_pbc=False)
    molecule.get_graph()
    offset = (a5 - positions[2]) + np.array([0.0, 0.0, 1.6])
    coords = molecule.get_positions()
    coords[6] = positions[2] + 1.35 * offset / np.linalg.norm(offset)
    molecule.set_positions(coords)
    return molecule


@pytest.mark.parametrize(
    "policy_name", ["fixed", "scheduled", "bounded", "bounded_default"]
)
def test_bond_diagnostics_use_the_policy_target_with_signed_closure(policy_name):
    from molcrys_kit.operations.ring_conformation import _verify

    source = ring_structure(5)
    reference_lengths = bonds(source.positions, 5)
    target_lengths = reference_lengths + np.array([0.03, -0.02, 0.04, -0.05, 0.10])
    if policy_name == "fixed":
        policy = RingPolicy(range(5), angle_policy="free")
        target_lengths = reference_lengths
    else:
        bounds = tuple((length - 0.2, length + 0.2) for length in reference_lengths)
        policy = RingPolicy(
            range(5),
            bond_policy="bounded" if policy_name.startswith("bounded") else "scheduled",
            bond_bounds_A=bounds,
            bond_targets_A=target_lengths if policy_name == "bounded" else None,
            angle_policy="free",
        )
        if policy_name == "bounded_default":
            target_lengths = reference_lengths
    ring = build_ring_model(source, policy)
    original = ring.model.reference_state()
    values = original.as_array()
    values[ring.model.layout.slice_for(f"mode:{ring.mode_id}").start] += 0.08
    state = original.replace_values(values)
    positions = ring.model.forward(state)
    cp = ring.observable.value(GeometrySnapshot.from_state(ring.model, state))
    report = _verify(
        ring,
        state,
        cp,
        constraints=(),
        cp_tolerance=1e-6,
        target_bonds=target_lengths if policy_name == "scheduled" else None,
    )
    deviations = bonds(positions, 5) - target_lengths
    assert report.bond_length_rms_deviation_A == pytest.approx(
        np.sqrt(np.mean(deviations**2)), abs=1e-12
    )
    assert report.closure_residual_A == pytest.approx(deviations[-1], abs=1e-12)
    assert report.bond_length_rms_deviation_A > 1e-4
    assert abs(report.closure_residual_A) > 1e-4
    if policy_name in {"scheduled", "bounded"}:
        assert report.closure_residual_A < 0.0
    if policy_name.startswith("bounded"):
        assert report.passed
        assert report.max_bond_error_A == 0.0


def test_legacy_ring_verification_remains_constructible_and_exportable():
    from molcrys_kit.operations.kinematic_path import path_from_states
    from molcrys_kit.operations.ring_conformation import RingVerification, _frames

    legacy = RingVerification(True, 0.0, 0.0, None, (), {}, ())
    assert legacy.bond_length_rms_deviation_A is None
    assert legacy.closure_residual_A is None
    ring = build_ring_model(ring_structure(5), RingPolicy(range(5)))
    state = ring.model.reference_state()
    path = path_from_states(ring.model, (state, state))
    frames = _frames(path, (legacy, legacy))
    assert "kinematic_ring_bond_length_rms_deviation_A" not in frames[0].info
    assert "kinematic_ring_closure_residual_A" not in frames[0].info


@pytest.mark.parametrize("n", [5, 6, 7])
def test_set_ring_cp_amplitudes_preserves_all_bonds_and_input(n):
    source = ring_structure(n)
    original = source.positions.copy()
    target = -reference_cp(source, n)
    if n == 7:
        assert np.linalg.norm(target[:2]) > 0.1
        assert np.linalg.norm(target[2:]) > 0.05
    amplitudes, phases = cp_to_polar(n, target)
    result = set_ring_conformation(
        source, range(n), amplitudes, phases, return_result=True
    )
    assert result.accepted, result.message
    assert isinstance(result.structure, Atoms)
    assert result.structure is not source
    np.testing.assert_array_equal(source.positions, original)
    np.testing.assert_allclose(
        bonds(result.structure.positions, n), bonds(original, n), atol=1e-6
    )
    assert result.verification.max_cp_error_A <= 1e-6
    assert result.verification.max_bond_error_A <= 1e-6
    assert result.structure.info["kinematic_endpoint_scope"] == "observable_targets"
    assert result.structure.info["kinematic_certificate"] == "sampled"


def test_cp_only_continuation_rechecks_each_sample_and_exact_resample_count():
    source = ring_structure(6)
    target = -reference_cp(source, 6)
    result = interpolate_ring_conformation(
        source, None, range(6), 5, target_cp=target, return_result=True
    )
    assert result.accepted, result.message
    assert result.endpoint_scope == "observable_targets"
    assert result.validation.provenance["endpoint_scope"] == "observable_targets"
    assert result.certificate == "sampled"
    assert len(result.frames) == 5
    assert result.validation.check("scheduled_targets").passed
    for frame, check, progress in zip(
        result.frames, result.verifications, result.path.lambdas
    ):
        assert check.passed
        assert frame.info["kinematic_endpoint_scope"] == "observable_targets"
        np.testing.assert_allclose(
            frame.info["kinematic_ring_cp_target_A"],
            result.path.schedule.value(progress),
        )
        np.testing.assert_allclose(
            bonds(frame.positions, 6), bonds(source.positions, 6), atol=1e-6
        )
    resampled = resample_continuation(result.path, n_images=7, preserve_knots=False)
    assert len(resampled.states) == 7
    assert validate_kinematic_path(resampled).accepted


def test_public_chair_arc_uses_the_declared_cp_waypoint():
    count = 6
    angles = np.arange(count) * 2.0 * np.pi / count
    radius = 1.5 / (2.0 * np.sin(np.pi / count))
    points = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), 0.2 * np.cos(3 * angles))
    )
    source = Atoms("C6", positions=points)
    start = reference_cp(source, count)
    waypoint = np.array([np.linalg.norm(start), 0.0, 0.0])
    result = interpolate_ring_conformation(
        source,
        None,
        range(count),
        5,
        target_cp=-start,
        method="arc",
        waypoints=(waypoint,),
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    np.testing.assert_allclose(
        result.frames[2].info["kinematic_ring_cp_target_A"], waypoint, atol=1e-10
    )
    assert result.verifications[2].max_cp_error_A <= 1e-6
    assert all(check.passed for check in result.verifications)


def test_complete_endpoint_reconstructs_all_atoms_not_only_cp():
    source = ring_structure(6)
    target = source.copy()
    target.positions += np.array([0.8, 0.2, 0.1])
    result = interpolate_ring_conformation(
        source, target, range(6), 3, return_result=True
    )
    assert result.accepted, result.message
    assert result.endpoint_scope == "complete_structure"
    assert result.validation.provenance["endpoint_scope"] == "complete_structure"
    assert result.validation.check("endpoints").kind == "hard"
    assert result.validation.check("endpoints").passed
    assert result.validation.check("endpoint_cell").passed
    assert validate_kinematic_path(result.path).accepted
    assert result.verifications[0].max_endpoint_error_A <= 1e-6
    assert result.verifications[-1].max_endpoint_error_A <= 1e-6
    assert result.endpoint_fit is not None and result.endpoint_fit.accepted
    np.testing.assert_allclose(result.frames[0].positions, source.positions, atol=1e-6)
    np.testing.assert_allclose(result.frames[-1].positions, target.positions, atol=1e-6)
    assert all(
        frame.info["kinematic_endpoint_scope"] == "complete_structure"
        for frame in result.frames
    )


def test_fixed_path_reconstructs_distinct_equal_bond_ring_endpoints():
    source = ring_structure(6)
    target = source.copy()
    target.positions[:, 2] *= -1.0
    np.testing.assert_allclose(
        bonds(source.positions, 6), bonds(target.positions, 6), atol=1e-12
    )
    assert not np.allclose(source.positions, target.positions)
    result = interpolate_ring_conformation(
        source, target, range(6), 5, max_iterations=400, return_result=True
    )
    assert result.accepted, result.message
    assert result.endpoint_scope == "complete_structure"
    assert result.validation.check("endpoints").passed
    assert result.validation.check("scheduled_targets").passed
    assert validate_kinematic_path(result.path).accepted
    np.testing.assert_allclose(result.frames[0].positions, source.positions, atol=1e-6)
    np.testing.assert_allclose(result.frames[-1].positions, target.positions, atol=1e-6)
    for frame, verification in zip(result.frames, result.verifications):
        np.testing.assert_allclose(
            bonds(frame.positions, 6), bonds(source.positions, 6), atol=1e-6
        )
        assert verification.passed


def test_fixed_bond_endpoint_mismatch_is_rejected_before_continuation():
    source = ring_structure(6)
    target = source.copy()
    target.positions[0, 0] += 0.03
    with pytest.raises(RingEndpointMismatchError, match="fixed ring-bond"):
        interpolate_ring_conformation(source, target, range(6), 3)


def test_complete_endpoint_never_unfreezes_caller_restricted_root():
    source = ring_structure(6)
    target = source.copy()
    target.positions += np.array([0.8, 0.2, 0.1])
    active = build_ring_model(source, RingPolicy(range(6))).active_dofs()
    result = interpolate_ring_conformation(
        source, target, range(6), 3, active_dofs=active, return_result=True
    )
    assert not result.accepted
    assert not result.frames
    assert result.endpoint_fit is not None and not result.endpoint_fit.accepted
    assert result.verifications[-1].max_endpoint_error_A > 1e-6


def test_same_cp_is_not_accepted_when_an_attached_bond_cannot_match():
    source = ring_structure(6, branch=True)
    target = source.copy()
    target.positions[6, 0] += 0.05
    result = interpolate_ring_conformation(
        source, target, range(6), 3, return_result=True
    )
    assert not result.accepted
    assert result.certificate == "none"
    assert not result.frames
    assert result.endpoint_fit is not None
    assert result.verifications[-1].max_endpoint_error_A > 1e-6


def test_substituent_transport_and_declared_stereochemistry_are_verified():
    source = ring_structure(6, branch=True)
    source += Atoms("C", positions=[source.positions[6] + [1.45, 0.0, 0.0]])
    policy = RingPolicy(range(6), stereo_centers=(0,))
    target = -reference_cp(source, 6)
    result = set_ring_conformation(
        source, range(6), target_cp=target, policy=policy, return_result=True
    )
    assert result.accepted, result.message
    assert result.verification.stereo_measurements
    assert result.structure.info["kinematic_stereo_signs_verified"] is True
    assert (
        result.structure.info["kinematic_stereo_measurements"]
        == result.verification.stereo_measurements
    )
    assert all(
        measurement["units"] == ["dimensionless"]
        for measurement in result.verification.stereo_measurements.values()
    )
    assert np.linalg.norm(
        result.structure.positions[6] - result.structure.positions[0]
    ) == pytest.approx(
        np.linalg.norm(source.positions[6] - source.positions[0]), abs=1e-8
    )
    assert np.linalg.norm(
        result.structure.positions[7] - result.structure.positions[6]
    ) == pytest.approx(
        np.linalg.norm(source.positions[7] - source.positions[6]), abs=1e-8
    )


def test_four_neighbor_stereocenter_exports_all_guard_measurements():
    source = ring_structure(6, branch=True)
    source += Atoms("H", positions=[source.positions[0] + [0.0, 0.0, -1.09]])
    policy = RingPolicy(range(6), stereo_centers=(0,))
    result = set_ring_conformation(
        source,
        range(6),
        target_cp=reference_cp(source, 6),
        policy=policy,
        return_result=True,
    )
    assert result.accepted, result.message
    checks = result.verification.stereo_measurements
    assert len(checks) == 4
    assert all("_anchor" in name for name in checks)
    assert all(item["units"] == ["dimensionless"] for item in checks.values())
    assert result.structure.info["kinematic_stereo_measurements"] == checks


@pytest.mark.parametrize("crystal_frame", [False, True])
def test_export_keeps_reference_cip_scope_separate_from_geometry_guard(
    tmp_path, monkeypatch, crystal_frame
):
    from dataclasses import replace

    from ase.io import read, write

    import molcrys_kit.operations.ring_conformation as operation

    source = ring_structure(6, branch=True)
    if crystal_frame:
        source = MolecularCrystal(
            np.diag([20.0] * 3), [source], pbc=(False, False, False)
        )
    reference_checks = {
        "center0": {"declared": "R", "observed": "R", "status": "matched"},
        "center1": {"declared": "S", "observed": None, "status": "indeterminate"},
    }
    original_builder = operation.build_ring_model

    def build_with_reference_checks(*args, **kwargs):
        ring = original_builder(*args, **kwargs)
        model = replace(
            ring.model,
            provenance={
                **ring.model.provenance,
                "stereochemistry_verified": False,
                "reference_atom_cip_checks": reference_checks,
            },
        )
        return replace(ring, model=model)

    monkeypatch.setattr(operation, "build_ring_model", build_with_reference_checks)
    result = operation.set_ring_conformation(
        source,
        range(6),
        target_cp=reference_cp(source, 6),
        policy=RingPolicy(range(6), stereo_centers=(0,)),
        return_result=True,
    )
    assert result.accepted, result.message
    metadata = result.structure.metadata if crystal_frame else result.structure.info
    assert metadata["kinematic_stereo_signs_verified"] is True
    assert metadata["kinematic_stereochemistry_verified"] is False
    assert metadata["kinematic_reference_atom_cip_checks"] == reference_checks
    if not crystal_frame:
        filename = tmp_path / "ring.extxyz"
        write(filename, result.structure, format="extxyz")
        loaded = read(filename, format="extxyz")
        assert not loaded.info["kinematic_stereochemistry_verified"]
        assert loaded.info["kinematic_reference_atom_cip_checks"] == reference_checks
    metadata["kinematic_reference_atom_cip_checks"]["center0"]["declared"] = "S"
    assert reference_checks["center0"]["declared"] == "R"


def test_caller_anchor_is_preserved_during_cp_driven_ring_edit():
    from molcrys_kit.kinematics.constraints import FixedAtomsConstraint

    source = ring_structure(5)
    ring = build_ring_model(source, RingPolicy(range(5)))
    anchor = FixedAtomsConstraint((ring.atom_ids[0],), tolerance=1e-6)
    result = set_ring_conformation(
        source,
        range(5),
        target_cp=-reference_cp(source, 5),
        constraints=(anchor,),
        active_dofs=ring.active_dofs(include_root=True),
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    np.testing.assert_allclose(
        result.structure.positions[0], source.positions[0], atol=1e-6
    )
    assert any(
        report.name == "fixed_atoms" and not report.violated()
        for report in result.verification.constraint_reports
    )


def test_default_public_return_values_are_structure_and_frame_list():
    from molcrys_kit.structures.molecule import CrystalMolecule

    source = ring_structure(5)
    cp = reference_cp(source, 5)
    structure = set_ring_conformation(source, range(5), target_cp=cp)
    assert isinstance(structure, Atoms)
    assert structure is not source
    frames = interpolate_ring_conformation(source, source.copy(), range(5), 2)
    assert isinstance(frames, list) and len(frames) == 2
    assert all(isinstance(frame, Atoms) for frame in frames)
    molecule = CrystalMolecule(source, check_pbc=False)
    transformed = set_ring_conformation(molecule, range(5), target_cp=cp)
    assert isinstance(transformed, CrystalMolecule)


def test_planar_zero_cp_target_is_valid_without_phase_singularity():
    source = ring_structure(6)
    result = set_ring_conformation(
        source,
        range(6),
        target_amplitudes=[0.0, 0.0],
        target_phases=[0.0, np.nan],
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    assert result.verification.max_cp_error_A <= 1e-6
    np.testing.assert_allclose(
        bonds(result.structure.positions, 6), bonds(source.positions, 6), atol=1e-6
    )


def test_heterocycle_public_edit_preserves_composition_and_all_ring_bonds():
    source = ring_structure(5)
    source[0].symbol = "O"
    target = -reference_cp(source, 5)
    result = set_ring_conformation(
        source, range(5), target_cp=target, return_result=True
    )
    assert result.accepted, result.message
    assert result.structure.get_chemical_symbols() == source.get_chemical_symbols()
    np.testing.assert_allclose(
        bonds(result.structure.positions, 5), bonds(source.positions, 5), atol=1e-6
    )


def test_typed_unsaturated_ring_keeps_explicit_bond_order_on_export():
    from molcrys_kit.chemistry.models import (
        BondKind,
        ChemicalAtom,
        ChemicalBond,
        FiniteChemicalEntity,
    )

    source = ring_structure(5)
    source[0].symbol = "O"
    crystal = MolecularCrystal(np.diag([20.0] * 3), [source], pbc=(False, False, False))
    molecule = crystal.molecules[0]
    ids = tuple(map(str, molecule.arrays["mck_atom_id"]))
    molecule.chemical_entity = FiniteChemicalEntity(
        entity_id="typed_ring",
        atoms=tuple(
            ChemicalAtom(atom_id=atom_id, element=symbol)
            for atom_id, symbol in zip(ids, source.get_chemical_symbols())
        ),
        bonds=tuple(
            ChemicalBond(
                ids[index],
                ids[(index + 1) % 5],
                order=2.0 if index == 2 else 1.0,
                kind=BondKind.COVALENT,
                stereochemistry="Z" if index == 2 else None,
            )
            for index in range(5)
        ),
    )
    ring = build_ring_model(crystal, RingPolicy(range(5)))
    target = ring.observable.value(
        GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    )
    result = set_ring_conformation(
        crystal, range(5), target_cp=target, return_result=True
    )
    assert result.accepted, result.message
    output_entity = result.structure.molecules[0].chemical_entity
    assert output_entity is not None
    assert [bond.order for bond in output_entity.bonds] == [1.0, 1.0, 2.0, 1.0, 1.0]
    assert output_entity.bonds[2].stereochemistry == "Z"
    measurements = result.structure.metadata["kinematic_stereo_measurements"]
    bond_checks = {
        name: value
        for name, value in measurements.items()
        if name.startswith("bond_stereo_")
    }
    assert bond_checks
    assert all(value["units"] == ["dimensionless"] for value in bond_checks.values())


def test_periodic_crystal_export_keeps_cell_pbc_and_endpoint_scope():
    source = ring_structure(5)
    crystal = MolecularCrystal(
        np.diag([20.0, 21.0, 22.0]), [source], pbc=(True, True, True)
    )
    ring = build_ring_model(crystal, RingPolicy(range(5)))
    target = -ring.observable.value(
        GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    )
    result = set_ring_conformation(
        crystal, range(5), target_cp=target, return_result=True
    )
    assert result.accepted, result.message
    assert isinstance(result.structure, MolecularCrystal)
    np.testing.assert_allclose(result.structure.lattice, crystal.lattice)
    assert result.structure.pbc == crystal.pbc
    assert result.structure.metadata["kinematic_endpoint_scope"] == "observable_targets"
    assert result.structure.metadata[
        "kinematic_ring_bond_length_rms_deviation_A"
    ] == pytest.approx(result.verification.bond_length_rms_deviation_A, abs=1e-12)
    assert result.structure.metadata[
        "kinematic_ring_closure_residual_A"
    ] == pytest.approx(result.verification.closure_residual_A, abs=1e-12)


def test_periodic_full_endpoint_accepts_a_whole_cell_image_and_records_scope():
    source = ring_structure(5)
    source.positions += [4.0, 5.0, 6.0]
    lattice = np.diag([20.0, 21.0, 22.0])
    first = MolecularCrystal(lattice, [source], pbc=(True, True, True))
    moved = source.copy()
    moved.positions += lattice[0]
    last = MolecularCrystal(lattice, [moved], pbc=(True, True, True))
    result = interpolate_ring_conformation(first, last, range(5), 2, return_result=True)
    assert result.accepted, result.message
    assert result.endpoint_scope == "complete_structure"
    assert result.validation.check("endpoints").passed
    assert result.verifications[-1].max_endpoint_error_A < 1e-6
    assert all(
        frame.metadata["kinematic_endpoint_scope"] == "complete_structure"
        for frame in result.frames
    )
    assert validate_kinematic_path(result.path).accepted


def wrapped_substituted_endpoint():
    source = ring_structure(6, branch=True)
    source.positions += [8.0, 0.4, 6.0]
    source.set_cell(np.diag([10.0, 10.0, 18.0]))
    source.set_pbc((True, True, False))
    ring = build_ring_model(source, RingPolicy(range(6)))
    cp = ring.observable.value(
        GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    )
    endpoint = set_ring_conformation(source, range(6), target_cp=-cp)
    before = endpoint.positions.copy()
    endpoint.wrap()
    image_shifts = np.rint(
        (endpoint.positions - before) @ np.linalg.inv(source.cell.array)
    ).astype(int)
    assert np.unique(image_shifts, axis=0).shape[0] > 1
    assert not np.array_equal(image_shifts[0], image_shifts[6])
    return source, endpoint


def test_complete_endpoint_lifts_individually_wrapped_ring_and_substituent():
    from molcrys_kit.utils.lattice_mic import minimum_image_cartesian

    source, endpoint = wrapped_substituted_endpoint()
    result = interpolate_ring_conformation(
        source, endpoint, range(6), 3, return_result=True
    )
    assert result.accepted, result.message
    assert result.endpoint_scope == "complete_structure"
    assert result.validation.check("endpoints").passed
    assert result.validation.check("endpoint_cell").passed
    achieved = result.frames[-1].positions
    errors = [
        np.linalg.norm(
            minimum_image_cartesian(left - right, source.cell.array, source.pbc)
        )
        for left, right in zip(achieved, endpoint.positions)
    ]
    assert max(errors) <= 1e-6
    assert np.linalg.norm(achieved[6] - achieved[0]) == pytest.approx(
        np.linalg.norm(source.positions[6] - source.positions[0]), abs=1e-6
    )


def test_periodically_wrapped_endpoint_with_broken_branch_topology_is_rejected():
    source, endpoint = wrapped_substituted_endpoint()
    endpoint.positions[6] += [2.5, 0.0, 0.0]
    endpoint.wrap()
    with pytest.raises(RingEndpointMismatchError, match="topology"):
        interpolate_ring_conformation(source, endpoint, range(6), 3)


def test_complete_endpoint_rejects_nonzero_periodic_ring_winding():
    source = ring_structure(5)
    source.positions += [3.5, 7.0, 7.0]
    source.set_cell(np.diag([7.5, 15.0, 15.0]))
    source.set_pbc((True, False, False))
    endpoint = source.copy()
    endpoint.positions[:] = [[0.3 + 1.5 * i, 7.0, 7.0] for i in range(5)]
    with pytest.raises(RingEndpointMismatchError, match="winding"):
        interpolate_ring_conformation(source, endpoint, range(5), 3)


def test_full_endpoint_rejects_pbc_cell_and_element_mismatch():
    source = ring_structure(5)
    lattice = np.diag([20.0, 21.0, 22.0])
    first = MolecularCrystal(lattice, [source], pbc=(True, True, True))
    wrong_pbc = MolecularCrystal(lattice, [source], pbc=(True, True, False))
    with pytest.raises(RingEndpointMismatchError, match="PBC"):
        interpolate_ring_conformation(first, wrong_pbc, range(5), 2)
    wrong_cell = MolecularCrystal(
        np.diag([20.1, 21.0, 22.0]), [source], pbc=(True, True, True)
    )
    with pytest.raises(RingEndpointMismatchError, match="lattice"):
        interpolate_ring_conformation(first, wrong_cell, range(5), 2)
    wrong_element = source.copy()
    wrong_element[0].symbol = "N"
    with pytest.raises(RingEndpointMismatchError, match="element mismatch"):
        interpolate_ring_conformation(source, wrong_element, range(5), 2)


def test_full_endpoint_preserves_stable_identity_under_permuted_target_order():
    from molcrys_kit.constants.config import KEY_ATOM_ID

    source = ring_structure(5)
    source.set_array(KEY_ATOM_ID, np.array([f"atom{i}" for i in range(5)]))
    target = source[[2, 4, 0, 1, 3]]
    result = interpolate_ring_conformation(
        source, target, range(5), 2, return_result=True
    )
    assert result.accepted, result.message
    assert result.validation.check("endpoints").passed
    assert tuple(result.frames[-1].arrays[KEY_ATOM_ID]) == tuple(
        source.arrays[KEY_ATOM_ID]
    )
    np.testing.assert_allclose(result.frames[-1].positions, source.positions, atol=1e-6)


def test_failure_reports_and_unsupported_bond_policies_are_explicit():
    source = ring_structure(5)
    target = -reference_cp(source, 5)
    failed = set_ring_conformation(
        source, range(5), target_cp=target, max_iterations=0, return_result=True
    )
    assert not failed.accepted
    assert failed.structure is None
    assert failed.solver.status.value != "converged"
    with pytest.raises(RingConformationSolveError) as error:
        set_ring_conformation(source, range(5), target_cp=target, max_iterations=0)
    assert error.value.result.solver.status == failed.solver.status
    with pytest.raises(KinematicError, match="bond_targets_A"):
        set_ring_conformation(
            source,
            range(5),
            target_cp=target,
            policy=RingPolicy(
                range(5), bond_policy="scheduled", bond_bounds_A=((1.0, 2.0),) * 5
            ),
        )
    with pytest.raises(KinematicError, match="choose"):
        set_ring_conformation(
            source,
            range(5),
            target_cp=target,
            target_amplitudes=[0.1],
            target_phases=[0.0],
        )


def test_failed_solve_retains_evaluable_bond_diagnostics(monkeypatch):
    from molcrys_kit.kinematics.observables import DegenerateObservableError
    import molcrys_kit.operations.ring_conformation as operation

    source = ring_structure(5)
    reference_lengths = bonds(source.positions, 5)
    targets = reference_lengths + np.array([0.03, -0.02, 0.04, -0.05, 0.10])
    bounds = tuple((length - 0.2, length + 0.2) for length in reference_lengths)
    policy = RingPolicy(range(5), bond_policy="scheduled", bond_bounds_A=bounds)
    kwargs = {
        "target_cp": reference_cp(source, 5),
        "policy": policy,
        "bond_targets_A": targets,
        "max_iterations": 0,
        "return_result": True,
    }
    result = operation.set_ring_conformation(source, range(5), **kwargs)
    assert not result.solver.accepted and not result.accepted
    assert result.structure is None and result.verification is not None
    deviations = reference_lengths - targets
    assert result.verification.bond_length_rms_deviation_A == pytest.approx(
        np.sqrt(np.mean(deviations**2)), abs=1e-12
    )
    assert result.verification.closure_residual_A == pytest.approx(
        deviations[-1], abs=1e-12
    )

    def unavailable(*args, **kwargs):
        raise DegenerateObservableError("undefined observation")

    monkeypatch.setattr(operation, "_verify", unavailable)
    unavailable_result = operation.set_ring_conformation(source, range(5), **kwargs)
    assert unavailable_result.verification is None
    assert unavailable_result.structure is None and not unavailable_result.accepted
    assert unavailable_result.solver.status == result.solver.status
    assert unavailable_result.solver.message == result.solver.message

    def unexpected(*args, **kwargs):
        raise RuntimeError("unexpected test error")

    monkeypatch.setattr(operation, "_verify", unexpected)
    with pytest.raises(RuntimeError, match="unexpected test error"):
        operation.set_ring_conformation(source, range(5), **kwargs)


def test_set_rejects_severe_overlap_even_if_ik_and_graph_exclusion_pass():
    import networkx as nx

    from molcrys_kit.structures.molecule import CrystalMolecule

    points = np.array(
        [[0, 0, 0], [1.5, 0, 0], [0.1, 0, 0.02], [-0.5, 1.2, 0.1], [0.6, 1.3, -0.1]]
    )
    source = CrystalMolecule(Atoms("C5", positions=points), check_pbc=False)
    source._graph = nx.cycle_graph(5)
    policy = RingPolicy(range(5), angle_policy="free")
    ring = build_ring_model(source, policy)
    target = ring.observable.value(
        GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    )
    result = set_ring_conformation(
        source, range(5), target_cp=target, policy=policy, return_result=True
    )
    assert result.solver.accepted
    assert result.verification.passed
    assert result.validation.check("periodic_contact").passed
    assert not result.validation.check("severe_overlap").passed
    assert not result.accepted and result.structure is None
    with pytest.raises(RingConformationSolveError) as error:
        set_ring_conformation(source, range(5), target_cp=target, policy=policy)
    assert not error.value.result.validation.check("severe_overlap").passed


def test_scheduled_bonds_are_hard_targets_for_every_full_endpoint_sample():
    from io import StringIO

    from ase.io import read, write

    source = ring_structure(6)
    final = source.copy()
    final.positions[:, :2] *= 1.02
    first_bonds = bonds(source.positions, 6)
    last_bonds = bonds(final.positions, 6)
    bounds = tuple(
        (min(a, b) - 0.01, max(a, b) + 0.01) for a, b in zip(first_bonds, last_bonds)
    )
    policy = RingPolicy(range(6), bond_policy="scheduled", bond_bounds_A=bounds)
    result = interpolate_ring_conformation(
        source,
        final,
        range(6),
        3,
        policy=policy,
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    assert result.endpoint_scope == "complete_structure"
    assert result.validation.check("scheduled_targets").passed
    assert result.validation.check("endpoints").passed
    np.testing.assert_allclose(result.frames[-1].positions, final.positions, atol=1e-6)
    for index, (frame, verification) in enumerate(
        zip(result.frames, result.verifications)
    ):
        expected = (1.0 - index / 2.0) * first_bonds + (index / 2.0) * last_bonds
        np.testing.assert_allclose(bonds(frame.positions, 6), expected, atol=1e-6)
        np.testing.assert_allclose(
            frame.info["kinematic_ring_bond_targets_A"], expected, atol=1e-12
        )
        np.testing.assert_allclose(
            frame.info["kinematic_ring_cp_target_A"],
            result.path.schedule.value(index / 2.0)[:3],
            atol=1e-12,
        )
        assert frame.info["kinematic_ring_bond_policy"] == "scheduled"
        assert verification.bond_policy == "scheduled" and verification.passed
        deviations = bonds(frame.positions, 6) - expected
        assert verification.bond_length_rms_deviation_A == pytest.approx(
            np.sqrt(np.mean(deviations**2)), abs=1e-12
        )
        assert verification.closure_residual_A == pytest.approx(
            deviations[-1], abs=1e-12
        )
        assert frame.info["kinematic_ring_closure_residual_A"] == pytest.approx(
            deviations[-1], abs=1e-12
        )
    stream = StringIO()
    write(stream, result.frames, format="extxyz")
    stream.seek(0)
    restored = read(stream, index=":", format="extxyz")
    assert all(
        frame.info["kinematic_endpoint_scope"] == "complete_structure"
        for frame in restored
    )
    np.testing.assert_allclose(
        restored[-1].info["kinematic_ring_bond_targets_A"], last_bonds
    )


def test_scheduled_cp_only_requires_and_enforces_declared_bond_targets():
    source = ring_structure(5)
    first_bonds = bonds(source.positions, 5)
    targets = first_bonds * 1.01
    bounds = tuple((value - 0.05, value + 0.05) for value in first_bonds)
    policy = RingPolicy(range(5), bond_policy="scheduled", bond_bounds_A=bounds)
    cp = reference_cp(source, 5)
    result = set_ring_conformation(
        source,
        range(5),
        target_cp=cp,
        policy=policy,
        bond_targets_A=targets,
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    np.testing.assert_allclose(bonds(result.structure.positions, 5), targets, atol=1e-6)
    assert result.structure.info["kinematic_ring_bond_policy"] == "scheduled"
    assert result.validation.check("scheduled_targets").kind == "hard"
    assert result.validation.check("scheduled_targets").passed
    with pytest.raises(KinematicError, match="bond_targets_A"):
        set_ring_conformation(
            source,
            range(5),
            target_cp=cp,
            policy=policy,
            bond_targets_A=first_bonds * 2,
        )


def test_scheduled_bond_waypoint_is_respected_and_exported():
    source = ring_structure(5)
    initial = bonds(source.positions, 5)
    waypoint = initial * 1.01
    bounds = tuple((value - 0.05, value + 0.05) for value in initial)
    policy = RingPolicy(range(5), bond_policy="scheduled", bond_bounds_A=bounds)
    result = interpolate_ring_conformation(
        source,
        None,
        range(5),
        3,
        target_cp=reference_cp(source, 5),
        policy=policy,
        bond_targets_A=initial,
        bond_waypoints_A=(waypoint,),
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    np.testing.assert_allclose(
        bonds(result.frames[1].positions, 5), waypoint, atol=1e-6
    )
    np.testing.assert_allclose(
        result.frames[1].info["kinematic_ring_bond_targets_A"], waypoint, atol=1e-12
    )
    assert result.validation.check("scheduled_targets").passed


def test_bounded_bonds_apply_bounds_and_soft_stretch_regularization():
    source = ring_structure(5)
    first_bonds = bonds(source.positions, 5)
    bounds = tuple((value - 0.08, value + 0.08) for value in first_bonds)
    policy = RingPolicy(range(5), bond_policy="bounded", bond_bounds_A=bounds)
    result = set_ring_conformation(
        source,
        range(5),
        target_cp=-reference_cp(source, 5),
        policy=policy,
        bond_weight=2.5,
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    assert result.verification.bond_policy == "bounded"
    assert any(
        name.startswith("ring_stretch_") for name in result.solver.objective_values
    )
    soft = [
        report.name for report in result.solver.task_reports if report.mode == "soft"
    ]
    assert len(soft) == 10
    assert set(soft) == {f"ring_angle_{i}" for i in range(5)} | {
        f"ring_stretch_{i}" for i in range(5)
    }
    lengths = bonds(result.structure.positions, 5)
    assert np.all(lengths >= np.asarray(bounds)[:, 0] - 1e-6)
    assert np.all(lengths <= np.asarray(bounds)[:, 1] + 1e-6)
    assert result.structure.info["kinematic_ring_bond_policy"] == "bounded"
    assert result.structure.info["kinematic_ring_bond_weight"] == 2.5
    assert result.ring.policy.bond_weight == 2.5
    with pytest.raises(KinematicError, match="bond_weight"):
        set_ring_conformation(
            source,
            range(5),
            target_cp=reference_cp(source, 5),
            policy=policy,
            bond_weight=0,
        )


def test_bounded_path_accepts_a_distinct_full_endpoint_within_bond_bounds():
    from io import StringIO

    from ase.io import read, write

    source = ring_structure(5)
    target = source.copy()
    target.positions[:, :2] *= 1.01
    initial = bonds(source.positions, 5)
    bounds = tuple((value - 0.06, value + 0.06) for value in initial)
    policy = RingPolicy(range(5), bond_policy="bounded", bond_bounds_A=bounds)
    result = interpolate_ring_conformation(
        source,
        target,
        range(5),
        3,
        policy=policy,
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    assert result.endpoint_scope == "complete_structure"
    np.testing.assert_allclose(result.frames[-1].positions, target.positions, atol=1e-6)
    for frame, verification in zip(result.frames, result.verifications):
        actual = bonds(frame.positions, 5)
        assert np.all(actual >= np.asarray(bounds)[:, 0] - 1e-6)
        assert np.all(actual <= np.asarray(bounds)[:, 1] + 1e-6)
        assert verification.bond_policy == "bounded" and verification.passed
        assert frame.info["kinematic_ring_bond_policy"] == "bounded"
        deviations = actual - initial
        expected_rms = np.sqrt(np.mean(deviations**2))
        assert verification.bond_length_rms_deviation_A == pytest.approx(
            expected_rms, abs=1e-12
        )
        assert verification.closure_residual_A == pytest.approx(
            deviations[-1], abs=1e-12
        )
        assert verification.max_bond_error_A == 0.0
        assert frame.info[
            "kinematic_ring_bond_length_rms_deviation_A"
        ] == pytest.approx(expected_rms, abs=1e-12)
        assert frame.info["kinematic_ring_closure_residual_A"] == pytest.approx(
            deviations[-1], abs=1e-12
        )
    assert result.verifications[-1].bond_length_rms_deviation_A > 0.01
    assert result.verifications[-1].closure_residual_A > 0.01
    stream = StringIO()
    write(stream, result.frames, format="extxyz")
    stream.seek(0)
    images = read(stream, index=":", format="extxyz")
    for image, verification in zip(images, result.verifications):
        assert image.info[
            "kinematic_ring_bond_length_rms_deviation_A"
        ] == pytest.approx(verification.bond_length_rms_deviation_A, abs=1e-12)
        assert image.info["kinematic_ring_closure_residual_A"] == pytest.approx(
            verification.closure_residual_A, abs=1e-12
        )


def test_bounded_policy_defaults_are_preserved_without_double_weighting():
    source = ring_structure(5)
    initial = bonds(source.positions, 5)
    desired = initial * 1.005
    bounds = tuple((value - 0.08, value + 0.08) for value in initial)
    policy = RingPolicy(
        range(5),
        bond_policy="bounded",
        bond_bounds_A=bounds,
        bond_targets_A=desired,
        bond_weight=3.0,
    )
    result = set_ring_conformation(
        source,
        range(5),
        target_cp=reference_cp(source, 5),
        policy=policy,
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    assert result.ring.policy.bond_weight == 3.0
    np.testing.assert_allclose(
        result.structure.info["kinematic_ring_bond_targets_A"], desired
    )
    soft = [
        report.name for report in result.solver.task_reports if report.mode == "soft"
    ]
    assert len(soft) == 10 and len(set(soft)) == 10
    assert np.linalg.norm(
        bonds(result.structure.positions, 5) - desired
    ) < np.linalg.norm(initial - desired)


def test_bounded_full_path_keeps_exact_initial_structure_despite_soft_target():
    source = ring_structure(5)
    initial = bonds(source.positions, 5)
    desired = initial * 1.005
    bounds = tuple((value - 0.08, value + 0.08) for value in initial)
    policy = RingPolicy(
        range(5),
        bond_policy="bounded",
        bond_bounds_A=bounds,
        bond_targets_A=desired,
        bond_weight=3.0,
    )
    result = interpolate_ring_conformation(
        source,
        source.copy(),
        range(5),
        3,
        policy=policy,
        max_iterations=400,
        return_result=True,
    )
    assert result.accepted, result.message
    assert result.validation.check("endpoints").passed
    np.testing.assert_allclose(result.frames[0].positions, source.positions, atol=1e-6)
    np.testing.assert_allclose(result.frames[-1].positions, source.positions, atol=1e-6)


def test_ring_ops_bind_contact_policy_on_created_paths():
    """Caller contact screens are stored on new paths and survive export."""
    source = close_contact_ring()
    policy = ContactPolicy(excluded_atom_pairs=(("a2", "a6"),))
    target = reference_cp(source, 5)
    interpolated = interpolate_ring_conformation(
        source,
        None,
        range(5),
        3,
        target_cp=target,
        contact_screen=policy,
        return_result=True,
    )
    assert interpolated.accepted, interpolated.message
    assert interpolated.path is not None
    assert interpolated.path.contact_policy == policy
    assert (
        interpolated.validation.provenance["contact_screen"]["policy_origin"]
        == "caller"
    )
    exported = path_to_ase_images(interpolated.path)
    assert exported
    for frame in exported:
        assert frame.info["kinematic_contact_policy"] == policy.to_dict()
        assert frame.info["kinematic_contact_policy_origin"] == "path"
    resampled = resample_continuation(interpolated.path, n_images=4)
    assert resampled.contact_policy == policy
    carried = validate_kinematic_path(resampled)
    assert carried.accepted, carried.message
    assert carried.provenance["contact_screen"]["policy_origin"] == "path"
    defaulted = validate_kinematic_path(resampled, contact_screen=ContactPolicy())
    assert defaulted.accepted is False
    assert defaulted.provenance["contact_screen"]["policy_origin"] == "caller"
    assert defaulted.check("periodic_contact").passed is False

    set_result = set_ring_conformation(
        source,
        range(5),
        target_cp=target,
        contact_screen=policy,
        return_result=True,
    )
    assert set_result.accepted, set_result.message
    assert (
        set_result.validation.provenance["contact_screen"]["policy_origin"] == "caller"
    )
    assert set_result.structure is not None
    assert set_result.structure.info["kinematic_contact_policy"] == policy.to_dict()
    assert set_result.structure.info["kinematic_contact_policy_origin"] == "path"
