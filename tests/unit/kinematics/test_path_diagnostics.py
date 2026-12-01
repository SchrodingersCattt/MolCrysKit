"""Path validation and embedding diagnostics (M3).

Every fixture is a small hand-built structure, so the hard checks are
exercised on real forward kinematics: one rigid molecule, one molecule with a
single torsion joint, and a two-molecule periodic crystal in a 20 A cubic cell
whose molecules are 8 A apart. Constraint checks use a dummy constraint that
implements the published protocol inside this test module, so they never
depend on milestone M2.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation

from molcrys_kit.analysis.path_diagnostics import (
    CHECK_KIND_DIAGNOSTIC,
    CHECK_KIND_HARD,
    nearest_image_report,
    validate_kinematic_path,
)
from molcrys_kit.kinematics import (
    DecompositionPolicy,
    EndpointPolicy,
    KinematicModel,
    KinematicState,
    replace_root_pose,
    root_translation,
)
from molcrys_kit.kinematics.constraints import ConstraintKind
from molcrys_kit.kinematics.decomposition import CellPolicy
from molcrys_kit.kinematics.errors import KinematicError
from molcrys_kit.kinematics.tolerances import DEFAULT_TOLERANCES
from molcrys_kit.operations.kinematic_path import KinematicPath, interpolate_kinematic
from molcrys_kit.structures.crystal import MolecularCrystal

CELL_A = 20.0
MOLECULE_SEPARATION_A = 8.0


def zigzag(n_atoms: int = 4, length: float = 1.5, bend_deg: float = 35.0) -> np.ndarray:
    """Return a planar zig-zag carbon chain with bond lengths ``length``."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        step = length * np.array([np.cos(angle), np.sin(angle), 0.0])
        positions[index] = positions[index - 1] + step
    return positions


def straight_chain() -> np.ndarray:
    """Collinear carbons: the torsion rotates about the chain axis."""
    return np.column_stack([np.arange(4) * 1.5, np.zeros(4), np.zeros(4)])


def rigid_model() -> KinematicModel:
    """One rigid body with a single Cartesian root translation."""
    return KinematicModel.from_structure(
        Atoms("C4", positions=zigzag(4)),
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )


def joint_model() -> KinematicModel:
    """Two bodies joined by one torsion joint."""
    return KinematicModel.from_structure(Atoms("C4", positions=straight_chain()))


def zigzag_joint_model() -> KinematicModel:
    """Torsion joint whose atoms sit off the rotation axis."""
    return KinematicModel.from_structure(Atoms("C4", positions=zigzag(4)))


def periodic_model(*, with_cell: bool = False) -> KinematicModel:
    """Two molecules ``8 A`` apart in a periodically repeated 20 A cell."""
    lattice = np.diag([CELL_A, CELL_A, CELL_A])
    molecule = zigzag(4)
    crystal = MolecularCrystal(
        lattice,
        [
            Atoms("C4", positions=molecule),
            Atoms(
                "C4", positions=molecule + np.array([MOLECULE_SEPARATION_A, 0.0, 0.0])
            ),
        ],
        pbc=(True, True, True),
    )
    return KinematicModel.from_structure(
        crystal,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
        cell=CellPolicy() if with_cell else None,
    )


def root_block(model: KinematicModel, index: int = 0) -> slice:
    body_id = model.layout.roots[index].body_id
    return model.layout.slice_for(f"root:{body_id}")


def fractional_of(state: KinematicState, block: slice) -> np.ndarray:
    return np.array(state.values[block.start + 4 : block.start + 7], dtype=float)


def translated_root(
    model: KinematicModel, state: KinematicState, shift: np.ndarray, index: int = 0
) -> KinematicState:
    """Return ``state`` with one periodic root translated by ``shift`` in the cell."""
    block = root_block(model, index)
    body_id = model.layout.roots[index].body_id
    return replace_root_pose(
        state, model.layout, body_id, translation=fractional_of(state, block) + shift
    )


def two_sample_path(model: KinematicModel, start, stop, *, approximate=False, **kwargs):
    """Explicit two-sample path, built without re-fitting any frame."""
    return KinematicPath(
        model=model,
        states=(start, stop),
        lambdas=np.array([0.0, 1.0]),
        approximate=approximate,
        **kwargs,
    )


@dataclass(frozen=True)
class RootOffsetConstraint:
    """Dummy hard equality constraint on one Cartesian root translation.

    ``residual = t_root - target`` in Angstrom, one component per axis.
    """

    body_id: str
    target: np.ndarray
    tolerance: float = 1e-6
    name: str = "root_offset"

    @property
    def kind(self) -> ConstraintKind:
        return ConstraintKind.EQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return ("A", "A", "A")

    @property
    def tolerances(self) -> tuple[float, ...]:
        return (self.tolerance, self.tolerance, self.tolerance)

    def labels(self):
        return tuple(f"root_offset[{axis}]" for axis in "xyz")

    def residual(self, model: KinematicModel, state: KinematicState) -> np.ndarray:
        return root_translation(state, model.layout, self.body_id) - self.target

    def jacobian(self, model: KinematicModel, state: KinematicState):
        return None

    def describe(self) -> str:
        return f"root {self.body_id} offset from {self.target}"


@dataclass(frozen=True)
class BondLengthConstraint:
    """Dummy hard equality constraint on one Euclidean atom-pair distance."""

    atom_id_a: str
    atom_id_b: str
    target: float
    tolerance: float = 1e-6
    name: str = "bond_length"

    @property
    def kind(self) -> ConstraintKind:
        return ConstraintKind.EQUALITY

    @property
    def units(self) -> tuple[str, ...]:
        return ("A",)

    @property
    def tolerances(self) -> tuple[float, ...]:
        return (self.tolerance,)

    def labels(self):
        return (f"d({self.atom_id_a},{self.atom_id_b})",)

    def residual(self, model: KinematicModel, state: KinematicState) -> np.ndarray:
        positions = model.forward(state)
        left = positions[model.global_index(self.atom_id_a)]
        right = positions[model.global_index(self.atom_id_b)]
        return np.array([float(np.linalg.norm(left - right)) - self.target])

    def jacobian(self, model: KinematicModel, state: KinematicState):
        return None

    def describe(self) -> str:
        return f"bond length {self.atom_id_a}-{self.atom_id_b} = {self.target}"


# ── clean paths ──────────────────────────────────────────────────────


def test_clean_rigid_path_is_accepted_with_a_sampled_certificate():
    model = rigid_model()
    start = model.reference_state()
    stop = replace_root_pose(
        start,
        model.layout,
        model.layout.roots[0].body_id,
        translation=root_translation(start, model.layout, "body000")
        + np.array([0.4, -0.2, 0.0]),
    )
    path = interpolate_kinematic(model, start, stop, n_images=7)
    report = validate_kinematic_path(path)
    assert report.accepted
    assert report.status == "valid"
    assert report.certificate == "sampled"
    assert report.n_frames == path.n_frames == 7
    assert report.failures == ()
    for name in (
        "fk_finite",
        "proper_rotations",
        "cell_validity",
        "identity_preservation",
        "continuity",
        "periodic_contact",
    ):
        check = report.check(name)
        assert check.kind == CHECK_KIND_HARD
        assert check.passed
    assert report.check("proper_rotations").worst_value <= 1e-12
    assert report.check("periodic_contact").passed


def test_selected_checks_report_only_a_subset():
    model = rigid_model()
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    report = validate_kinematic_path(path, checks=["fk_finite"])
    assert [check.name for check in report.checks] == ["fk_finite"]
    assert not report.accepted and report.status == "incomplete"
    assert report.check("fk_finite").kind == CHECK_KIND_HARD
    assert report.provenance["requested_checks"] == ["fk_finite"]
    with pytest.raises(KeyError):
        report.check("continuity")


@pytest.mark.parametrize("name", ["not_a_check", "fk_finite ", "FK_FINITE"])
def test_unknown_check_names_raise(name: str):
    model = rigid_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    with pytest.raises(KinematicError):
        validate_kinematic_path(path, checks=[name])


def test_clean_periodic_path_is_accepted_and_reports_cell_and_contact():
    model = periodic_model(with_cell=True)
    start = model.reference_state()
    stop = translated_root(model, start, np.array([0.05, 0.05, 0.0]), index=1)
    path = interpolate_kinematic(model, start, stop, n_images=5)
    report = validate_kinematic_path(path)
    assert report.accepted
    assert report.certificate == "sampled"
    cell = report.check("cell_validity")
    assert cell.kind == CHECK_KIND_HARD and cell.passed
    assert cell.units == "A^3"
    assert cell.worst_value > 0.0
    assert "determinant" in cell.detail
    contact = report.check("periodic_contact")
    assert contact.passed
    assert contact.tolerance == pytest.approx(1.6, abs=1e-12)
    assert "including allowed periodic images" in contact.detail
    assert "sampled frames only" in contact.detail
    assert "A" == contact.units


def test_identity_preservation_detail_states_what_was_verified():
    model = periodic_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    check = validate_kinematic_path(path, checks=["identity_preservation"]).check(
        "identity_preservation"
    )
    assert check.kind == CHECK_KIND_HARD and check.passed
    assert check.worst_value == 0.0
    assert "structure_view" in check.detail
    assert "atom ids" in check.detail
    assert "2 components" in check.detail


def test_diagnostic_checks_never_reject_but_are_reported():
    model = zigzag_joint_model()
    start = model.reference_state()
    values = start.as_array()
    values[model.layout.slice_for("joint:joint000")] = 1.2
    path = two_sample_path(model, start, model.state_from_array(values))
    report = validate_kinematic_path(path)
    assert report.accepted
    spacing = report.check("spacing")
    assert spacing.kind == CHECK_KIND_DIAGNOSTIC and spacing.passed
    assert spacing.worst_value > 0.0
    assert "min" in spacing.detail and "median" in spacing.detail
    image = report.check("image_report")
    assert image.kind == CHECK_KIND_DIAGNOSTIC and image.passed
    assert "no periodic root" in image.detail


# ── constraints ──────────────────────────────────────────────────────


def test_constraint_violation_is_hard_and_names_the_worst_sample():
    model = rigid_model()
    start = model.reference_state()
    body_id = model.layout.roots[0].body_id
    anchor = root_translation(start, model.layout, body_id)
    stop = replace_root_pose(
        start, model.layout, body_id, translation=anchor + np.array([1.0, 0.0, 0.0])
    )
    path = interpolate_kinematic(model, start, stop, n_images=5)
    constraint = RootOffsetConstraint(body_id=body_id, target=anchor, tolerance=1e-6)
    report = validate_kinematic_path(path, constraints=[constraint])
    assert not report.accepted
    assert report.status == "invalid"
    assert [check.name for check in report.failures] == ["constraint_satisfaction"]
    check = report.check("constraint_satisfaction")
    assert check.kind == CHECK_KIND_HARD
    assert check.sample_index == path.n_frames - 1
    assert check.worst_value == pytest.approx(1.0, abs=1e-9)
    assert check.tolerance == pytest.approx(1e-6)
    assert check.units == "A"
    assert "root_offset" in check.detail


def test_satisfied_constraint_is_a_passing_hard_check_with_units():
    model = rigid_model()
    start = model.reference_state()
    stop = replace_root_pose(
        start,
        model.layout,
        model.layout.roots[0].body_id,
        translation=root_translation(start, model.layout, "body000")
        + np.array([0.0, 0.3, 0.0]),
    )
    path = interpolate_kinematic(model, start, stop, n_images=4)
    constraint = BondLengthConstraint(
        atom_id_a=model.atom_ids[0],
        atom_id_b=model.atom_ids[1],
        target=float(np.linalg.norm(model.positions[0] - model.positions[1])),
        tolerance=1e-6,
    )
    report = validate_kinematic_path(path, constraints=[constraint])
    check = report.check("constraint_satisfaction")
    assert check.kind == CHECK_KIND_HARD
    assert check.passed
    assert check.units == "A"
    assert check.tolerance == pytest.approx(1e-6)
    assert check.worst_value <= 1e-9
    assert report.accepted


def test_constraint_check_is_skipped_as_a_diagnostic_without_constraints():
    model = rigid_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    check = validate_kinematic_path(path).check("constraint_satisfaction")
    assert check.kind == CHECK_KIND_DIAGNOSTIC
    assert check.passed
    assert check.tolerance is None
    assert "skipped" in check.detail


def test_unevaluable_constraint_is_reported_not_raised():
    model = rigid_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    constraint = RootOffsetConstraint(
        body_id=model.layout.roots[0].body_id,
        target=root_translation(
            model.reference_state(), model.layout, model.layout.roots[0].body_id
        ),
    )
    object.__setattr__(constraint, "residual", _raise_not_implemented)
    report = validate_kinematic_path(path, constraints=[constraint])
    check = report.check("constraint_satisfaction")
    assert not check.passed
    assert not report.accepted
    assert "could not be evaluated" in check.detail


def _raise_not_implemented(*args, **kwargs):
    raise NotImplementedError("M2: constraints are implemented in milestone M2")


# ── periodic contact ─────────────────────────────────────────────────


def test_periodic_contact_reports_coincidence_instead_of_a_spike():
    model = periodic_model()
    start = model.reference_state()
    block = root_block(model, 1)
    body_id = model.layout.roots[1].body_id
    coincident = replace_root_pose(
        start, model.layout, body_id, translation=start.values[4:7]
    )
    assert np.array_equal(
        fractional_of(coincident, block), fractional_of(start, root_block(model, 0))
    )
    path = two_sample_path(model, start, coincident)
    report = validate_kinematic_path(path, checks=["periodic_contact"])
    check = report.check("periodic_contact")
    assert check.kind == CHECK_KIND_HARD
    assert not check.passed
    assert check.worst_value <= 1e-8
    assert check.sample_index == 1
    assert check.detail.startswith("coincidence")
    assert "m0:a0" in check.detail and "m1:a0" in check.detail
    assert "sampled frames only" in check.detail
    assert not report.accepted


def test_periodic_contact_rejects_an_overlap_that_is_not_coincident():
    model = periodic_model()
    start = model.reference_state()
    stop = translated_root(model, start, np.array([-0.16, 0.0, 0.0]), index=1)
    path = two_sample_path(model, start, stop)
    check = validate_kinematic_path(path, checks=["periodic_contact"]).check(
        "periodic_contact"
    )
    assert not check.passed
    assert check.worst_value < check.tolerance
    assert check.worst_value > 1e-8
    assert "closest screened pair" in check.detail
    assert "coincidence" not in check.detail


def test_contact_screen_override_raises_the_threshold():
    model = periodic_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    default = validate_kinematic_path(path, checks=["periodic_contact"])
    assert default.check("periodic_contact").passed
    strict = validate_kinematic_path(
        path, checks=["periodic_contact"], contact_screen={"min_separation_A": 6.0}
    )
    check = strict.check("periodic_contact")
    assert not check.passed
    assert check.tolerance == pytest.approx(6.0)
    assert "contact_screen['min_separation_A']" in check.detail


def test_contact_screen_override_can_widen_the_bond_exclusion():
    model = rigid_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    loosened = validate_kinematic_path(
        path,
        checks=["periodic_contact"],
        contact_screen={"graph_distance_exclusion": 0},
    ).check("periodic_contact")
    assert not loosened.passed
    assert loosened.worst_value == pytest.approx(1.5, abs=1e-9)
    assert "m0:a0-m0:a1" in loosened.detail


@pytest.mark.parametrize(
    "screen",
    [
        {"min_separation_A": 1.0, "unknown_key": 2},
        {"min_separation_A": -1.0},
        {"min_separation_A": float("nan")},
        {"graph_distance_exclusion": 1.5},
        {"graph_distance_exclusion": -1},
        "min_separation_A",
        object(),
    ],
)
def test_invalid_contact_screens_raise(screen):
    model = rigid_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    with pytest.raises(KinematicError):
        validate_kinematic_path(path, contact_screen=screen)


# ── continuity ───────────────────────────────────────────────────────


def test_continuity_fails_on_a_lattice_image_jump():
    model = periodic_model()
    start = model.reference_state()
    block = root_block(model, 1)
    jumped = translated_root(model, start, np.array([1.0, 0.0, 0.0]), index=1)
    path = KinematicPath(
        model=model, states=(start, jumped, start), lambdas=np.array([0.0, 0.5, 1.0])
    )
    report = validate_kinematic_path(path, checks=["continuity", "image_report"])
    check = report.check("continuity")
    assert check.kind == CHECK_KIND_HARD
    assert not check.passed
    assert check.units == "fractional"
    assert check.tolerance == pytest.approx(0.5)
    assert check.worst_value == pytest.approx(1.0)
    assert check.sample_index == 1
    assert "root" in check.detail
    assert not report.accepted
    image = report.check("image_report")
    assert image.kind == CHECK_KIND_DIAGNOSTIC
    assert image.worst_value == pytest.approx(1.0)
    assert image.sample_index == 1
    assert "largest shift relative to the reference state" in image.detail
    assert "1=(1, 0, 0)" in image.detail
    assert fractional_of(jumped, block)[0] == pytest.approx(
        fractional_of(start, block)[0] + 1.0
    )


def test_continuity_fails_on_a_torsion_branch_jump():
    model = joint_model()
    start = model.reference_state()
    block = model.layout.slice_for("joint:joint000")
    values = start.as_array()
    values[block] = 2.0 * np.pi
    jumped = model.state_from_array(values)
    path = two_sample_path(model, start, jumped)
    report = validate_kinematic_path(path, checks=["continuity"])
    check = report.check("continuity")
    assert not check.passed
    assert check.units == "rad"
    assert check.worst_value == pytest.approx(2.0 * np.pi)
    assert check.tolerance == pytest.approx(np.pi)
    assert check.sample_index == 1
    assert "joint000" in check.detail
    assert not report.accepted and report.status == "invalid"


def test_continuity_passes_on_a_lifted_torsion_path():
    model = joint_model()
    block = model.layout.slice_for("joint:joint000")
    values = model.reference_state().as_array()
    values[block] = 3.0
    start = model.state_from_array(values)
    values = start.as_array()
    values[block] = 3.5
    stop = model.state_from_array(values)
    path = interpolate_kinematic(model, start, stop, n_images=5)
    check = validate_kinematic_path(path, checks=["continuity"]).check("continuity")
    assert check.passed
    assert check.worst_value <= 0.5 * (3.5 - 3.0) + 1e-12
    assert check.tolerance == pytest.approx(np.pi)


# ── finiteness and state size ────────────────────────────────────────


def test_huge_but_finite_values_are_reported_not_rejected():
    model = rigid_model()
    start = model.reference_state()
    block = root_block(model, 0)
    values = start.as_array()
    values[block.start + 4 : block.start + 7] += 1e10
    path = two_sample_path(model, start, model.state_from_array(values))
    report = validate_kinematic_path(path, checks=["fk_finite"])
    check = report.check("fk_finite")
    assert check.passed
    assert check.worst_value > 1e9
    assert not report.accepted and report.status == "incomplete"


def test_non_finite_forward_kinematics_fails_the_finite_check():
    model = periodic_model(with_cell=True)
    start = model.reference_state()
    values = start.as_array()
    values[model.layout.slice_for("cell")] = 800.0
    broken = KinematicState(values)
    path = two_sample_path(model, start, broken)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        report = validate_kinematic_path(path, checks=["fk_finite"])
    check = report.check("fk_finite")
    assert check.kind == CHECK_KIND_HARD
    assert not check.passed
    assert check.sample_index == 1
    assert "non-finite" in check.detail
    assert not report.accepted and report.status == "invalid"


def test_mismatched_state_size_raises():
    model = rigid_model()
    other = joint_model().reference_state()
    path = KinematicPath(
        model=model,
        states=(other, other),
        lambdas=np.array([0.0, 1.0]),
    )
    with pytest.raises(KinematicError):
        validate_kinematic_path(path)


@pytest.mark.parametrize(
    "broken",
    [
        object(),
        SimpleNamespace(model=rigid_model(), states=(), lambdas=np.array([0.0, 1.0])),
        SimpleNamespace(
            model=rigid_model(),
            states=(rigid_model().reference_state(), rigid_model().reference_state()),
            lambdas=np.array([0.5, 0.5]),
        ),
        SimpleNamespace(
            model=rigid_model(),
            states=(rigid_model().reference_state(), rigid_model().reference_state()),
            lambdas=np.array([0.0, 1.5]),
        ),
    ],
)
def test_paths_without_a_usable_structure_raise(broken):
    with pytest.raises(KinematicError):
        validate_kinematic_path(broken)


def test_duck_typed_path_is_accepted():
    model = rigid_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    duck = SimpleNamespace(model=path.model, states=path.states, lambdas=path.lambdas)
    report = validate_kinematic_path(duck, checks=["fk_finite", "continuity"])
    assert not report.accepted and report.status == "incomplete"
    assert report.provenance["path_source"] == "unknown"
    assert report.provenance["branch_policy"] == "unknown"


# ── embeddings ───────────────────────────────────────────────────────


def test_nearest_image_report_of_the_reference_is_zero():
    model = periodic_model()
    report = nearest_image_report(model.reference_state(), model)
    assert set(report) == {"body000", "body001"}
    assert all(shift == (0, 0, 0) for shift in report.values())


def test_nearest_image_report_floors_the_unwrapped_translation():
    model = periodic_model()
    start = model.reference_state()
    moved = translated_root(model, start, np.array([1.3, -0.2, 2.4]), index=1)
    report = nearest_image_report(moved, model)
    assert report["body000"] == (0, 0, 0)
    assert report["body001"] == (1, -1, 2)
    reference = nearest_image_report(start, model)
    assert report["body001"] != reference["body001"]


def test_nearest_image_report_requires_a_matching_state():
    model = periodic_model()
    with pytest.raises(KinematicError):
        nearest_image_report(joint_model().reference_state(), model)


def test_nearest_image_report_is_empty_without_a_lattice():
    model = rigid_model()
    assert nearest_image_report(model.reference_state(), model) == {}


# ── endpoints ────────────────────────────────────────────────────────


def rigid_pair_model():
    """Strict rigid pair model whose endpoints differ by a pure translation."""
    initial = Atoms("C4", positions=zigzag(4))
    final = initial.copy()
    final.set_positions(initial.get_positions() + np.array([0.3, 0.0, 0.0]))
    return KinematicModel.from_structure_pair(
        initial, final, decomposition=DecompositionPolicy(rotatable_policy="none")
    )


def hinge_pair_endpoints():
    """Initial/final pair: a torsion hinge plus an isotropic shape change.

    The pair is exactly representable by the one-joint/one-mode model that
    :func:`hinge_pair_model` builds, so a correctly fitted path reaches both
    targets inside ``fit_position_A``.
    """
    initial = Atoms("C4", positions=zigzag(4))
    positions = initial.get_positions()
    axis = positions[2] - positions[1]
    axis = axis / np.linalg.norm(axis)
    centroid = positions[[2, 3]].mean(axis=0)
    target = positions.copy()
    target[[2, 3]] = centroid + 1.03 * (positions[[2, 3]] - centroid)
    rotation = Rotation.from_rotvec(axis * np.radians(55.0)).as_matrix()
    target[[2, 3]] = (target[[2, 3]] - positions[1]) @ rotation.T + positions[1]
    return initial, Atoms("C4", positions=target)


def hinge_pair_model():
    """Bounded-flexibility pair model with one joint and one shape mode."""
    initial, final = hinge_pair_endpoints()
    return KinematicModel.from_structure_pair(initial, final)


def approximate_pair_model():
    """Explicitly approximate pair model: one rigid body, no shape mode."""
    initial, final = hinge_pair_endpoints()
    return KinematicModel.from_structure_pair(
        initial,
        final,
        decomposition=DecompositionPolicy(rotatable_policy="none"),
        flexibility="approximate",
    )


def test_endpoints_check_is_hard_for_a_strict_rigid_model():
    model = rigid_pair_model()
    assert model.endpoint_policy is EndpointPolicy.STRICT_RIGID
    assert set(model.pair_targets) == {"initial", "final"}
    start = model.reference_state()
    body_id = model.layout.roots[0].body_id
    stop = replace_root_pose(
        start,
        model.layout,
        body_id,
        translation=root_translation(start, model.layout, body_id)
        + np.array([0.3, 0.0, 0.0]),
    )
    path = two_sample_path(model, start, stop)
    report = validate_kinematic_path(path, checks=["endpoints", "fk_finite"])
    check = report.check("endpoints")
    assert check.kind == CHECK_KIND_HARD
    assert check.passed
    assert check.units == "A"
    assert check.tolerance == pytest.approx(DEFAULT_TOLERANCES.fit_position_A)
    assert check.worst_value <= 1e-12
    assert "initial" in check.detail and "final" in check.detail
    assert not report.accepted and report.status == "incomplete"


def test_endpoints_check_rejects_a_mismatched_strict_endpoint():
    model = rigid_pair_model()
    start = model.reference_state()
    body_id = model.layout.roots[0].body_id
    stop = replace_root_pose(
        start,
        model.layout,
        body_id,
        translation=root_translation(start, model.layout, body_id)
        + np.array([0.2, 0.0, 0.0]),
    )
    report = validate_kinematic_path(
        two_sample_path(model, start, stop), checks=["endpoints"]
    )
    check = report.check("endpoints")
    assert not check.passed
    assert check.worst_value == pytest.approx(0.1, abs=1e-9)
    assert check.tolerance == pytest.approx(DEFAULT_TOLERANCES.fit_position_A)
    assert [failure.name for failure in report.failures] == ["endpoints"]
    assert not report.accepted


def test_endpoints_check_is_hard_for_a_bounded_flexibility_model():
    """A bounded-flexibility model promises accurate endpoints under its model.

    This replaces the earlier expectation that every non-rigid policy was a
    pure diagnostic: the epic contract makes endpoint accuracy hard for
    ``strict_rigid`` *and* ``bounded_flexibility``, and only an explicitly
    ``bounded_approximation`` model is reported without rejection.
    """
    initial, final = hinge_pair_endpoints()
    model = hinge_pair_model()
    assert model.endpoint_policy is EndpointPolicy.BOUNDED_FLEXIBILITY
    start = model.fit(initial, strict=True)
    stop = model.fit(final, strict=True)
    assert start.accepted is True and stop.accepted is True
    path = interpolate_kinematic(model, start.state, stop.state, n_images=5)
    report = validate_kinematic_path(path, checks=["endpoints"])
    check = report.check("endpoints")
    assert check.kind == CHECK_KIND_HARD
    assert check.passed
    assert check.units == "A"
    assert check.tolerance == pytest.approx(DEFAULT_TOLERANCES.fit_position_A)
    assert check.worst_value <= DEFAULT_TOLERANCES.fit_position_A
    assert "bounded_flexibility" in check.detail
    assert "initial" in check.detail and "final" in check.detail
    assert "worst endpoint" in check.detail
    assert not report.accepted and report.status == "incomplete"


def test_endpoints_check_rejects_a_bounded_flexibility_path_that_ignores_the_mode():
    model = hinge_pair_model()
    start = model.reference_state()
    report = validate_kinematic_path(
        two_sample_path(model, start, start), checks=["endpoints"]
    )
    check = report.check("endpoints")
    expected = float(
        np.linalg.norm(model.forward(start) - model.pair_targets["final"], axis=1).max()
    )
    assert expected > DEFAULT_TOLERANCES.fit_position_A
    assert check.kind == CHECK_KIND_HARD
    assert not check.passed
    assert check.units == "A"
    assert check.tolerance == pytest.approx(DEFAULT_TOLERANCES.fit_position_A)
    assert check.worst_value == pytest.approx(expected, rel=1e-9)
    assert check.sample_index == 1
    assert "worst endpoint final at sample 1" in check.detail
    assert [failure.name for failure in report.failures] == ["endpoints"]
    assert not report.accepted


def test_endpoints_check_is_diagnostic_only_for_an_approximate_model():
    initial, final = hinge_pair_endpoints()
    model = approximate_pair_model()
    assert model.endpoint_policy is EndpointPolicy.BOUNDED_APPROXIMATION
    start = model.fit(initial)
    stop = model.fit(final)
    assert start.accepted is True
    assert stop.accepted is True and stop.approximate is True
    report = validate_kinematic_path(
        two_sample_path(model, start.state, stop.state), checks=["endpoints"]
    )
    check = report.check("endpoints")
    expected = float(
        np.linalg.norm(
            model.forward(stop.state) - model.pair_targets["final"], axis=1
        ).max()
    )
    assert expected > DEFAULT_TOLERANCES.fit_position_A
    assert check.kind == CHECK_KIND_DIAGNOSTIC
    assert check.passed
    assert check.tolerance is None
    assert check.worst_value == pytest.approx(expected, rel=1e-9)
    assert check.sample_index == 1
    assert "bounded_approximation" in check.detail
    assert "actual reconstructed endpoints" in check.detail
    assert "never snapped" in check.detail
    assert not report.accepted and report.status == "incomplete"


def test_endpoints_check_reports_missing_pair_targets():
    model = rigid_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    check = validate_kinematic_path(path, checks=["endpoints"]).check("endpoints")
    assert check.kind == CHECK_KIND_DIAGNOSTIC
    assert check.passed
    assert check.worst_value == 0.0
    assert "no mapped pair targets" in check.detail


# ── approximate paths and reporting ──────────────────────────────────


def test_approximate_path_is_labelled_and_reported():
    model = rigid_model()
    start = model.reference_state()
    stop = replace_root_pose(
        start,
        model.layout,
        model.layout.roots[0].body_id,
        translation=root_translation(start, model.layout, "body000")
        + np.array([0.1, 0.0, 0.0]),
    )
    path = two_sample_path(
        model,
        start,
        stop,
        approximate=True,
        actual_endpoints={
            "initial": model.forward(start),
            "final": model.forward(stop),
        },
        endpoint_residuals={"initial": 0.0, "final": 0.031},
    )
    report = validate_kinematic_path(path)
    check = report.check("approximate_endpoints")
    assert check.kind == CHECK_KIND_HARD
    assert not check.passed
    assert check.worst_value == pytest.approx(0.031)
    assert "not the original targets" in check.detail
    assert "'final': 0.031" in check.detail
    assert not report.accepted
    assert report.status == "incomplete"
    assert report.provenance["path_approximate"] is True
    assert report.provenance["approximate_endpoint_residual_verification"] == {
        "initial": "declared_only",
        "final": "declared_only",
    }


def test_approximate_endpoints_check_is_absent_by_default():
    model = rigid_model()
    path = two_sample_path(model, model.reference_state(), model.reference_state())
    names = [check.name for check in validate_kinematic_path(path).checks]
    assert "approximate_endpoints" not in names
    assert "endpoints" in names


def test_to_dict_and_summary_round_trip():
    model = periodic_model(with_cell=True)
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    report = validate_kinematic_path(path)
    data = report.to_dict()
    assert data["accepted"] == report.accepted
    assert data["status"] == report.status == "valid"
    assert data["certificate"] == report.certificate == "sampled"
    assert data["n_frames"] == report.n_frames == path.n_frames
    assert data["failures"] == [check.name for check in report.failures] == []
    assert [entry["name"] for entry in data["checks"]] == [
        check.name for check in report.checks
    ]
    for entry, check in zip(data["checks"], report.checks):
        assert entry["kind"] == check.kind
        assert entry["passed"] == check.passed
        assert entry["worst_value"] == check.worst_value
        assert entry["units"] == check.units
        assert entry["tolerance"] == check.tolerance
        assert entry["sample_index"] == check.sample_index
        assert entry["detail"] == check.detail
    summary = report.summary()
    assert "PathValidationReport(accepted=True, status=valid" in summary
    assert "certificate=sampled" in summary
    for check in report.checks:
        assert check.name in summary


def test_provenance_records_tolerances_screen_and_independence():
    model = periodic_model()
    path = interpolate_kinematic(
        model, model.reference_state(), model.reference_state(), n_images=3
    )
    provenance = validate_kinematic_path(path).provenance
    assert provenance["certificate"] == "sampled"
    assert provenance["tolerance_classes"]["fit_position_A"] == pytest.approx(
        DEFAULT_TOLERANCES.fit_position_A
    )
    assert provenance["tolerance_classes"]["constraint_angle_rad"] == pytest.approx(
        DEFAULT_TOLERANCES.constraint_angle_rad
    )
    screen = provenance["contact_screen"]
    assert screen["min_separation_A"] == pytest.approx(1.6)
    assert screen["graph_distance_exclusion"] == 3
    assert screen["source"] == "Kinematics contact constant"
    assert provenance["branch_policy"] == "shortest"
    assert provenance["path_source"] == "direct"
    assert provenance["model_policy"] == model.endpoint_policy.value
    assert "re-evaluated" in provenance["independence"]
    assert provenance["coincidence_tolerance_A"] == pytest.approx(1e-8)
