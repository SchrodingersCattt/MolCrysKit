"""Rigid-hinged and ring-closure kinematic workflows in one script.

The script builds two geometry-only examples from hand-made coordinates:

1. a hinged two-fragment structure whose endpoint pair needs one bounded local
   shape mode (the standard pair workflow), and
2. a six-membered ring whose closure bond is cut explicitly, so that the ring
   pucker is a kinematic degree of freedom and ring closure becomes an explicit
   constraint that both fitting and path optimisation must satisfy.

It prints the honest verdicts: a direct path that violates closure is refused,
and the constrained solve that repairs it is reported with the achieved
residuals. No chemistry-specific distance, phase sequence or energy barrier is
assumed anywhere.

Run:  python examples/kinematic_ring_example.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # run directly from a checkout
    sys.path.insert(0, str(REPO_ROOT))

from ase import Atoms  # noqa: E402

from molcrys_kit.analysis import validate_kinematic_path  # noqa: E402
from molcrys_kit.kinematics import (  # noqa: E402
    DecompositionPolicy,
    KinematicModel,
    apply_tangent,
    ring_closure_constraints,
    tangent_slices,
    tangent_size,
)
from molcrys_kit.operations import interpolate_kinematic  # noqa: E402


def zigzag(n_atoms: int = 4, length: float = 1.5) -> np.ndarray:
    """A short carbon-like chain with well-defined bond geometry."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        positions[index] = positions[index - 1] + np.array(
            [length, 0.0, 0.0 if index % 2 else 0.6 * length]
        )
    return positions


def ring_positions(n_atoms: int = 6, length: float = 1.5) -> np.ndarray:
    """A regular planar polygon, so every ring angle is defined."""
    radius = length / (2.0 * np.sin(np.pi / n_atoms))
    angles = np.linspace(0.0, 2.0 * np.pi, n_atoms, endpoint=False)
    return np.column_stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.zeros(n_atoms)]
    )


def hinged_pair() -> tuple[Atoms, Atoms]:
    """Parent fragment plus a child fragment rotated about its attachment bond."""
    initial = Atoms("C4", positions=zigzag(4))
    positions = initial.get_positions()
    axis = positions[2] - positions[1]
    axis = axis / np.linalg.norm(axis)
    centroid = positions[[2, 3]].mean(axis=0)
    target = positions.copy()
    target[[2, 3]] = centroid + 1.02 * (positions[[2, 3]] - centroid)
    angle = np.radians(50.0)
    rotation = (
        np.eye(3)
        + np.sin(angle)
        * np.array(
            [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
        )
        + (1.0 - np.cos(angle)) * (np.outer(axis, axis) - np.eye(3))
    )
    target[[2, 3]] = (target[[2, 3]] - positions[1]) @ rotation.T + positions[1]
    final = Atoms("C4", positions=target)
    return initial, final


def open_ring_model() -> KinematicModel:
    """Six-ring with one explicitly cut bond, so the pucker is a joint."""
    ring = Atoms("C6", positions=ring_positions(6))
    return KinematicModel.from_structure(
        ring,
        decomposition=DecompositionPolicy(
            rotatable_policy="all_bridges",
            keep_rings_rigid=False,
            force_joints=(("m0:a0", "m0:a1"),),
        ),
    )


def hinged_workflow() -> None:
    initial, final = hinged_pair()
    model = KinematicModel.from_structure_pair(initial, final)
    print("hinged pair: policy =", model.endpoint_policy.value)
    print(
        "  bodies =",
        len(model.bodies),
        "joints =",
        len(model.joints),
        "modes =",
        len(model.modes),
    )
    for label, structure in (("initial", initial), ("final", final)):
        result = model.fit(structure, strict=True)
        print(
            f"  {label} fit: accepted={result.accepted} "
            f"max residual={result.residuals.max_atom_A:.3e} A "
            f"status={result.status.value}"
        )
    start = model.fit(initial, strict=True)
    stop = model.fit(final, strict=True)
    path = interpolate_kinematic(model, start.state, stop.state, n_images=7)
    report = validate_kinematic_path(path)
    print(
        "  direct path:",
        f"accepted={report.accepted}",
        f"frames={report.n_frames}",
        f"certificate={report.certificate}",
    )


def closure_sensitivity(model: KinematicModel, constraint, reference):
    """First-order sensitivity of each closure residual to each joint."""
    slices = tangent_slices(model)
    step_size = 1e-6
    rows = []
    for joint in model.joints:
        start = slices[f"joint:{joint.joint_id}"].start
        step = np.zeros(tangent_size(model))
        step[start] = 1.0
        plus = constraint.residual(
            model, apply_tangent(model, reference, step, scale=step_size)
        )
        minus = constraint.residual(
            model, apply_tangent(model, reference, step, scale=-step_size)
        )
        rows.append((plus - minus) / (2.0 * step_size))
    return np.column_stack(rows) if rows else np.zeros((constraint.size, 0))


def ring_workflow() -> None:
    model = open_ring_model()
    (closure,) = ring_closure_constraints(model, model.atom_ids)
    reference = model.reference_state()
    print("ring: bodies =", len(model.bodies), "joints =", len(model.joints))
    print("  forced cut =", model.closure_edges, "closure units =", closure.units)
    print(
        "  closure residual at the reference:",
        np.array2string(closure.residual(model, reference), precision=3),
        "(cut length A, two cut angles rad)",
    )

    sensitivity = closure_sensitivity(model, closure, reference)
    print(
        "  closure sensitivity d(residual)/d(joint) at the reference:",
        np.array2string(sensitivity, precision=3),
    )
    probe = 0.1
    joint_block = tangent_slices(model)[f"joint:{model.joints[0].joint_id}"].start
    probe_step = np.zeros(tangent_size(model))
    probe_step[joint_block] = probe
    second_order = closure.residual(model, apply_tangent(model, reference, probe_step))
    print(
        f"  residual at a {probe:.2f} rad joint rotation:",
        np.array2string(second_order, precision=4),
        "-> the planar reference is a stationary (first-order flat) geometry of the",
    )
    print(
        "  closure set, so a pucker is second-order and needs a declared flexible",
        "parameterisation or the ring-specific solver tracked in #118.",
    )

    joint_block = tangent_slices(model)[f"joint:{model.joints[0].joint_id}"].start
    step = np.zeros(tangent_size(model))
    step[joint_block] = 0.35
    pucked = apply_tangent(model, reference, step)
    print(
        "  closure residual after a joint rotation:",
        np.array2string(closure.residual(model, pucked), precision=3),
    )

    direct = interpolate_kinematic(
        model, reference, pucked, n_images=5, constraints=(closure,)
    )
    report = validate_kinematic_path(direct, constraints=direct.constraints)
    check = report.check("constraint_satisfaction")
    print(
        "  direct path:",
        f"accepted={report.accepted}",
        f"worst closure residual {check.worst_value:.3e} {check.units}",
        f"(tol {check.tolerance:.1e})",
    )

    # A closure-compatible target: a rigid motion of the whole ring keeps the
    # cut-bond length and both cut angles exact, so the same constraint set
    # accepts the path.
    rigid = reference.as_array()
    rigid[0:4] = [np.cos(0.2), 0.0, 0.0, np.sin(0.2)]
    rigid_state = model.state_from_array(rigid)
    rigid_path = interpolate_kinematic(
        model, reference, rigid_state, n_images=5, constraints=(closure,)
    )
    rigid_report = validate_kinematic_path(
        rigid_path, constraints=rigid_path.constraints
    )
    print(
        "  closure-preserving rigid path:",
        f"accepted={rigid_report.accepted}",
        f"worst closure residual {rigid_report.check('constraint_satisfaction').worst_value:.3e}",
    )

    # A closure-violating target is reported as infeasible, with the achieved
    # residuals - never silently snapped onto the closure set.
    fit = model.fit(
        (model.atom_ids, model.forward(pucked)),
        strict=False,
        constraints=(closure,),
    )
    violated = [report.violated() for report in fit.constraint_reports]
    worst = (
        max(report.worst()[1] for report in fit.constraint_reports)
        if fit.constraint_reports
        else float("nan")
    )
    print(
        "  projected fit of a closure-violating target:",
        f"status={fit.status.value}",
        f"max position residual={fit.residuals.max_atom_A:.3e} A",
        f"closure violated={violated}",
        f"worst closure residual={worst:.3e}",
    )
    print("   reason:", fit.reason)
    print(
        "   the projection reaches closure and reports the positional price it paid;",
        "no state is snapped and no status is claimed without a residual.",
    )
    print(
        "  a local solver cannot prove infeasibility; a pucker needs the ring",
        "solver in #118 or an explicit flexible coordinate.",
    )


def main() -> None:
    print("MolCrysKit kinematic examples (geometry only, no chemistry or dynamics)")
    hinged_workflow()
    ring_workflow()


if __name__ == "__main__":
    main()
