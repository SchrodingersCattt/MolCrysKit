"""Interpolate a pair-derived kinematic path and report its trajectory.

The structure, the two endpoints and the local deformation are synthetic and
geometric only. The script reports coordinates, fit residuals and validation
checks; it does not claim a mechanism, an energy or a barrier.
"""

import sys
from pathlib import Path

# Run this script from a checkout without installing the package first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ase import Atoms
from scipy.spatial.transform import Rotation

from molcrys_kit.analysis import describe_trajectory, validate_kinematic_path
from molcrys_kit.kinematics import DecompositionPolicy, KinematicModel
from molcrys_kit.operations import interpolate_kinematic
from molcrys_kit.structures.crystal import MolecularCrystal

#: Triclinic cell, so the periodic roots use non-orthogonal fractional images.
CELL = np.array(
    [[18.0, 0.0, 0.0], [2.0, 17.0, 0.0], [1.0, 2.0, 19.0]],
    dtype=float,
)
SECOND_MOLECULE_OFFSET = np.array([8.0, 7.0, 6.0])


def zigzag(n_atoms=4, length=1.5, bend_deg=35.0):
    """Return a planar zig-zag carbon chain with ``length`` bonds."""
    positions = np.zeros((n_atoms, 3), dtype=float)
    for index in range(1, n_atoms):
        angle = np.radians(bend_deg if index % 2 else -bend_deg)
        positions[index] = positions[index - 1] + length * np.array(
            [np.cos(angle), np.sin(angle), 0.0]
        )
    return positions


def build_endpoints():
    """Return the two synthetic crystal endpoints of one articulated motion."""
    molecule = zigzag()
    first = Atoms("C4", positions=molecule)
    second = Atoms("C4", positions=molecule + SECOND_MOLECULE_OFFSET)
    initial = MolecularCrystal(CELL, [first, second], pbc=(True, True, True))

    rotation = Rotation.from_rotvec([0.0, 0.0, np.pi / 3.0]).as_matrix()
    centroid = molecule.mean(axis=0)
    rotated = (molecule - centroid) @ rotation.T + centroid
    rotated = rotated + SECOND_MOLECULE_OFFSET
    # One atom moves out of the rigid template: the pair declares one bounded
    # local shape mode, so the final endpoint is representable at eta > 0.
    deformed = rotated.copy()
    deformed[3] += np.array([0.0, 0.0, 0.08])
    final = MolecularCrystal(
        CELL,
        [
            Atoms("C4", positions=molecule),
            Atoms("C4", positions=deformed),
        ],
        pbc=(True, True, True),
    )
    return initial, final


def main():
    """Build, fit, interpolate, validate and report one kinematic path."""
    initial, final = build_endpoints()
    model = KinematicModel.from_structure_pair(
        initial,
        final,
        mapping={
            atom_id: atom_id for atom_id in initial.to_ase().arrays["mck_atom_id"]
        },
        decomposition=DecompositionPolicy(rotatable_policy="none"),
    )
    start = model.fit(initial, strict=True)
    stop = model.fit(final, strict=True)
    start.require_representable()
    stop.require_representable()

    path = interpolate_kinematic(model, start.state, stop.state, n_images=9)
    report = validate_kinematic_path(path)
    frames = path.to_crystal_frames()
    description = describe_trajectory(model, frames)

    print(
        "model: policy={0}, atoms={1}, bodies={2}, joints={3}, modes={4}, "
        "coordinates={5}".format(
            model.endpoint_policy.value,
            len(model.atom_ids),
            len(model.bodies),
            len(model.joints),
            len(model.modes),
            model.layout.size,
        )
    )
    for label, result in (("initial", start), ("final", stop)):
        print(
            f"{label} fit: {result.status.value}, max atom residual "
            f"{result.residuals.max_atom_A:.3e} A, tolerance "
            f"{result.tolerance_A:.1e} A"
        )
    print(
        "mode values: "
        + ", ".join(
            f"{name}={np.asarray(values).round(3).tolist()}"
            for name, values in stop.diagnostics.get("mode_values", {}).items()
        )
    )
    print(
        f"path: frames={path.n_frames}, source={path.source}, "
        f"lambda=[{path.lambdas[0]:.2f}, {path.lambdas[-1]:.2f}]"
    )
    print(
        f"validation: accepted={report.accepted}, status={report.status}, "
        f"failures={[check.name for check in report.failures]}"
    )
    print(
        f"trajectory: {description.summary()}, ase frames="
        f"{len(path.to_ase_images())}, crystal frames={len(frames)}"
    )
    print(
        "continuity: "
        + ", ".join(
            f"{slot}={value:.3e}" for slot, value in description.continuity.items()
        )
    )
    return report


if __name__ == "__main__":
    main()
