"""Follow a sampled five-membered-ring puckering schedule.

Run from the repository root with ``python -m examples.constrained_ring_example``.
The mirrored target below is known to retain all bond lengths. A CP-only
schedule does not claim to reconstruct a separately supplied full endpoint.
"""

import numpy as np
from ase import Atoms

from molcrys_kit.kinematics import GeometrySnapshot, RingPolicy, build_ring_model
from molcrys_kit.operations import interpolate_ring_conformation


def main():
    n = 5
    angles = 2 * np.pi * np.arange(n) / n
    radius = 1.5 / (2 * np.sin(np.pi / n))
    positions = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), 0.12 * np.cos(2 * angles))
    )
    structure = Atoms("C5", positions=positions)
    ring = build_ring_model(structure, RingPolicy(range(n)))
    start = ring.observable.value(
        GeometrySnapshot.from_state(ring.model, ring.model.reference_state())
    )
    result = interpolate_ring_conformation(
        structure, None, range(n), n_images=5, target_cp=-start, return_result=True
    )
    if not result.accepted:
        raise RuntimeError(result.message)
    print(f"Accepted {len(result.frames)} sampled frames")
    print(f"Endpoint scope: {result.endpoint_scope}")
    print(f"Certificate: {result.certificate}")
    print(
        f"Largest ring-bond error: {max(x.max_bond_error_A for x in result.verifications):.3g} A"
    )


if __name__ == "__main__":
    main()
