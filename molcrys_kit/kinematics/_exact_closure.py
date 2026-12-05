"""Reference invariants for mapped bounded-exact endpoint pairs."""

import numpy as np

from ..utils.geometry import kabsch_align
from .constraints import DistanceConstraint
from .decomposition import DecompositionResult, _resolve_pair_mapping
from .errors import EndpointRepresentationError, UnsupportedStructureError
from .model import LocalModeSpec
from .observables import GeometrySnapshot
from .ring import RingPolicy, _ids, _marked_stereocenters, build_ring_model
from .ring_system import _atom_stereo_invariants


def exact_ring_decomposition(view, target, mapping, policy, decomposition, cell):
    """Give the declared ring its own shape chart before fitting branch modes."""
    if len(view.components) != 1:
        raise UnsupportedStructureError("bounded-exact ring pairs require a single finite component")
    if policy.freeze_joint_anchors or policy.protected_atom_groups:
        raise UnsupportedStructureError("bounded-exact ring pairs do not support protected groups or frozen anchors")

    resolved, _ = _resolve_pair_mapping(view, target, mapping, warnings=[])
    ordered = target.positions[[target.index(resolved[atom_id]) for atom_id in view.atom_ids]]
    ids = _ids(view, policy.ring_atoms)
    indices = [view.index(atom_id) for atom_id in ids]
    reference_ring = view.positions[indices]
    target_ring = ordered[indices]
    lengths = np.linalg.norm(np.roll(reference_ring, -1, axis=0) - reference_ring, axis=1)
    stretch = policy.max_bond_length_change_A or 2 * policy.max_local_displacement_A
    bounds = tuple((max(float(length) - stretch, np.finfo(float).tiny), float(length) + stretch)
                   for length in lengths)
    ring = build_ring_model(view.structure, RingPolicy(ids, bond_policy="bounded", bond_bounds_A=bounds),
                            cell=cell, decomposition=decomposition)
    base = ring.model
    backbone = base.body(ring.body_id)
    center = target_ring.mean(axis=0)
    rotation, _ = kabsch_align(backbone.local_positions, target_ring - center)
    deformed = (target_ring - center) @ rotation
    coordinates = np.einsum("kij,ij->k", backbone.geometry.basis, deformed - backbone.local_positions)
    modes = list(base.modes)
    maximum_by_body = {}
    for joint in base.joints:
        branch = base.body(joint.child_body_id)
        frame = joint.parent_attachment
        initial_frame, initial_pivot = frame.pose(backbone, backbone.local_positions)
        stop_frame, stop_pivot = frame.pose(backbone, deformed)
        offset = view.centroid_of(branch.global_indices) - reference_ring.mean(axis=0)
        branch_in_backbone = (ordered[list(branch.global_indices)] - center) @ rotation
        transported = (branch_in_backbone - stop_pivot) @ stop_frame @ initial_frame.T
        delta = transported + initial_pivot - offset - branch.local_positions
        maximum = float(np.max(np.linalg.norm(delta, axis=1)))
        if maximum > policy.max_local_displacement_A:
            raise EndpointRepresentationError(message=(
                f"attached body {branch.body_id!r} requires a local displacement of {maximum:.6g} A; "
                f"limit is {policy.max_local_displacement_A:.6g} A"
            ))
        maximum_by_body[branch.body_id] = maximum
        if np.any(delta):
            modes.append(LocalModeSpec(f"{branch.body_id}_pair", branch.body_id, delta[None],
                                       bounds=(0., 1.), provenance="pair-derived-exact", interpolation="smoothstep"))

    seed = {"root_poses": {backbone.body_id: [rotation.tolist(), center.tolist()]},
            "joint_angles": {}, "mode_coordinates": {ring.mode_id: coordinates.tolist()}}
    result = DecompositionResult(
        bodies=base.bodies, joints=base.joints, modes=tuple(modes), cell_chart=base.cell_chart,
        provenance={**base.provenance, "bounded_exact_seed": seed, "paired_branch_displacements_A": maximum_by_body},
        warnings=base.warnings, mapping=resolved,
    )
    # A mapped endpoint fixes the ring bond lengths and angles already. The
    # single-reference ring builder's soft preferences are for free ring tasks.
    return result, base.invariants


def closure_invariants(view, target, policy):
    centers = set(_marked_stereocenters(view))
    start = GeometrySnapshot(view.atom_ids, view.positions, view.lattice, view.pbc)
    finish = GeometrySnapshot(view.atom_ids, target, view.lattice, view.pbc)
    invariants = _atom_stereo_invariants(view, centers, start)
    for stereo in invariants:
        v0 = float(stereo.observable.value(start)[0])
        v1 = float(stereo.observable.value(finish)[0])
        if v0 * v1 <= 0:
            raise EndpointRepresentationError(message=f"{stereo.name}: endpoint changes or loses handedness")
    stretch = policy.max_bond_length_change_A
    if stretch is None:
        stretch = 2 * policy.max_local_displacement_A
    for component in view.components:
        graph = view.component_graph(component.index)
        for i, j in sorted(graph.edges()):
            first, second = component.atom_ids[i], component.atom_ids[j]
            a, b = view.index(first), view.index(second)
            length = float(np.linalg.norm(view.positions[a] - view.positions[b]))
            final_length = float(np.linalg.norm(target[a] - target[b]))
            if abs(final_length - length) > stretch:
                raise EndpointRepresentationError(message=(
                    f"bond {first!r}–{second!r} changes by {abs(final_length-length):.6g} A; limit is {stretch:.6g} A"
                ))
            invariants.append(DistanceConstraint(first, second, tolerance=0., bounds=(max(0., length-stretch), length+stretch),
                                                 name=f"bounded_exact_bond:{first}:{second}"))
    return tuple(invariants)
