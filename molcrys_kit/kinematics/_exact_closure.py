"""Mapped bounded-exact endpoint frames and reference invariants."""

from dataclasses import replace

import numpy as np

from ..constants.config import (
    KINEMATICS_ENDPOINT_SKELETON_ITERATIONS,
    KINEMATICS_ENDPOINT_TRANSPORT_ITERATIONS,
)
from ..utils.geometry import kabsch_align, rotation_exp_vector
from .constraints import DistanceConstraint
from .decomposition import (
    DecompositionResult,
    _PAIR_LOCAL_DISPLACEMENT_TOL_A,
    _attachment_pair_displacement,
    _parent_first_order,
    _resolve_pair_mapping,
)
from .errors import EndpointRepresentationError, UnsupportedStructureError
from .model import EndpointPolicy, KinematicModel, LocalModeSpec
from .observables import GeometrySnapshot
from .ring import RingPolicy, _ids, _marked_stereocenters, build_ring_model
from .ring_system import _atom_stereo_invariants


def _maximum_displacement(displacements):
    return max(float(np.linalg.norm(delta, axis=1).max()) for delta in displacements.values())


def _transported_trial(bodies, joints, targets, centroids, root_poses, joint_poses=None, *, degenerate_joints=None):
    """Re-express the mapped target in the trial's actual moving frames."""
    by_id = {body.body_id: body for body in bodies}
    by_child = {joint.child_body_id: joint for joint in joints}
    frames, angles, displacements = dict(root_poses), {}, {}
    for body_id in _parent_first_order(bodies):
        body = by_id[body_id]
        if body.is_root:
            rotation, origin = frames[body_id]
            displacements[body_id] = (targets[body_id] - origin) @ rotation - body.local_positions
            continue
        joint = by_child[body_id]
        delta = _attachment_pair_displacement(
            body, joint, by_id, centroids, frames, displacements, targets[body_id],
            transported_frames=frames, joint_angles=angles,
            prescribed_angle=None if joint_poses is None else joint_poses[joint.joint_id],
            degenerate_joints=degenerate_joints,
        )
        if delta is None:
            raise UnsupportedStructureError(f"missing chemical attachment of {joint.joint_id!r}")
        displacements[body_id] = delta
    return frames, angles, displacements


def _fit_skeleton_poses(view, bodies, joints, targets, *, refine):
    """Fit the allowed rigid/hinge forest to the already lifted target positions."""
    from .forward import body_transforms
    from .inverse import fit_state

    ids = tuple(atom_id for body in bodies for atom_id in body.atom_ids)
    local = {atom_id: index for index, atom_id in enumerate(ids)}
    data = {atom_id: row for body in bodies for atom_id, row in zip(body.atom_ids, targets[body.body_id], strict=True)}
    indices = [view.index(atom_id) for atom_id in ids]
    # Fit the lifted Cartesian targets, without wrapping on either endpoint's
    # lattice. The reconstructed pair model keeps the real cell and PBC.
    components = []
    for component in view.components:
        selected = tuple(atom_id for atom_id in component.atom_ids if atom_id in local)
        if selected:
            sub = [view.index(atom_id) for atom_id in selected]
            components.append(replace(component, index=len(components), atom_ids=selected,
                                      global_indices=tuple(local[atom_id] for atom_id in selected),
                                      symbols=tuple(view.symbols[index] for index in sub),
                                      positions=view.positions[sub]))
    scratch = replace(view, atom_ids=ids, symbols=tuple(view.symbols[index] for index in indices),
                      positions=view.positions[indices], lattice=None, pbc=(False, False, False),
                      index_of=local, components=tuple(components))
    skeleton_bodies = tuple(replace(body, global_indices=tuple(local[atom_id] for atom_id in body.atom_ids))
                            for body in bodies)
    model = KinematicModel.from_decomposition(
        scratch, DecompositionResult(skeleton_bodies, tuple(joints)), endpoint_policy=EndpointPolicy.BOUNDED_APPROXIMATION,
    )
    result = fit_state(model, (ids, np.array([data[atom_id] for atom_id in ids])), strict=False,
                       max_iterations=KINEMATICS_ENDPOINT_SKELETON_ITERATIONS, refine=refine)
    poses = {body.body_id: pose for body, pose in zip(model.bodies, body_transforms(model, result.state), strict=True)
             if body.is_root}
    angles = {joint.joint_id: float(result.state.values[model.layout.slice_for(f"joint:{joint.joint_id}")][0])
              for joint in joints}
    return poses, angles, float(result.residuals.max_atom_A)


def _refine_transported_poses(bodies, joints, targets, centroids, trial):
    """Reduce the maximum local residual directly in the transported frames."""
    from scipy.optimize import minimize

    frames, angles, displacements = trial
    roots = tuple(body.body_id for body in bodies if body.is_root)
    initial = np.r_[np.zeros(6 * len(roots)), [angles[joint.joint_id] for joint in joints],
                    _maximum_displacement(displacements)]
    best = trial
    best_maximum = initial[-1]

    def constraints(values):
        nonlocal best, best_maximum
        root_poses = {}
        for body_id, motion in zip(roots, values[:6*len(roots)].reshape(-1, 6), strict=True):
            rotation, origin = frames[body_id]
            root_poses[body_id] = rotation_exp_vector(motion[:3]) @ rotation, origin + motion[3:]
        joint_poses = {joint.joint_id: angle for joint, angle in zip(joints, values[6*len(roots):-1], strict=True)}
        candidate = _transported_trial(bodies, joints, targets, centroids, root_poses, joint_poses)
        delta = np.concatenate(list(candidate[2].values()))
        lengths = np.linalg.norm(delta, axis=1)
        maximum = float(lengths.max())
        if maximum < best_maximum:
            best, best_maximum = candidate, maximum
        return values[-1] - lengths

    bounds = [(None, None)] * (6*len(roots)) + [joint.bounds or (None, None) for joint in joints] + [(0., None)]
    minimize(lambda values: values[-1], initial, method="SLSQP", bounds=bounds,
             constraints={"type": "ineq", "fun": constraints},
             options={"maxiter": KINEMATICS_ENDPOINT_TRANSPORT_ITERATIONS})
    return best


def fit_transported_pair_frames(view, bodies, joints, targets, endpoint_frames, centroids, limit, *, refine=True):
    """Try the direct frame construction, then coupled poses before a bound refusal.

    The fallback's independent variable is the complete root/joint pose, not a
    deformation amplitude. Each candidate's local displacements are recovered
    algebraically using the target attachment axes. The strict endpoint fit
    separately verifies the chosen modes in the finished model.
    """
    owners = {}
    by_id = {body.body_id: body for body in bodies}
    for body_id in _parent_first_order(bodies):
        body = by_id[body_id]
        owners[body_id] = body_id if body.is_root else owners[body.parent_id]
    frames, angles, displacements, report = {}, {}, {}, {}
    for body_id in dict.fromkeys(owners.values()):
        cluster = tuple(body for body in bodies if owners[body.body_id] == body_id)
        hinges = tuple(joint for joint in joints if owners[joint.parent_body_id] == body_id)
        degenerate_joints = set()
        greedy = _transported_trial(cluster, hinges, targets, centroids, {body_id: endpoint_frames[body_id]},
                                    degenerate_joints=degenerate_joints)
        initial = _maximum_displacement(greedy[2])
        selected = greedy
        info = {"initial_max_local_displacement_A": initial}
        use_subtree_pose = bool(degenerate_joints and initial > _PAIR_LOCAL_DISPLACEMENT_TOL_A)
        if refine and (initial > limit or use_subtree_pose):
            poses, twists, skeleton_error = _fit_skeleton_poses(view, cluster, hinges, targets,
                                                                refine=initial > limit)
            candidate = _transported_trial(cluster, hinges, targets, centroids, poses, twists)
            if _maximum_displacement(candidate[2]) < initial:
                selected = candidate
            info["skeleton_max_position_error_A"] = skeleton_error
            if use_subtree_pose:
                info["underdetermined_joints"] = sorted(degenerate_joints)
            if _maximum_displacement(selected[2]) > limit:
                selected = _refine_transported_poses(cluster, hinges, targets, centroids, selected)
                info["refined_transported_poses"] = True
        frames.update(selected[0])
        angles.update(selected[1])
        displacements.update(selected[2])
        info["selected_max_local_displacement_A"] = _maximum_displacement(selected[2])
        report[body_id] = info
    return frames, angles, displacements, report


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
