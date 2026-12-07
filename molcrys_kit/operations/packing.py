"""Finite molecular packing on fixed cells, with explicit contact and region rules.

Search uses reproducible insertion, independent kinematic states, and a
collective projected gradient on the existing tangent charts. Final acceptance
rebuilds geometry and checks the declared constraints independently.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations
from numbers import Integral
from time import perf_counter
from types import MappingProxyType

import numpy as np
from ase import Atoms
from scipy.spatial.transform import Rotation

from ..constants.config import KEY_ATOM_ID, KINEMATICS_CONSTRAINT_POSITION_TOL_A
from ..geometry.contacts import ContactRules, contact_penalty, iter_contact_violations
from ..geometry.neighbors import NeighborIndex
from ..geometry.regions import RegionConstraint
from ..kinematics._bond_stereo_reference import _reference_bond_cip_checks
from ..kinematics._stereo_reference import _reference_atom_cip_checks
from ..kinematics._feasibility import state_bound_violations
from ..kinematics.constraints import ConstraintKind, constraint_jacobian, constraints_satisfied
from ..kinematics.coordinates import KinematicState
from ..kinematics.decomposition import DecompositionPolicy
from ..kinematics.errors import KinematicError, UnsupportedStructureError
from ..kinematics.forward import apply_tangent, tangent_slices, tangent_size
from ..kinematics.ring import RingPolicy
from ..kinematics.solver import IKProblem, solve_kinematic_ik
from ..kinematics.templates import TemplateKinematics, materialize_molecular_instances
from ..structures.crystal import MolecularCrystal
from ..structures.molecular_template import MolecularInstance, MolecularPose, MolecularTemplate, _atom_identity_key


@dataclass(frozen=True, eq=False)
class PackingDomain:
    """Fixed row-vector cell. Nonperiodic faces bound the movable atoms."""

    cell: np.ndarray
    pbc: tuple[bool, bool, bool] = (True, True, True)

    def __post_init__(self):
        cell = np.array(self.cell, dtype=float, copy=True)
        if (
            cell.shape != (3, 3) or not np.isfinite(cell).all()
            or abs(np.linalg.det(cell)) <= 1e-12
        ):
            raise ValueError("packing requires a finite nonsingular 3×3 cell")
        pbc = tuple(self.pbc)
        if len(pbc) != 3 or not all(isinstance(flag, (bool, np.bool_)) for flag in pbc):
            raise ValueError("packing requires three Boolean periodic flags")
        cell.setflags(write=False)
        object.__setattr__(self, "cell", cell)
        object.__setattr__(self, "pbc", tuple(map(bool, pbc)))


@dataclass(frozen=True)
class RigidPolicy:
    """Keep the template's reference geometry fixed."""


@dataclass(frozen=True)
class EnsemblePolicy:
    """Choose among caller-declared, atom-order-mapped conformers."""

    conformers: Sequence[MolecularTemplate]
    probabilities: Sequence[float] | None = None

    def __post_init__(self):
        conformers = tuple(self.conformers)
        if not conformers or any(not isinstance(item, MolecularTemplate) for item in conformers):
            raise ValueError("ensemble must contain at least one MolecularTemplate conformer")
        object.__setattr__(self, "conformers", conformers)
        if self.probabilities is not None:
            probabilities = np.asarray(self.probabilities, dtype=float)
            if (
                probabilities.shape != (len(conformers),) or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1, atol=1e-12, rtol=0)
            ):
                raise ValueError("ensemble probabilities must be nonnegative and sum to one")
            object.__setattr__(self, "probabilities", tuple(probabilities / probabilities.sum()))


@dataclass(frozen=True)
class ArticulatedPolicy:
    """Allow typed torsions or motion on a supported single-state ring model."""

    decomposition: DecompositionPolicy | None = None
    ring: RingPolicy | None = None
    joint_bounds_rad: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    reference_weight: float = 0.

    def __post_init__(self):
        if self.ring is not None and self.decomposition is not None:
            raise ValueError("choose ring or torsional decomposition for a component")
        if self.ring is None and self.decomposition is None:
            object.__setattr__(
                self, "decomposition", DecompositionPolicy(allow_untyped_bridges=False)
            )
        if not np.isfinite(self.reference_weight) or self.reference_weight < 0:
            raise ValueError("reference_weight must be finite and nonnegative")
        bounds = {}
        for name, pair in self.joint_bounds_rad.items():
            low, high = pair
            if not np.isfinite([low, high]).all() or low > high:
                raise ValueError("joint bounds must be finite and ordered")
            bounds[name] = (float(low), float(high))
        object.__setattr__(self, "joint_bounds_rad", MappingProxyType(bounds))


@dataclass(frozen=True)
class PackingRegion:
    """Apply a region to every atom, or to these template-local indices."""

    constraint: RegionConstraint
    atom_indices: tuple[int, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.constraint, RegionConstraint):
            raise ValueError("packing regions require a RegionConstraint")
        if self.atom_indices is not None:
            indices = tuple(self.atom_indices)
            if not indices or any(
                isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral) or index < 0
                for index in indices
            ) or len(set(indices)) != len(indices):
                raise ValueError("region atom_indices must be distinct nonnegative integers")
            object.__setattr__(self, "atom_indices", indices)


@dataclass(frozen=True)
class PackingComponent:
    """An exact species count and its independent initialization policies."""

    template: MolecularTemplate
    count: int
    conformation: RigidPolicy | EnsemblePolicy | ArticulatedPolicy = field(default_factory=RigidPolicy)
    name: str | None = None
    regions: tuple[PackingRegion, ...] = ()
    initial_poses: tuple[MolecularPose, ...] = ()

    def __post_init__(self):
        if not isinstance(self.template, MolecularTemplate):
            raise ValueError("packing component requires a MolecularTemplate")
        if isinstance(self.count, (bool, np.bool_)) or not isinstance(self.count, Integral) or self.count <= 0:
            raise ValueError("packing counts must be positive integers")
        if self.name is not None and (not isinstance(self.name, str) or not self.name.strip()):
            raise ValueError("component name must be a nonempty string")
        if not isinstance(self.conformation, (RigidPolicy, EnsemblePolicy, ArticulatedPolicy)):
            raise ValueError("unknown packing conformation policy")
        regions, poses = tuple(self.regions), tuple(self.initial_poses)
        if poses and (len(poses) != self.count or any(pose.template is not self.template for pose in poses)):
            raise ValueError("supply one pose of the component template per instance")
        for region in regions:
            if not isinstance(region, PackingRegion):
                raise ValueError("component regions must be PackingRegion records")
            if region.atom_indices is not None and max(region.atom_indices) >= self.template.atom_count:
                raise ValueError("region atom index is outside the template")
        object.__setattr__(self, "regions", regions)
        object.__setattr__(self, "initial_poses", poses)


@dataclass(frozen=True, eq=False)
class PackingProblem:
    """Geometry-only packing constraints, with an optional fixed obstacle host."""

    domain: PackingDomain
    components: Sequence[PackingComponent]
    host: Atoms | MolecularCrystal | None = None
    contact_policy: ContactRules = field(default_factory=lambda: ContactRules(default_A=1.5))
    region_tolerance_A: float = 1e-6

    def __post_init__(self):
        components = tuple(self.components)
        if not components or any(not isinstance(item, PackingComponent) for item in components):
            raise ValueError("packing requires one or more components")
        if not isinstance(self.domain, PackingDomain) or not isinstance(self.contact_policy, ContactRules):
            raise ValueError("packing requires a PackingDomain and ContactRules")
        names = [item.name or f"component-{index}" for index, item in enumerate(components)]
        if len(set(names)) != len(names):
            raise ValueError("packing component names must be unique")
        if not np.isfinite(self.region_tolerance_A) or self.region_tolerance_A < 0:
            raise ValueError("region tolerance must be finite and nonnegative")
        object.__setattr__(self, "components", components)


@dataclass(frozen=True)
class PackingOptions:
    """Bounded work and seeded initialization for all conformation policies."""

    seed: int = 0
    max_attempts: int = 4
    insertion_trials: int = 24
    max_iterations: int = 100
    neighbor_backend: str = "numpy"
    max_seconds: float | None = None

    def __post_init__(self):
        for name, minimum in (("seed", 0), ("max_attempts", 1), ("insertion_trials", 1), ("max_iterations", 0)):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.neighbor_backend not in {"numpy", "ase"}:
            raise ValueError("packing neighbor backend must be numpy or ase")
        if self.max_seconds is not None and (not np.isfinite(self.max_seconds) or self.max_seconds <= 0):
            raise ValueError("packing wall-time budget must be positive and finite")


class PackingStatus(str, Enum):
    ACCEPTED = "accepted"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CONSTRAINT_VIOLATION = "constraint_violation"
    UNSUPPORTED = "unsupported"
    INVALID_INPUT = "invalid_input"


@dataclass(frozen=True, eq=False)
class PackingResult:
    """Outcome, state inventory and diagnostics for a packing problem."""

    status: PackingStatus
    crystal: MolecularCrystal | None
    host: Atoms | None
    instances: tuple[MolecularInstance, ...]
    conformer_indices: tuple[int, ...]
    states: tuple[KinematicState, ...]
    attempts: int
    iterations: int
    options: PackingOptions
    max_contact_violation_A: float | None = None
    max_region_violation_A: float | None = None
    message: str = ""

    @property
    def accepted(self):
        return self.status is PackingStatus.ACCEPTED

    def to_dict(self):
        """Serialize search settings and accepted instance identities."""
        return {
            "status": self.status.value,
            "message": self.message,
            "seed": int(self.options.seed),
            "backend": self.options.neighbor_backend,
            "attempts": self.attempts,
            "iterations": self.iterations,
            "options": {
                "max_attempts": self.options.max_attempts,
                "insertion_trials": self.options.insertion_trials,
                "max_iterations": self.options.max_iterations,
                "max_seconds": self.options.max_seconds,
            },
            "max_contact_violation_A": self.max_contact_violation_A,
            "max_region_violation_A": self.max_region_violation_A,
            "host_atom_count": 0 if self.host is None else len(self.host),
            "instances": [
                {
                    "id": item.instance_id, "template": item.template.identifier,
                    "atom_ids": list(item.atom_ids), "conformer_index": index,
                }
                for item, index in zip(self.instances, self.conformer_indices)
            ],
        }

    def to_ase(self, *, include_host: bool = False) -> Atoms:
        """Export accepted molecules, optionally appending the obstacle geometry."""
        if self.crystal is None:
            raise ValueError("packing result has no accepted structure")
        atoms = self.crystal.to_ase()
        if include_host and self.host is not None and len(self.host):
            from ..structures._chemistry_metadata import CHEMISTRY_INFO_KEY

            host = self.host.copy()
            host.set_array(KEY_ATOM_ID, None)
            host.set_array(KEY_ATOM_ID, np.asarray([f"host:{i}" for i in range(len(host))]))
            atoms.set_array("packing_host", np.zeros(len(atoms), dtype=bool))
            host.set_array("packing_host", np.ones(len(host), dtype=bool))
            identifiers = np.concatenate((atoms.arrays[KEY_ATOM_ID], host.arrays[KEY_ATOM_ID]))
            atoms.extend(host)
            atoms.set_array(KEY_ATOM_ID, None)
            atoms.set_array(KEY_ATOM_ID, identifiers)
            atoms.info.pop(CHEMISTRY_INFO_KEY, None)
        return atoms


@dataclass(frozen=True)
class _PreparedComponent:
    spec: PackingComponent
    models: tuple[TemplateKinematics, ...]
    exclusions: frozenset[tuple[int, int]]
    orientations: tuple[tuple[int, tuple[int, int, int], float], ...]
    bounds: tuple[tuple[int, float, float], ...]
    internal_dofs: tuple[int, ...]
    protected_pairs: np.ndarray
    check_stereo: bool


@dataclass(frozen=True)
class _Placed:
    component: _PreparedComponent
    instance: MolecularInstance
    conformer: int
    state: KinematicState

    @property
    def model(self):
        return self.component.models[self.conformer].model


class _PackingBudget(Exception):
    pass


def _tetrahedral_signs(template: MolecularTemplate):
    neighbors = [[] for _ in range(template.atom_count)]
    for bond in template.bonds:
        neighbors[bond.left].append(bond.right)
        neighbors[bond.right].append(bond.left)
    result = []
    for atom, annotation in enumerate(template.stereochemistry):
        if str(annotation) not in {"R", "S"}:
            continue
        if len(neighbors[atom]) < 3:
            raise UnsupportedStructureError("declared tetrahedral stereo requires three explicit neighbors")
        for triple in combinations(sorted(neighbors[atom]), 3):
            determinant = np.linalg.det(template.atoms.positions[list(triple)] - template.atoms.positions[atom])
            if abs(determinant) > 1e-9:
                result.append((atom, triple, float(np.sign(determinant))))
        if not result or result[-1][0] != atom:
            raise UnsupportedStructureError("declared stereocenter is geometrically degenerate")
    return tuple(result)


def _preserves_orientation(points, orientations):
    return all(
        sign * np.linalg.det(points[list(triple)] - points[atom]) > 1e-9
        for atom, triple, sign in orientations
    )


def _prepare(problem):
    compiled = {}
    components = []
    for spec in problem.components:
        policy = spec.conformation
        template = spec.template
        orientations = _tetrahedral_signs(template)
        source_ids = template.atoms.arrays.get(KEY_ATOM_ID)
        variants = policy.conformers if isinstance(policy, EnsemblePolicy) else (template,)
        decomposition = ring = None
        if isinstance(policy, ArticulatedPolicy):
            ring = policy.ring
            if ring is None:
                decomposition = policy.decomposition
                if (
                    decomposition.allow_untyped_bridges or decomposition.rotatable_policy == "all_bridges"
                    or decomposition.force_joints
                ):
                    raise UnsupportedStructureError("articulated packing requires a typed rotatable-bond policy")
            else:
                if (
                    ring.bond_policy == "scheduled" or not ring.preserve_stereochemistry
                    or ring.unsaturated_torsion_policy != "reference"
                ):
                    raise UnsupportedStructureError("packing requires a self-contained ring policy with stereo and unsaturation guards")

        models = []
        for variant in variants:
            if (
                variant.atom_count != template.atom_count or variant.bonds != template.bonds
                or not np.array_equal(source_ids, variant.atoms.arrays.get(KEY_ATOM_ID))
                or any(_atom_identity_key(variant.atoms, i) != _atom_identity_key(template.atoms, i)
                       for i in range(template.atom_count))
                or not _preserves_orientation(variant.atoms.positions, orientations)
            ):
                raise ValueError("ensemble conformer changes template atom order, topology or stereochemistry")
            key = id(variant), id(decomposition), id(ring)
            if key not in compiled:
                compiled[key] = TemplateKinematics.compile(variant, decomposition=decomposition, ring=ring)
            models.append(compiled[key])
        model = models[0].model
        entity = model.structure.chemical_entity
        check_stereo = bool(orientations) or any(bond.stereochemistry for bond in entity.bonds)
        if check_stereo:
            for compiled_model in models:
                _reference_atom_cip_checks(compiled_model.model.view)
                _reference_bond_cip_checks(compiled_model.model.view)
        protected = {bond.pair() for bond in template.bonds}
        if ring is None:
            graph = model.view.component_graph(0)
            for neighbors in graph.adj.values():
                protected.update(combinations(sorted(neighbors), 2))
        else:
            # Ring bond and angle semantics are delegated to RingPolicy.
            protected.clear()
        protected_pairs = np.asarray(sorted(protected), dtype=int).reshape(-1, 2)
        if len(model.layout.roots) != 1 or (ring is None and model.closure_edges):
            raise UnsupportedStructureError("packing needs one connected model or a supported ring with closure invariants")
        exclusions = set()
        bounds = []
        internal = ()
        if isinstance(policy, ArticulatedPolicy):
            from networkx import all_pairs_shortest_path_length

            graph = model.view.component_graph(0)
            for left, distances in all_pairs_shortest_path_length(graph, cutoff=2):
                exclusions.update((left, right) for right in distances if left < right)
            for body in model.bodies:
                if not any(mode.body_id == body.body_id for mode in model.modes):
                    exclusions.update(combinations(sorted(body.global_indices), 2))
            joint_slices = {slot.joint_id: model.layout.slice_for(f"joint:{slot.joint_id}") for slot in model.layout.joints}
            for name, (low, high) in policy.joint_bounds_rad.items():
                if name not in joint_slices:
                    raise ValueError(f"unknown packing joint {name!r}")
                bounds.append((joint_slices[name].start, low, high))
            root = tangent_slices(model)[f"root:{model.layout.roots[0].body_id}"]
            internal = tuple(i for i in range(tangent_size(model)) if not root.start <= i < root.stop)
        components.append(_PreparedComponent(
            spec, tuple(models), frozenset(exclusions), orientations, tuple(bounds), internal,
            protected_pairs, check_stereo,
        ))
    return components


def _copy_host(host):
    if host is None:
        return None
    if isinstance(host, MolecularCrystal):
        host = host.to_ase()
    if not isinstance(host, Atoms) or not np.isfinite(host.positions).all():
        raise ValueError("fixed host must be a finite ASE geometry or MolecularCrystal")
    return host.copy()


def _bounded_state(component, model, state):
    if not component.bounds:
        return state
    values = state.as_array()
    for index, low, high in component.bounds:
        values[index] = np.clip(values[index], low, high)
    return model.state_from_array(values)


def _molecular_violations(item, points):
    if not _preserves_orientation(points, item.component.orientations):
        return True
    if state_bound_violations(item.model, item.state):
        return True
    if any(not low <= item.state.values[index] <= high for index, low, high in item.component.bounds):
        return True
    if not constraints_satisfied(item.model, item.state, item.model.invariants):
        return True
    left, right = item.component.protected_pairs.T
    reference = item.model.view.positions
    expected = np.linalg.norm(reference[left] - reference[right], axis=1)
    current = np.linalg.norm(points[left] - points[right], axis=1)
    if np.any(np.abs(current - expected) > KINEMATICS_CONSTRAINT_POSITION_TOL_A):
        return True
    if item.component.check_stereo:
        view = replace(item.model.view, positions=points)
        try:
            _reference_atom_cip_checks(view)
            _reference_bond_cip_checks(view)
        except KinematicError:
            return True
    return False


def _region_terms(problem, item, positions, inverse, *, differentiate):
    domain = problem.domain
    frac = positions @ inverse
    finite = ~np.asarray(domain.pbc, dtype=bool)
    inv = inverse[:, finite]
    lengths = np.linalg.norm(inv, axis=0)
    face_coords = frac[:, finite]
    violations = np.maximum(np.maximum(-face_coords, face_coords - 1), 0.) / lengths
    loss = float(np.sum(violations ** 2))
    worst = float(np.max(violations, initial=0.))
    gradient = None
    if differentiate:
        signs = np.where(face_coords < 0., -1., 1.)
        gradient = ((2 * violations * signs) / lengths) @ inv.T
    for entry in item.component.spec.regions:
        selection = slice(None) if entry.atom_indices is None else list(entry.atom_indices)
        residual, derivative = entry.constraint.evaluate(
            positions[selection], cell=domain.cell, pbc=domain.pbc, differentiate=differentiate,
        )
        residual = np.maximum(residual, 0.)
        loss += float(residual @ residual)
        worst = max(worst, float(residual.max(initial=0.)))
        if differentiate and np.any(residual):
            if derivative is None:
                raise UnsupportedStructureError("collective packing requires gradients for violated custom region fields")
            gradient[selection] += 2 * residual[:, None] * derivative
    return loss, worst, gradient


class _PackingGeometry:
    def __init__(self, problem, components, host, options):
        self.problem = problem
        self.domain = problem.domain
        self.inverse = np.linalg.inv(self.domain.cell)
        self.options = options
        self.rules = replace(problem.contact_policy, exclude_same_instance_zero=False, tolerance_A=0.)
        self.host_positions = np.empty((0, 3)) if host is None else host.positions.copy()
        self.ids = [f"host:{i}" for i in range(len(self.host_positions))]
        self.types = [] if host is None else host.get_chemical_symbols()
        self.owner = [-1] * len(self.host_positions)
        self.local = [-1] * len(self.host_positions)
        self.rows = []
        self.slices = []
        for index, component in enumerate(components):
            prefix = component.spec.name or f"component-{index}"
            for copy in range(component.spec.count):
                instance = MolecularInstance(f"{prefix}:{copy}", component.spec.template)
                begin = len(self.ids)
                self.ids.extend(instance.atom_ids)
                self.types.extend(component.spec.template.atoms.get_chemical_symbols())
                self.owner.extend([len(self.rows)] * len(instance.atom_ids))
                self.local.extend(range(len(instance.atom_ids)))
                self.slices.append(slice(begin, len(self.ids)))
                self.rows.append((component, instance, copy))
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("host and mobile atom IDs must be distinct")
        known = set(self.ids)
        for pair in (*self.rules.pair_limits_A, *self.rules.image_limits_A,
                     *self.rules.excluded_zero_pairs, *self.rules.excluded_images):
            if pair[0] not in known or pair[1] not in known:
                raise ValueError(f"packing rule references an unknown atom ID: {pair[:2]}")
            if len(pair) == 3 and any(shift and not flag for shift, flag in zip(pair[2], self.domain.pbc)):
                raise ValueError("contact shift lies on a nonperiodic axis")

    def excludes(self, first, second, image):
        owner = self.owner[first]
        if owner != self.owner[second]:
            return False
        if owner < 0:
            return True
        if any(image):
            return False
        component = self.rows[owner][0]
        return not isinstance(component.spec.conformation, ArticulatedPolicy) or (
            self.local[first], self.local[second],
        ) in component.exclusions

    def contacts(self, positions, deadline, *, indices=None, acceptance=False):
        rules = self.problem.contact_policy if acceptance else self.rules
        # A rigid-instance exclusion must never hide a flexible intramolecular pair.
        if rules.exclude_same_instance_zero:
            rules = replace(rules, exclude_same_instance_zero=False)
        if indices is None:
            ids, types, owner = self.ids, self.types, self.owner
            exclude = self.excludes
        else:
            ids = [self.ids[index] for index in indices]
            types = [self.types[index] for index in indices]
            owner = [self.owner[index] for index in indices]
            guest = owner[-1]

            def exclude(a, b, shift):
                return (owner[a] != guest and owner[b] != guest) or self.excludes(indices[a], indices[b], shift)

        return iter_contact_violations(
            positions, self.domain.cell, self.domain.pbc, atom_ids=ids, atom_types=types, owners=owner,
            rules=rules, backend=self.options.neighbor_backend, exclude=exclude, check_deadline=deadline,
        )

    def initialize(self, rng, attempt, deadline):
        index = NeighborIndex(self.domain.cell, self.domain.pbc, self.rules.cutoff_A)
        for position in self.host_positions:
            index.insert(position)
        result = []
        for owner, (component, instance, copy) in enumerate(self.rows):
            deadline()
            spec = component.spec
            variant = 0
            if isinstance(spec.conformation, EnsemblePolicy):
                variant = int(rng.choice(len(component.models), p=spec.conformation.probabilities))
            reference = component.models[variant]
            template = reference.template
            atom_slice = self.slices[owner]
            own_indices = list(range(atom_slice.start, atom_slice.stop))
            best_score = float("inf")
            trial_count = 1 if attempt == 0 and spec.initial_poses else self.options.insertion_trials
            for trial in range(trial_count):
                deadline()
                if trial == 0 and attempt == 0 and spec.initial_poses:
                    request = spec.initial_poses[copy]
                    pose = replace(request, template=template)
                else:
                    pose = MolecularPose(template, rng.random(3), Rotation.random(random_state=rng).as_matrix())
                state = reference.state_for_pose(pose, self.domain.cell)
                state = _bounded_state(component, reference.model, state)
                item = _Placed(component, instance, variant, state)
                xyz = item.model.forward(state)
                nearby = sorted({i for point in xyz for i in index.candidates(point)}) if self.rules.cutoff_A else []
                indices = nearby + own_indices
                points = np.vstack(([index.positions[i] for i in nearby], xyz)) if nearby else xyz
                _, contact, _, _ = contact_penalty(
                    points, self.domain.cell, self.contacts(points, deadline, indices=indices),
                    differentiate=False,
                )
                _, region, _ = _region_terms(self.problem, item, xyz, self.inverse, differentiate=False)
                value = max(contact, region)
                if value < best_score:
                    best_score, best, best_points = value, item, xyz
                if value <= self.problem.region_tolerance_A:
                    break
            result.append(best)
            for point in best_points:
                index.insert(point)
        return result

    def score(self, placed, deadline, *, differentiate=False, acceptance=False):
        xyz = [item.model.forward(item.state) for item in placed]
        positions = np.concatenate([self.host_positions, *xyz])
        contacts = self.contacts(positions, deadline, acceptance=acceptance)
        loss, contact, gradient, _ = contact_penalty(
            positions, self.domain.cell, contacts, differentiate=differentiate,
        )
        directions = []
        region = 0.
        invalid = False
        for item, points, span in zip(placed, xyz, self.slices):
            deadline()
            amount, peak, derivative = _region_terms(
                self.problem, item, points, self.inverse, differentiate=differentiate,
            )
            loss += amount
            region = max(region, peak)
            if acceptance:
                invalid = invalid or _molecular_violations(item, points)
            if differentiate:
                directions.append(item.model.vjp(item.state, gradient[span] + derivative))
            policy = item.component.spec.conformation
            if isinstance(policy, ArticulatedPolicy) and policy.reference_weight:
                for slot in item.model.layout.joints:
                    key = f"joint:{slot.joint_id}"
                    value = item.state.values[item.model.layout.slice_for(key)]
                    loss += policy.reference_weight * float(value @ value)
                    if differentiate:
                        directions[-1][tangent_slices(item.model)[key]] += 2 * policy.reference_weight * value
        return loss, contact, region, directions, invalid


def _project_direction(item, direction):
    model = item.model
    internal = list(item.component.internal_dofs)
    if not internal:
        return direction
    equalities = [
        constraint_jacobian(model, item.state, constraint)[:, internal]
        for constraint in model.invariants
        if constraint.kind == ConstraintKind.EQUALITY
    ]
    if equalities:
        jacobian = np.vstack(equalities)
        # Orthogonally project this single ring's internal coordinates into
        # its equality tangent space before the existing IK correction.
        normal, *_ = np.linalg.lstsq(jacobian.T, direction[internal], rcond=None)
        direction[internal] -= jacobian.T @ normal
    return direction


def _retract(item, step, timeout):
    model = item.model
    state = _bounded_state(item.component, model, apply_tangent(model, item.state, step))
    if model.invariants and not constraints_satisfied(model, state, model.invariants):
        # The correction uses the same hard constraints and holds the
        # requested root pose fixed. Angle and other soft search priors are
        # not part of this projection.
        projector = replace(model, default_objectives=())
        result = solve_kinematic_ik(IKProblem(
            projector, state, active_dofs=item.component.internal_dofs,
            max_iterations=32, max_wall_seconds=timeout,
        ))
        state = _bounded_state(item.component, model, result.state)
        if state_bound_violations(model, state) or not constraints_satisfied(model, state, model.invariants):
            return None
    return replace(item, state=state)


def pack_molecules(problem: PackingProblem, options: PackingOptions | None = None) -> PackingResult:
    """Find an admissible exact inventory or return a typed bounded-search outcome."""
    options = PackingOptions() if options is None else options
    attempts = iterations = 0
    host = None
    best_contact = best_region = None
    end = None if options.max_seconds is None else perf_counter() + options.max_seconds

    def remaining():
        if end is None:
            return None
        left = end - perf_counter()
        if left <= 0:
            raise _PackingBudget()
        return left

    def result(status, message, placed=(), crystal=None):
        return PackingResult(
            status, crystal, host,
            tuple(item.instance for item in placed),
            tuple(item.conformer for item in placed),
            tuple(item.state for item in placed),
            attempts, iterations, options, best_contact, best_region, message,
        )

    try:
        host = _copy_host(problem.host)
        components = _prepare(problem)
        geometry = _PackingGeometry(problem, components, host, options)
        rng = np.random.default_rng(options.seed)
        for attempt in range(options.max_attempts):
            attempts += 1
            placed = geometry.initialize(rng, attempt, remaining)
            for iteration in range(options.max_iterations + 1):
                remaining()
                _, contact, region, _, invalid = geometry.score(placed, remaining, acceptance=True)
                if best_contact is None or max(contact, region) < max(best_contact, best_region):
                    best_contact, best_region = contact, region
                if contact == 0. and region <= problem.region_tolerance_A and not invalid:
                    accepted = []
                    for item in placed:
                        compiled = item.component.models[item.conformer]
                        identity = MolecularInstance(item.instance.instance_id, compiled.template)
                        accepted.append((identity, compiled, item.state))
                    crystal = materialize_molecular_instances(
                        accepted, lattice=problem.domain.cell, pbc=problem.domain.pbc,
                    )
                    if len(crystal.molecules) != len(geometry.rows) or any(
                        tuple(molecule.arrays[KEY_ATOM_ID]) != item.instance.atom_ids
                        or len(molecule.get_graph().edges) != len(item.instance.template.bonds)
                        for item, molecule in zip(placed, crystal.molecules)
                    ):
                        raise ValueError("packed structure inventory or topology differs from the specification")
                    best_contact, best_region = contact, region
                    packed = result(PackingStatus.ACCEPTED, "fresh contact, region and molecular checks passed", placed, crystal)
                    crystal.metadata["packing"] = packed.to_dict()
                    return packed
                if iteration == options.max_iterations:
                    break
                iterations += 1
                value, _, _, directions, _ = geometry.score(placed, remaining, differentiate=True)
                directions = [_project_direction(item, direction) for item, direction in zip(placed, directions)]
                largest = max(float(np.linalg.norm(direction)) for direction in directions)
                if largest == 0.:
                    break
                scale = min(1., .4 / largest)
                for _ in range(12):
                    trial = [_retract(item, -scale * direction, remaining()) for item, direction in zip(placed, directions)]
                    if all(item is not None for item in trial):
                        trial_value, *_ = geometry.score(trial, remaining)
                        if trial_value < value:
                            placed = trial
                            break
                    scale *= .5
                else:
                    break
        if options.max_iterations == 0:
            return result(PackingStatus.CONSTRAINT_VIOLATION, "initialized states violated the constraints")
        return result(PackingStatus.BUDGET_EXHAUSTED, "no accepted configuration within the requested search budget")
    except _PackingBudget:
        return result(PackingStatus.BUDGET_EXHAUSTED, "wall-time budget exhausted")
    except UnsupportedStructureError as exc:
        return result(PackingStatus.UNSUPPORTED, str(exc))
    except (KinematicError, ValueError, TypeError) as exc:
        return result(PackingStatus.INVALID_INPUT, str(exc))
