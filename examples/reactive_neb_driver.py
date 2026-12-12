"""Reference external driver: fixed-cell NEB over reactive handoff images.

MolCrysKit generates, validates and exports geometric initial paths. It does
not implement a nudged elastic band optimizer. This script is an *external*
driver: it reads images that follow the reactive handoff contract
(``docs/reactive-handoff.md``), runs ASE's own NEB (``ase.mep.NEB``) with a
caller-chosen calculator, and writes a log, a restartable band and a
convergence report. It uses only public MolCrysKit names, so it can be copied
and adapted.

Reading the result: the report is about the band that was optimized with the
named calculator on the declared electronic state. A lower energy of an
*initial* path is not evidence of a better minimum-energy path, and an
unconverged band has no barrier. Barriers are differences to the first and
last image. They are reported only when those images are the declared
endpoints (``path_lambda`` 0 and 1), and their energies are single points of
the supplied endpoint geometries: this driver does not relax endpoints.

The calculator factory receives the whole declared state as one
:class:`DeclaredElectronicState`. The built-in calculators are analytic test
potentials (EMT, Lennard-Jones) that cannot represent an electronic state, so
a charged or open-shell handoff is refused for them instead of being run as a
neutral closed-shell system. Register a production calculator with
:func:`register_calculator` and ``supports_electronic_state=True``.

Named outcomes (``NEBReport.status``):

``converged``
    the band force is below ``fmax``;
``unconverged``
    the step budget ran out first;
``broken_constraint``
    an undeclared bond formed or broke, the cell changed, or a fixed atom
    moved;
``calculator_error``
    the calculator raised while evaluating an image;
``missing_endpoints``
    the band lacks an interior image or a declared endpoint;
``unsupported_electronic_state``
    the state is charged or open shell and the calculator factory does not
    declare support for it;
``restart_mismatch``
    the restart checkpoint is missing, incomplete or belongs to a
    different path, reaction, calculator or constraints;
``constraint_conflict``
    constraints carried by the images differ between images or leave no atom
    free.

Usage::

    python examples/reactive_neb_driver.py band.extxyz --calculator lj \
        --workdir neb_run --fmax 0.05 --steps 200
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones
from ase.constraints import FixAtoms
from ase.optimize import BFGS, FIRE

try:  # ASE >= 3.23
    from ase.mep import NEB
except ImportError:  # pragma: no cover - older ASE
    from ase.neb import NEB

from molcrys_kit.operations import (
    ReactiveHandoff,
    ReactiveHandoffError,
    ReactiveHandoffFormatError,
    check_reactive_bond_invariant,
    check_reactive_neb_band,
    reactive_path_from_ase_images,
    read_reactive_path_trajectory,
    write_reactive_path_trajectory,
)

LOG_SCHEMA = "reactive_neb_driver.log.v3"
LOG_NAME = "neb_log.json"
BAND_NAME = "neb_band.extxyz"
REPORT_NAME = "neb_report.txt"

STATUS_CONVERGED = "converged"
STATUS_UNCONVERGED = "unconverged"
STATUS_BROKEN_CONSTRAINT = "broken_constraint"
STATUS_CALCULATOR_ERROR = "calculator_error"
STATUS_MISSING_ENDPOINTS = "missing_endpoints"
STATUS_UNSUPPORTED_STATE = "unsupported_electronic_state"
STATUS_RESTART_MISMATCH = "restart_mismatch"
STATUS_CONSTRAINT_CONFLICT = "constraint_conflict"

ENDPOINT_ENERGY_NOTE = (
    "endpoint energies are single-point energies of the supplied endpoint "
    "geometries; the endpoints were not relaxed by this driver"
)

#: Position change above which a fixed atom or the cell counts as moved (A).
GEOMETRY_TOLERANCE_A = 1.0e-8

CalculatorFactory = Callable[..., Any]
_OPTIMIZERS = {"FIRE": FIRE, "BFGS": BFGS}


class NEBDriverError(RuntimeError):
    """A NEB run did not end in a converged band. ``status`` names why."""

    status = "failed"


class NEBUnconvergedError(NEBDriverError):
    status = STATUS_UNCONVERGED


class NEBConstraintError(NEBDriverError):
    status = STATUS_BROKEN_CONSTRAINT


class NEBCalculatorError(NEBDriverError):
    status = STATUS_CALCULATOR_ERROR


class NEBMissingEndpointsError(NEBDriverError):
    status = STATUS_MISSING_ENDPOINTS


class NEBElectronicStateError(NEBDriverError):
    status = STATUS_UNSUPPORTED_STATE


class NEBRestartMismatchError(NEBDriverError):
    status = STATUS_RESTART_MISMATCH


class NEBConstraintConflictError(NEBDriverError):
    status = STATUS_CONSTRAINT_CONFLICT


_ERRORS = {
    STATUS_UNCONVERGED: NEBUnconvergedError,
    STATUS_BROKEN_CONSTRAINT: NEBConstraintError,
    STATUS_CALCULATOR_ERROR: NEBCalculatorError,
    STATUS_MISSING_ENDPOINTS: NEBMissingEndpointsError,
    STATUS_UNSUPPORTED_STATE: NEBElectronicStateError,
    STATUS_RESTART_MISMATCH: NEBRestartMismatchError,
    STATUS_CONSTRAINT_CONFLICT: NEBConstraintConflictError,
}


@dataclass(frozen=True)
class DeclaredElectronicState:
    """Everything the handoff declares about the electronic state.

    ``charge`` is the total charge of the cell and ``multiplicity`` is
    ``2S + 1``. ``unrestricted`` asks for a spin-polarized treatment. Formal
    charges are ``(atom index, charge)`` pairs and radical sites are atom
    indices, for the reactant and the product endpoint; they are empty when
    the handoff declares only a charge and a multiplicity. ``record`` is the
    unmodified ``electronic_state`` object of the handoff payload.
    """

    charge: int
    multiplicity: int
    unrestricted: bool
    n_electrons: int | None
    reactant_formal_charges: tuple[tuple[int, int], ...]
    product_formal_charges: tuple[tuple[int, int], ...]
    reactant_radical_sites: tuple[int, ...]
    product_radical_sites: tuple[int, ...]
    record: dict[str, Any]

    @classmethod
    def from_handoff(cls, handoff: ReactiveHandoff) -> "DeclaredElectronicState":
        record = dict(handoff.electronic_state)

        def side(name: str, key: str) -> list[Any]:
            return list((record.get(name) or {}).get(key, []))

        return cls(
            charge=int(handoff.charge),
            multiplicity=int(handoff.multiplicity),
            unrestricted=bool(record.get("unrestricted", handoff.multiplicity != 1)),
            n_electrons=record.get("n_electrons"),
            reactant_formal_charges=tuple((int(i), int(q)) for i, q in side("reactant", "formal_charges")),
            product_formal_charges=tuple((int(i), int(q)) for i, q in side("product", "formal_charges")),
            reactant_radical_sites=tuple(int(i) for i in side("reactant", "radical_sites")),
            product_radical_sites=tuple(int(i) for i in side("product", "radical_sites")),
            record=record,
        )

    @property
    def is_neutral_closed_shell(self) -> bool:
        return self.charge == 0 and self.multiplicity == 1 and not self.unrestricted


#: name -> factory(state, **parameters) -> ASE calculator
CALCULATORS: dict[str, CalculatorFactory] = {
    "emt": lambda state, **parameters: EMT(**parameters),
    "lj": lambda state, **parameters: LennardJones(**parameters),
}
#: Names whose factory sets up the calculator for the declared state.
STATE_AWARE_CALCULATORS: set[str] = set()


def register_calculator(
    name: str, factory: CalculatorFactory, *, supports_electronic_state: bool = False
) -> None:
    """Register ``factory(state, **parameters) -> calculator``.

    The factory is called once per image with the
    :class:`DeclaredElectronicState`. Pass ``supports_electronic_state=True``
    only when the returned calculator is set up for the declared charge,
    multiplicity and spin treatment. Without it the driver refuses a charged
    or open-shell handoff with ``unsupported_electronic_state``. A factory
    passed directly to :func:`run_neb` declares support through a
    ``supports_electronic_state = True`` attribute.
    """
    CALCULATORS[str(name)] = factory
    STATE_AWARE_CALCULATORS.discard(str(name))
    if supports_electronic_state:
        STATE_AWARE_CALCULATORS.add(str(name))


@dataclass(frozen=True)
class NEBSettings:
    """Numerical settings of one run. All of them are written to the log."""

    climb: bool = True
    fmax: float = 0.05
    max_steps: int = 200
    spring_constant: float = 0.1
    optimizer: str = "FIRE"
    method: str = "improvedtangent"
    fixed_atoms: tuple[int, ...] = ()
    calculator_parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class NEBReport:
    """Outcome of one run, with everything a reported barrier must carry."""

    status: str
    message: str
    calculator: str
    charge: int
    multiplicity: int
    n_images: int
    fmax_criterion: float
    climb: bool
    steps: int
    restarts: int
    final_fmax: float | None
    energies_eV: list[float]
    max_forces_eV_per_A: list[float]
    highest_image: int | None
    barrier_forward_eV: float | None
    barrier_reverse_eV: float | None
    path_sha256: str | None
    bond_invariant: dict[str, Any]
    log_path: str
    band_path: str
    first_lambda: float = 0.0
    last_lambda: float = 1.0
    endpoint_energy_note: str = ENDPOINT_ENERGY_NOTE
    electronic_state: dict[str, Any] = field(default_factory=dict)
    state_on_images: dict[str, Any] = field(default_factory=dict)
    calculator_fingerprint: str = ""
    fixed_atoms: list[int] = field(default_factory=list)
    fixed_atoms_from_images: list[int] = field(default_factory=list)

    @property
    def converged(self) -> bool:
        return self.status == STATUS_CONVERGED

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def raise_for_status(self) -> None:
        """Raise the named error unless the band converged."""
        if not self.converged:
            raise _ERRORS.get(self.status, NEBDriverError)(self.message)

    def summary(self) -> str:
        """Plain-text convergence report."""
        lines = [
            f"status: {self.status}",
            f"message: {self.message}",
            f"calculator: {self.calculator}",
            f"calculator fingerprint: {self.calculator_fingerprint}",
            f"total charge: {self.charge}   multiplicity: {self.multiplicity}   "
            f"unrestricted: {self.electronic_state.get('unrestricted')}",
            f"state set on images: {self.state_on_images}",
            f"end images at path_lambda {self.first_lambda} and {self.last_lambda}",
            f"fixed atoms: {self.fixed_atoms} (carried by the images: {self.fixed_atoms_from_images})",
            f"images: {self.n_images}   climbing image: {self.climb}",
            f"criterion: band force <= {self.fmax_criterion} eV/A",
            f"steps: {self.steps}   restarts: {self.restarts}   final band force: {self.final_fmax}",
            f"exported path sha256: {self.path_sha256}",
            f"band: {self.band_path}",
            f"log: {self.log_path}",
        ]
        if self.converged:
            lines += [
                f"highest image: {self.highest_image}",
                f"forward barrier: {self.barrier_forward_eV:.6f} eV",
                f"reverse barrier: {self.barrier_reverse_eV:.6f} eV",
                f"note: {self.endpoint_energy_note}",
            ]
        else:
            lines.append("no barrier is reported: the run did not end in a converged band")
        return "\n".join(lines) + "\n"


def _load(source: Any) -> ReactiveHandoff:
    if isinstance(source, (str, Path)):
        return read_reactive_path_trajectory(source)
    frames = source.images if isinstance(source, ReactiveHandoff) else source
    return reactive_path_from_ase_images(frames)


def _fingerprint(name: str, parameters: dict[str, Any]) -> str:
    text = json.dumps({"calculator": name, "parameters": parameters}, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_restart(
    log_path: Path, band_path: Path, binding: dict[str, Any]
) -> tuple[ReactiveHandoff, list[dict[str, Any]], int]:
    if not log_path.is_file() or not band_path.is_file():
        raise NEBRestartMismatchError(f"restart requires both {LOG_NAME} and {BAND_NAME}")
    try:
        previous = json.loads(log_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise NEBRestartMismatchError(f"invalid restart log: {error}") from None
    if not isinstance(previous, dict) or previous.get("schema") != LOG_SCHEMA:
        raise NEBRestartMismatchError("missing or unsupported restart log schema")

    stored_binding = previous.get("binding")
    steps = previous.get("steps")
    restarts = previous.get("restarts")
    band_sha256 = previous.get("band_sha256")
    if (
        not isinstance(stored_binding, dict)
        or not isinstance(steps, list)
        or not all(isinstance(step, dict) for step in steps)
        or type(restarts) is not int
        or restarts < 0
        or not isinstance(band_sha256, str)
    ):
        raise NEBRestartMismatchError("incomplete restart log")
    different = sorted(
        key
        for key, value in binding.items()
        if key not in stored_binding or value != stored_binding[key]
    )
    if different:
        raise NEBRestartMismatchError(f"the restart binding differs in {different}")

    try:
        if hashlib.sha256(band_path.read_bytes()).hexdigest() != band_sha256:
            raise NEBRestartMismatchError(f"{BAND_NAME} does not match the restart log")
        stored = read_reactive_path_trajectory(band_path)
    except (OSError, ReactiveHandoffError) as error:
        raise NEBRestartMismatchError(f"invalid restart band: {error}") from None
    return stored, steps, restarts + 1


def _image_fixed_atoms(images: Sequence[Atoms]) -> tuple[list[int] | None, str]:
    """Atoms fixed by ``FixAtoms`` constraints the images already carry."""
    per_image = []
    for image in images:
        indices: set[int] = set()
        for constraint in image.constraints:
            if not isinstance(constraint, FixAtoms):
                return None, f"unsupported constraint {type(constraint).__name__} on an image"
            indices.update(int(index) for index in constraint.get_indices())
        per_image.append(sorted(indices))
    if any(item != per_image[0] for item in per_image):
        return None, "the images carry different FixAtoms constraints"
    return per_image[0], ""


def _apply_declared_state(
    images: Sequence[Atoms], lambdas: Sequence[float], state: DeclaredElectronicState
) -> dict[str, Any]:
    """Set initial charges and moments where the declaration determines them.

    An endpoint image gets the values of its own side. An interior image gets
    a value only on atoms where both sides agree; atoms whose value changes
    along the path are left at zero and listed. Moments are set to one per
    radical site only when the radical count equals ``multiplicity - 1`` on
    both sides, that is, when all unpaired electrons are parallel. Any other
    spin coupling is not fixed by the declaration and is left to the caller.
    """
    count = len(images[0])

    def dense(pairs: Sequence[tuple[int, int]]) -> np.ndarray:
        values = np.zeros(count)
        for index, value in pairs:
            values[index] += value
        return values

    charges = (dense(state.reactant_formal_charges), dense(state.product_formal_charges))
    moments = (
        dense([(index, 1) for index in state.reactant_radical_sites]),
        dense([(index, 1) for index in state.product_radical_sites]),
    )
    unpaired = state.multiplicity - 1
    moments_determined = all(int(side.sum()) == unpaired for side in moments)
    summary: dict[str, Any] = {
        "initial_charges": "formal charges" if any(side.any() for side in charges) else "none declared",
        "initial_magnetic_moments": (
            "none declared"
            if not any(side.any() for side in moments) and unpaired == 0
            else "one per radical site"
            if moments_determined
            else "not set: the declaration does not fix the spin coupling"
        ),
        "atoms_changing_formal_charge": [int(i) for i in np.flatnonzero(charges[0] != charges[1])],
        "atoms_changing_radical_count": [int(i) for i in np.flatnonzero(moments[0] != moments[1])],
    }
    for image, lam in zip(images, lambdas):
        for sides, setter, enabled in (
            (charges, image.set_initial_charges, True),
            (moments, image.set_initial_magnetic_moments, moments_determined),
        ):
            if not enabled or not any(side.any() for side in sides):
                continue
            if lam == 0.0:
                values = sides[0]
            elif lam == 1.0:
                values = sides[1]
            else:
                values = np.where(sides[0] == sides[1], sides[0], 0.0)
            setter(values)
    return summary


def _constraint_problems(
    images: Sequence[Atoms], reference: Sequence[np.ndarray], cell: np.ndarray,
    fixed: Sequence[int], handoff: ReactiveHandoff,
) -> tuple[list[str], dict[str, Any]]:
    problems: list[str] = []
    for index, image in enumerate(images):
        if np.abs(np.asarray(image.cell) - cell).max() > GEOMETRY_TOLERANCE_A:
            problems.append(f"image {index}: the cell changed in a fixed-cell run")
        if fixed and np.abs(image.positions[list(fixed)] - reference[index][list(fixed)]).max() > GEOMETRY_TOLERANCE_A:
            problems.append(f"image {index}: a fixed atom moved")
    invariant = check_reactive_bond_invariant(
        images, handoff.bond_changes, bond_scale=handoff.bond_scale
    )
    problems += invariant["violations"]
    return problems, invariant


def run_neb(
    source: Any,
    *,
    calculator: str | CalculatorFactory,
    workdir: str | Path,
    settings: NEBSettings | None = None,
    restart: bool = False,
) -> NEBReport:
    """Optimize a fixed-cell band with ASE's NEB and report the outcome.

    ``source`` is a handoff trajectory path, contract images or a
    ``ReactiveHandoff``. ``calculator`` is a registered name or a factory
    ``factory(state, **parameters)``.

    ``FixAtoms`` constraints already on the images are kept and combined with
    ``settings.fixed_atoms``; the report lists both. The stored band keeps the
    constraints the images came with.

    With ``restart=True`` the band stored in ``workdir`` by an earlier run
    replaces the geometry of ``source`` and the step log continues. The
    restart requires a complete checkpoint and matching initial path,
    reaction declaration, calculator, parameters, and constraints.
    A restart refused during validation leaves the run files untouched.

    A new run writes the log, the band and a text report.
    Nothing is raised for a failed run unless
    :meth:`NEBReport.raise_for_status` is called.
    """
    settings = settings or NEBSettings()
    if settings.optimizer not in _OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {sorted(_OPTIMIZERS)}")
    target = Path(workdir)
    log_path, band_path = target / LOG_NAME, target / BAND_NAME

    handoff = _load(source)
    declared = DeclaredElectronicState.from_handoff(handoff)
    if isinstance(calculator, str):
        name, factory = calculator, CALCULATORS[calculator]
        state_aware = calculator in STATE_AWARE_CALCULATORS
    else:
        name, factory = getattr(calculator, "__name__", "custom"), calculator
        state_aware = bool(getattr(calculator, "supports_electronic_state", False))
    image_fixed, constraint_message = _image_fixed_atoms(handoff.images)
    settings_fixed = sorted({int(index) for index in settings.fixed_atoms})
    fixed = sorted(set(image_fixed or ()) | set(settings_fixed))
    factory_type = type(factory)
    factory_module = getattr(factory, "__module__", factory_type.__module__)
    if factory_module == __name__:
        factory_module = Path(__file__).stem
    factory_name = getattr(factory, "__qualname__", factory_type.__qualname__)
    endpoint_provenance = handoff.provenance.get("endpoints")
    source_mapping = (
        endpoint_provenance.get("source_product_index_by_reactant")
        if isinstance(endpoint_provenance, dict)
        else None
    )
    binding = {
        "path_sha256": handoff.provenance.get("path_sha256"),
        "initial_geometry_sha256": handoff.geometry_sha256,
        "path_lambdas": list(handoff.lambdas),
        "bond_changes": sorted(
            [
                min(change.atom_i, change.atom_j),
                max(change.atom_i, change.atom_j),
                change.reactant_bonded,
                change.product_bonded,
            ]
            for change in handoff.bond_changes
        ),
        "bond_scale": handoff.bond_scale,
        "product_index_by_reactant": list(handoff.result.product_index_by_reactant),
        "product_image_shifts": [list(row) for row in handoff.result.product_image_shifts],
        "source_product_index_by_reactant": source_mapping,
        "calculator": str(name),
        "calculator_factory": f"{factory_module}.{factory_name}",
        "calculator_fingerprint": _fingerprint(str(name), settings.calculator_parameters),
        "calculator_supports_electronic_state": state_aware,
        "charge": declared.charge,
        "multiplicity": declared.multiplicity,
        "electronic_state": declared.record,
        "fixed_atoms": fixed,
        "fixed_atoms_from_images": image_fixed,
        "settings_fixed_atoms": settings_fixed,
    }

    previous_steps: list[dict[str, Any]] = []
    restarts = 0
    refusal: tuple[str, str] | None = None
    if restart:
        try:
            handoff, previous_steps, restarts = _read_restart(log_path, band_path, binding)
        except NEBRestartMismatchError as error:
            refusal = (STATUS_RESTART_MISMATCH, str(error))

    images = [image.copy() for image in handoff.images]
    original_constraints = [list(image.constraints) for image in images]
    for image in images:
        image.set_constraint(FixAtoms(indices=fixed) if fixed else None)
    start_positions = [image.positions.copy() for image in images]
    cell = np.asarray(images[0].cell, dtype=float).copy()
    state_on_images: dict[str, Any] = {}

    steps: list[dict[str, Any]] = list(previous_steps)
    state: dict[str, Any] = {"final_fmax": None, "steps": 0}
    energies: list[float] = []
    max_forces: list[float] = []
    invariant: dict[str, Any] = {"satisfied": None, "violations": [], "declared_pairs": []}

    if refusal is None and image_fixed is None:
        refusal = (STATUS_CONSTRAINT_CONFLICT, constraint_message)
    if refusal is None and len(fixed) >= len(images[0]):
        refusal = (
            STATUS_CONSTRAINT_CONFLICT,
            "the constraints on the images and settings.fixed_atoms leave no atom free",
        )
    if refusal is None:
        try:
            invariant = check_reactive_neb_band(handoff)
        except ReactiveHandoffFormatError as error:
            refusal = (STATUS_MISSING_ENDPOINTS, str(error))
        else:
            if not invariant["satisfied"]:
                refusal = (
                    STATUS_BROKEN_CONSTRAINT,
                    "input band: " + "; ".join(invariant["violations"]),
                )
    if refusal is None and not declared.is_neutral_closed_shell and not state_aware:
        refusal = (
            STATUS_UNSUPPORTED_STATE,
            f"calculator {name!r} does not declare support for an electronic state, and "
            f"the handoff declares charge {declared.charge}, multiplicity "
            f"{declared.multiplicity}, unrestricted {declared.unrestricted}",
        )
    if refusal is not None:
        status, message = refusal
    else:
        state_on_images = _apply_declared_state(images, handoff.lambdas, declared)
        try:
            for image in images:
                image.calc = factory(declared, **settings.calculator_parameters)
            band = NEB(
                images,
                k=settings.spring_constant,
                climb=settings.climb,
                method=settings.method,
                allow_shared_calculator=False,
            )
            optimizer = _OPTIMIZERS[settings.optimizer](band, logfile=None)

            def record() -> None:
                band_forces = band.get_forces()
                state["final_fmax"] = float(np.sqrt((band_forces**2).sum(axis=1).max()))
                state["steps"] = int(optimizer.nsteps)
                steps.append(
                    {
                        "step": len(steps),
                        "band_fmax_eV_per_A": state["final_fmax"],
                        "energies_eV": [float(image.get_potential_energy()) for image in images],
                        "max_forces_eV_per_A": [
                            float(np.sqrt((image.get_forces() ** 2).sum(axis=1).max()))
                            for image in images
                        ],
                    }
                )

            optimizer.attach(record)
            optimizer.run(fmax=settings.fmax, steps=settings.max_steps)
            energies = steps[-1]["energies_eV"]
            max_forces = steps[-1]["max_forces_eV_per_A"]
        except Exception as error:  # the calculator is caller code; name the failure
            status = STATUS_CALCULATOR_ERROR
            message = f"{type(error).__name__}: {error}"
        else:
            problems, invariant = _constraint_problems(
                images, start_positions, cell, fixed, handoff
            )
            if problems:
                status = STATUS_BROKEN_CONSTRAINT
                message = "optimized band: " + "; ".join(problems)
            elif state["final_fmax"] is not None and state["final_fmax"] <= settings.fmax:
                status = STATUS_CONVERGED
                message = f"band force {state['final_fmax']:.6g} eV/A is within {settings.fmax} eV/A"
            else:
                status = STATUS_UNCONVERGED
                message = (
                    f"band force {state['final_fmax']} eV/A is above {settings.fmax} eV/A "
                    f"after {state['steps']} steps"
                )

    converged = status == STATUS_CONVERGED
    highest = int(np.argmax(energies)) if converged else None
    report = NEBReport(
        status=status,
        message=message,
        calculator=str(name),
        charge=declared.charge,
        multiplicity=declared.multiplicity,
        n_images=len(images),
        fmax_criterion=float(settings.fmax),
        climb=bool(settings.climb),
        steps=len(steps),
        restarts=restarts,
        final_fmax=state["final_fmax"],
        energies_eV=list(energies),
        max_forces_eV_per_A=list(max_forces),
        highest_image=highest,
        barrier_forward_eV=float(energies[highest] - energies[0]) if converged else None,
        barrier_reverse_eV=float(energies[highest] - energies[-1]) if converged else None,
        path_sha256=binding["path_sha256"],
        bond_invariant={
            "satisfied": invariant["satisfied"],
            "violations": invariant["violations"],
            "declared_pairs": invariant["declared_pairs"],
        },
        log_path=str(log_path),
        band_path=str(band_path),
        first_lambda=float(handoff.lambdas[0]),
        last_lambda=float(handoff.lambdas[-1]),
        electronic_state={
            "charge": declared.charge,
            "multiplicity": declared.multiplicity,
            "unrestricted": declared.unrestricted,
            "record": declared.record,
        },
        state_on_images=state_on_images,
        calculator_fingerprint=binding["calculator_fingerprint"],
        fixed_atoms=list(fixed),
        fixed_atoms_from_images=list(image_fixed or []),
    )
    if restart and refusal is not None:
        return report

    stored_images = []
    for index, image in enumerate(images):
        copy = image.copy()
        copy.set_constraint(original_constraints[index] or None)
        if energies:
            copy.info["neb_energy_eV"] = energies[index]
            copy.info["neb_max_force_eV_per_A"] = max_forces[index]
        stored_images.append(copy)
    write_reactive_path_trajectory(stored_images, band_path)
    log = {
        "schema": LOG_SCHEMA,
        "handoff_version": handoff.version,
        "settings": asdict(settings),
        "binding": binding,
        "band_sha256": hashlib.sha256(band_path.read_bytes()).hexdigest(),
        "restarts": restarts,
        "report": {k: v for k, v in report.to_dict().items() if k not in {"log_path", "band_path"}},
        "steps": steps,
    }
    log_path.write_text(json.dumps(log, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (target / REPORT_NAME).write_text(report.summary(), encoding="utf-8")
    return report

def build_synthetic_example():
    """Synthetic periodic atom-transfer path for a smoke run.

    Returns ``(images, settings)``. The geometry is invented for testing the
    workflow. It is not derived from a simulation or an experiment and is not
    a model of any material. Heavy atoms are held fixed and the Lennard-Jones
    parameters are arbitrary, so the resulting number has no physical meaning.
    """
    from molcrys_kit.operations import (
        DeclaredReaction,
        ReactiveElectronicState,
        ReactivePathConfig,
        build_reactive_endpoints,
        interpolate_reactive_endpoints,
        reactive_path_to_ase_images,
    )

    cell = np.array([[9.0, 0.0, 0.0], [0.8, 8.5, 0.0], [0.3, 0.4, 8.0]])
    positions = np.array(
        [
            [8.2, 4.0, 4.0],
            [8.2, 5.4, 4.0],
            [9.23, 4.0, 4.0],
            [1.9, 4.0, 4.0],  # periodic image of the acceptor at x = 10.9
            [1.9, 2.6, 4.0],
            [4.0, 1.0, 1.0],
            [4.0, 2.35, 1.0],
        ]
    )
    frame = Atoms("NCHOCFB", positions=positions, cell=cell, pbc=True)
    endpoints = build_reactive_endpoints(
        frame,
        DeclaredReaction.proton_transfer(donor=0, hydrogen=2, acceptor=3),
        electronic_state=ReactiveElectronicState(
            total_charge=0, multiplicity=1, formal_charges={0: 1, 3: -1}
        ),
        source="synthetic example; not derived from a simulation",
    )
    result = interpolate_reactive_endpoints(endpoints, config=ReactivePathConfig(n_images=7))
    settings = NEBSettings(
        fmax=0.01,
        max_steps=300,
        fixed_atoms=(0, 1, 3, 4, 5, 6),
        calculator_parameters={"sigma": 0.95, "epsilon": 1.0},
    )
    return reactive_path_to_ase_images(result), settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trajectory", nargs="?", help="handoff trajectory (.extxyz or .traj)")
    parser.add_argument("--calculator", default="lj", choices=sorted(CALCULATORS))
    parser.add_argument("--workdir", default="neb_run")
    parser.add_argument("--fmax", type=float, default=NEBSettings.fmax)
    parser.add_argument("--steps", type=int, default=NEBSettings.max_steps)
    parser.add_argument("--no-climb", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--synthetic-example", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.synthetic_example:
        source, settings = build_synthetic_example()
    elif arguments.trajectory:
        source = arguments.trajectory
        settings = NEBSettings(
            climb=not arguments.no_climb, fmax=arguments.fmax, max_steps=arguments.steps
        )
    else:
        parser.error("give a trajectory or --synthetic-example")
    report = run_neb(
        source,
        calculator=arguments.calculator,
        workdir=arguments.workdir,
        settings=settings,
        restart=arguments.restart,
    )
    print(report.summary(), end="")
    return 0 if report.converged else 1


if __name__ == "__main__":
    raise SystemExit(main())
