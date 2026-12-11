"""Reference external driver: fixed-cell NEB over reactive handoff images.

MolCrysKit generates, validates and exports geometric initial paths. It does
not implement a nudged elastic band optimizer. This script is an *external*
driver: it reads images that follow the reactive handoff contract
(``docs/reactive-handoff.md``), runs ASE's own NEB (``ase.mep.NEB``) with a
caller-chosen calculator, and writes a log, a restartable band and a
convergence report. It uses only public MolCrysKit names, so it can be copied
and adapted.

Reading the result: the report is about the band that was optimized with the
named calculator on the declared charge and multiplicity. A lower energy of
an *initial* path is not evidence of a better minimum-energy path, and an
unconverged band has no barrier. The built-in calculators are analytic test
potentials (EMT, Lennard-Jones); they ignore the declared electronic state and
say nothing about real chemistry. Register a production calculator with
:func:`register_calculator`; its factory receives the charge and multiplicity.

Named outcomes (``NEBReport.status``):

``converged``
    the band force is below ``fmax``;
``unconverged``
    the step budget ran out first;
``broken_constraint``
    an undeclared bond formed or broke, the cell changed, or a fixed atom
    moved;
``calculator_error``
    the calculator raised while evaluating an image.

Usage::

    python examples/reactive_neb_driver.py band.extxyz --calculator lj \
        --workdir neb_run --fmax 0.05 --steps 200
"""

from __future__ import annotations

import argparse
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
    check_reactive_bond_invariant,
    reactive_path_from_ase_images,
    read_reactive_path_trajectory,
    write_reactive_path_trajectory,
)

LOG_SCHEMA = "reactive_neb_driver.log.v1"
LOG_NAME = "neb_log.json"
BAND_NAME = "neb_band.extxyz"
REPORT_NAME = "neb_report.txt"

STATUS_CONVERGED = "converged"
STATUS_UNCONVERGED = "unconverged"
STATUS_BROKEN_CONSTRAINT = "broken_constraint"
STATUS_CALCULATOR_ERROR = "calculator_error"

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


_ERRORS = {
    STATUS_UNCONVERGED: NEBUnconvergedError,
    STATUS_BROKEN_CONSTRAINT: NEBConstraintError,
    STATUS_CALCULATOR_ERROR: NEBCalculatorError,
}

#: name -> factory(charge=..., multiplicity=..., **parameters) -> ASE calculator
CALCULATORS: dict[str, CalculatorFactory] = {
    "emt": lambda charge, multiplicity, **parameters: EMT(**parameters),
    "lj": lambda charge, multiplicity, **parameters: LennardJones(**parameters),
}


def register_calculator(name: str, factory: CalculatorFactory) -> None:
    """Register ``factory(charge=..., multiplicity=..., **parameters)``.

    The factory is called once per image. It must return a calculator that is
    set up for the given total charge and spin multiplicity.
    """
    CALCULATORS[str(name)] = factory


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
            f"total charge: {self.charge}   multiplicity: {self.multiplicity}",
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
            ]
        else:
            lines.append("no barrier is reported for a band that did not converge")
        return "\n".join(lines) + "\n"


def _load(source: Any) -> ReactiveHandoff:
    if isinstance(source, ReactiveHandoff):
        return source
    if isinstance(source, (str, Path)):
        return read_reactive_path_trajectory(source)
    return reactive_path_from_ase_images(list(source))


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
    ``ReactiveHandoff``. ``calculator`` is a registered name or a factory.
    With ``restart=True`` the band stored in ``workdir`` by an earlier run
    replaces ``source`` and the step log continues. The log, the band and a
    text report are written on every outcome; nothing is raised for a failed
    run unless :meth:`NEBReport.raise_for_status` is called.
    """
    settings = settings or NEBSettings()
    target = Path(workdir)
    target.mkdir(parents=True, exist_ok=True)
    log_path, band_path = target / LOG_NAME, target / BAND_NAME
    previous_steps: list[dict[str, Any]] = []
    restarts = 0
    if restart and band_path.exists() and log_path.exists():
        previous = json.loads(log_path.read_text(encoding="utf-8"))
        previous_steps = list(previous.get("steps", []))
        restarts = int(previous.get("restarts", 0)) + 1
        handoff = read_reactive_path_trajectory(band_path)
    else:
        handoff = _load(source)

    name = calculator if isinstance(calculator, str) else getattr(calculator, "__name__", "custom")
    factory = CALCULATORS[calculator] if isinstance(calculator, str) else calculator
    if settings.optimizer not in _OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {sorted(_OPTIMIZERS)}")
    images = [image.copy() for image in handoff.images]
    fixed = tuple(int(index) for index in settings.fixed_atoms)
    for image in images:
        image.set_constraint(FixAtoms(indices=list(fixed)) if fixed else None)
    start_positions = [image.positions.copy() for image in images]
    cell = np.asarray(images[0].cell, dtype=float).copy()

    steps: list[dict[str, Any]] = list(previous_steps)
    state: dict[str, Any] = {"final_fmax": None, "steps": 0}
    status, message = STATUS_UNCONVERGED, ""
    energies: list[float] = []
    max_forces: list[float] = []

    problems, invariant = _constraint_problems(images, start_positions, cell, fixed, handoff)
    if problems:
        status = STATUS_BROKEN_CONSTRAINT
        message = "input band: " + "; ".join(problems)
    else:
        try:
            for image in images:
                image.calc = factory(
                    charge=handoff.charge,
                    multiplicity=handoff.multiplicity,
                    **settings.calculator_parameters,
                )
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

    stored = []
    for index, image in enumerate(images):
        copy = image.copy()
        copy.set_constraint(None)
        if energies:
            copy.info["neb_energy_eV"] = energies[index]
            copy.info["neb_max_force_eV_per_A"] = max_forces[index]
        stored.append(copy)
    write_reactive_path_trajectory(stored, band_path)

    converged = status == STATUS_CONVERGED
    highest = int(np.argmax(energies)) if converged else None
    report = NEBReport(
        status=status,
        message=message,
        calculator=str(name),
        charge=handoff.charge,
        multiplicity=handoff.multiplicity,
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
        path_sha256=handoff.provenance.get("path_sha256"),
        bond_invariant={
            "satisfied": invariant["satisfied"],
            "violations": invariant["violations"],
            "declared_pairs": invariant["declared_pairs"],
        },
        log_path=str(log_path),
        band_path=str(band_path),
    )
    log = {
        "schema": LOG_SCHEMA,
        "handoff_version": handoff.version,
        "settings": asdict(settings),
        "restarts": restarts,
        "report": {k: v for k, v in report.to_dict().items() if k not in {"log_path", "band_path"}},
        "electronic_state": handoff.electronic_state,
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
