"""Measure Packmol and MolCrysKit on the same finite-box water packing cases.

Run from a checkout with desktop dependencies and an optional Packmol binary.
Each engine runs in a fresh subprocess so peak RSS is attributable to that case.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import Atoms
from ase.io import read, write
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from molcrys_kit.geometry.contacts import ContactRules, iter_contact_violations
from molcrys_kit.geometry.regions import ImplicitShape, RegionConstraint
from molcrys_kit.kinematics import TemplateKinematics, apply_tangent, tangent_size, tangent_slices
from molcrys_kit.operations import (
    ArticulatedPolicy, EnsemblePolicy, MolecularPose, MolecularTemplate, PackingComponent,
    PackingDomain, PackingOptions, PackingProblem, PackingRegion, RigidPolicy, pack_molecules,
)

_WATER = Atoms("OH2", positions=[(0, 0, 0), (.9572, 0, 0), (-.23999, .92663, 0)])
_LIMIT = 1.4
_TOLERANCE = .002


def measure(engine, count, seed, packmol):
    side = 3.8 * count ** (1 / 3)
    cell = np.eye(3) * side
    pbc = (False, False, False)
    start = perf_counter()
    status = "ok"
    if engine == "mck":
        template = MolecularTemplate(_WATER, bonds=((0, 1, 1), (0, 2, 1)))
        result = pack_molecules(PackingProblem(
            PackingDomain(cell, pbc), (PackingComponent(template, count),),
            contact_policy=ContactRules(default_A=_LIMIT, tolerance_A=_TOLERANCE),
            region_tolerance_A=_TOLERANCE,
        ), PackingOptions(seed=seed, max_attempts=1, max_iterations=100, max_seconds=180))
        atoms = result.to_ase() if result.accepted else Atoms()
        status = result.status.value
        usage = resource.getrusage(resource.RUSAGE_SELF)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write(directory / "water.xyz", _WATER, format="xyz")
            spec = f"""tolerance {_LIMIT}
filetype xyz
seed {seed}
precision 0.000001
nloop 100
output packed.xyz
structure water.xyz
  number {count}
  inside box 0. 0. 0. {side:.10f} {side:.10f} {side:.10f}
end structure
"""
            try:
                run = subprocess.run(
                    [packmol], cwd=tmp, input=spec, capture_output=True, text=True, timeout=180,
                )
                path = directory / "packed.xyz"
                atoms = read(path) if path.is_file() and run.returncode == 0 else Atoms()
                if not len(atoms):
                    status = "no_output"
            except subprocess.TimeoutExpired:
                atoms, status = Atoms(), "timeout"
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    seconds = perf_counter() - start
    match = len(atoms) == 3 * count
    peak_violation = None
    if match:
        ids = tuple(map(str, range(len(atoms))))
        contacts = iter_contact_violations(
            atoms.positions, cell, pbc, atom_ids=ids, atom_types=atoms.get_chemical_symbols(),
            owners=np.repeat(np.arange(count), 3),
            rules=ContactRules(default_A=_LIMIT, exclude_same_instance_zero=True),
            backend="ase",
        )
        peak_violation = max(
            max((contact.overlap_A for contact in contacts), default=0.),
            float(np.max(-atoms.positions, initial=0.)),
            float(np.max(atoms.positions - side, initial=0.)),
        )
    return {
        "engine": engine, "seed": seed, "requested_atoms": 3 * count,
        "actual_atoms": len(atoms), "success": match and peak_violation <= _TOLERANCE,
        "status": status, "max_violation_A": peak_violation, "seconds": seconds,
        "peak_rss_kib": usage.ru_maxrss,
    }



def measure_conformation(mode, seed):
    template = MolecularTemplate(
        Atoms("C4", positions=[(0, 0, 0), (1.5, 0, 0), (2.2, 1.3, 0), (3.65, 1.3, .4)]),
        bonds=((0, 1, 1), (1, 2, 1), (2, 3, 1)),
    )
    policy = ArticulatedPolicy()
    compiled = TemplateKinematics.compile(template, decomposition=policy.decomposition)
    joint = compiled.model.joints[0].joint_id
    tangent = np.zeros(tangent_size(compiled.model))
    tangent[tangent_slices(compiled.model)[f"joint:{joint}"]] = 1.3
    target = compiled.model.forward(apply_tangent(compiled.model, compiled.reference_state, tangent))
    conformer = MolecularTemplate(Atoms("C4", positions=target), bonds=template.bonds)
    policies = {
        "rigid": RigidPolicy(),
        "ensemble": EnsemblePolicy((template, conformer), probabilities=(.5, .5)),
        "articulated": ArticulatedPolicy(joint_bounds_rad={joint: (0., 1.7)}),
    }
    regions = tuple(
        PackingRegion(RegionConstraint(ImplicitShape.sphere(.13), center=point + 5.), (i,))
        for i, point in enumerate(target)
    )
    problem = PackingProblem(
        PackingDomain(np.eye(3) * 16., (False, False, False)), (
            PackingComponent(template, 1, policies[mode], initial_poses=(
                MolecularPose(template, [5./16.] * 3, anchor=0),
            ), regions=regions),
        ), contact_policy=ContactRules(default_A=.8), region_tolerance_A=1e-5,
    )
    start = perf_counter()
    outcome = pack_molecules(problem, PackingOptions(seed=seed, max_attempts=2, max_iterations=240))
    seconds = perf_counter() - start
    rmsd = None
    if outcome.accepted:
        points = outcome.to_ase().positions
        reference = template.atoms.positions
        _, deviation = Rotation.align_vectors(points - points.mean(0), reference - reference.mean(0))
        rmsd = deviation / np.sqrt(len(points))
    return {
        "mode": mode, "seed": seed, "success": outcome.accepted,
        "max_region_violation_A": outcome.max_region_violation_A,
        "max_contact_violation_A": outcome.max_contact_violation_A,
        "conformer_index": outcome.conformer_indices[0] if outcome.accepted else None,
        "rmsd_after_rigid_alignment_A": rmsd, "seconds": seconds,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=[30, 333, 3333])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 23, 47])
    parser.add_argument("--packmol", default="packmol")
    parser.add_argument("--conformations", action="store_true")
    parser.add_argument("--mode", choices=("rigid", "ensemble", "articulated"))
    parser.add_argument("--engine", choices=("mck", "packmol"))
    options = parser.parse_args()
    if options.mode:
        print(json.dumps(measure_conformation(options.mode, options.seeds[0])))
        return
    if options.conformations:
        for seed in options.seeds:
            for mode in ("rigid", "ensemble", "articulated"):
                print(subprocess.check_output([
                    sys.executable, __file__, "--mode", mode, "--seeds", str(seed),
                ], text=True).strip(), flush=True)
        return
    if options.engine:
        print(json.dumps(measure(options.engine, options.counts[0], options.seeds[0], options.packmol)))
        return
    for count in options.counts:
        for seed in options.seeds:
            for engine in ("mck", "packmol"):
                command = [
                    sys.executable, __file__, "--engine", engine, "--counts", str(count),
                    "--seeds", str(seed), "--packmol", options.packmol,
                ]
                print(subprocess.check_output(command, text=True).strip(), flush=True)


if __name__ == "__main__":
    main()
