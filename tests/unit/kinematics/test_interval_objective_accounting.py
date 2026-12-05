import time
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.kinematics import ContactPolicy, KinematicModel, tangent_size
from molcrys_kit.kinematics._contact_objective import _Pair, contact_energy_gradient
from molcrys_kit.kinematics.optimize import SolverBudget, SolverStatus, TrajectoryObjective, optimize_kinematic_states
from molcrys_kit.structures.crystal import MolecularCrystal


def test_positive_sub_clearance_penalty_is_included_in_independent_objective():
    crystal = MolecularCrystal(np.diag([10.] * 3), [Atoms("He", positions=[[0, 0, 0]]),
                                                    Atoms("He", positions=[[1.02, 0, 0]])], pbc=(False,) * 3)
    model = KinematicModel.from_structure(crystal)
    state = model.reference_state()
    pair = _Pair(0, 1, (0, 0, 0))
    policy = ContactPolicy(default_min_separation_A=1.)
    bound = policy.bind(model)
    clearance = 0.05

    def term(states, free):
        # This representative witness is on frozen geometry. It can carry a
        # positive reserve-shortfall penalty despite meeting the hard minimum.
        value, _ = contact_energy_gradient(model, states[0], model.forward(states[0]),
                                           None, bound, [pair], variable_cell=False, clearance_A=clearance)
        return value, np.zeros(len(free) * tangent_size(model))

    def independently_rebuild(states):
        distance = np.linalg.norm(np.diff(model.forward(states[0]), axis=0)[0])
        return max(0., policy.default_min_separation_A + clearance - distance) ** 2

    result = optimize_kinematic_states(
        model, (state,) * 3, objective=TrajectoryObjective(contact_policy=policy),
        _interval_term=term, _independent_interval_value=independently_rebuild,
    )
    report = result.contact_report
    assert result.status is SolverStatus.CONVERGED
    assert report["independent_violations"] == 0
    assert report["independent_interval_objective"] == pytest.approx(.03 ** 2)
    assert report["independent_total_objective"] == pytest.approx(result.final_value)
    assert report["objective_consistent"]



def test_expired_final_validation_never_reports_a_clearance_certificate(monkeypatch):
    from molcrys_kit.kinematics import _contact_geometry, optimize

    model = KinematicModel.from_structure(Atoms("C2", positions=[[0, 0, 0], [1.5, 0, 0]]))
    state = model.reference_state()
    clock = [0.]
    monkeypatch.setattr(optimize, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter))
    original = _contact_geometry.severe_overlap_report

    def expire_before_next_frame(*args):
        clock[0] = 2.
        return original(*args)

    monkeypatch.setattr(_contact_geometry, "severe_overlap_report", expire_before_next_frame)
    result = optimize_kinematic_states(model, (state,) * 3, budget=SolverBudget(max_wall_seconds=1.0))
    assert result.status is SolverStatus.BUDGET_EXHAUSTED
    assert result.contact_report["clearance_certificate"] == "not_evaluated"
    assert result.contact_report["independent_validation_complete"] is False
    assert result.contact_report["phase_wall_seconds"]["independent_validation"] >= 0
