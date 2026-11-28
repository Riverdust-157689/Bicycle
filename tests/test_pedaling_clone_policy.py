"""Clone correctness stays strict without demanding a deterministic GPU backend."""

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    accepted_clone_check,
    clone_substep_diagnostics,
    complete_clone_check,
    hold_actions,
)


def verified_report():
    return {
        "passed": False,
        "execution_unchanged": True,
        "restore_checks": [
            {"integration_state_max_error": 0.0, "observation_max_error": 0.0},
            {"integration_state_max_error": 0.0, "observation_max_error": 0.0},
        ],
        "repeated_raw_costs_finite": True,
        "repeated_controls_identical": True,
        "repeated_rollouts_agree": False,
        "repeated_crank_phase_max_error": 0.006779,
    }


def test_nondeterministic_gpu_check_does_not_relabel_repeatability_as_passed():
    report = complete_clone_check(verified_report(), require_repeatability=False)
    assert report["passed"] and report["clone_state_verified"]
    assert not report["repeated_rollouts_agree"]
    assert report["repeatability_warning"]
    assert report["passed_scope"] == "state_copy_and_execution_isolation"
    assert accepted_clone_check(report)
    strict = complete_clone_check(verified_report(), require_repeatability=True)
    assert not strict["passed"] and not accepted_clone_check(strict)


@pytest.mark.parametrize(
    "problem",
    ["state", "observation", "nan", "isolation", "missing_probe", "nonfinite_cost", "controls"],
)
def test_diagnostic_mode_never_bypasses_a_real_clone_error(problem):
    report = verified_report()
    report["repeated_rollouts_agree"] = True
    if problem == "state":
        report["restore_checks"][1]["integration_state_max_error"] = 1e-8
    elif problem == "observation":
        report["restore_checks"][0]["observation_max_error"] = 0.01
    elif problem == "nan":
        report["restore_checks"][0]["observation_max_error"] = float("nan")
    elif problem == "isolation":
        report["execution_unchanged"] = False
    elif problem == "missing_probe":
        report["restore_checks"].pop()
    elif problem == "nonfinite_cost":
        report["repeated_raw_costs_finite"] = False
    else:
        report["repeated_controls_identical"] = False
    report = complete_clone_check(report, require_repeatability=False)
    assert not report["passed"] and not accepted_clone_check(report)


def test_loader_accepts_legacy_strict_check_but_not_unverified_warning_only_check():
    assert accepted_clone_check(
        {"passed": True, "execution_unchanged": True, "repeated_rollouts_agree": True}
    )
    bad = {
        "passed": True,
        "execution_unchanged": True,
        "repeatability_required": False,
        "clone_state_verified": True,
        "repeated_rollouts_agree": False,
    }
    assert not accepted_clone_check(bad)


def test_substep_diagnostic_locates_the_first_crank_divergence():
    first = {"qpos": torch.zeros(4, 2, 3), "qvel": torch.zeros(4, 2, 3)}
    second = copy.deepcopy(first)
    second["qpos"][2:, 1, 1] = 0.0002
    second["qvel"][1, 0, 0] = 0.1
    report = clone_substep_diagnostics(first, second, 1, 0.002)
    assert report["first_crank_divergence_substep"] == 3
    assert report["first_crank_divergence_time_s"] == pytest.approx(0.006)
    assert report["first_divergent_world"] == 1
    assert report["max_crank_phase_error_rad"] == pytest.approx(0.0002)


def test_native_diagnostic_captures_every_physics_substep(tmp_path):
    import json
    from pathlib import Path

    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.control.pedaling_mpc import PedalingSamplingMpc
    from bicycle_sim.control.pedaling_native_audit import NativeBatch, NativeClone
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())
    built = build_rider_model(cfg)
    env, rollout = NativePedalingIlEnv(cfg, built), NativeBatch(cfg, built, 4)
    settings = replace(
        PedalingMpcSettings(), candidates=4, horizon_steps=4, knots=2, execute_steps=2
    )
    planner = PedalingSamplingMpc(env, rollout, settings, clone_factory=NativeClone)
    planner.clone.capture()
    actions = hold_actions(env).expand(4, 2, -1).clone()
    before = env.q.clone()
    planner.evaluate(actions, trace_substeps=True)
    trace = planner.last_evaluation["substep_trace"]
    assert trace["qpos"].shape == (2 * cfg["control_decimation"], 4, env.m.nq)
    assert trace["qvel"].shape == (2 * cfg["control_decimation"], 4, env.m.nv)
    torch.testing.assert_close(env.q, before, atol=0, rtol=0)
    path = tmp_path / "clone_substeps.npz"
    np.savez_compressed(path, **{k: v.numpy() for k, v in trace.items()})
    with np.load(path, allow_pickle=False) as archive:
        assert np.isfinite(archive["qpos"]).all() and np.isfinite(archive["qvel"]).all()
