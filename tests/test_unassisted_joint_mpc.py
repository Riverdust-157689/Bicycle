"""Zero-aid checks, real-model prediction/execution, priors and label integrity."""

import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.control.balance_mpc import unassisted_config
from bicycle_sim.control.lookup_balance import rolling_start_velocity
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    require_unassisted,
    validate_planning_environment,
)
from bicycle_sim.control.pedaling_native_audit import NativeClone
from bicycle_sim.control.pedaling_snapshot import integration_state
from bicycle_sim.control.unassisted_joint_mpc import (
    CollectedMotionPrior,
    JointBalanceSettings,
    UnassistedJointMpc,
    qualify_joint_expert,
)
from bicycle_sim.rl.rider_model import build_rider_model


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    source = tmp_path_factory.mktemp("motion_prior")
    original = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
    original.update(episode_seconds=8)
    original["speed_objective"]["success_tail_seconds"] = 4
    cfg = unassisted_config(original)
    built = build_rider_model(cfg)
    q, ctrl, _ = build_start(built, 0)
    # Synthetic labels validate interpolation/schema only. They are never used
    # as an asserted successful physical demonstration by these tests.
    phase = np.linspace(0, 3.2 * 2 * math.pi, 401)
    legs = np.stack(
        [
            np.interp(
                np.remainder(phase, 2 * math.pi),
                np.linspace(0, 2 * math.pi, 25),
                built[3]["leg_table"][:, j],
            )
            for j in range(12)
        ],
        -1,
    )
    legs[0] = ctrl[built[3]["leg_act"]]
    actions = np.zeros((400, 35))
    actions[:, 32] = 0.02 * np.sin(phase[1:])
    before = np.repeat(q[None], 400, 0)
    np.savez_compressed(
        source / "demonstrations.npz",
        crank_before_rad=phase[:-1],
        crank_after_rad=phase[1:],
        leg_target_before=legs[:-1],
        leg_target_after=legs[1:],
        actions=actions,
        qpos_before=before,
    )
    (source / "run.json").write_text(
        json.dumps({"backend": "mjlab/MuJoCo-Warp", "environment": original, "test_fixture": True})
    )
    (source / "results.json").write_text(
        json.dumps(
            {
                "screen_passed": True,
                "error": None,
                "initial_forward_speed_mps": 1.0,
                "initial_crank_speed_rad_s": 0.0,
                "test_fixture": True,
            }
        )
    )
    mujoco.mj_saveModel(built[0], str(source / "scene.mjb"))
    mujoco.mj_saveLastXML(str(source / "scene.xml"), built[0])
    recipe = json.loads(Path("configs/planning/d_unassisted_joint_cem.json").read_text())
    settings = PedalingMpcSettings(**recipe["planner"])
    return cfg, built, source, settings


def make_planner(fixture, *, horizon=4, candidates=12, iterations=1):
    cfg, built, source, base = fixture
    env = NativePedalingIlEnv(cfg, built)
    rollout = NativePedalingIlEnv(cfg, built, worlds=candidates)
    q, ctrl, _ = build_start(built, 0)
    v, _ = rolling_start_velocity(built[0], q, 1.0)
    install_start(env, q, ctrl, "native", initial_qvel=v)
    settings = replace(
        base,
        candidates=candidates,
        horizon_steps=horizon,
        execute_steps=min(2, horizon),
        knots=2,
        iterations=iterations,
    )
    planner = UnassistedJointMpc(
        env,
        rollout,
        built,
        settings,
        JointBalanceSettings(),
        CollectedMotionPrior(source),
        clone_factory=NativeClone,
    )
    return env, rollout, planner


def test_phase_prior_closes_cycle_and_matches_recorded_startup(fixture):
    _, built, source, _ = fixture
    prior = CollectedMotionPrior(source)
    torch.testing.assert_close(
        prior.sample(torch.tensor([0.0]))[0, :12],
        torch.tensor(prior.initial_q[built[3]["leg_q"]], dtype=torch.float32),
        atol=1e-5,
        rtol=0,
    )
    around = prior.sample(torch.tensor([2 * math.pi - 1e-6, 2 * math.pi + 1e-6]))
    assert abs(around[0] - around[1]).max() < 1e-4
    periodic = prior.sample(torch.tensor([6 * math.pi + 0.5, 8 * math.pi + 0.5]))
    torch.testing.assert_close(periodic[0], periodic[1], atol=1e-5, rtol=0)
    assert torch.isfinite(prior.sample(torch.tensor([-0.1, 100.0]))).all()


def test_new_road_mode_still_requires_exactly_zero_assistance(fixture):
    cfg, _, _, _ = fixture
    validate_planning_environment(cfg)
    for change in (
        {"d_balance_support_scale": 0.5},
        {"crank_assistance_override": 1.0},
        {"wheel_ground_rolling_friction_m": 0.0},
    ):
        with pytest.raises(ValueError):
            validate_planning_environment(cfg | change)


def test_both_prediction_and_execution_environments_must_be_zero_aid(fixture):
    cfg, built, source, base = fixture
    env = NativePedalingIlEnv(cfg, built)
    rollout = NativePedalingIlEnv(cfg | {"d_balance_support_scale": 0.5}, built, worlds=12)
    with pytest.raises(ValueError):
        UnassistedJointMpc(
            env,
            rollout,
            built,
            replace(base, candidates=12),
            JointBalanceSettings(),
            CollectedMotionPrior(source),
            clone_factory=NativeClone,
        )


def test_joint_corrections_are_real_absolute_targets_and_feedback_is_pure(fixture):
    env, _, p = make_planner(fixture)
    before = integration_state(env, "native")
    zero = torch.zeros(1, 35)
    nominal, _ = p.compose_feedback(env, zero)
    changed = zero.clone()
    changed[:, 20:32] = 0.8
    changed[:, 32:35] = 0.5
    corrected, _ = p.compose_feedback(env, changed)
    assert abs(corrected[:, 20:32] - nominal[:, 20:32]).max() > 0.01
    assert abs(corrected[:, 32:35] - nominal[:, 32:35]).max() > 0.01
    torch.testing.assert_close(corrected[:, 14:20], nominal[:, 14:20])
    np.testing.assert_array_equal(before, integration_state(env, "native"))
    assert (abs(corrected) <= 1 + 1e-6).all()
    p.execute(changed)
    require_unassisted(env)
    limits = env.leg_limits
    expected = 2 * (env.leg_target - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1
    torch.testing.assert_close(env.previous[:, 20:32], expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(
        env.previous[:, 32:35], env.waist_offset / env.waist_scale, atol=1e-6, rtol=0
    )


def test_steer_rate_bound_uses_adopted_reference_and_pack_has_no_state_leak(fixture):
    env, _, p = make_planner(fixture)
    p.last_steer_reference = 0.1
    raw = torch.ones(2, 8, 18)
    raw[1, :, 0] = -1
    action = p.pack(raw)
    refs = action[:, :, 0] * env.cfg["steering_reference_limit_rad"]
    delta = p.balance.steer_rate_rad_s * env.dt
    assert refs[0, 0] == pytest.approx(0.1 + delta)
    assert refs[1, 0] == pytest.approx(0.1 - delta)
    assert abs(torch.diff(refs, dim=1)).max() <= delta + 1e-6
    assert p.last_steer_reference == 0.1
    torch.testing.assert_close(p.pack(raw), action)


def test_cadence_changes_integrated_guide_and_each_replan_reanchors_actual_phase(fixture):
    env, _, p = make_planner(fixture, horizon=64)
    raw = torch.zeros(2, 64, 18)
    raw[0, :, 2] = -1
    raw[1, :, 2] = 1
    before = env.q.clone()
    action = p.pack(raw)
    # A real cadence difference accumulates over the horizon; it is not just
    # a per-step lookahead offset collinear with the phase-lead parameter.
    assert action[1, -1, 3] - action[0, -1, 3] > 1.0
    assert torch.all(action[:, :, 4] == 1)
    torch.testing.assert_close(env.q, before)
    env.q[0, env.crank_q] += 0.2  # proposal-mapping unit test only
    shifted = p.pack(raw)
    torch.testing.assert_close(
        shifted[:, :, 3] - action[:, :, 3], torch.full((2, 64), 0.2), atol=1e-6, rtol=0
    )


def test_same_feedback_in_cloned_predictions_and_real_execution(fixture):
    env, rollout, p = make_planner(fixture)
    p.clone.capture()
    parameters = torch.zeros(1, 35)
    parameters[:, 0] = 0.03 / env.cfg["steering_reference_limit_rad"]
    parameters[:, 20:32] = 0.1
    before = integration_state(env, "native")
    p.evaluate(parameters[:, None].expand(12, 1, -1))
    predicted_q, predicted_v = rollout.q[0].clone(), rollout.v[0].clone()
    np.testing.assert_array_equal(before, integration_state(env, "native"))
    p.execute(parameters)
    torch.testing.assert_close(env.q[0], predicted_q, atol=2e-6, rtol=0)
    torch.testing.assert_close(env.v[0], predicted_v, atol=2e-5, rtol=0)
    assert p.last_steer_reference == pytest.approx(0.03)


def test_body_posture_cost_uses_initial_reference_across_replans_and_predictions(fixture):
    _, rollout, planner = make_planner(fixture)
    planner.balance = replace(
        planner.balance, body_lean_weight=4, body_lateral_weight=2, terminal_body_weight=6
    )
    planner.clone.capture()
    planner.clone.restore()
    planner.action_for_environment(rollout, torch.zeros(12, 35))
    initial_lean = planner.body_posture.initial_lean.clone()
    before = planner.extra_rate_cost_terms(rollout, {}, None)
    assert before["body_lateral_lean"].max() < 1e-8
    # Physically rotate the rider's free root, leaving the bike pose unchanged.
    from bicycle_sim.control.body_posture import RiderPostureReference

    for data in rollout.data:
        qadr = rollout.pelvis_q
        rotation = np.array([math.cos(0.1), math.sin(0.1), 0, 0])
        quaternion = data.qpos[qadr + 3 : qadr + 7].copy()
        mujoco.mju_mulQuat(data.qpos[qadr + 3 : qadr + 7], rotation, quaternion)
        mujoco.mj_forward(rollout.m, data)
    rollout.refresh()
    after = planner.extra_rate_cost_terms(rollout, {}, None)
    assert after["body_lateral_lean"].min() > before["body_lateral_lean"].max() + 1
    # A new planning capture must not move the posture target to the drifted pose.
    planner.clone.capture()
    torch.testing.assert_close(planner.body_posture.initial_lean, initial_lean)
    assert RiderPostureReference(rollout).errors(rollout)[0].abs().max() < 1e-6
    planner.evaluate(torch.zeros(12, 1, 35))
    assert "terminal_body_posture" in planner.last_evaluation["cost_terms"]
    planner.execute(torch.zeros(1, 35))
    fields = planner.extra_execution_fields()
    assert fields["pelvis_torso_lateral_lean_error_rad"].shape == (1, 2)
    assert fields["pelvis_torso_lateral_displacement_m"].shape == (1, 2)
    torch.testing.assert_close(planner.body_posture.initial_lean, initial_lean)


def test_delayed_recovery_inherits_real_age_on_every_candidate_evaluation(fixture):
    env, rollout, planner = make_planner(fixture)
    planner.balance = replace(planner.balance, body_recovery_weight=1)
    data = env.data[0]
    qadr = env.pelvis_q
    rotation = np.array([math.cos(0.15), math.sin(0.15), 0, 0])
    quaternion = data.qpos[qadr + 3 : qadr + 7].copy()
    mujoco.mju_mulQuat(data.qpos[qadr + 3 : qadr + 7], rotation, quaternion)
    mujoco.mj_forward(env.m, data)
    env.refresh()
    # Seed a preceding 0.72s excursion to check history-dependent scoring.
    for _ in range(36):
        planner.execution_recovery.update(
            planner.body_posture.angular_errors(env), env.dt, planner.balance
        )
    before = {
        name: getattr(planner.execution_recovery, name).clone()
        for name in planner.execution_recovery.buffers
    }
    planner.clone.capture()
    actions = torch.zeros(rollout.num_envs, 2, 35)
    planner.evaluate(actions)
    first = planner.last_evaluation["cost_terms"]["body_delayed_recovery"].clone()
    assert first.min() > 0  # 0.72 + 0.04 crosses the 0.75s grace.
    for name, value in before.items():
        torch.testing.assert_close(getattr(planner.execution_recovery, name), value)
    planner.evaluate(actions)
    torch.testing.assert_close(
        planner.last_evaluation["cost_terms"]["body_delayed_recovery"],
        first,
        atol=1e-6,
        rtol=1e-5,
    )
    planner.execute(torch.zeros(1, 35))
    assert (planner.execution_recovery.age[..., 0] > before["age"][..., 0]).all()
    assert planner.execution_recovery.settled.max() <= env.dt


def test_formal_joint_planner_does_not_call_per_step_zero_force_assertions(fixture, monkeypatch):
    from bicycle_sim.control import pedaling_mpc

    _, _, planner = make_planner(fixture)

    def unexpected(_env):
        raise AssertionError("Formal joint planning must not make per-step zero-force assertions")

    monkeypatch.setattr(pedaling_mpc, "require_planning_forces", unexpected)
    planner.clone.capture()
    parameters = torch.zeros(1, 35)
    planner.evaluate(parameters[:, None].expand(12, 1, -1))
    planner.execute(parameters)
    assert planner.runtime_force_checks is False
    assert pedaling_mpc.PedalingSamplingMpc.runtime_force_checks is True


def test_six_cm_reference_error_is_soft_but_real_contact_loss_is_hard(fixture):
    env, _, p = make_planner(fixture)
    metrics = p.execution_contacts.metrics()
    metrics["contact_constraint_failure"].fill_(True)
    metrics["max_foot_position_error_m"].fill_(0.2)
    assert not p.candidate_contact_failure(env, metrics).any()
    metrics["max_each_unloaded_s"][:, 0] = 0.31
    assert p.candidate_contact_failure(env, metrics).all()


def test_plan_searches_legs_and_waist_and_keeps_lookahead_at_collection_end(fixture):
    env, _, p = make_planner(fixture, horizon=8)
    env.length.fill_(env.max_steps - 1)  # clock-only unit test, not recorded rollout data
    observed = []
    original = p.evaluate

    def evaluate(actions, **kwargs):
        observed.append(actions.clone())
        return original(actions, **kwargs)

    p.evaluate = evaluate
    actions, report = p.plan()
    assert observed[0].shape == (12, 8, 35)
    assert observed[0][8:, :, 20:32].abs().max() > 0.01
    assert observed[0][8:, :, 32:35].abs().max() > 0.01
    if actions is not None:
        assert len(actions) == 1 and report["horizon_steps"] == 8
    assert not p._frozen_probe_action


def test_prepare_and_native_collection_have_zero_aid_metadata_and_absolute_labels(
    fixture, tmp_path, monkeypatch
):
    from bicycle_sim.cli.collect_unassisted_joint_mpc import main

    _, _, source, settings = fixture
    recipe = tmp_path / "tiny.json"
    recipe.write_text(
        json.dumps(
            {
                "planner": asdict(replace(settings, horizon_steps=4, execute_steps=2, knots=2)),
                "balance": asdict(JointBalanceSettings()),
            }
        )
    )
    output = tmp_path / "native"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_unassisted_joint_mpc",
            "--source",
            str(source),
            "--planner-config",
            str(recipe),
            "--backend",
            "native",
            "--smoke",
            "--episode-seconds",
            "0.08",
            "--output",
            str(output),
        ],
    )
    main()
    result = json.loads((output / "results.json").read_text())
    meta = json.loads((output / "run.json").read_text())
    assert result["duration_s"] == 0.08 and result["error"] is None
    assert result["runtime_zero_force_assertions"] is False
    assert result["body_recovery_diagnostics"]["settings"]["body_recovery_grace_s"] == 0.75
    assert "max_applied_wrench" not in result
    assert result["initial_forward_speed_mps"] == 1 and result["initial_crank_speed_rad_s"] == 0
    assert not result["qualified_demonstration"] and not meta["physical_balance_support"]
    assert meta["environment"]["d_balance_support_scale"] == 0
    with np.load(output / "demonstrations.npz") as data:
        assert data["observations"].shape == (4, 207) and data["actions"].shape == (4, 35)
        assert data["body_recovery_age_s"].shape == (4, 2, 2)
        assert not any("work" in k or "power" in k for k in data.files)
        assert not data["qualified_demonstration"].any()
    assert (output / "start_state.npz").is_file() and (output / "stopped_state.npz").is_file()


def test_delayed_recovery_recipe_replaces_strong_immediate_and_terminal_posture_costs():
    recipe = json.loads(Path("configs/planning/d_unassisted_joint_recovery_cem.json").read_text())
    settings = JointBalanceSettings(**recipe["balance"])
    assert settings.body_recovery_grace_s == 0.75
    assert settings.body_recovery_weight > 0
    assert settings.body_lean_tolerance_rad == pytest.approx(math.radians(5))
    assert settings.body_yaw_tolerance_rad == pytest.approx(math.radians(10))
    assert (
        settings.body_lean_weight
        == settings.body_lateral_weight
        == settings.terminal_body_weight
        == 0
    )
    assert recipe["planner"]["body_weight"] == 0.5
    assert (recipe["planner"]["horizon_steps"], recipe["planner"]["execute_steps"]) == (64, 4)


def test_no_cuda_is_not_a_native_fallback(tmp_path, monkeypatch):
    from bicycle_sim.cli.collect_unassisted_joint_mpc import main

    output = tmp_path / "gpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["collect_unassisted_joint_mpc", "--output", str(output)])
    with pytest.raises(SystemExit):
        main()
    assert not output.exists()


def test_eight_second_quality_does_not_require_twenty_seconds(fixture):
    cfg, _, _, _ = fixture
    rows = [
        {
            "crank_before_rad": i * 0.06,
            "crank_after_rad": (i + 1) * 0.06,
            "crank_speed_rad_s": 3.0,
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "hard_contact_failure": False,
            "hand_region": np.ones(2),
            "terminated": False,
            "truncated": i == 399,
            "forward_speed_mps": 1.8,
            "motor_torque_Nm": 0,
            "max_applied_wrench": 0,
        }
        for i in range(400)
    ]
    result = qualify_joint_expert(rows, cfg, 0.02, 400, gpu=True, clone_verified=True, error=None)
    assert result["qualified_demonstration"] and result["data_usable_for_il"]
    rows[0]["terminated"] = True
    assert not qualify_joint_expert(
        rows, cfg, 0.02, 400, gpu=True, clone_verified=True, error=None
    )["qualified_demonstration"]
