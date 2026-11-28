"""Real-model FK/Jacobian checks, paired feedback forecasts and data gates."""

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, planning_execution_action
from bicycle_sim.control.pedaling_native_audit import NativeClone
from bicycle_sim.control.pedaling_snapshot import integration_state
from bicycle_sim.control.steering_disturbance import (
    SteeringDisturbanceMpc,
    SteeringDisturbanceSettings,
    TorsoFrameArmIK,
    qualify_disturbance,
)
from bicycle_sim.rl.rider_model import build_rider_model


@pytest.fixture(scope="module")
def setup():
    cfg = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
    planner = PedalingMpcSettings(
        **json.loads(Path("configs/planning/d_supported_road_disturbance_cem.json").read_text())
    )
    return cfg, build_rider_model(cfg), planner


def test_reference_is_smooth_bounded_and_returns_to_zero():
    wave = SteeringDisturbanceSettings()
    times = torch.linspace(0, 8, 801, dtype=torch.float64)
    ref = wave.reference(times)
    assert float(ref.max()) == pytest.approx(math.radians(3))
    assert float(ref.min()) == pytest.approx(-math.radians(3))
    assert not ref[times < 2].any() and not ref[times > 6].any()
    for boundary in (2, 4, 6):
        t = torch.tensor(float(boundary), dtype=torch.float64, requires_grad=True)
        y = wave.reference(t)
        dy = torch.autograd.grad(y, t, create_graph=True)[0]
        ddy = torch.autograd.grad(dy, t)[0]
        assert abs(float(y.detach())) < 1e-10
        assert abs(float(dy.detach())) < 1e-10
        assert abs(float(ddy.detach())) < 1e-10
    assert not replace(wave, amplitude_deg=0).reference(times).any()


def test_torso_frame_fk_and_jacobians_match_mujoco_in_varied_actual_poses(setup):
    cfg, built, _ = setup
    m, q0, _, maps = built
    ik = TorsoFrameArmIK(built, cfg, SteeringDisturbanceSettings(), "cpu")
    rng = np.random.default_rng(19)
    for _ in range(4):
        d = mujoco.MjData(m)
        d.qpos[:] = q0
        d.qpos[maps["arm_q"]] += rng.uniform(-0.08, 0.08, 14)
        d.qpos[maps["waist_q"]] += rng.uniform(-0.03, 0.03, 3)
        d.qpos[int(m.joint("floating_base_joint").qposadr[0]) :][:3] += rng.uniform(-0.02, 0.02, 3)
        mujoco.mj_forward(m, d)
        q = torch.tensor(d.qpos[maps["arm_q"]][None], dtype=torch.float32)
        p, R, jp, jr = ik.forward(q)
        torso_R = d.xmat[ik.torso].reshape(3, 3)
        want_p = (torso_R.T @ (d.site_xpos[ik.sites] - d.xpos[ik.torso]).T).T
        want_R = torso_R.T @ d.site_xmat[ik.sites].reshape(2, 3, 3)
        np.testing.assert_allclose(p[0], want_p, atol=2e-7)
        np.testing.assert_allclose(R[0], want_R, atol=3e-7)
        for side, site in enumerate(ik.sites):
            a, b = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, a, b, site)
            indices = maps["arm_v"][side * 7 : side * 7 + 7]
            np.testing.assert_allclose(jp[0, side], torso_R.T @ a[:, indices], atol=2e-7)
            np.testing.assert_allclose(jr[0, side], torso_R.T @ b[:, indices], atol=3e-7)


def test_targets_follow_real_torso_and_virtual_turn_geometry_without_mutating_physics(setup):
    cfg, built, _ = setup
    m, _, _, maps = built
    env = NativePedalingIlEnv(cfg, built)
    ik = TorsoFrameArmIK(built, cfg, SteeringDisturbanceSettings(), "cpu")
    env.data[0].qpos[maps["waist_q"]] += [0.02, -0.015, 0.01]
    mujoco.mj_forward(m, env.data[0])
    env.refresh()
    before = integration_state(env, "native")
    reference = torch.tensor([math.radians(3)])
    p, R = ik.target(env, reference)
    scratch = mujoco.MjData(m)
    scratch.qpos[:] = env.data[0].qpos
    scratch.qpos[ik.steer_q] = reference.item()
    mujoco.mj_kinematics(m, scratch)
    torso_R = scratch.xmat[ik.torso].reshape(3, 3)
    grips_R = scratch.geom_xmat[ik.grips].reshape(2, 3, 3)
    target = scratch.geom_xpos[ik.grips] + (grips_R @ ik.local_position.numpy()[..., None]).squeeze(
        -1
    )
    want = (torso_R.T @ (target - scratch.xpos[ik.torso]).T).T
    np.testing.assert_allclose(p[0], want, atol=2e-7)
    np.testing.assert_allclose(R[0], torso_R.T @ grips_R @ ik.local_rotation.numpy(), atol=3e-7)
    action, diag = ik.solve(env, reference)
    targets = ik.nominal + action * cfg["arm_offset_limit_rad"]
    assert (targets >= ik.lower - 1e-6).all() and (targets <= ik.upper + 1e-6).all()
    assert (
        abs(targets - (ik.nominal + env.offset)).max()
        <= cfg["arm_target_rate_rad_s"] * env.dt + 1e-6
    )
    assert torch.isfinite(diag["arm_ik_position_error_m"]).all()
    np.testing.assert_array_equal(before, integration_state(env, "native"))
    # A different real waist pose changes the target expressed at the shoulders.
    env.data[0].qpos[maps["waist_q"]] -= [0.02, -0.015, 0.01]
    mujoco.mj_forward(m, env.data[0])
    env.refresh()
    new_p, _ = ik.target(env, reference)
    assert abs(new_p - p).max() > 0.001


def test_each_rollout_world_uses_its_own_feedback_and_search_cannot_overwrite_arms(setup):
    cfg, built, base = setup
    source = NativePedalingIlEnv(cfg, built)
    batch = NativePedalingIlEnv(cfg, built, worlds=4)
    settings = replace(base, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2)
    planner = SteeringDisturbanceMpc(
        source, batch, built, settings, SteeringDisturbanceSettings(), clone_factory=NativeClone
    )
    q, ctrl, _ = build_start(built, 0)
    install_start(source, q, ctrl, "native")
    planner.reset_feedback()
    # Unit check of the scripted future clock, not a fabricated recorded rollout.
    source.length.fill_(150)
    planner.clone.capture()
    planner.clone.restore()
    source_state = integration_state(source, "native")
    search = torch.linspace(-0.2, 0.2, 35)[None]
    expected = planning_execution_action(source, search)
    action = planner.action_for_environment(source, search)
    forecast = planner.action_for_environment(batch, search.expand(4, -1))
    torch.testing.assert_close(forecast, action.expand(4, -1), atol=2e-5, rtol=0)
    torch.testing.assert_close(action[:, 14:], expected[:, 14:])
    assert not planner.noise[:, :14].any()
    altered = search.clone()
    altered[:, :14] = 1
    torch.testing.assert_close(planner.action_for_environment(source, altered), action)
    np.testing.assert_array_equal(source_state, integration_state(source, "native"))
    # Different candidate torso -> different arm solution, even at the same clock.
    batch.data[1].qpos[built[3]["waist_q"]] += [0, 0.02, 0]
    mujoco.mj_forward(batch.m, batch.data[1])
    batch.refresh()
    changed = planner.action_for_environment(batch, search.expand(4, -1))
    assert abs(changed[1, :14] - changed[0, :14]).max() > 1e-3


def good_rows(seconds, wave):
    n = round(seconds / 0.02)
    reference = wave.reference(torch.arange(1, n + 1) * 0.02).numpy()
    return [
        {
            "crank_before_rad": i * 0.074,
            "crank_after_rad": (i + 1) * 0.074,
            "crank_speed_rad_s": 3.7,
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "contact_constraint_failure": False,
            "hand_region": np.ones(2),
            "hand_opposition": np.ones(2, dtype=bool),
            "foot_normal_N": np.full(2, 100),
            "motor_torque_Nm": 0,
            "terminated": False,
            "truncated": i == n - 1,
            "forward_speed_mps": 2,
            "frame_position_before_m": np.array([i * 0.04, 0, 0]),
            "frame_position_world_m": np.array([(i + 1) * 0.04, 0, 0]),
            "actual_steer_rad": float(reference[i]),
            "desired_steer_rad": float(reference[i]),
        }
        for i in range(n)
    ]


def test_clone_probe_checks_initial_feedback_then_freezes_controls_only_for_probe(
    setup, monkeypatch
):
    from bicycle_sim.control.pedaling_mpc import PedalingSamplingMpc

    cfg, built, base = setup
    source = NativePedalingIlEnv(cfg, built)
    batch = NativePedalingIlEnv(cfg, built, worlds=4)
    settings = replace(base, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2)
    planner = SteeringDisturbanceMpc(
        source, batch, built, settings, SteeringDisturbanceSettings(), clone_factory=NativeClone
    )
    planner.clone.capture()
    planner.clone.restore()
    reference = planner.disturbance.reference((source.length.float() + 1) * source.dt)
    planner._clone_probe_arm_action = planner.arm_ik.solve(source, reference)[0]
    planner.last_clone_check = {}
    monkeypatch.setattr(PedalingSamplingMpc, "_verify_restored_clone", lambda self: None)
    planner._verify_restored_clone()
    assert planner.last_clone_check["initial_arm_ik_max_action_error"] < 1e-4
    batch.data[1].qpos[built[3]["waist_q"]] += [0, 0.03, 0]
    mujoco.mj_forward(batch.m, batch.data[1])
    batch.refresh()
    with pytest.raises(RuntimeError, match="Initial torso-frame IK mapping differs"):
        planner._verify_restored_clone()
    # The open-loop probe applies the fixed command despite perturbed feedback.
    search = torch.zeros(4, 35)
    frozen = planner.action_for_environment(batch, search)
    torch.testing.assert_close(frozen[:, :14], planner._clone_probe_arm_action.expand(4, -1))
    planner._clone_probe_arm_action = None
    feedback = planner.action_for_environment(batch, search)
    assert abs(feedback[1, :14] - feedback[0, :14]).max() > 1e-3


def test_gpu_probe_restores_feedback_after_preflight_error(setup, monkeypatch):
    from bicycle_sim.control.pedaling_mpc import PedalingSamplingMpc

    cfg, built, base = setup
    source = NativePedalingIlEnv(cfg, built)
    batch = NativePedalingIlEnv(cfg, built, worlds=4)
    settings = replace(base, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2)
    planner = SteeringDisturbanceMpc(
        source, batch, built, settings, SteeringDisturbanceSettings(), clone_factory=NativeClone
    )

    def fail(self):
        assert self._clone_probe_arm_action is not None
        self.last_clone_check = {"passed": False}
        raise RuntimeError("intentional probe failure")

    monkeypatch.setattr(PedalingSamplingMpc, "check_clone_consistency", fail)
    # Only select the GPU dispatch branch; all tensors remain CPU. This tests
    # cleanup on error, not GPU physics or GPU consistency.
    monkeypatch.setattr(source, "device", "cuda:0")
    with pytest.raises(RuntimeError, match="intentional probe failure"):
        planner.check_clone_consistency()
    assert planner._clone_probe_arm_action is None
    assert planner.last_clone_check["passed"] is False


def test_short_screen_is_not_il_data_and_real_steering_must_be_achieved(setup):
    cfg, _, settings = setup
    wave = SteeringDisturbanceSettings()
    rows = good_rows(8, wave)
    result = qualify_disturbance(rows, settings, wave, cfg, 0.02, 400)
    assert (
        result["screen_passed"]
        and not result["qualified_demonstration"]
        and not result["data_usable_for_il"]
    )
    full = qualify_disturbance(good_rows(20, wave), settings, wave, cfg, 0.02, 1000)
    assert full["qualified_demonstration"] and full["data_usable_for_il"]
    for row in rows:
        row["actual_steer_rad"] = 0
    result = qualify_disturbance(rows, settings, wave, cfg, 0.02, 400)
    assert not result["screen_passed"]
    assert {"positive_steer_excursion", "negative_steer_excursion"} <= set(result["failed_gates"])
    native = qualify_disturbance(good_rows(20, wave), settings, wave, cfg, 0.02, 1000, gpu=False)
    assert not native["qualified_demonstration"] and "gpu_physics" in native["failed_gates"]


@pytest.mark.parametrize("initial_speed", [None, 0.0])
def test_native_smoke_records_real_absolute_labels_and_forces(tmp_path, monkeypatch, initial_speed):
    from bicycle_sim.cli.collect_steering_disturbance_mpc import main

    output = tmp_path / "smoke"
    speed = 1.0 if initial_speed is None else initial_speed
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_steering_disturbance_mpc",
            "--backend",
            "native",
            "--smoke",
            "--cases",
            "perturb",
            "--episode-seconds",
            "0.08",
            "--budget-seconds",
            "60",
            *([] if initial_speed is None else ["--initial-speed-mps", str(initial_speed)]),
            "--output",
            str(output),
        ],
    )
    main()
    result = json.loads((output / "perturb/results.json").read_text())
    assert result["executed_steps"] == 4 and result["clone_verified"]
    assert not result["qualified_demonstration"] and not result["data_usable_for_il"]
    assert result["initial_forward_speed_mps"] == pytest.approx(speed, abs=1e-6)
    assert result["initial_crank_speed_rad_s"] == 0
    assert result["task_variant"] == ("moving_start" if speed else "zero_speed_start")
    assert result["initial_velocity_max"] > 1 if speed else result["initial_velocity_max"] == 0
    meta = json.loads((output / "perturb/run.json").read_text())
    assert meta["initial_speed_mps"] == speed
    assert meta["environment"]["initial_speed_mps"] == 0  # original reset/audit guard retained
    # Native smoke now runs the GPU constructor's speed-window validation too.
    from bicycle_sim.rl.riding_speed import validate_speed_objective

    validate_speed_objective(meta["environment"]["speed_objective"], 0.08)
    with np.load(output / "perturb/demonstrations.npz") as data:
        assert data["actions"].shape == (4, 35) and data["observations"].shape == (4, 207)
        assert data["steering_reference_future_rad"].shape == (4, 64)
        assert not data["qualified_demonstration"].any()
        assert abs(data["motor_torque_Nm"]).max() == 0
        assert "hand_mean_force_on_hand_frame_N" in data
        assert not any("work" in key or "power" in key for key in data.files)
        model = mujoco.MjModel.from_binary_path(str(output / "scene.mjb"))
        root = int(model.joint("floating_base_joint").dofadr[0])
        velocity = data["qvel_before"][0]
        np.testing.assert_allclose(velocity[root : root + 3], velocity[:3], atol=1e-6)
        for side in ("rear", "front"):
            wheel = int(model.joint(f"{side}_wheel_spin").dofadr[0])
            assert velocity[wheel] == pytest.approx(speed / 0.27, abs=1e-6)
        assert velocity[int(model.joint("crank_spin").dofadr[0])] == 0
        leg_ids = [
            model.actuator(f"{s}_{p}_joint").id
            for s in ("left", "right")
            for p in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        ]
        limits = model.actuator_ctrlrange[leg_ids]
        np.testing.assert_allclose(
            data["actions"][:, 20:32],
            2 * (data["leg_target_after"] - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1,
            atol=2e-6,
        )
    with np.load(output / "perturb/trajectory.npz") as track:
        assert track["speed_mps"][0] == pytest.approx(speed, abs=1e-6)


def test_gpu_entry_never_silently_falls_back(tmp_path, monkeypatch):
    from bicycle_sim.cli.collect_steering_disturbance_mpc import main

    output = tmp_path / "gpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["collect_steering_disturbance_mpc", "--output", str(output)])
    with pytest.raises(SystemExit):
        main()
    assert not output.exists()


@pytest.mark.parametrize("seconds, tail", [(8, 4), (20, 5)])
def test_preparation_validates_exact_gpu_speed_metric_windows(tmp_path, monkeypatch, seconds, tail):
    from bicycle_sim.cli.collect_steering_disturbance_mpc import main
    from bicycle_sim.rl.riding_speed import EpisodeSpeedMetrics

    output = tmp_path / "prepared"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_steering_disturbance_mpc",
            "--prepare-only",
            "--episode-seconds",
            str(seconds),
            "--output",
            str(output),
        ],
    )
    main()
    meta = json.loads((output / "run.json").read_text())
    objective = meta["environment"]["speed_objective"]
    original = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())[
        "speed_objective"
    ]
    assert objective == original | {"success_tail_seconds": tail}
    # Instantiate the actual metric that GPU environment construction uses;
    # this failed for 8s before the fix, although native physics smoke passed.
    metric = EpisodeSpeedMetrics(1, round(seconds / 0.02), 0.02, objective, "cpu")
    assert metric.grace_steps == 200
    assert metric.tail_start == round((seconds - tail) / 0.02)
