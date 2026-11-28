"""Actual-model isolation, applied torque caps and signed grasp-wrench checks."""

import copy
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.control.arm_compliance import (
    ArmServoSettings,
    HandHandlebarMonitor,
    apply_arm_servo_settings,
    hand_contact_wrenches,
)
from bicycle_sim.control.balance_mpc import unassisted_config
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint


@pytest.fixture(scope="module")
def fixture():
    cfg = unassisted_config(
        json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
    )
    return cfg, build_rider_model(cfg)


def test_override_only_changes_arm_servo_parameters_and_wrist_only_keeps_shoulders(fixture):
    _, (original, q, ctrl, maps) = fixture
    for path in ("d_wrist_soft_servo.json", "d_arm_soft_servo.json"):
        settings = ArmServoSettings(**json.loads((Path("configs/control") / path).read_text()))
        m = copy.copy(original)
        report = apply_arm_servo_settings(m, maps, settings)
        other = np.setdiff1d(np.arange(m.nu), maps["arm_act"])
        for name in (
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_forcerange",
            "actuator_forcelimited",
        ):
            np.testing.assert_array_equal(getattr(m, name)[other], getattr(original, name)[other])
        for name in (
            "jnt_range",
            "jnt_actfrcrange",
            "dof_damping",
            "body_mass",
            "geom_friction",
            "actuator_ctrlrange",
        ):
            np.testing.assert_array_equal(getattr(m, name), getattr(original, name))
        assert model_fingerprint(m) != model_fingerprint(original)
        assert report["cartesian_force_limit_guaranteed"] is False
        if path.startswith("d_wrist"):
            ids = maps["arm_act"][[0, 1, 2, 3, 7, 8, 9, 10]]
            for name in (
                "actuator_gainprm",
                "actuator_biasprm",
                "actuator_forcerange",
                "actuator_forcelimited",
            ):
                np.testing.assert_array_equal(getattr(m, name)[ids], getattr(original, name)[ids])
        d = mujoco.MjData(m)
        d.qpos[:], d.ctrl[:] = q, ctrl
        # Deliberately huge position error: applied torque stays bounded.
        ids = maps["arm_act"]
        d.ctrl[ids] = m.actuator_ctrlrange[ids, 1]
        mujoco.mj_forward(m, d)
        caps = np.asarray(report["effective_torque_limit_Nm"])
        assert np.all(abs(d.qfrc_actuator[maps["arm_v"]]) <= caps + 1e-8)
        kd = -m.actuator_biasprm[ids, 2]
        np.testing.assert_allclose(
            kd,
            report["original_kd_Nm_s_rad"]
            * np.sqrt(m.actuator_gainprm[ids, 0] / np.asarray(report["original_kp_Nm_rad"])),
        )


def test_opposing_squeeze_cancels_force_but_retains_normal_load_and_wrist_moment():
    # Grip 0, left hand geom 1; contact directions both point along world +x.
    # Second contact reverses geom order, so its force on the hand is -x.
    geom = torch.tensor([[0, 1], [1, 0], [0, 1]])
    frame = torch.eye(3).repeat(3, 1, 1)
    position = torch.tensor([[0.0, 1, 0], [0, -1, 0], [0, 0, 0]])
    force = torch.tensor([[10.0, 0, 0, 0, 0, 0], [10, 0, 0, 0, 0, 0], [999, 0, 0, 0, 0, 0]])
    wrench, normal = hand_contact_wrenches(
        geom,
        frame,
        position,
        force,
        torch.zeros(3, dtype=torch.long),
        torch.tensor([True, True, False]),
        torch.tensor([-1, 0]),
        torch.tensor([0, 2]),
        torch.zeros(1, 2, 3),
        1,
    )
    torch.testing.assert_close(wrench[0, 0, :3], torch.zeros(3))
    torch.testing.assert_close(wrench[0, 0, 3:], torch.tensor([0.0, 0, -20]))
    assert float(normal[0, 0]) == 20
    assert not wrench[0, 1].any()
    # Rotating the contact frame rotates the world force, not its sign rule.
    rotated = frame[:1].clone()
    rotated[0] = torch.tensor([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    wrench, _ = hand_contact_wrenches(
        geom[:1],
        rotated,
        position[:1],
        force[:1],
        torch.zeros(1, dtype=torch.long),
        torch.tensor([True]),
        torch.tensor([-1, 0]),
        torch.tensor([0, 2]),
        torch.zeros(1, 2, 3),
        1,
    )
    torch.testing.assert_close(wrench[0, 0, :3], torch.tensor([0.0, 10, 0]))


def test_substep_diagnostics_match_native_contact_forces_and_joint_torques(fixture):
    cfg, original = fixture
    built = (copy.copy(original[0]), *original[1:])
    settings = ArmServoSettings()
    apply_arm_servo_settings(built[0], built[3], settings)
    env = NativePedalingIlEnv(cfg, built)
    q, ctrl, _ = build_start(built, 0)
    install_start(env, q, ctrl, "native")
    monitor = HandHandlebarMonitor(env)
    action = torch.zeros(1, 35)
    action[:, 20:32] = (
        2 * (env.leg_target - env.leg_limits[:, 0]) / (env.leg_limits[:, 1] - env.leg_limits[:, 0])
        - 1
    )
    torques = []
    samples = []

    def callback(current, speed):
        current.update_finger_contacts(include_support_metrics=False)
        monitor.sample_gpu(current)
        # Separate native contact-force calculation; do not use the monitor's LUT/sign.
        d, m = current.data[0], current.m
        net = np.zeros((2, 3))
        for ci, contact in enumerate(d.contact):
            for side, wrist in enumerate(monitor.wrists):
                for hand_geom, grip_geom, sign in (
                    (contact.geom2, contact.geom1, 1),
                    (contact.geom1, contact.geom2, -1),
                ):
                    body = int(m.geom_bodyid[hand_geom])
                    while body and body != wrist:
                        body = int(m.body_parentid[body])
                    if body == wrist and grip_geom in current.grips:
                        force = np.zeros(6)
                        mujoco.mj_contactForce(m, d, ci, force)
                        net[side] += sign * contact.frame.reshape(3, 3).T @ force[:3]
        samples.append(net)
        torques.append(abs(d.qfrc_actuator[built[3]["arm_v"]]).copy())

    env.step(action, substep_callback=callback)
    metrics = monitor.metrics(env)
    assert monitor.elapsed == pytest.approx(env.dt)
    np.testing.assert_allclose(
        metrics["hand_mean_force_on_hand_world_N"][0], np.mean(samples, 0), rtol=2e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        metrics["arm_peak_applied_joint_torque_Nm"][0], np.max(torques, 0), rtol=2e-5, atol=1e-5
    )
    assert all(torch.isfinite(v).all() for v in metrics.values())


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_gains_rejected(value):
    with pytest.raises(ValueError):
        ArmServoSettings(wrist_kp_Nm_rad=value)
