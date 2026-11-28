"""Actual-model table, unchanged IL channels/history and honest deadline metrics."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bicycle_sim.cli.evaluate_lookup_balance_il import main, run_trial
from bicycle_sim.control.balance_mpc import unassisted_config
from bicycle_sim.control.lookup_balance import (
    ArmTable,
    LookupBalanceController,
    LookupBalanceSettings,
    build_arm_table,
    latency_report,
    rolling_start_velocity,
)
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings
from bicycle_sim.rl.rider_model import build_rider_model


@pytest.fixture(scope="module")
def cfg():
    return unassisted_config(
        json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
    )


@pytest.fixture(scope="module")
def built(cfg):
    return build_rider_model(cfg)


@pytest.fixture(scope="module")
def calibrated(cfg, built):
    return build_arm_table(built, cfg, LookupBalanceSettings())


class FakePolicy:
    def __init__(self, nominal=None):
        self.settings = DiffusionSettings(
            diffusion_steps=4, inference_steps=2, channels=8, embedding_dim=8
        )
        self.action_mean = torch.zeros(35)
        self.nominal = torch.linspace(-0.3, 0.3, 35) if nominal is None else nominal
        self.inputs = []

    def sample(self, observations, **kwargs):
        self.inputs.append(observations.clone())
        return self.nominal[None, None].expand(1, 64, -1).clone()


def test_actual_contact_model_offline_table_is_bounded_and_does_not_change_plant(
    cfg, built, calibrated
):
    table, report = calibrated
    assert built[0].neq == 0
    assert report["passed"] and report["geometry_only_not_contact_validation"]
    assert len(table["angles_rad"]) == 41
    assert table["angles_rad"][20] == 0
    assert abs(table["arm_actions"]).max() <= 1
    qids = built[3]["arm_q"]
    aids = built[3]["arm_act"]
    np.testing.assert_allclose(
        table["arm_targets_rad"],
        built[2][aids] + table["arm_actions"] * cfg["arm_offset_limit_rad"],
        atol=1e-12,
    )
    assert np.linalg.norm(table["arm_targets_rad"][0] - table["arm_targets_rad"][-1]) > 0.1
    assert np.max(abs(built[1][qids] - table["arm_targets_rad"][20])) < 0.1


def test_table_interpolates_on_device_and_clamps_outside(calibrated):
    table = ArmTable(calibrated[0], "cpu")
    torch.testing.assert_close(table.lookup(table.angles), table.actions)
    midpoint = (table.angles[:-1] + table.angles[1:]) / 2
    torch.testing.assert_close(
        table.lookup(midpoint), (table.actions[:-1] + table.actions[1:]) / 2, atol=1e-6, rtol=0
    )
    torch.testing.assert_close(table.lookup(torch.tensor([-1.0, 1.0])), table.actions[[0, -1]])


def test_only_arms_are_replaced_and_history_contains_actual_composed_action(calibrated):
    policy = FakePolicy()
    controller = LookupBalanceController(
        policy, ArmTable(calibrated[0], "cpu"), LookupBalanceSettings()
    )
    rotation = torch.eye(3)[None]
    previous = torch.zeros(1, 35)
    observations = []
    for step in range(17):
        observation = torch.zeros(1, 207)
        observation[:, 102:137] = previous
        observations.append(observation.clone())
        omega = torch.tensor([[0.1, 0, 0]])
        action, nominal, reference, raw = controller.action(observation, rotation, omega)
        assert float(raw[0]) == pytest.approx(-0.07)
        assert float(reference[0]) == pytest.approx(-0.07)
        assert torch.equal(action[:, 14:], nominal[:, 14:])
        torch.testing.assert_close(action[:, :14], controller.table.lookup(reference))
        previous = action
    assert controller.il.sampled_chunks == 2
    torch.testing.assert_close(policy.inputs[1][:, 0], observations[15])
    torch.testing.assert_close(policy.inputs[1][:, 1], observations[16])
    controller.reset()
    assert controller.il.sampled_chunks == 0


def test_feedback_uses_roll_and_rate_and_pure_il_preserves_all_actions(calibrated):
    controller = LookupBalanceController(
        FakePolicy(), ArmTable(calibrated[0], "cpu"), LookupBalanceSettings()
    )
    roll = 0.1
    rotation = torch.tensor(
        [[[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]],
        dtype=torch.float32,
    )
    action, nominal, ref, raw = controller.action(
        torch.zeros(1, 207), rotation, torch.tensor([[0.1, 0, 0]]), feedback=False
    )
    assert float(raw) == pytest.approx(-0.37)
    assert float(ref) == pytest.approx(-0.35)
    assert torch.equal(action, nominal)


def test_amortized_fast_does_not_mean_every_tick_meets_deadline():
    report = latency_report(
        [0.04, 0.001, 0.001, 0.03],
        dt=0.02,
        execution_steps=16,
        update_mask=[True, False, False, True],
    )
    assert report["amortized_control_compute_fraction"] < 1
    assert report["control_deadline_misses"] == 2
    assert not report["all_measured_ticks_within_period"]
    assert report["il_update_period_ms"] == 320
    assert report["between_il_update_ticks"]["max_ms"] == 1
    assert not report["hard_realtime_guarantee"]


def test_gpu_entry_does_not_implicitly_fall_back(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "gpu"
    monkeypatch.setattr(sys, "argv", ["evaluate_lookup_balance_il", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not output.exists()


def test_paired_native_trials_capture_identical_initial_il_noise_and_absolute_actions(
    cfg, built, calibrated, tmp_path
):
    env = NativePedalingIlEnv(cfg, built)
    nominal = torch.zeros(35)
    nominal[20:32] = (
        2
        * (env.leg_target[0] - env.leg_limits[:, 0])
        / (env.leg_limits[:, 1] - env.leg_limits[:, 0])
        - 1
    )
    policy = FakePolicy(nominal)
    table = ArmTable(calibrated[0], "cpu")
    (tmp_path / "scene.xml").write_text("<mujoco/>")
    (tmp_path / "scene.mjb").write_bytes(b"unit fixture; not a render model")
    for mode in ["il", "lookup"]:
        result = run_trial(
            tmp_path / mode,
            env,
            built,
            policy,
            table,
            LookupBalanceSettings(),
            {"backend": "native_cpu_lookup_balance"},
            mode=mode,
            seed=42,
            steps=4,
            warmup=1,
        )
        assert result["duration_s"] == pytest.approx(0.08)
        assert result["max_applied_wrench"] == 0
        assert result["max_motor_torque_Nm"] == 0
        assert not result["qualified_demonstration"]
        assert "clone_verified" not in result["gates"]
        with np.load(tmp_path / mode / "transitions.npz") as rows:
            np.testing.assert_array_equal(rows["actions"][:, 14:], rows["il_actions"][:, 14:])
            np.testing.assert_array_equal(rows["next_observations"][:, 102:137], rows["actions"])
    with (
        np.load(tmp_path / "il/policy_inputs.npz") as a,
        np.load(tmp_path / "lookup/policy_inputs.npz") as b,
    ):
        np.testing.assert_array_equal(a["initial_noise"], b["initial_noise"])
        np.testing.assert_array_equal(a["history"], b["history"])


def test_contact_diagnostic_continues_by_default_but_remains_unqualified(
    cfg, built, calibrated, tmp_path, monkeypatch
):
    env = NativePedalingIlEnv(cfg, built)
    nominal = torch.zeros(35)
    nominal[20:32] = (
        2
        * (env.leg_target[0] - env.leg_limits[:, 0])
        / (env.leg_limits[:, 1] - env.leg_limits[:, 0])
        - 1
    )
    (tmp_path / "scene.xml").write_text("<mujoco/>")
    (tmp_path / "scene.mjb").write_bytes(b"unit fixture")
    monkeypatch.setattr(
        "bicycle_sim.cli.evaluate_lookup_balance_il.hard_contact_failure",
        lambda *args: torch.tensor([True]),
    )
    for strict in [False, True]:
        result = run_trial(
            tmp_path / str(strict),
            env,
            built,
            FakePolicy(nominal),
            ArmTable(calibrated[0], "cpu"),
            LookupBalanceSettings(),
            {"backend": "native_cpu_lookup_balance"},
            mode="lookup",
            seed=42,
            steps=4,
            warmup=0,
            terminate_on_contact_failure=strict,
        )
        assert result["duration_s"] == pytest.approx(0.02 if strict else 0.08)
        assert result["first_contact_failure_s"] == 0.02
        assert not result["gates"]["no_contact_loss"]
        assert not result["qualified_demonstration"]


def test_moving_initial_state_matches_body_wheel_and_stationary_crank(cfg, built):
    env = NativePedalingIlEnv(cfg, built)
    q, ctrl, _ = build_start(built, 0)
    velocity, report = rolling_start_velocity(env.m, q, 1.0)
    pelvis_v = int(env.m.joint("floating_base_joint").dofadr[0])
    np.testing.assert_allclose(velocity[:3], velocity[pelvis_v : pelvis_v + 3], atol=0)
    assert np.linalg.norm(velocity[:3]) == pytest.approx(1)
    for side in ("rear", "front"):
        index = int(env.m.joint(f"{side}_wheel_spin").dofadr[0])
        assert velocity[index] == pytest.approx(1 / 0.27)
    assert velocity[int(env.m.joint("crank_spin").dofadr[0])] == 0
    assert (velocity[built[3]["leg_v"]] == 0).all()
    assert (velocity[built[3]["arm_v"]] == 0).all()
    install_start(env, q, ctrl, "native", initial_qvel=velocity)
    assert float(env.state()[1][0, 0]) == pytest.approx(1, abs=1e-5)
    np.testing.assert_allclose(env.v[0], velocity, atol=1e-6)
    assert float(env.assistance[0]) == 0
    assert env.sim.data.xfrc_applied.abs().max() == 0
    assert env.sim.data.qfrc_applied.abs().max() == 0
    assert report["velocity_applied_only_at_cold_reset"]
    # Keep the shared training/reset schema strictly zero-speed.
    assert cfg["initial_speed_mps"] == 0
    from bicycle_sim.rl.d_curriculum import validate_d_config

    with pytest.raises(ValueError, match="zero speed"):
        validate_d_config(cfg | {"initial_speed_mps": 1.0})
    zeros, _ = rolling_start_velocity(env.m, q, 0)
    assert not zeros.any()
    for invalid in [-1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            rolling_start_velocity(env.m, q, invalid)


def test_moving_start_is_recorded_and_paired_noise_is_preserved(cfg, built, calibrated, tmp_path):
    env = NativePedalingIlEnv(cfg, built)
    nominal = torch.zeros(35)
    nominal[20:32] = (
        2
        * (env.leg_target[0] - env.leg_limits[:, 0])
        / (env.leg_limits[:, 1] - env.leg_limits[:, 0])
        - 1
    )
    (tmp_path / "scene.xml").write_text("<mujoco/>")
    (tmp_path / "scene.mjb").write_bytes(b"unit fixture")
    for mode in ["il", "lookup"]:
        result = run_trial(
            tmp_path / mode,
            env,
            built,
            FakePolicy(nominal),
            ArmTable(calibrated[0], "cpu"),
            LookupBalanceSettings(),
            {"backend": "native_cpu_lookup_balance"},
            mode=mode,
            seed=42,
            steps=4,
            warmup=1,
            initial_speed_mps=1.0,
        )
        assert result["initial_forward_speed_mps"] == pytest.approx(1, abs=1e-5)
        assert result["initial_crank_speed_rad_s"] == 0
        assert result["task_variant"] == "moving_start"
        assert result["duration_s"] == pytest.approx(0.08)
        assert result["max_motor_torque_Nm"] == 0
        with np.load(tmp_path / mode / "trajectory.npz") as trace:
            assert trace["speed_mps"][0] == pytest.approx(1, abs=1e-5)
        with np.load(tmp_path / mode / "policy_inputs.npz") as inputs:
            assert inputs["history"][0, -1, 3] == pytest.approx(0.25, abs=1e-5)
    with (
        np.load(tmp_path / "il/policy_inputs.npz") as a,
        np.load(tmp_path / "lookup/policy_inputs.npz") as b,
    ):
        np.testing.assert_array_equal(a["initial_noise"], b["initial_noise"])
        np.testing.assert_array_equal(a["history"], b["history"])
