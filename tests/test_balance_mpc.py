"""Coupled planning, independent clocks and no actuator/state shortcuts."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim.cli.collect_balanced_road_mpc import export_dataset, qualify
from bicycle_sim.cli.collect_balanced_road_mpc import main as collection_main
from bicycle_sim.cli.collect_supported_road_mpc import save_rows
from bicycle_sim.control.balance_mpc import (
    BalanceMpcSettings,
    BalanceSamplingMpc,
    CandidateLowerForecast,
    HandlebarIK,
    LowerBodyNominal,
    NativeBalanceBatch,
    hard_contact_failure,
    unassisted_config,
    validate_environment,
)
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
from bicycle_sim.control.pedaling_native_audit import NativeClone
from bicycle_sim.control.pedaling_snapshot import integration_state
from bicycle_sim.rl.pedaling_il import observation_slices
from bicycle_sim.rl.pedaling_mixed import load_mixed_dataset
from bicycle_sim.rl.rider_model import build_rider_model


@pytest.fixture(scope="module")
def cfg():
    return unassisted_config(
        json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
    )


@pytest.fixture(scope="module")
def built(cfg):
    return build_rider_model(cfg)


class FakePolicy:
    def __init__(self):
        self.action_mean = torch.zeros(35)
        self.settings = SimpleNamespace(
            prediction_horizon=64, observation_horizon=2, observation_dim=207, inference_steps=20
        )
        self.inputs = []

    def sample(self, observations, **kwargs):
        self.inputs.append(observations.clone())
        # Temporal labels reveal accidental rewind or wrong remainder indexing.
        return torch.arange(64)[None, :, None].expand(len(observations), -1, 35).float()


def test_lower_clock_independent_of_upper_replans_and_actual_history():
    policy = FakePolicy()
    nominal = LowerBodyNominal(policy, BalanceMpcSettings())
    forecasts = {}
    for step in range(21):
        nominal.observe(torch.full((1, 207), float(step)), step)
        if step % 4 == 0:
            forecasts[step] = nominal.forecast(step)
    assert [u["step"] for u in nominal.updates] == [0, 16]
    assert len(policy.inputs) == 2
    assert forecasts[4][0, 0] == 4
    assert forecasts[12][-1, 0] == 43
    assert forecasts[16][0, 0] == 0
    assert forecasts[20][0, 0] == 4
    assert policy.inputs[1][0, :, 0].tolist() == [15, 16]
    with pytest.raises(ValueError, match="exactly once"):
        nominal.observe(torch.zeros(1, 207), 20)


def test_event_update_cooldown_and_no_synthetic_future():
    nominal = LowerBodyNominal(FakePolicy(), BalanceMpcSettings(horizon_steps=64))
    for step in range(3):
        nominal.observe(torch.zeros(1, 207), step)
        nominal.forecast(step)
    # A 64-step upper lookahead consumes the entire 64-step IL forecast;
    # subsequent replans must refresh rather than pad invented future actions.
    assert [u["reason"] for u in nominal.updates] == [
        "initial",
        "forecast_exhausted",
        "forecast_exhausted",
    ]
    nominal = LowerBodyNominal(FakePolicy(), BalanceMpcSettings())
    for step in range(5):
        nominal.observe(torch.zeros(1, 207), step)
        nominal.forecast(step, "waist_correction")
    assert nominal.updates == [
        {"step": 0, "reason": "initial"},
        {"step": 4, "reason": "waist_correction"},
    ]


def test_candidate_future_refresh_uses_predicted_history_and_common_noise_without_mutating_il():
    class Policy(FakePolicy):
        def __init__(self):
            super().__init__()
            self.noises = []

        def sample(self, observations, **kwargs):
            self.inputs.append(observations.clone())
            self.noises.append(kwargs["initial_noise"].clone())
            return kwargs["initial_noise"] * 0.001 + observations[:, -1, :1, None] * 0.001

    policy = Policy()
    nominal = LowerBodyNominal(policy, BalanceMpcSettings())
    for step in range(13):
        nominal.observe(torch.full((1, 207), float(step)), step)
        if step == 0:
            nominal.forecast(step)
    nominal.forecast(12)
    state = nominal.generator.get_state().clone()
    histories = [h.clone() for h in nominal.history]
    preview = nominal.preview(12)
    env = SimpleNamespace(num_envs=4, device="cpu")
    env.observe = lambda: torch.arange(4).float()[:, None].expand(-1, 207)
    predicted = CandidateLowerForecast(preview, env)
    forecast = nominal.forecast(12)
    for step in range(8):
        result = predicted.action(env, step, forecast)
    assert predicted.updates == 1
    assert policy.inputs[-1][0, :, 0].tolist() == [0, 0]
    assert policy.inputs[-1][3, :, 0].tolist() == [3, 3]
    torch.testing.assert_close(policy.noises[-1][0], policy.noises[-1][3], rtol=0, atol=0)
    assert not torch.equal(result[0], result[3])
    assert torch.equal(state, nominal.generator.get_state())
    for before, after in zip(histories, nominal.history):
        assert torch.equal(before, after)
    # Another CEM iteration gets identical future noise, not a fresh draw.
    again = CandidateLowerForecast(preview, env)
    for step in range(8):
        repeated = again.action(env, step, forecast)
    torch.testing.assert_close(result, repeated, rtol=0, atol=0)


@pytest.mark.parametrize(
    "change",
    [
        {"execute_steps": 33},
        {"horizon_steps": 0},
        {"candidates": 3},
        {"knots": 1},
        {"lower_min_update_steps": 17},
        {"ik_damping": 0},
        {"steer_noise_rad": float("nan")},
        {"elite_fraction": 0},
    ],
)
def test_invalid_settings(change):
    with pytest.raises(ValueError):
        replace(BalanceMpcSettings(), **change)


def test_requires_zero_assistance_and_full_road_physics(cfg):
    validate_environment(cfg)
    assert cfg["wheel_ground_rolling_friction_m"] == 0.00405
    assert cfg["transmission"]["rear_wheel_revolutions_per_crank_revolution"] == 2
    for change in [
        {"d_balance_support_scale": 1},
        {"crank_assistance_override": 0.1},
        {"initial_speed_mps": 1},
        {"pedaling_planning_mode": "supported_road"},
        {"d_load": {}},
        {"wheel_ground_rolling_friction_m": 0},
    ]:
        with pytest.raises(ValueError):
            validate_environment(cfg | change)


def test_6d_ik_tracks_both_steering_signs_and_changed_torso_without_writing_plant(cfg, built):
    m, q0, ctrl, maps = built
    assert m.neq == 0
    ik = HandlebarIK(built, cfg, BalanceMpcSettings())
    q_before, ctrl_before = q0.copy(), ctrl.copy()
    targets = []
    for steer, waist in [(-0.15, np.zeros(3)), (0.15, np.zeros(3)), (0.15, np.array([0, 0.05, 0]))]:
        offset = np.zeros(14)
        for _ in range(20):
            arm, pos, rot = ik.solve(q0, steer, waist, offset, 0.02)
            target = ik.arm_nominal + arm * cfg["arm_offset_limit_rad"]
            assert np.max(abs(target - (ik.arm_nominal + offset))) <= 0.080001
            assert (target >= ik.lower - 1e-9).all() and (target <= ik.upper + 1e-9).all()
            offset = arm * cfg["arm_offset_limit_rad"]
        assert max(pos) < 0.002 and max(rot) < 0.02
        targets.append(target)
    assert np.linalg.norm(targets[0] - targets[1]) > 0.1
    assert np.linalg.norm(targets[1] - targets[2]) > 0.02
    np.testing.assert_array_equal(q0, q_before)
    np.testing.assert_array_equal(ctrl, ctrl_before)
    assert len(maps["arm_act"]) == 14


def test_reference_error_is_soft_but_physical_unloading_is_hard():
    settings = BalanceMpcSettings()
    metrics = {
        "max_both_unloaded_s": torch.zeros(2),
        "max_each_unloaded_s": torch.zeros(2, 2),
        "max_hand_ungrasped_s": torch.zeros(2, 2),
    }
    geometry = {"hand_region": torch.ones(2, 2)}
    monitor = SimpleNamespace(failed=torch.ones(2, dtype=torch.bool))
    assert not hard_contact_failure(monitor, metrics, geometry, settings).any()
    metrics["max_each_unloaded_s"][1, 0] = 0.302
    assert hard_contact_failure(monitor, metrics, geometry, settings).tolist() == [False, True]


def test_full_dynamics_clone_planning_and_actual_action_contract(cfg, built):
    settings = BalanceMpcSettings(
        candidates=4, horizon_steps=4, execute_steps=2, knots=2, iterations=1
    )
    execution = NativePedalingIlEnv(cfg, built)
    rollout = NativeBalanceBatch.create(cfg, built, settings.candidates)
    q, ctrl, _ = build_start(built, 0)
    install_start(execution, q, ctrl, "native")
    planner = BalanceSamplingMpc(execution, rollout, built, settings, clone_factory=NativeClone)
    nominal = torch.zeros(4, 35)
    nominal[:, 20:32] = (
        2
        * (execution.leg_target[0] - execution.leg_limits[:, 0])
        / (execution.leg_limits[:, 1] - execution.leg_limits[:, 0])
        - 1
    )
    state = integration_state(execution, "native")
    assert planner.check_clone(nominal)["passed"]
    plan, report = planner.plan(nominal)
    assert plan is not None and report["iterations"][0]["valid_candidates"] > 0
    np.testing.assert_array_equal(integration_state(execution, "native"), state)
    with pytest.raises(TimeoutError):
        planner.plan(nominal, deadline=0)
    np.testing.assert_array_equal(integration_state(execution, "native"), state)
    before_obs = execution.observe().clone()
    before_length = int(execution.length[0])
    # Coupling is in the FULL action passed to dynamics; no incremental legs.
    planner.execute(plan, 0)
    assert int(execution.length[0]) == before_length + 1
    assert execution.previous.shape == (1, 35)
    torch.testing.assert_close(execution.previous[0, 20:32], nominal[0, 20:32])
    slices = observation_slices()
    torch.testing.assert_close(execution.observe()[:, slices["previous"]], execution.previous)
    assert not torch.equal(before_obs, execution.observe())
    torch.testing.assert_close(
        execution.v[0, execution.spins[0]],
        planner.last_prediction["crank_speed"][0],
        rtol=0,
        atol=1e-6,
    )
    assert execution.sim.data.actuator_force[0, execution.crank_act] == 0
    assert execution.sim.data.xfrc_applied.abs().max() == 0
    assert execution.sim.data.qfrc_applied.abs().max() == 0


def test_unqualified_cpu_or_short_rollout_cannot_export(tmp_path, cfg):
    result = qualify([], cfg, 0.02, 1000, gpu=False, clone_verified=True, error=None)
    assert not result["qualified_demonstration"]
    assert "gpu_physics" in result["failed_gates"]
    assert "complete_20_seconds" in result["failed_gates"]
    with pytest.raises(ValueError, match="unqualified"):
        export_dataset(tmp_path, [{"qualified_demonstration": False}], cfg, None)
    assert not (tmp_path / "dataset").exists()


def test_gpu_collection_never_silently_falls_back_to_cpu(monkeypatch, tmp_path):
    output = tmp_path / "requires_gpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["collect_balanced_road_mpc", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        collection_main()
    assert exc.value.code == 2
    assert not output.exists()


def test_export_preserves_composed_actions_and_loads_in_existing_dp_dataset_interface(
    tmp_path, cfg
):
    # Synthetic unit fixture checks the archive contract, not physical qualification.
    rows = [
        {
            "qualified_demonstration": True,
            "observations": np.full(207, step / 1000, dtype=np.float32),
            "actions": np.linspace(-0.5, 0.5, 35, dtype=np.float32),
        }
        for step in range(70)
    ]
    (tmp_path / "scene.xml").write_text("<mujoco/>")
    save_rows(tmp_path / "demonstrations.npz", rows)
    export_dataset(tmp_path, rows, cfg, SimpleNamespace(dt=0.02, leg_limits=torch.zeros(12, 2)))
    arrays, loaded_cfg, _ = load_mixed_dataset(tmp_path / "dataset")
    np.testing.assert_array_equal(arrays["actions"], np.array([r["actions"] for r in rows]))
    np.testing.assert_array_equal(
        arrays["observations"], np.array([r["observations"] for r in rows])
    )
    np.testing.assert_array_equal(arrays["source_step"], np.arange(70))
    assert loaded_cfg == cfg


def test_strict_final_qualification_counts_turns_and_speed_without_tail_turn_gate(cfg):
    rows = []
    for i in range(1000):
        rows.append(
            {
                "crank_before_rad": i * 8 * 2 * np.pi / 1000,
                "crank_after_rad": (i + 1) * 8 * 2 * np.pi / 1000,
                "crank_speed_rad_s": 2.5,
                "forward_speed_mps": 2.0,
                "correct_foot_loaded_fraction": [1, 1],
                "hand_opposed_substep_fraction": [1, 1],
                "motor_torque_Nm": 0,
                "max_applied_wrench": 0,
                "max_foot_position_error_m": [0.07, 0.01],
                "terminated": False,
                "hard_contact_failure": False,
            }
        )
    result = qualify(rows, cfg, 0.02, 1000, gpu=True, clone_verified=True, error=None)
    assert result["qualified_demonstration"]
    assert result["net_crank_turns"] == pytest.approx(8)
    assert "tail_turn" not in str(result["gates"])
    rows[-1]["terminated"] = True
    assert not qualify(rows, cfg, 0.02, 1000, gpu=True, clone_verified=True, error=None)[
        "qualified_demonstration"
    ]
