"""Absolute command semantics, legacy-demo conversion and actor export contract."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim.rl.d_curriculum import validate_d_config
from bicycle_sim.rl.pedaling_il import (
    absolute_demonstrations,
    fold_input_normalization,
    normalization_statistics,
    observation_slices,
)
from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
from bicycle_sim.rl.whole_body import (
    LEG,
    absolute_leg_targets,
    direct_joint_targets,
    normalized_joint_targets,
)


def test_absolute_leg_commands_converge_to_a_position_without_integrating_the_action():
    limits = torch.tensor([[-2.0, 2.0], [-1.0, 3.0]])
    action, target = torch.tensor([[0.5, -0.5]]), torch.zeros(1, 2)
    for _ in range(100):
        target = absolute_leg_targets(action, target, limits, 2.5, 0.02)
    expected = direct_joint_targets(action, limits)
    torch.testing.assert_close(target, expected)
    for _ in range(20):
        target = absolute_leg_targets(action, target, limits, 2.5, 0.02)
    torch.testing.assert_close(target, expected)
    torch.testing.assert_close(
        absolute_leg_targets(torch.zeros_like(action), target, limits, None, 0.02),
        torch.tensor([[0.0, 1.0]]),
    )


def test_gpu_task_uses_the_same_absolute_command_with_an_optional_slew_bound():
    env = SimpleNamespace(
        leg_control_mode="direct_position",
        direct_legs=True,
        leg_target=torch.zeros(1, 12),
        leg_limits=torch.tensor([[-2.0, 2.0]] * 12),
        cfg={"direct_leg_target_rate_rad_s": 2.5},
        dt=0.02,
    )
    action = torch.zeros(1, 35)
    action[:, LEG] = 1
    RiderGpuEnv.set_leg_actions(env, action)
    torch.testing.assert_close(env.leg_target, torch.full((1, 12), 0.05))
    env.cfg.clear()  # legacy direct-position tasks retain their original mapping
    RiderGpuEnv.set_leg_actions(env, action)
    torch.testing.assert_close(env.leg_target, torch.full((1, 12), 2.0))


@pytest.fixture
def converted_fixture():
    n = 4
    limits = np.array([[-2.0, 2.0]] * 12, dtype=np.float32)
    actions = np.zeros((n, 35), dtype=np.float32)
    actions[:, :20] = 0.12
    actions[:, LEG] = 0.4
    before = np.arange(n, dtype=np.float32)[:, None] * 0.02 * np.ones((1, 12), np.float32)
    after = before + 0.02
    obs, nxt = np.zeros((n, 207), np.float32), np.zeros((n, 207), np.float32)
    slices = observation_slices()
    obs[:, slices["leg_target"]] = before / 2
    nxt[:, slices["leg_target"]] = after / 2
    obs[1:, slices["previous"]] = actions[:-1]
    nxt[:, slices["previous"]] = actions
    arrays = {
        "observations": obs,
        "next_observations": nxt,
        "actions": actions,
        "leg_target_before": before,
        "leg_target_after": after,
        "episode_id": np.zeros(n, int),
        "step": np.arange(n),
        "qualified_demonstration": np.ones(n, bool),
        "motor_torque_Nm": np.zeros(n),
        "contact_constraint_failure": np.zeros(n, bool),
        "terminated": np.zeros(n, bool),
    }
    return arrays, limits


def test_conversion_preserves_targets_and_relabels_both_observation_histories(converted_fixture):
    arrays, limits = converted_fixture
    converted = absolute_demonstrations(arrays, limits, rate=2.5, dt=0.02)
    restored = direct_joint_targets(
        torch.tensor(converted["actions"][:, LEG]), torch.tensor(limits)
    )
    np.testing.assert_allclose(restored, arrays["leg_target_after"], atol=2e-7)
    previous_leg = slice(
        observation_slices()["previous"].start + 20, observation_slices()["previous"].start + 32
    )
    np.testing.assert_array_equal(converted["observations"][0, previous_leg], 0)
    np.testing.assert_array_equal(
        converted["observations"][1:, previous_leg], converted["actions"][:-1, LEG]
    )
    np.testing.assert_array_equal(
        converted["next_observations"][:, previous_leg], converted["actions"][:, LEG]
    )
    np.testing.assert_array_equal(converted["actions"][:, :20], arrays["actions"][:, :20])
    np.testing.assert_array_equal(arrays["actions"][:, LEG], np.float32(0.4))
    for before, action, expected in zip(
        arrays["leg_target_before"], converted["actions"][:, LEG], arrays["leg_target_after"]
    ):
        result = absolute_leg_targets(
            torch.tensor(action)[None], torch.tensor(before)[None], torch.tensor(limits), 2.5, 0.02
        )
        np.testing.assert_allclose(result[0], expected, atol=2e-7)


@pytest.mark.parametrize(
    "problem",
    [
        "unqualified",
        "assisted",
        "failed",
        "nonfinite",
        "missing_step",
        "wrong_history",
        "wrong_target",
        "excess_rate",
    ],
)
def test_conversion_rejects_untrustworthy_or_incompatible_records(converted_fixture, problem):
    arrays, limits = converted_fixture
    arrays = copy.deepcopy(arrays)
    if problem == "unqualified":
        arrays["qualified_demonstration"][0] = False
    elif problem == "assisted":
        arrays["motor_torque_Nm"][0] = 0.1
    elif problem == "failed":
        arrays["contact_constraint_failure"][0] = True
    elif problem == "nonfinite":
        arrays["actions"][0, 0] = np.nan
    elif problem == "missing_step":
        arrays["step"][1] = 2
    elif problem == "wrong_history":
        arrays["observations"][1, observation_slices()["previous"].start] = 0
    elif problem == "wrong_target":
        arrays["observations"][0, observation_slices()["leg_target"].start] += 0.1
    elif problem == "excess_rate":
        arrays["leg_target_after"][0, 0] += 0.1
    with pytest.raises(ValueError):
        absolute_demonstrations(arrays, limits, rate=2.5, dt=0.02)


def test_folded_normalization_exports_the_existing_ppo_actor_without_a_runtime_scaler():
    pytest.importorskip("skrl")
    from gymnasium.spaces import Box

    from bicycle_sim.rl.skrl_agents import Policy

    policy = Policy(
        Box(-np.inf, np.inf, (207,), np.float32),
        Box(-1, 1, (35,), np.float32),
        "cpu",
        [16, 16],
        raw_gaussian=True,
    )
    torch.manual_seed(1)
    x, mean = torch.randn(12, 207), torch.randn(207)
    scale = torch.rand(207) + 0.1
    folded = fold_input_normalization(policy.net, mean, scale)
    exported = Policy(
        policy.observation_space, policy.action_space, "cpu", [16, 16], raw_gaussian=True
    )
    exported.load_state_dict(
        {
            "log_std": policy.log_std.detach(),
            **{"net." + k: v for k, v in folded.state_dict().items()},
        }
    )
    with torch.no_grad():
        expected = policy.net((x - mean) / scale)
        actual = exported.compute({"states": x}, "policy")[0]
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_d_accepts_absolute_targets_but_rejects_invalid_slew_rates():
    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_ppo.json").read_text())
    validate_d_config(
        dict(cfg, leg_control_mode="direct_position", direct_leg_target_rate_rad_s=2.5)
    )
    for rate in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            validate_d_config(
                dict(cfg, leg_control_mode="direct_position", direct_leg_target_rate_rad_s=rate)
            )


@pytest.fixture(scope="module")
def native_absolute():
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_ppo.json").read_text())
    cfg.update(leg_control_mode="direct_position", direct_leg_target_rate_rad_s=2.5)
    return NativePedalingIlEnv(cfg, build_rider_model(cfg))


def test_native_diagnostic_uses_the_existing_207_feature_observation_and_absolute_targets(
    native_absolute,
):
    env = native_absolute
    initial = env.observe()
    assert initial.shape == (1, 207) and torch.isfinite(initial).all()
    np.testing.assert_array_equal(initial[0, observation_slices()["previous"]], 0)
    action = torch.zeros(1, 35)
    action[:, LEG] = normalized_joint_targets(env.leg_target, env.leg_limits)
    target = env.leg_target.clone()
    env.step(action)
    torch.testing.assert_close(env.leg_target, target, atol=3e-7, rtol=1e-5)
    torch.testing.assert_close(env.observe()[:, observation_slices()["previous"]], action)


def test_stopped_boundary_contains_full_native_integration_and_control_history(
    native_absolute, tmp_path
):
    import mujoco

    from bicycle_sim.cli.evaluate_pedaling_il import save_boundary
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings

    env = native_absolute
    monitor = PedalingContactMonitor(1, "cpu", PedalingMpcSettings())
    before = env.data[0].time
    save_boundary(tmp_path, env, monitor, "native", env.observe())
    with np.load(tmp_path / "stopped_state.npz") as snapshot:
        size = mujoco.mj_stateSize(env.m, int(mujoco.mjtState.mjSTATE_INTEGRATION))
        assert snapshot["integration_state"].shape == (size,)
        np.testing.assert_array_equal(snapshot["controller_previous"], env.previous.numpy())
        np.testing.assert_array_equal(snapshot["controller_leg_target"], env.leg_target.numpy())
        assert "contact_each_unloaded_s" in snapshot
    assert env.data[0].time == before


def test_normalization_can_keep_reference_mixture_when_sampling_changes():
    x = torch.tensor(
        [[0.0, 2.0, 0.0], [2.0, 2.0, 0.0], [4.0, 2.0, 0.0], [10.0, 6.0, 0.0], [14.0, 6.0, 0.0]]
    )
    mean, scale = normalization_statistics(x, base_count=3, correction_fraction=0.5)
    weights = torch.tensor([1 / 6, 1 / 6, 1 / 6, 1 / 4, 1 / 4])[:, None]
    expected_mean = (weights * x).sum(0)
    expected_scale = (weights * (x - expected_mean).square()).sum(0).sqrt().clamp_min(0.05)
    torch.testing.assert_close(mean, expected_mean)
    torch.testing.assert_close(scale, expected_scale)
    changed_mean, _ = normalization_statistics(x, base_count=3, correction_fraction=0.25)
    assert not torch.allclose(mean, changed_mean)
    # Default behavior is the legacy population standard deviation.
    default_mean, default_scale = normalization_statistics(x)
    torch.testing.assert_close(default_mean, x.mean(0), rtol=0, atol=0)
    torch.testing.assert_close(
        default_scale, x.std(0, unbiased=False).clamp_min(0.05), rtol=0, atol=0
    )


def test_normalization_rejects_missing_source_or_invalid_mixture():
    x = torch.zeros(3, 207)
    for base_count, fraction in [
        (0, 0.5),
        (3, 0.5),
        (None, 0.5),
        (1, 0),
        (1, 1),
        (1, float("nan")),
    ]:
        with pytest.raises(ValueError, match="two nonempty sources"):
            normalization_statistics(x, base_count=base_count, correction_fraction=fraction)
