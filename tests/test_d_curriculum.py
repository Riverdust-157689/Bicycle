"""D invariants, reset/observation contract and physically scoped balance support."""

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.cli.probe_rider_gpu import summarize_episodes
from bicycle_sim.rl.d_curriculum import (
    curriculum_scales,
    final_curriculum_transition,
    rate_position_targets,
    riding_reward,
    roll_support,
    validate_d_config,
)
from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
from bicycle_sim.rl.rider_recording import episode_is_successful
from bicycle_sim.rl.riding_speed import EpisodeSpeedMetrics

CFG = json.loads(Path("configs/rl/bicycle_d_zero_start_ppo.json").read_text())


def test_curriculum_withdraws_support_before_auxiliary_and_can_be_held():
    validate_d_config(CFG)
    assert curriculum_scales(0, CFG) == (1, 1)
    assert curriculum_scales(8388608, CFG) == (1, 1)
    assert curriculum_scales(16777216, CFG) == (0.5, 1)
    assert curriculum_scales(25165824, CFG) == (0, 1)
    assert curriculum_scales(29360128, CFG) == (0, 0.5)
    assert curriculum_scales(final_curriculum_transition(CFG), CFG) == (0, 0)
    assert curriculum_scales(10**10, dict(CFG, d_curriculum_fixed_transitions=0)) == (1, 1)


@pytest.mark.parametrize(
    "change",
    [
        {"initial_speed_mps": 1},
        {"initial_crank_speed_rad_s": 1},
        {"crank_assistance_override": 0.1},
        {"leg_control_mode": "phase_residual"},
        {"leg_velocity_feedforward": True},
        {"whole_body_control": False},
        {"observe_pedal_joints": False},
        {"d_curriculum_start_transitions": -1},
    ],
)
def test_d_rejects_assistance_or_moving_resets(change):
    with pytest.raises(ValueError):
        validate_d_config(dict(CFG, **change))


def test_rate_targets_hold_nominal_without_a_phase_path_and_span_joint_limits():
    limits = torch.tensor([[-2.0, 1.0], [-1.0, 3.0]])
    initial = torch.tensor([[-0.7, 0.8]])
    torch.testing.assert_close(
        rate_position_targets(initial, torch.zeros(1, 2), limits, 2, 0.02), initial
    )
    target = initial.clone()
    for _ in range(100):
        target = rate_position_targets(target, torch.tensor([[1.0, -1.0]]), limits, 2, 0.02)
    torch.testing.assert_close(target, torch.tensor([[1.0, -1.0]]))


def test_roll_support_is_yaw_invariant_bounded_torque_and_exactly_zero_when_removed():
    angle = 0.1
    R = torch.tensor(
        [
            [
                [1.0, 0, 0],
                [0, math.cos(angle), -math.sin(angle)],
                [0, math.sin(angle), math.cos(angle)],
            ]
        ]
    )
    omega = torch.tensor([[0.2, 0.3, 0.4]])
    torque, _ = roll_support(R, omega, 1, CFG["d_curriculum"])
    assert torque[0, 0] < 0
    assert torque[0, 1] == torque[0, 2] == 0
    yaw = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rotated, _ = roll_support(yaw @ R, omega, 1, CFG["d_curriculum"])
    torch.testing.assert_close(rotated, torque @ yaw.T)
    zero, _ = roll_support(R, omega, 0, CFG["d_curriculum"])
    assert torch.count_nonzero(zero) == 0
    bounded, _ = roll_support(R, 1e6 * omega, 1, CFG["d_curriculum"])
    assert bounded.norm() <= CFG["d_curriculum"]["roll_max_torque_Nm"]


def test_final_reward_has_no_contact_crank_action_or_smoothing_bonus():
    rotation = torch.eye(3).repeat(2, 1, 1)
    velocity = torch.tensor([[2.0, 0, 0], [0.0, 0, 0]])
    omega = torch.zeros(2, 3)
    action = torch.zeros(2, 35)
    feet, fingers = torch.zeros(2, 2), torch.zeros(2, 6)
    rate, _, main, auxiliary = riding_reward(
        rotation,
        velocity,
        omega,
        action,
        action,
        feet,
        fingers,
        torch.zeros(2),
        torch.zeros(2),
        0,
        CFG,
    )
    changed, *_ = riding_reward(
        rotation,
        velocity,
        omega,
        torch.ones_like(action),
        -torch.ones_like(action),
        feet + 100,
        fingers + 10,
        torch.ones(2) * 20,
        torch.ones(2) * 100,
        0,
        CFG,
    )
    torch.testing.assert_close(changed, rate)
    torch.testing.assert_close(main, rate)
    assert torch.count_nonzero(auxiliary) == 0
    assert rate[0] > 0 > rate[1]
    # Even with every contact bonus, standing is worse than forward driving.
    standing, *_ = riding_reward(
        rotation,
        velocity * 0,
        omega,
        action,
        action,
        feet + 100,
        fingers + 100,
        torch.zeros(2),
        torch.zeros(2),
        1,
        CFG,
    )
    assert standing.max() < 0
    assert standing.min() * CFG["episode_seconds"] > -CFG["failure_penalty"]


def test_zero_start_grace_allows_acceleration_but_final_window_still_requires_speed():
    metric = EpisodeSpeedMetrics(2, 1000, 0.02, CFG["speed_objective"], "cpu")
    for step in range(1, 1001):
        speed = torch.tensor(
            [0.0 if step <= 200 else 2.0, 0.0 if step <= 200 or step > 950 else 2.0]
        )
        result = metric.update(speed, torch.full((2,), step), torch.tensor([step == 1000] * 2))
    assert result["speed_qualified_success"].tolist() == [True, False]
    assert result["episode_speed_in_band_fraction"][0] == 1
    assert result["episode_mean_forward_speed_mps"][0] == pytest.approx(1.6)
    metric.reset(torch.tensor([1]))
    assert metric.eligible_count.tolist() == [800, 0]


@pytest.fixture
def d_model():
    return build_rider_model(CFG)


def test_d_reuses_accepted_elliptic_physics_and_zero_action_native_setup(d_model):
    m, q, ctrl, maps = d_model
    ref = json.loads(Path(CFG["whole_body_reference_path"]).read_text())
    assert model_fingerprint(m) == ref["model_fingerprint"]
    assert m.neq == 0
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = q, ctrl
    mujoco.mj_forward(m, d)
    frame = m.body("bike_frame").id
    sensor = m.sensor("bike_gyro")
    gyro = slice(int(sensor.adr[0]), int(sensor.adr[0]) + 3)
    for _ in range(500):
        torque, _ = roll_support(
            torch.tensor(d.xmat[frame].reshape(1, 3, 3).copy()),
            torch.tensor(d.sensordata[gyro][None].copy()),
            1,
            CFG["d_curriculum"],
        )
        d.xfrc_applied[frame, 3:] = torque[0].numpy()
        mujoco.mj_step(m, d)
        assert d.actuator_force[m.actuator("crank_drive").id] == 0
    assert np.isfinite(d.qpos).all() and not d.warning.number.any()
    assert np.linalg.norm(d.qvel[:2]) < 0.03
    assert np.arccos(d.xmat[frame].reshape(3, 3)[2, 2]) < 0.01
    np.testing.assert_array_equal(d.ctrl[maps["leg_act"]], ctrl[maps["leg_act"]])
    np.testing.assert_array_equal(d.xfrc_applied[:, :3], 0)


def reset_fixture(d_model):
    m, q, ctrl, maps = d_model
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = q, ctrl
    mujoco.mj_forward(m, d)
    env = RiderGpuEnv.__new__(RiderGpuEnv)
    env.cfg = copy.deepcopy(CFG)
    env.device, env.num_envs, env.num_actions = "cpu", 2, 35
    env.m, env.q0, env.ctrl0 = m, torch.tensor(q).float(), torch.tensor(ctrl).float()
    env.dt = m.opt.timestep * CFG["control_decimation"]
    env.maps = {
        k: torch.as_tensor(v).float()
        if k in ("leg_table", "hand_open", "hand_closed")
        else torch.as_tensor(v).long()
        for k, v in maps.items()
    }
    data = SimpleNamespace(
        qpos=env.q0.repeat(2, 1),
        qvel=torch.zeros(2, m.nv),
        ctrl=env.ctrl0.repeat(2, 1),
        xfrc_applied=torch.zeros(2, m.nbody, 6),
        xmat=torch.tensor(d.xmat.copy()).float().repeat(2, 1, 1),
        geom_xpos=torch.tensor(d.geom_xpos.copy()).float().repeat(2, 1, 1),
        sensordata=torch.zeros(2, m.nsensordata),
    )
    env.sim = SimpleNamespace(data=data, reset=lambda ids: None, forward=lambda: None)
    env.whole_body = env.natural_grasp = env.direct_legs = env.observe_pedal_joints = True
    env.d_curriculum = CFG["d_curriculum"]
    env.leg_control_mode = "rate_position"
    env.training_transitions = 0
    env.frame, env.pelvis_body, env.seat_geom = (
        m.body("bike_frame").id,
        m.body("pelvis").id,
        m.geom("saddle").id,
    )
    env.pelvis_q = int(m.joint("floating_base_joint").qposadr[0])
    env.pelvis_v = int(m.joint("floating_base_joint").dofadr[0])
    env.crank_q = int(m.joint("crank_spin").qposadr[0])
    env.steer_q, env.steer_v = int(m.joint("steer").qposadr[0]), int(m.joint("steer").dofadr[0])
    env.spins = torch.tensor(
        [m.joint(n).dofadr[0] for n in ("crank_spin", "rear_wheel_spin", "front_wheel_spin")]
    )
    env.wheel_v = env.spins[1:]
    env.gyro_slice = slice(0, 3)
    env.foot_geoms = [m.geom(f"{s}_riding_sole").id for s in ("left", "right")]
    env.pedal_geoms = [m.geom(f"{s}_pedal_platform").id for s in ("left", "right")]
    for name, width in (
        ("previous", 35),
        ("offset", 14),
        ("leg_offset", 12),
        ("waist_offset", 3),
        ("closure", 6),
        ("finger_forces", 6),
        ("support_forces", 3),
    ):
        setattr(env, name, torch.zeros(2, width))
    for name in ("returns", "d_start_phase", "d_max_support", "d_max_auxiliary", "assistance"):
        setattr(env, name, torch.zeros(2))
    env.length = torch.zeros(2, dtype=torch.long)
    env.leg_target = env.ctrl0[env.maps["leg_act"]].repeat(2, 1)
    env.leg_limits = torch.tensor(m.actuator_ctrlrange[maps["leg_act"]]).float()
    env.waist_scale = torch.tensor(CFG["waist_offset_limit_rad"])
    env.speed_metrics = None
    env.update_finger_contacts = lambda: None
    return env


@pytest.mark.parametrize("reward_version", [1, 2])
def test_real_reset_has_zero_velocity_preserves_other_world_and_no_stage_observation(
    d_model, reward_version
):
    env = reset_fixture(d_model)
    if reward_version == 2:
        env.cfg = json.loads(Path("configs/rl/bicycle_d_zero_start_contact_ppo.json").read_text())
        env.d_curriculum = env.cfg["d_curriculum"]
    env.v[1] = 0.2
    env.sim.data.xfrc_applied[1, env.frame, 3] = 7
    other_q, other_v = env.q[1].clone(), env.v[1].clone()
    before = env.reset(torch.tensor([0]))
    assert before.shape == (2, 207)
    assert torch.count_nonzero(env.v[0]) == 0
    assert env.assistance[0] == 0
    torch.testing.assert_close(env.q[1], other_q)
    torch.testing.assert_close(env.v[1], other_v)
    assert env.sim.data.xfrc_applied[1, env.frame, 3] == 7
    env.training_transitions = final_curriculum_transition(CFG)
    after = env.observe()
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    env.set_leg_actions(torch.zeros(2, 35))
    env.apply_leg_control()
    torch.testing.assert_close(
        env.sim.data.ctrl[0, env.maps["leg_act"]], env.ctrl0[env.maps["leg_act"]]
    )


def test_supported_probe_is_never_reported_as_free_riding_success():
    episodes = [
        {
            "survived_horizon": True,
            "speed_qualified_success": True,
            "d_free_riding_success": free,
            "duration_s": 20,
            "tilt_failure": False,
            "ground_failure": False,
        }
        for free in (False, True)
    ]
    assert not episode_is_successful(episodes[0]) and episode_is_successful(episodes[1])
    assert summarize_episodes(episodes)["d_free_riding_20s_rate"] == 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(
    "config_path",
    [
        "configs/rl/bicycle_d_zero_start_ppo.json",
        "configs/rl/bicycle_d_zero_start_contact_ppo.json",
    ],
)
def test_d_gpu_smoke_zero_reset_all_actions_and_final_support_off(config_path):
    from bicycle_sim.rl.cuda_context import shared_cuda_stream

    cfg = dict(json.loads(Path(config_path).read_text()), num_envs=2)
    with shared_cuda_stream("cuda:0"):
        env = RiderGpuEnv(cfg)
        assert (env.num_actions, env.num_observations) == (35, 207)
        assert env.v.abs().max() == 0
        _, _, _, _, info = env.step(torch.full((2, 35), 0.2, device="cuda:0"))
        assert env.waist_offset.abs().sum() > 0 and env.offset.abs().sum() > 0
        assert (env.leg_target - env.ctrl0[env.maps["leg_act"]]).abs().sum() > 0
        assert env.closure.min() > 0.9
        assert info["d_support_scale"].min() == 1
        assert env.sim.data.actuator_force[:, env.crank_act].abs().max() == 0
        env.cfg["d_curriculum_fixed_transitions"] = final_curriculum_transition(cfg)
        env.reset(torch.arange(2, device="cuda:0"))
        _, _, _, _, info = env.step(torch.zeros(2, 35, device="cuda:0"))
        assert torch.count_nonzero(env.sim.data.xfrc_applied[:]) == 0
        assert info["d_auxiliary_reward_rate"].abs().max() == 0


@pytest.mark.parametrize("mode", ["resume", "evaluate"])
def test_training_entry_carries_curriculum_clock_and_evaluation_defaults_to_final(
    tmp_path, monkeypatch, mode
):
    import sys
    from contextlib import nullcontext

    import bicycle_sim.cli.train_rider as cli
    import bicycle_sim.rl.cuda_context as cuda

    source = tmp_path / "previous"
    source.mkdir()
    (source / "run.json").write_text(json.dumps({"algorithm": "ppo", "environment": CFG}))
    (source / "completion.json").write_text(
        json.dumps(
            {
                "finished": True,
                "smoke_only": False,
                "curriculum_transitions": 8388608,
            }
        )
    )
    checkpoint = source / "final.pt"
    checkpoint.touch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(cuda, "shared_cuda_stream", lambda device: nullcontext())
    captured = {}
    monkeypatch.setattr(cli, "run_training", lambda args, cfg, version: captured.update(cfg))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_rider",
            "--algorithm",
            "ppo",
            "--config",
            "configs/rl/bicycle_d_zero_start_ppo.json",
            f"--{mode}",
            str(checkpoint),
            "--output",
            str(tmp_path / "next"),
        ],
    )
    cli.main()
    if mode == "resume":
        assert captured["d_curriculum_start_transitions"] == 8388608
        assert "d_curriculum_fixed_transitions" not in captured
    else:
        assert captured["d_curriculum_fixed_transitions"] == final_curriculum_transition(CFG)
        assert curriculum_scales(0, captured) == (0, 0)
