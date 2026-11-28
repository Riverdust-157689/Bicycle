"""Stand constraints, passive load physics and the road-load measurement contract."""

import copy
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.cli.audit_pedaling_load import analyze_recording, summarize_samples
from bicycle_sim.rl.d_curriculum import riding_reward, validate_d_config
from bicycle_sim.rl.pedaling_load import axle_contact_moments
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

CFG = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_ppo.json").read_text())


@pytest.fixture(scope="module")
def setup():
    return build_rider_model(CFG)


def test_stand_keeps_roots_and_real_robot_contacts_with_only_frame_weld(setup):
    m, q, ctrl, maps = setup
    road_cfg = copy.deepcopy(CFG)
    road_cfg.pop("d_stationary_trainer")
    road, rq, rc, _ = build_rider_model(road_cfg)
    assert (m.nq, m.nv, m.nu) == (road.nq, road.nv, road.nu)
    np.testing.assert_array_equal(q, rq)
    np.testing.assert_array_equal(ctrl, rc)
    ref = json.loads(Path(CFG["whole_body_reference_path"]).read_text())
    assert model_fingerprint(road) == ref["model_fingerprint"]
    assert m.neq == 1
    assert set(m.eq_obj1id) == {0}
    assert set(m.eq_obj2id) == {m.body("bike_frame").id}
    d = mujoco.MjData(m)
    d.qpos[:], d.ctrl[:] = q, ctrl
    max_drift = 0
    crank = m.actuator("crank_drive").id
    floor = m.geom("ground").id
    tires = {m.geom(f"{s}_wheel_tire").id for s in ("rear", "front")}
    for _ in range(500):
        mujoco.mj_step(m, d)
        max_drift = max(max_drift, np.linalg.norm(d.qpos[:3] - q[:3]))
        assert d.actuator_force[crank] == 0
        assert not any(floor in c.geom and tires.intersection(c.geom) for c in d.contact)
    assert max_drift < 0.0002
    assert not d.warning.number.any()
    np.testing.assert_array_equal(d.ctrl[maps["leg_act"]], ctrl[maps["leg_act"]])
    # Only crank damping changes; pedal-platform bearings remain passive and unchanged.
    for name in ("left_pedal_spin", "right_pedal_spin"):
        j = m.joint(name).dofadr[0]
        assert m.dof_damping[j] == road.dof_damping[j]


def test_added_crank_damping_always_dissipates_energy(setup):
    m, q, _, _ = setup
    crank = m.joint("crank_spin").dofadr[0]
    for speed in (-10, -3.7, 0, 3.7, 10):
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[crank] = q, speed
        mujoco.mj_forward(m, d)
        assert d.qfrc_passive[crank] == pytest.approx(-0.11 * speed)
        assert d.qfrc_passive[crank] * speed <= 0


@pytest.mark.parametrize("damping", [-0.1, float("nan"), float("inf")])
def test_rejects_invalid_load(damping):
    cfg = copy.deepcopy(CFG)
    cfg["d_stationary_trainer"]["crank_damping_Nm_s_rad"] = damping
    with pytest.raises(ValueError, match="damping"):
        validate_d_config(cfg)


def test_stand_requires_fixed_curriculum():
    with pytest.raises(ValueError, match="hold"):
        validate_d_config(dict(CFG, d_curriculum_fixed_transitions=1))


def test_stand_reward_has_no_speed_bonus_and_dense_contact_before_rotation():
    state = {
        "foot_pose": torch.ones(1, 2),
        "hand_pose": torch.ones(1, 2),
        "hand_region": torch.ones(1, 2),
        "tracking_cost": torch.zeros(1),
        "limit_cost": torch.zeros(1),
        "limit_fraction": torch.zeros(1),
    }

    def evaluate(speed, crank):
        terms = {}
        rate, _, main, _ = riding_reward(
            torch.eye(3)[None],
            torch.tensor([[speed, 0.0, 0.0]]),
            torch.zeros(1, 3),
            torch.zeros(1, 35),
            torch.zeros(1, 35),
            torch.ones(1, 2) * 10,
            torch.ones(1, 6) * 10,
            torch.tensor([crank]),
            torch.zeros(1),
            1,
            CFG,
            contact_state=state,
            terms=terms,
        )
        assert main == 0
        return rate.item(), terms

    resting, terms = evaluate(0.0, 0.0)
    moving, _ = evaluate(2.0, 0.0)
    pedaling, _ = evaluate(0.0, CFG["crank_speed_rad_s"])
    assert resting == moving == pytest.approx(3)
    assert terms["d_grasp_contact_reward_rate"] > 0
    assert pedaling == pytest.approx(14)
    assert pedaling > resting


def test_wheel_axle_moment_includes_force_lever_and_rolling_moment_with_correct_sign():
    wrench = torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0, 3.0]]).repeat(2, 1)
    total, rolling = axle_contact_moments(
        wrench,
        torch.eye(3).repeat(2, 1, 1),
        torch.tensor([[1.0, 0.0, 0.0]]).repeat(2, 1),
        torch.zeros(2, 3),
        torch.tensor([[0.0, 0.0, 1.0]]).repeat(2, 1),
        torch.tensor([True, False]),
    )
    torch.testing.assert_close(total, torch.tensor([5.0, -5.0]))
    torch.testing.assert_close(rolling, torch.tensor([3.0, -3.0]))
    total, rolling = axle_contact_moments(
        torch.tensor([[0.0, 0.0, 0.0, 5.0, 0.0, 0.0]]),
        torch.eye(3)[None],
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.tensor([True]),
    )
    assert total.item() == 5 and rolling.item() == 0


def test_load_quantiles_are_power_equivalent_at_target_cadence():
    # 2 m/s -> 3.7037 equivalent crank rad/s; 3.7 Nm -> ~1 Nm s/rad at target.
    report = summarize_samples([{"speed_mps": 2.0, "passive_loss_W": 13.7174211248}])
    target = report["speed_bins"][3]
    assert target["road_loss_equivalent_damping_at_target_Nm_s_rad"]["p50"] == pytest.approx(1)
    drive = target["steady_viscous_freewheel_estimate"]
    assert drive["required_crank_speed_rad_s"]["p50"] == pytest.approx(5.55555556)
    assert drive["load_equivalent_damping_Nm_s_rad"]["p50"] == pytest.approx(2 / 3)
    assert report["speed_bins"][0]["passive_loss_W"] == {"count": 0}
    with pytest.raises(ValueError):
        summarize_samples([], 0)


def test_actual_recording_uses_saved_wrenches_not_native_force_reconstruction(
    tmp_path, setup, monkeypatch
):
    m, q, _, _ = setup
    # This synthetic recording tests analysis math, not the stand's physical measurements.
    mujoco.mj_saveLastXML(str(tmp_path / "scene.xml"), m)
    (tmp_path / "run.json").write_text(
        json.dumps({"backend": "synthetic GPU fixture", "environment": {}})
    )
    v = np.zeros((3, m.nv))
    for side in ("rear", "front"):
        v[:, m.joint(f"{side}_wheel_spin").dofadr[0]] = 2 / 0.27
    np.savez(
        tmp_path / "trajectory.npz",
        qpos=np.tile(q, (3, 1)),
        qvel=v,
        time_s=np.array([0.5, 0.6, 0.7]),
        speed_mps=np.full(3, 2.0),
        roll_rad=np.zeros(3),
        actual_steer_rad=np.zeros(3),
        motor_power_W=np.zeros(3),
        wheel_ground_normal_N=np.ones((3, 2)) * 100,
        wheel_ground_axle_torque_Nm=np.ones((3, 2)) * -10,
        wheel_ground_rolling_torque_Nm=np.ones((3, 2)) * -0.5,
        wheel_passive_spin_power_W=np.ones((3, 2)) * -0.2,
        freewheel_passive_power_W=np.zeros(3),
    )
    monkeypatch.setattr(
        mujoco, "mj_contactForce", lambda *a: pytest.fail("Do not reconstruct GPU force")
    )
    report = analyze_recording(tmp_path, 3.7037037037)
    assert report["selected_samples"] == 3
    assert report["samples"][0]["passive_loss_W"] == pytest.approx(2 / 0.27 + 0.4)
    assert report["samples"][0]["wheel_axle_torque_Nm"] == [-10, -10]


@pytest.mark.parametrize("release", [False, True])
def test_resume_keeps_stand_or_explicitly_releases_to_zero_start(tmp_path, monkeypatch, release):
    import sys
    from contextlib import nullcontext

    from bicycle_sim.cli import train_rider as cli
    from bicycle_sim.rl import cuda_context

    source = tmp_path / "stand"
    source.mkdir()
    (source / "run.json").write_text(json.dumps({"algorithm": "ppo", "environment": CFG}))
    (source / "completion.json").write_text(
        json.dumps(
            {
                "finished": True,
                "smoke_only": False,
                "curriculum_transitions": 10000000,
            }
        )
    )
    checkpoint = source / "final.pt"
    checkpoint.touch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(cuda_context, "shared_cuda_stream", lambda device: nullcontext())
    captured = {}
    monkeypatch.setattr(cli, "run_training", lambda args, cfg, version: captured.update(cfg))
    argv = [
        "train_rider",
        "--config",
        "configs/rl/bicycle_d_stationary_trainer_ppo.json",
        "--resume",
        str(checkpoint),
        "--output",
        str(tmp_path / "next"),
    ]
    if release:
        argv.append("--release-trainer")
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert captured["d_curriculum_fixed_transitions"] == 0
    assert ("d_stationary_trainer" not in captured) == release
    assert captured["initial_speed_mps"] == captured["initial_crank_speed_rad_s"] == 0
    if release:
        assert captured["d_curriculum_start_transitions"] == 0
    validate_d_config(captured)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_stand_observations_partial_reset_and_zero_wheel_ground_load():
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    cfg = dict(copy.deepcopy(CFG), num_envs=2)
    with shared_cuda_stream("cuda:0"):
        env = RiderGpuEnv(cfg)
        assert env.observe().shape == (2, 207)
        assert env.num_actions == 35
        assert torch.count_nonzero(env.v) == 0
        for _ in range(10):
            env.step(torch.zeros(2, 35, device="cuda:0"))
        assert env.wheel_ground_normal.abs().max() == 0
        assert env.sim.data.xfrc_applied.abs().max() == 0
        assert env.sim.data.actuator_force[:, env.crank_act].abs().max() == 0
        assert (env.q[:, :3] - env.q0[:3]).abs().max() < 0.001
        other = env.q[1].clone()
        env.reset(torch.tensor([0], device="cuda:0"))
        torch.testing.assert_close(other, env.q[1], atol=0, rtol=0)
        torch.testing.assert_close(env.q[0], env.q0)
