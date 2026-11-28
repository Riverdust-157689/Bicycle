"""Stage transfer, released-frame physics and speed-qualified supported riding."""

import copy
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.cli.train_pedaling_dppo import (
    environment_config,
    training_preflight,
    transfer_policy,
)
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, PedalingDiffusion
from bicycle_sim.rl.pedaling_dppo import (
    FAMILY,
    DppoSettings,
    PedalingDppo,
    checkpoint_payload,
    load_dppo,
)
from bicycle_sim.rl.pedaling_dppo_evaluation import evaluation_score, road_startup_metrics
from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand, require_roll_support_only
from bicycle_sim.rl.rider_model import build_rider_model


def source_config():
    return json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())


def road_config():
    return environment_config({"environment": source_config()}, 1, release_trainer=True)


def small_source():
    torch.set_num_threads(1)
    base = PedalingDiffusion(
        DiffusionSettings(
            prediction_horizon=64,
            execution_horizon=4,
            diffusion_steps=8,
            inference_steps=4,
            channels=8,
            embedding_dim=16,
        )
    )
    actor = PedalingDppo(base, DppoSettings(ft_denoising_steps=2, critic_hidden=16))
    with torch.no_grad():
        actor.actor_ft.output.bias.add_(0.03)
        actor.critic[-1].bias.fill_(5)
    return actor


def test_transfer_preserves_both_denoisers_but_resets_critic_and_refuses_schedule_change():
    source = small_source()
    original = copy.deepcopy(source.state_dict())
    transferred = transfer_policy(source, source.dppo_settings, "cpu")
    report = training_preflight(source, transferred, torch.randn(3, 2, 207))
    assert report["deterministic_action_max_error"] == 0
    assert transferred.critic[-1].bias.item() == 0
    assert source.critic[-1].bias.item() == 5
    for component in ("base_policy", "actor_ft"):
        assert all(
            torch.equal(v, getattr(transferred, component).state_dict()[k])
            for k, v in getattr(source, component).state_dict().items()
        )
    assert all(torch.equal(v, source.state_dict()[k]) for k, v in original.items())
    with pytest.raises(ValueError, match="schedule"):
        transfer_policy(source, replace(source.dppo_settings, ft_denoising_steps=1), "cpu")


def test_release_restores_road_contact_and_load_without_changing_policy_dimensions():
    cfg = source_config()
    before = copy.deepcopy(cfg)
    road = environment_config({"environment": cfg}, 1, release_trainer=True)
    assert cfg == before
    assert "d_stationary_trainer" not in road
    stand, *_, maps = build_rider_model(cfg)
    released, q, ctrl, _ = build_rider_model(road)
    assert stand.neq == 1 and released.neq == 0
    assert (stand.nq, stand.nv, stand.nu) == (released.nq, released.nv, released.nu)
    np.testing.assert_array_equal(stand.actuator_ctrlrange, released.actuator_ctrlrange)
    crank = released.joint("crank_spin").dofadr[0]
    assert released.dof_damping[crank] == pytest.approx(0.01)
    d = mujoco.MjData(released)
    d.qpos[:], d.ctrl[:] = q, ctrl
    mujoco.mj_forward(released, d)
    floor = released.geom("ground").id
    tires = {released.geom(f"{s}_wheel_tire").id for s in ("rear", "front")}
    assert any(floor in c.geom and tires.intersection(c.geom) for c in d.contact)
    assert len(maps["leg_act"]) == 12
    assert road["initial_speed_mps"] == road["initial_crank_speed_rad_s"] == 0
    assert road["crank_assistance_override"] == 0
    assert road["d_curriculum_fixed_transitions"] == 0


def support_fixture():
    return SimpleNamespace(
        cfg=road_config(),
        frame=1,
        crank_act=0,
        assistance=torch.zeros(1),
        state=lambda: (torch.eye(3)[None], torch.zeros(1, 3), torch.zeros(1, 3)),
        sim=SimpleNamespace(
            data=SimpleNamespace(
                xfrc_applied=torch.zeros(1, 3, 6),
                qfrc_applied=torch.zeros(1, 4),
                actuator_force=torch.zeros(1, 2),
            )
        ),
    )


@pytest.mark.parametrize(
    "violation",
    [
        "frame_force",
        "yaw_torque",
        "pitch_torque",
        "other_body",
        "oversized",
        "motor",
        "joint_force",
        "assistance",
    ],
)
def test_support_checker_allows_only_bounded_frame_roll_torque(violation):
    env = support_fixture()
    env.sim.data.xfrc_applied[0, 1, 3] = 60
    require_roll_support_only(env)
    data = env.sim.data
    if violation == "frame_force":
        data.xfrc_applied[0, 1, 0] = 1
    elif violation == "yaw_torque":
        data.xfrc_applied[0, 1, 5] = 1
    elif violation == "pitch_torque":
        data.xfrc_applied[0, 1, 4] = 1
    elif violation == "other_body":
        data.xfrc_applied[0, 2, 3] = 1
    elif violation == "oversized":
        data.xfrc_applied[0, 1, 3] = 121
    elif violation == "motor":
        data.actuator_force[0, 0] = 1
    elif violation == "joint_force":
        data.qfrc_applied[0, 0] = 1
    else:
        env.assistance.fill_(1)
    with pytest.raises(RuntimeError, match="assistance"):
        require_roll_support_only(env)


def test_speed_qualification_rejects_standing_and_early_bursts_and_uses_fixed_tail():
    cfg = road_config()

    def metric(speeds):
        return road_startup_metrics(
            [{"forward_speed_mps": v, "terminated": False} for v in speeds], cfg, 0.02, 1000
        )

    stopped = metric([0] * 1000)
    assert not stopped["speed_qualified"] and stopped["full_budget_target_speed_score"] == 0
    launch = metric([0] * 200 + [2] * 800)
    assert launch["speed_qualified"] and launch["forward_distance_m"] == 32
    burst = metric([2] * 10)
    assert not burst["speed_qualified"] and burst[
        "full_budget_target_speed_score"
    ] == pytest.approx(0.01)
    assert not metric([2] * 800 + [0] * 200)["speed_qualified"]

    def result(m):
        return {
            "task_stage": "supported_road_startup",
            "qualified_full_horizon_count": int(m["speed_qualified"]),
            "mean_full_budget_target_speed_score": m["full_budget_target_speed_score"],
            "mean_forward_distance_m": m["forward_distance_m"],
        }

    assert (
        evaluation_score(result(launch))
        > evaluation_score(result(burst))
        > evaluation_score(result(stopped))
    )


def test_road_validation_requires_cuda_without_creating_output(tmp_path, monkeypatch):
    from bicycle_sim.cli import validate_pedaling_dppo as cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "validation"
    monkeypatch.setattr(sys, "argv", ["validate", "--run", str(tmp_path), "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2 and not output.exists()


def test_stand_validator_redirects_road_policies(tmp_path, monkeypatch, capsys):
    from bicycle_sim.cli import validate_pedaling_diffusion as cli

    (tmp_path / "run.json").write_text(
        json.dumps({"policy_family": FAMILY, "task_stage": "supported_road_startup"})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["validate", "--run", str(tmp_path), "--output", str(tmp_path / "validation"), "--dry-run"],
    )
    with pytest.raises(SystemExit):
        cli.main()
    assert "bicycle_sim.cli.validate_pedaling_dppo" in capsys.readouterr().err


def test_native_road_cold_starts_support_and_real_policy_transfer_pipeline(tmp_path, monkeypatch):
    from bicycle_sim.cli import train_pedaling_dppo as cli
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv

    cfg = road_config()
    env = NativePedalingIlEnv(cfg, build_rider_model(cfg))
    wrapper = PedalingDppoStand(env, backend="native")
    for phase in range(6):
        observation = wrapper.reset(torch.tensor([0]))
        assert observation.shape == (1, 207) and not env.v.any()
        assert int(wrapper.phase_index[0]) == phase
    # A roll perturbation must receive real stabilizing torque, with no force.
    angle = 0.005
    env.data[0].qpos[3:7] = [np.cos(angle / 2), np.sin(angle / 2), 0, 0]
    mujoco.mj_forward(env.m, env.data[0])
    env.refresh()
    env.before_physics_step()
    assert env.data[0].xfrc_applied[env.frame, 3] < -1
    assert not env.data[0].xfrc_applied[env.frame, :3].any()
    wrapper.reset(torch.tensor([0]))
    source = tmp_path / "source"
    source.mkdir()
    actor = small_source()
    torch.save(checkpoint_payload(actor, iteration=200, transitions=1182720), source / "best.pt")
    (source / "run.json").write_text(
        json.dumps({"policy_family": FAMILY, "environment": source_config()})
    )
    np.savez(
        source / "preflight_inputs.npz",
        observations=np.zeros((8, 207), np.float32),
        actions=np.zeros((8, 35), np.float32),
    )
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"policy": asdict(actor.dppo_settings), "training": {}}))
    output = tmp_path / "road"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--run",
            str(source),
            "--checkpoint",
            "best.pt",
            "--config",
            str(settings),
            "--release-trainer",
            "--cpu-diagnostic",
            "--output",
            str(output),
        ],
    )
    cli.main()
    meta = json.loads((output / "run.json").read_text())
    assert meta["task_stage"] == "supported_road_startup" and meta["actor_transfer"]
    assert (
        meta["critic_initialization"] == "fresh"
        and "d_stationary_trainer" not in meta["environment"]
    )
    initial = load_dppo(output / "initial.pt", "cpu")
    assert initial.critic[-1].bias.item() == 0
    assert all(
        torch.equal(v, initial.actor_ft.state_dict()[k])
        for k, v in actor.actor_ft.state_dict().items()
    )
    completion = json.loads((output / "completion.json").read_text())
    assert completion["finished"] and completion["actor_updates"] > 0 and completion["smoke_only"]
    evaluation = output / "evaluation/iteration0000_ddim"
    result = json.loads((evaluation / "results.json").read_text())
    assert result["task_stage"] == "supported_road_startup" and result["balance_support_enabled"]
    assert not result["free_riding_result"] and result["qualified_full_horizon_count"] == 0
    with np.load(evaluation / "cohort_trajectory.npz") as trajectory:
        assert not trajectory["qvel"][0].any()
        assert not trajectory["motor_torque_Nm"].any()
        assert not any("power" in k or "work" in k for k in trajectory.files)
        assert "roll_support_torque_Nm" in trajectory.files


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_road_six_cold_starts_and_partial_reset_preserve_live_world():
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    cfg = road_config() | {"num_envs": 6}
    with shared_cuda_stream("cuda:0"):
        env = RiderGpuEnv(cfg, device="cuda:0")
        wrapper = PedalingDppoStand(env)
        wrapper.reset(torch.arange(6, device="cuda:0"))
        torch.testing.assert_close(env.q, wrapper.starts, atol=0, rtol=0)
        assert not env.v.any() and env.m.neq == 0
        wrapper.step(torch.zeros(6, 35, device="cuda:0"))
        live = env.q[1:].clone()
        wrapper.reset(torch.tensor([0], device="cuda:0"))
        torch.testing.assert_close(live, env.q[1:], atol=0, rtol=0)
        assert not env.v[0].any()
        require_roll_support_only(env)
