"""Motion reward invariants, passive loads and fail-closed stage orchestration."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.cli import run_pedaling_load_curriculum as cli
from bicycle_sim.rl.d_curriculum import riding_reward, validate_d_config
from bicycle_sim.rl.pedaling_load_curriculum import (
    curriculum_score,
    motion_config,
    probe_passes,
    stage_config,
    stage_gate,
)
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint


def base_config():
    return json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())


def reward(cfg, delta, *, dt=0.02, speed=0.0, feet=10.0, fingers=10.0, auxiliary=1):
    state = {
        "foot_pose": torch.ones(1, 2),
        "hand_pose": torch.ones(1, 2),
        "hand_region": torch.ones(1, 2),
        "tracking_cost": torch.zeros(1),
        "limit_cost": torch.zeros(1),
        "limit_fraction": torch.zeros(1),
    }
    terms = {}
    rate, _, main, aux = riding_reward(
        torch.eye(3)[None],
        torch.tensor([[speed, 0, 0]]),
        torch.zeros(1, 3),
        torch.zeros(1, 35),
        torch.zeros(1, 35),
        torch.full((1, 2), feet),
        torch.full((1, 6), fingers),
        torch.tensor([delta / dt]),
        None,
        auxiliary,
        cfg,
        contact_state=state,
        terms=terms,
        motion_state={"crank_delta_rad": torch.tensor([delta]), "dt": dt},
    )
    return float(rate), float(main), float(aux), terms


def test_forward_backward_cycle_is_negative_even_with_unequal_speeds_and_holding_is_zero():
    cfg = motion_config(base_config())
    validate_d_config(cfg)
    forward = reward(cfg, 0.8, dt=0.02)[0] * 0.02
    reverse = reward(cfg, -0.8, dt=0.2)[0] * 0.2
    assert forward == pytest.approx(4 * 0.8 / (2 * np.pi))
    assert forward + reverse == pytest.approx(-4 * 0.8 / (2 * np.pi))
    assert reward(cfg, 0)[0] == 0
    assert reward(cfg, 2 * np.pi, dt=1)[0] == pytest.approx(4)


def test_dense_speed_from_rest_and_contact_loss_never_produces_positive_credit():
    cfg = motion_config(stage_config(base_config(), "road", 0))
    resting = reward(cfg, 0, speed=0)[1]
    assert resting == 0
    assert reward(cfg, 0, speed=0.1)[1] == pytest.approx(0.2)
    assert reward(cfg, 0, speed=2)[1] == pytest.approx(4)
    assert reward(cfg, 0, speed=-0.1)[1] < 0
    assert reward(cfg, 0, speed=3)[1] < reward(cfg, 0, speed=2)[1]
    assert reward(cfg, 0, feet=0, fingers=0)[2] == pytest.approx(-0.5)
    assert reward(cfg, 0, speed=0.1, feet=0, fingers=0, auxiliary=0)[0] == pytest.approx(0.2)


def test_v2_behavior_remains_unchanged_and_v3_requires_real_displacement():
    cfg = base_config()
    assert reward(cfg, 0)[0] > 0  # Historical stand contact rewards remain intact.
    cfg = motion_config(cfg)
    with pytest.raises(ValueError, match="motion reward"):
        validate_d_config(cfg | {"d_motion_reward": {}})
    cfg["d_motion_reward"]["reverse_turn_cost"] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_d_config(cfg)


@pytest.mark.parametrize(
    "kind,scale",
    [("road", 0), ("road", 0.25), ("road", 1), ("trainer", 0), ("trainer", 0.25), ("trainer", 1)],
)
def test_load_models_keep_mass_actions_and_nominal_pose_with_only_passive_changes(kind, scale):
    cfg = base_config()
    original = copy.deepcopy(cfg)
    baseline = build_rider_model(cfg)
    staged = build_rider_model(motion_config(stage_config(cfg, kind, scale)))
    m, q, ctrl, maps = staged
    before = baseline[0]
    assert cfg == original
    assert (m.nq, m.nv, m.nu) == (before.nq, before.nv, before.nu)
    np.testing.assert_array_equal(m.body_mass, before.body_mass)
    np.testing.assert_array_equal(m.body_inertia, before.body_inertia)
    np.testing.assert_array_equal(m.actuator_ctrlrange, before.actuator_ctrlrange)
    np.testing.assert_array_equal(m.actuator_gainprm, before.actuator_gainprm)
    np.testing.assert_array_equal(m.actuator_forcerange, before.actuator_forcerange)
    np.testing.assert_array_equal(q, baseline[1])
    np.testing.assert_array_equal(ctrl, baseline[2])
    assert len(maps["robot_q"]) == 43 and len(maps["leg_act"]) == 12
    crank = int(m.joint("crank_spin").dofadr[0])
    rear = int(m.joint("rear_wheel_spin").dofadr[0])
    if kind == "road":
        assert m.neq == 0 and m.npair == (0 if scale == 0 else 2)
        assert m.dof_damping[crank] == 0.01
        assert m.dof_armature[rear] == 0.001
        if scale:
            np.testing.assert_allclose(m.pair_friction[:, 3:], 0.00405 * scale)
        else:
            # Removing rolling pairs must retain ordinary tire/ground contact.
            d = mujoco.MjData(m)
            d.qpos[:], d.ctrl[:] = q, ctrl
            mujoco.mj_forward(m, d)
            floor = m.geom("ground").id
            tire = {m.geom(f"{s}_wheel_tire").id for s in ("rear", "front")}
            assert any(floor in c.geom and tire.intersection(c.geom) for c in d.contact)
    else:
        assert m.neq == 1 and m.npair == 0
        assert m.dof_damping[crank] == pytest.approx(0.11 - 0.1 * scale)
        assert m.dof_armature[rear] == pytest.approx(0.001 + scale * 3.19724474608)
        assert m.dof_frictionloss[rear] == pytest.approx(scale * 1.7240746616136)
        assert m.dof_damping[rear] == pytest.approx(0.01 + scale * 0.01)


def test_stage_endpoints_are_exact_and_reject_invalid_loads():
    cfg = base_config()
    m = build_rider_model(cfg)[0]
    assert model_fingerprint(
        build_rider_model(stage_config(cfg, "trainer", 0))[0]
    ) == model_fingerprint(m)
    road = cfg.copy()
    road.pop("d_stationary_trainer")
    assert model_fingerprint(
        build_rider_model(stage_config(cfg, "road", 1))[0]
    ) == model_fingerprint(build_rider_model(road)[0])
    for scale in (-1, 1.01, float("nan"), True):
        with pytest.raises(ValueError):
            validate_d_config(stage_config(cfg, "road", scale))


def fake_result(*, passed=6, speed=False, whole=True, reverse=0.1, turns=9):
    return {
        "task_stage": "supported_road_startup",
        "qualified_full_horizon_count": 6 if speed else 0,
        "mean_full_budget_target_speed_score": 0.5,
        "mean_forward_distance_m": 4,
        "first_two_turns_passed_count": passed,
        "mean_net_crank_turns": turns,
        "required_net_crank_turns": 8.0,
        "episodes": [
            {
                "phase_deg": i * 60,
                "survived_horizon": whole,
                "whole_horizon_passed": speed,
                "backward_crank_turns": reverse,
                "startup_protocol": {
                    "qualified_demonstration": i < passed,
                    "forward_rotation_fraction": 0.95,
                    "net_crank_turns": turns,
                },
                "supported_road": {"forward_distance_m": 4},
            }
            for i in range(6)
        ],
    }


def test_promotion_requires_whole_episodes_contact_real_progress_and_final_speed():
    r = fake_result()
    assert stage_gate(r)["passed"] and not stage_gate(r, require_speed=True)["passed"]
    assert stage_gate(fake_result(speed=True), require_speed=True)["passed"]
    assert not stage_gate(fake_result(passed=4))["passed"]
    assert not stage_gate(fake_result(whole=False))["passed"]
    assert not stage_gate(fake_result(reverse=1))["passed"]
    assert not stage_gate(fake_result(speed=True, turns=7.999), require_speed=True)["passed"]
    assert stage_gate(fake_result(speed=True, turns=8), require_speed=True)["passed"]
    assert probe_passes(fake_result(passed=4, whole=False))["passed"]
    assert curriculum_score(r) > curriculum_score(fake_result(passed=4))


def test_choose_stages_uses_highest_feasible_load_and_falls_back_without_motor_help():
    cfg = cli.load_config(Path("configs/rl/d_pedaling_load_curriculum.json"))
    probes = [{"scale": s, "feasibility": {"passed": s <= 0.25}} for s in (0, 0.25, 1)]
    stages = cli.choose_stages(probes, cfg)
    assert stages[0] == {"kind": "road", "scale": 0.25, "require_speed": False}
    assert stages[-1] == {"kind": "road", "scale": 1, "require_speed": True}
    stages = cli.choose_stages([], cfg)
    assert stages[0]["kind"] == "trainer" and stages[0]["scale"] == 0
    assert [s["scale"] for s in stages if s["kind"] == "road"] == cfg["road_scales"]


def test_curriculum_requires_cuda_and_never_creates_output_when_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["course", "--output", str(tmp_path / "new")])
    with pytest.raises(SystemExit):
        cli.main()
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("gate_pass", [True, False])
@pytest.mark.parametrize(
    "source_family", ["pedaling_dppo_v1", "pedaling_diffusion_action_chunk_v1"]
)
def test_orchestration_probes_then_promotes_only_after_verified_stage_and_resumes_same_level(
    tmp_path, monkeypatch, gate_pass, source_family
):
    source = tmp_path / "source"
    source.mkdir()
    (source / "best.pt").write_bytes(b"source-actor")
    (source / "run.json").write_text(
        json.dumps({"policy_family": source_family, "environment": base_config()})
    )
    cfg = cli.load_config(Path("configs/rl/d_pedaling_load_curriculum.json"))
    cfg.update(probe_road_scales=[0], road_scales=[0, 1], trainer_scales=[0, 1])
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    args = SimpleNamespace(
        run=source,
        checkpoint="best.pt",
        config=path,
        output=tmp_path / "course",
        device="cuda:0",
        seed=42,
        stage_iterations=2,
        probe_only=False,
        resume=False,
        dry_run=False,
        smoke=False,
        cpu_diagnostic=False,
    )
    calls = []

    def worker(cmd, check):
        target = Path(cmd[cmd.index("--output") + 1])
        target.mkdir(parents=True)
        calls.append(cmd)
        if "--preflight-only" in cmd:
            out = target / "evaluation/iteration0000_ddim"
            out.mkdir(parents=True)
            (out / "results.json").write_text(json.dumps(fake_result()))
        else:
            (target / "completion.json").write_text(
                json.dumps({"curriculum_gate_passed": gate_pass, "transitions": 24})
            )
            for name in ("passed.pt", "best.pt", "scene.xml", "preflight_inputs.npz"):
                (target / name).write_bytes(b"trained")
            (target / "run.json").write_text(
                json.dumps({"policy_family": "pedaling_dppo_v1", "environment": base_config()})
            )

    monkeypatch.setattr(cli.subprocess, "run", worker)
    cli.run(args, cfg)
    m = json.loads((args.output / "curriculum.json").read_text())
    assert m["source_policy_family"] == source_family
    assert m["initial_actor_origin"] == (
        "direct_diffusion_IL"
        if source_family == "pedaling_diffusion_action_chunk_v1"
        else "transferred_DPPO"
    )
    assert m["finished"] == gate_pass
    assert len(calls) == (3 if gate_pass else 2)
    if gate_pass:
        assert m["stage_index"] == 2 and (args.output / "final.pt").read_bytes() == b"trained"
        assert "--stage-require-road-speed" in calls[-1]
    else:
        assert m["status"] == "stage_budget_exhausted" and m["stage_index"] == 0
        args.resume = True
        cli.run(args, cfg)
        m = json.loads((args.output / "curriculum.json").read_text())
        assert len(calls) == 3  # Probe is reused; same level gets one new attempt.
        assert m["stage_index"] == 0 and len(m["attempts"]) == 2
        assert calls[-1][calls[-1].index("--run") + 1] == str(Path(m["attempts"][0]["output"]))
    # Changing the startup scope must open a new branch, not alter this run.
    args.resume = True
    args.phases = [0]
    with pytest.raises(ValueError, match="changed"):
        cli.run(args, cfg)
    args.phases = None
    # Mutation of a source checkpoint must never silently restart the course.
    args.resume = True
    (source / "best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        cli.run(args, cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_zero_rolling_stage_can_step_with_v3_reward_and_cold_reset():
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    cfg = motion_config(stage_config(base_config(), "road", 0)) | {"num_envs": 6}
    with shared_cuda_stream("cuda:0"):
        env = RiderGpuEnv(cfg, device="cuda:0")
        wrapper = PedalingDppoStand(env)
        observation = wrapper.reset(torch.arange(6, device="cuda:0"))
        assert observation.shape == (6, 207) and not env.v.any()
        obs, r, *_, info = wrapper.step(torch.zeros(6, 35, device="cuda:0"))
        assert torch.isfinite(obs).all() and torch.isfinite(r).all()
        assert "d_reverse_turn_penalty_rate" in info
        assert not env.sim.data.actuator_force[:, env.crank_act].any()


@pytest.mark.parametrize("first_confirmation_fails", [False, True])
@pytest.mark.parametrize("progress_profile,combined", [(False, False), (True, False), (True, True)])
def test_training_stage_exports_exact_two_seed_passed_policy_and_can_end_before_updates(
    tmp_path, monkeypatch, first_confirmation_fails, progress_profile, combined
):
    from dataclasses import asdict

    from bicycle_sim.cli import train_pedaling_dppo as train_cli
    from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, PedalingDiffusion
    from bicycle_sim.rl.pedaling_dppo import (
        DppoSettings,
        PedalingDppo,
        checkpoint_payload,
        load_dppo,
    )
    from bicycle_sim.rl.pedaling_dppo_update import DppoTrainSettings

    torch.set_num_threads(1)
    source = tmp_path / "source"
    source.mkdir()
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
    settings = DppoSettings(ft_denoising_steps=2, critic_hidden=16)
    policy = PedalingDppo(base, settings)
    torch.save(checkpoint_payload(policy, iteration=200, transitions=100), source / "best.pt")
    (source / "run.json").write_text(
        json.dumps({"policy_family": "pedaling_dppo_v1", "environment": base_config()})
    )
    np.savez(
        source / "preflight_inputs.npz",
        observations=np.zeros((8, 207), np.float32),
        actions=np.zeros((8, 35), np.float32),
    )
    model = build_rider_model(base_config())[0]
    from bicycle_sim.rl import rider_gpu_env

    monkeypatch.setattr(
        rider_gpu_env, "RiderGpuEnv", lambda cfg, **kw: SimpleNamespace(m=model, cfg=cfg)
    )
    monkeypatch.setattr(
        train_cli, "PedalingDppoStand", lambda env, **kw: SimpleNamespace(env=env, cfg=env.cfg)
    )

    class Collector:
        transitions = 0

        def __init__(self, *args, **kwargs):
            pass

        def collect(self, chunks):
            self.transitions += 4
            return {}, []

    monkeypatch.setattr(train_cli, "ChunkCollector", Collector)
    updates = []

    def update(actor, *args, **kwargs):
        updates.append(1)
        with torch.no_grad():
            actor.actor_ft.output.bias.add_(0.01)
        return {"actor_optimizer_steps": 1, "critic_optimizer_steps": 1}

    monkeypatch.setattr(train_cli, "update_policy", update)
    evaluated = []

    def evaluate(actor, stand, *, steps, seed, output, explore, promotion_profile=None, world_seeds=None):
        output.mkdir(parents=True)
        evaluated.append(seed)
        r = fake_result(
            passed=(3 if progress_profile else 4) if first_confirmation_fails and (combined or seed == 43) and not updates else 6
        )
        for e in r["episodes"]:
            e["supported_road"]["tail_speed_in_band_fraction"] = 1.0
        assert (promotion_profile is not None) == progress_profile
        assert world_seeds == ([42, 100045, 200048, 43, 100046, 200049] if combined else None)
        return r

    monkeypatch.setattr(train_cli, "evaluate_policy", evaluate)
    output = tmp_path / "stage"
    args = SimpleNamespace(
        run=source,
        checkpoint="best.pt",
        output=output,
        seed=42,
        device="cpu",
        cpu_diagnostic=False,
        preflight_only=False,
        dry_run=False,
        smoke=False,
        release_trainer=False,
        load_kind="road",
        load_scale=0,
        motion_reward=True,
        curriculum_gate=True,
        stage_require_road_speed=False,
        skip_exploration_preflight=True,
    )
    if progress_profile:
        args.stage_promotion = json.loads(
            Path("configs/rl/d_pedaling_balance_grouped_curriculum_v2.json").read_text()
        )["promotion_profiles"]["supported"]
    if combined:
        args.combined_evaluation = True
        args.phases = [0]
    training = DppoTrainSettings(
        num_envs=1, iterations=1, rollout_chunks=1, evaluation_interval=1, save_interval=1
    )
    train_cli.run(args, settings, training)
    completion = json.loads((output / "completion.json").read_text())
    assert completion["curriculum_gate_passed"]
    assert completion["iteration"] == int(first_confirmation_fails)
    assert len(updates) == int(first_confirmation_fails)
    assert evaluated == (
        ([42, 42] if first_confirmation_fails else [42]) if combined else
        ([42, 43, 42, 43] if first_confirmation_fails else [42, 43])
    )
    passed = load_dppo(output / "passed.pt", "cpu")
    difference = passed.actor_ft.output.bias - policy.actor_ft.output.bias
    torch.testing.assert_close(
        difference,
        torch.full_like(difference, 0.01 if first_confirmation_fails else 0),
        atol=1e-7,
        rtol=0,
    )
    assert json.loads((output / "run.json").read_text())["diffusion"] == asdict(base.settings)
