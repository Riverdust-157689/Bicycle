"""Stage-three physics coordinates, joint tracking, replay and pathwise updates."""

import copy
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.tracking.env import TrackingEnv
from bicycle_sim.tracking.models import (
    Actor,
    Critic,
    WorldModel,
    dynamics_loss,
    lambda_returns,
    tracking_reward,
)
from bicycle_sim.tracking.reference import (
    FAMILY,
    Reference,
    prepare_reference,
    tracking_environment,
    write_json,
)
from bicycle_sim.tracking.replay import Replay
from bicycle_sim.tracking.state import schema_from_model
from bicycle_sim.tracking.trainer import (
    load_run,
    train,
    update_actor,
    update_world,
    validate_settings,
)


@pytest.fixture(scope="module")
def setup():
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = tracking_environment(
        json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())
    )
    cfg.update(num_envs=1, direct_leg_target_rate_rad_s=2.5)
    m, q, ctrl, maps = build_rider_model(cfg)
    schema = schema_from_model(m, maps, cfg, q, ctrl)
    context = np.concatenate(
        (
            np.zeros(14),
            np.full(6, cfg["hand_nominal_closure"]),
            ctrl[maps["leg_act"]],
            np.zeros(3),
            np.zeros(35),
        )
    )
    states = np.tile(np.concatenate((q, np.zeros(m.nv), context)), (15, 1)).astype(np.float32)
    states[:, schema["joints"][4]["q"]] += np.arange(15) * 0.025
    manifest = {"family": FAMILY, "schema": schema, "environment": cfg}
    return m, manifest, states


@pytest.fixture
def ref(setup):
    return Reference(setup[1], setup[2], future=4)


def test_tangent_integration_and_difference_match_mujoco(setup, ref):
    m = setup[0]
    rng = np.random.default_rng(29)
    q = ref.x[0, : m.nq].numpy().astype(np.float64)
    tangent = rng.normal(size=m.nv) * 0.03
    expected = q.copy()
    mujoco.mj_integratePos(m, expected, tangent, 1.0)
    actual = ref.spec.integrate(torch.tensor(q), torch.tensor(tangent))
    np.testing.assert_allclose(actual.numpy(), expected, atol=2e-10)
    diff = ref.spec.difference(actual, torch.tensor(q))
    np.testing.assert_allclose(diff.numpy(), tangent, atol=2e-10)


def test_forward_kinematics_matches_actual_model_and_has_finite_gradient(setup, ref):
    m = setup[0]
    d = mujoco.MjData(m)
    q = ref.x[[0, 5, 12], : m.nq].clone().requires_grad_()
    p, r = ref.spec.kinematics(q)
    for i in range(3):
        d.qpos[:] = q[i].detach().numpy()
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(p[i].detach().numpy(), d.xpos, atol=4e-7)
        np.testing.assert_allclose(r[i].detach().numpy(), d.xmat.reshape(-1, 3, 3), atol=4e-7)
    (p[..., ref.spec.key_bodies, :].square().sum() + r.square().sum()).backward()
    assert torch.isfinite(q.grad).all()
    assert q.grad[:, ref.spec.robot_q].abs().sum() > 0


def test_quaternion_sign_does_not_change_features_or_physical_loss(ref):
    x, flipped = ref.x[:2].clone(), ref.x[:2].clone()
    for j in ref.spec.free:
        flipped[:, j["q"] + 3 : j["q"] + 7] *= -1
    torch.testing.assert_close(ref.spec.features(x), ref.spec.features(flipped))
    loss, _ = dynamics_loss(flipped, x, ref)
    assert float(loss) == pytest.approx(0, abs=1e-18)


@pytest.mark.parametrize(
    "joint",
    [
        "steer",
        "rear_wheel_spin",
        "front_wheel_spin",
        "crank_spin",
        "left_pedal_spin",
        "right_pedal_spin",
    ],
)
def test_tracking_penalizes_each_bicycle_joint_position_and_velocity(ref, joint):
    x = ref.x[:1].clone()
    tau = torch.tensor([0])
    action = ref.spec.hold_action(x)
    _, perfect, _ = tracking_reward(x, action, action, tau, ref)
    assert perfect.item() == pytest.approx(1.0)
    j = ref.spec.names[joint]
    x[:, j["q"]] += 0.7
    x[:, ref.spec.nq + j["v"]] += 4
    _, score, terms = tracking_reward(x, action, action, tau, ref)
    assert score < perfect
    assert terms["bicycle_joints"] < 1
    assert terms["bicycle_joint_velocity"] < 1


def test_tracking_penalizes_bicycle_frame_pose_and_motion(ref):
    x = ref.x[:1].clone()
    x[:, 0] += 0.2
    x[:, ref.spec.nq] += 2
    a = ref.spec.hold_action(x)
    _, _, terms = tracking_reward(x, a, a, torch.tensor([0]), ref)
    assert terms["bicycle_pose"] < 0.5
    assert terms["bicycle_velocity"] < 0.6


def test_full_crank_turn_cannot_alias_reference_progress(ref):
    x = ref.x[:1].clone()
    x[:, ref.spec.crank_q] += 2 * np.pi
    a = ref.spec.hold_action(x)
    _, _, terms = tracking_reward(x, a, a, torch.tensor([0]), ref)
    assert terms["bicycle_joints"] < 0.01


def test_actor_receives_all_future_frames_and_only_outputs_one_absolute_action(ref):
    torch.manual_seed(6)
    actor = Actor(ref, 16)
    x = ref.x[:2]
    obs, goals = ref.features(x, torch.tensor([0, ref.n - 1]))
    frames = goals.reshape(2, ref.future, -1)
    torch.testing.assert_close(frames[0, :, -1], torch.ones(ref.future))
    torch.testing.assert_close(frames[1, :, -1], torch.tensor([1.0, 0, 0, 0]))
    action = actor((obs, goals))
    assert action.shape == (2, 35)
    assert action.abs().max() <= 1
    # Alter a later frame only; an earlier/single-target actor would ignore this.
    changed = goals.clone()
    changed[:, -frames.shape[-1] :] += 0.4
    assert not torch.equal(action, actor((obs, changed)))
    assert not any("predict" in name for name, _ in actor.named_parameters())
    assert ref.critic_features(x, torch.tensor([0, ref.n - 1]))[0].shape[-1] == obs.shape[-1] + 1


def test_world_model_covers_joint_state_and_exact_controller_memory(setup, ref):
    env = TrackingEnv(ref, setup[1], 1, "cpu", cpu_diagnostic=True)
    x = env.reset(torch.tensor([0]), torch.tensor([0]))
    a = torch.linspace(-0.8, 0.8, 35)[None]
    expected_ctx = ref.spec.advance_context(x[:, ref.spec.physical_dim :], a)
    y, _, _, metrics = env.step(a)
    torch.testing.assert_close(y[:, ref.spec.physical_dim :], expected_ctx, atol=2e-6, rtol=0)
    assert not any("work" in key or "power" in key for key in metrics)
    model = WorldModel(ref, 16)
    predicted = model(x, a, ref)
    torch.testing.assert_close(predicted[:, ref.spec.physical_dim :], expected_ctx)
    assert predicted.shape == x.shape == (1, 194)
    for j in ref.spec.free:
        torch.testing.assert_close(
            predicted[:, j["q"] + 3 : j["q"] + 7].norm(dim=-1), torch.ones(1)
        )
    loss, groups = dynamics_loss(predicted, y, ref)
    assert set(groups) == {"bike_position", "rider_position", "bike_velocity", "rider_velocity"}
    loss.backward()
    assert torch.isfinite(model.net[-1].weight.grad).all()
    assert model.net[-1].weight.grad[:12].abs().sum() > 0


def test_reset_restores_mid_reference_controller_without_advancing_physics(setup, ref):
    env = TrackingEnv(ref, setup[1], 1, "cpu", cpu_diagnostic=True)
    x = env.reset(torch.tensor([0]), torch.tensor([5]))
    torch.testing.assert_close(x, ref.x[5:6])
    assert env.raw.length.item() == 0
    assert env.raw.data[0].time == 0
    assert np.abs(env.raw.data[0].qacc_warmstart).max() == 0


def test_rebuilt_physical_load_mismatch_is_rejected(setup, ref):
    altered = copy.deepcopy(setup[1])
    altered["environment"]["d_stationary_trainer"]["crank_damping_Nm_s_rad"] = 0.7
    with pytest.raises(ValueError, match="schema"):
        TrackingEnv(ref, altered, 1, "cpu", cpu_diagnostic=True)


def test_replay_windows_exclude_resets_and_overwritten_prefixes():
    replay = Replay(12, 2, 3)
    for t in range(13):
        x = torch.tensor([[t] * 3, [t + 100] * 3], dtype=torch.float32)
        tau = torch.tensor([t % 3, t])
        episode = torch.tensor([t // 3, 0])
        replay.add(x, torch.full((2, 35), float(t)), x + 1, tau, episode)
    states, actions = replay.windows(256, 3)
    assert (states[:, 1:, 0] - states[:, :-1, 0] == 1).all()
    assert states[:, 0, 0].min() >= 7
    assert actions[:, -1, 0].max() <= 12
    x, tau = replay.starts(64)
    assert (tau >= 0).all()
    with pytest.raises(ValueError, match="window"):
        replay.windows(1, 7)


def tiny_settings():
    cfg = json.loads(Path("configs/tracking/tracker_wm_v1.json").read_text())
    cfg.update(
        actor_width=16,
        model_width=24,
        future_frames=4,
        num_envs=1,
        max_vector_steps=6,
        model_window=2,
        imagination_horizon=4,
        wm_batch=2,
        actor_batch=2,
        wm_updates=1,
        critic_epochs=1,
        critic_minibatches=1,
        replay_capacity=64,
        budget_seconds=120,
        log_interval=6,
        save_interval=6,
        evaluation_interval=6,
        start_zero_fraction=1.0,
    )
    return cfg


def test_joint_updates_change_actor_while_wm_is_frozen_during_imagination(ref):
    torch.set_num_threads(2)
    cfg = tiny_settings()
    replay = Replay(16, 1, ref.spec.state_dim)
    for t in range(8):
        replay.add(
            ref.x[t : t + 1],
            ref.spec.hold_action(ref.x[t : t + 1]),
            ref.x[t + 1 : t + 2],
            torch.tensor([t]),
            torch.tensor([0]),
        )
    actor, critic, model = Actor(ref, 16), Critic(ref, 16), WorldModel(ref, 24)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    update_world(model, opt, replay, ref, cfg, None)
    wm_before = {k: v.clone() for k, v in model.state_dict().items()}
    actor_before = {k: v.clone() for k, v in actor.state_dict().items()}
    # Exercise the production 32-step gradient path, including finite clip ends.
    cfg["imagination_horizon"] = 32
    metrics = update_actor(
        actor,
        critic,
        model,
        torch.optim.Adam(actor.parameters(), lr=0.001),
        torch.optim.Adam(critic.parameters(), lr=0.001),
        replay,
        ref,
        cfg,
        None,
    )
    assert metrics["critic_optimizer_steps"] > 0
    assert np.isfinite(list(metrics.values())).all()
    assert all(torch.equal(v, wm_before[k]) for k, v in model.state_dict().items())
    assert any(not torch.equal(v, actor_before[k]) for k, v in actor.state_dict().items())
    assert all(p.requires_grad for p in model.parameters())


def test_lambda_returns_do_not_bootstrap_terminal():
    r = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    v = torch.full_like(r, 10)
    done = torch.tensor([[False, True], [True, True]])
    out = lambda_returns(r, v, done, gamma=0.9, lam=1)
    torch.testing.assert_close(out, torch.tensor([[2.8, 1.0], [2.0, 2.0]]))


def test_normal_run_requires_explicit_cuda_before_creating_output(tmp_path):
    with pytest.raises(RuntimeError, match="CUDA"):
        train(tmp_path / "missing", tmp_path / "run", tiny_settings(), device="cpu")
    assert not (tmp_path / "run").exists()


def test_cpu_end_to_end_checkpoints_and_evaluation_contract(tmp_path, setup):
    from bicycle_sim.tracking.reference import digest

    source = tmp_path / "reference"
    source.mkdir()
    np.savez_compressed(source / "reference.npz", states=setup[2])
    manifest = copy.deepcopy(setup[1])
    manifest["reference_sha256"] = digest(source / "reference.npz")
    write_json(source / "reference.json", manifest)
    out = tmp_path / "run"
    cfg = tiny_settings()
    train(source, out, cfg, device="cpu", cpu_diagnostic=True)
    actor, _model, reference, _, meta = load_run(out)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["actor_optimizer_steps"] > 0
    assert summary["wm_optimizer_steps"] > 0
    assert meta["reference_prediction_head"] is False
    assert meta["contact_work_reward"] is False
    assert (out / "scene.mjb").exists()
    assert (out / "initial.pt").exists() and (out / "checkpoint_0000006.pt").exists()
    result = summary["final_evaluation"]
    assert result["initial_velocity_max"] == 0
    assert result["evaluation_from_reference_frame"] == 0
    assert result["reference_completed"] is False  # eight-step diagnostic is not a full clip
    assert result["coverage_adjusted_tracking"] < result["mean_tracking"]
    assert actor(reference.features(reference.x[:1], torch.tensor([0]))).shape == (1, 35)
    with pytest.raises(FileExistsError):
        train(source, out, cfg, device="cpu", cpu_diagnostic=True)

    # Resume networks, Adam moments, scheduling and replay into fresh episodes.
    saved = torch.load(out / "final.pt", weights_only=True)
    assert saved["optimizers"]["actor"]["state"]
    resumed = tmp_path / "continued"
    train(source, resumed, cfg, device="cpu", cpu_diagnostic=True, resume=out / "final.pt")
    initial = torch.load(resumed / "initial.pt", weights_only=True)
    final = torch.load(resumed / "final.pt", weights_only=True)
    for key in ("actor", "critic", "world_model", "optimizers"):
        assert_tree_equal(initial[key], saved[key])
    assert final["counters"]["vector_steps"] == 2 * saved["counters"]["vector_steps"]
    assert final["counters"]["actor_optimizer_steps"] > saved["counters"]["actor_optimizer_steps"]
    assert final["replay"]["count"] == 2 * saved["replay"]["count"]
    old_rows = min(saved["replay"]["count"], saved["replay"]["capacity"])
    new_episodes = final["replay"]["buffers"]["episode"][old_rows:]
    assert new_episodes.min() > saved["replay"]["buffers"]["episode"].max()
    continuation = json.loads((resumed / "run.json").read_text())
    assert continuation["restored_optimizer_state"] and continuation["restored_replay"]
    assert (resumed / "best.pt").exists() and (resumed / "latest.pt").exists()

    # Old checkpoints support weight continuation without inventing missing state.
    for key in ("optimizers", "replay", "rng", "update_credit"):
        saved.pop(key)
    torch.save(saved, out / "legacy.pt")
    legacy = tmp_path / "legacy_continued"
    train(source, legacy, cfg, device="cpu", cpu_diagnostic=True, resume=out / "legacy.pt")
    legacy_meta = json.loads((legacy / "run.json").read_text())
    assert not legacy_meta["restored_optimizer_state"] and not legacy_meta["restored_replay"]

    invalid = copy.deepcopy(cfg)
    invalid["future_frames"] += 1
    with pytest.raises(ValueError, match="Resume settings differ"):
        train(
            source,
            tmp_path / "invalid",
            invalid,
            device="cpu",
            cpu_diagnostic=True,
            resume=out / "final.pt",
        )
    assert not (tmp_path / "invalid").exists()


def assert_tree_equal(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for k in left:
            assert_tree_equal(left[k], right[k])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    elif isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    else:
        assert left == right


def test_setting_validation_and_no_motor_reference(setup):
    cfg = tiny_settings()
    validate_settings(cfg)
    cfg["future_frames"] = 0
    with pytest.raises(ValueError):
        validate_settings(cfg)
    invalid = copy.deepcopy(setup[1]["environment"])
    invalid["crank_assistance_override"] = 1
    with pytest.raises(ValueError, match="motor"):
        tracking_environment(invalid)


def test_replay_and_rng_checkpoint_roundtrip_after_ring_overwrite():
    from bicycle_sim.tracking.checkpoint import restore_rng, rng_state

    original = Replay(8, 2, 3)
    for t in range(10):
        x = torch.full((2, 3), float(t))
        original.add(
            x, torch.zeros(2, 35), x + 1, torch.full((2,), t), torch.zeros(2, dtype=torch.long)
        )
    restored = Replay(8, 2, 3)
    restored.load_state_dict(original.state_dict())
    for method, args in (("windows", (16, 3)), ("starts", (16,))):
        left = getattr(original, method)(*args, generator=torch.Generator().manual_seed(31))
        right = getattr(restored, method)(*args, generator=torch.Generator().manual_seed(31))
        assert_tree_equal(left, right)
    generator = torch.Generator().manual_seed(71)
    saved = rng_state(generator, "cpu")
    expected = torch.rand(4), torch.rand(4, generator=generator)
    restore_rng(saved, generator, "cpu")
    assert_tree_equal(expected, (torch.rand(4), torch.rand(4, generator=generator)))


def test_resume_rejects_changed_physical_manifest(tmp_path):
    from bicycle_sim.tracking.checkpoint import validate_resume
    from bicycle_sim.tracking.reference import digest

    original = {
        "reference_sha256": "state_hash",
        "environment": {"d_stationary_trainer": {"crank_damping_Nm_s_rad": 0.1}},
    }
    write_json(tmp_path / "reference.json", original)
    payload = {
        "reference_sha256": "state_hash",
        "reference_manifest_sha256": digest(tmp_path / "reference.json"),
        "settings": tiny_settings(),
    }
    validate_resume(payload, tiny_settings(), original, tmp_path)
    original["environment"]["d_stationary_trainer"]["crank_damping_Nm_s_rad"] = 0.2
    write_json(tmp_path / "reference.json", original)
    with pytest.raises(ValueError, match="physics changed"):
        validate_resume(payload, tiny_settings(), original, tmp_path)


def test_reference_export_uses_full_boundaries_and_rejects_gaps(tmp_path, setup, ref):
    source = tmp_path / "source"
    source.mkdir()
    env = TrackingEnv(ref, setup[1], 1, "cpu", cpu_diagnostic=True)
    env.reset(torch.tensor([0]), torch.tensor([0]))
    rows = []
    for t in range(3):
        before, obs = env.state()[0].numpy(), env.raw.observe()[0].numpy()
        y, _, _, _ = env.step(ref.spec.hold_action(env.state()))
        rows.append(
            {
                "step": t,
                "qpos_before": before[: ref.spec.nq],
                "qvel_before": before[ref.spec.nq : ref.spec.physical_dim],
                "qpos_after": y[0, : ref.spec.nq].numpy(),
                "qvel_after": y[0, ref.spec.nq : ref.spec.physical_dim].numpy(),
                "observations": obs,
                "next_observations": env.raw.observe()[0].numpy(),
                "leg_target_before": before[
                    ref.spec.physical_dim + 20 : ref.spec.physical_dim + 32
                ],
                "leg_target_after": y[
                    0, ref.spec.physical_dim + 20 : ref.spec.physical_dim + 32
                ].numpy(),
                "episode_id": 0,
                "qualified_demonstration": True,
                "contact_constraint_failure": False,
                "motor_torque_Nm": 0.0,
            }
        )
    arrays = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    write_json(source / "run.json", {"environment": setup[1]["environment"]})
    np.savez_compressed(source / "demonstrations.npz", **arrays)
    target = tmp_path / "prepared"
    meta = prepare_reference(source, target)
    exported, _ = Reference.load(target)
    assert meta["transitions"] == 3
    assert len(exported.x) == 4
    assert meta["action_supervision"] is False
    torch.testing.assert_close(exported.x[-1], y[0])
    road_meta = prepare_reference(source, tmp_path / "road_reference", unassisted_road=True)
    road_ref, _ = Reference.load(tmp_path / "road_reference")
    torch.testing.assert_close(road_ref.x, exported.x)
    assert road_meta["environment_mode"] == "unassisted_road"
    assert road_meta["reference_motion_warning"]
    road_env = TrackingEnv(road_ref, road_meta, 1, "cpu", cpu_diagnostic=True)
    assert road_env.m.neq == 0
    assert road_env.m.npair > env.m.npair  # wheel-ground rolling contacts restored
    assert road_env.m.nexclude < env.m.nexclude
    assert not road_env.cfg.get("d_curriculum") and not road_env.cfg.get("d_stationary_trainer")
    assert road_env.cfg["crank_assistance_override"] == 0
    crank_v = int(road_env.m.joint("crank_spin").dofadr[0])
    assert env.m.dof_damping[crank_v] - road_env.m.dof_damping[crank_v] == pytest.approx(0.1)
    road_env.reset(torch.tensor([0]), torch.tensor([0]))
    road_env.step(road_ref.spec.hold_action(road_env.state()))
    assert road_env.raw.sim.data.actuator_force[:, road_env.raw.crank_act].abs().max() == 0
    road_env.raw.data[0].xfrc_applied[road_env.raw.frame, 0] = 1
    with pytest.raises(RuntimeError, match="external wrench"):
        road_env.step(road_ref.spec.hold_action(road_env.state()))
    arrays["step"][1] = 7
    np.savez_compressed(source / "demonstrations.npz", **arrays)
    with pytest.raises(ValueError, match="contiguous"):
        prepare_reference(source, tmp_path / "bad")


@pytest.mark.parametrize("horizon", [32, 64])
def test_full_imagination_has_real_pathwise_action_gradient(setup, horizon):
    torch.manual_seed(19)
    torch.set_num_threads(2)
    states = np.repeat(setup[2][:1], 100, axis=0)
    states[:, 10] += np.arange(100) * 0.025
    ref = Reference(setup[1], states, future=4)
    actor, critic, wm = Actor(ref, 16), Critic(ref, 16), WorldModel(ref, 24)
    with torch.no_grad():
        wm.net[-1].weight.uniform_(-0.0001, 0.0001)
    replay = Replay(8, 1, ref.spec.state_dim)
    replay.add(
        ref.x[:1], ref.spec.hold_action(ref.x[:1]), ref.x[1:2], torch.tensor([0]), torch.tensor([0])
    )
    cfg = tiny_settings()
    cfg["imagination_horizon"] = horizon
    metrics = update_actor(
        actor,
        critic,
        wm,
        torch.optim.Adam(actor.parameters(), lr=0.001),
        torch.optim.Adam(critic.parameters(), lr=0.001),
        replay,
        ref,
        cfg,
        None,
    )
    assert metrics["imagined_control_steps"] == 2 * horizon
    assert metrics["actor_grad_norm"] > 0
    assert np.isfinite(list(metrics.values())).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires local visible CUDA")
def test_gpu_real_step_controller_parity_and_partial_reset(setup):
    torch.manual_seed(27)
    ref = Reference(setup[1], setup[2], future=4).to("cuda:0")
    env = TrackingEnv(ref, setup[1], 2, "cuda:0")
    x = env.reset(torch.tensor([0, 1], device="cuda:0"), torch.tensor([0, 5], device="cuda:0"))
    action = ref.spec.hold_action(x)
    predicted = ref.spec.advance_context(x[:, ref.spec.physical_dim :], action)
    y, _, _, _ = env.step(action)
    torch.testing.assert_close(y[:, ref.spec.physical_dim :], predicted, atol=2e-6, rtol=0)
    preserved = y[1].clone()
    reset = env.reset(torch.tensor([0], device="cuda:0"), torch.tensor([3], device="cuda:0"))
    torch.testing.assert_close(reset[1], preserved, atol=2e-6, rtol=0)
    torch.testing.assert_close(reset[0], ref.x[3], atol=2e-6, rtol=0)
    actor, wm = Actor(ref, 16).to("cuda:0"), WorldModel(ref, 24).to("cuda:0")
    u = actor(ref.features(reset, torch.tensor([3, 6], device="cuda:0")))
    loss, _ = dynamics_loss(wm(reset, u, ref), reset, ref)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in wm.parameters())
