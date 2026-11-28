"""Denoising probabilities, frozen IL, actual-prefix returns and reference PPO parity."""

import ast
import copy
import hashlib
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.rl.pedaling_diffusion import FAMILY as DP_FAMILY
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, PedalingDiffusion
from bicycle_sim.rl.pedaling_dppo import (
    DppoSettings,
    PedalingDppo,
    checkpoint_payload,
    denoising_ppo_loss,
    generalized_advantage,
    load_dppo,
    prefix_mean,
)
from bicycle_sim.rl.pedaling_dppo_rollout import ChunkCollector
from bicycle_sim.rl.pedaling_dppo_update import DppoTrainSettings, make_optimizers, update_policy


@pytest.fixture
def base():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    return PedalingDiffusion(
        DiffusionSettings(
            prediction_horizon=8,
            execution_horizon=2,
            diffusion_steps=8,
            inference_steps=4,
            channels=8,
            embedding_dim=16,
        )
    )


def policy(base, **kwargs):
    return PedalingDppo(base, DppoSettings(ft_denoising_steps=2, critic_hidden=16, **kwargs))


@pytest.mark.parametrize("ft", [1, 2, 4])
def test_zero_update_deterministic_sampler_preserves_pretrained_actions_and_normalization(base, ft):
    actor = PedalingDppo(base, DppoSettings(ft_denoising_steps=ft, critic_hidden=16))
    obs, latent = torch.randn(3, 2, 207), torch.randn(3, 8, 35)
    torch.testing.assert_close(
        actor.sample(obs, initial_noise=latent),
        base.sample(obs, initial_noise=latent),
        rtol=0,
        atol=0,
    )
    assert all(not p.requires_grad for p in actor.base_policy.parameters())
    assert all(p.requires_grad for p in actor.actor_ft.parameters())
    assert all(
        torch.equal(base.state_dict()[k], v) for k, v in actor.base_policy.state_dict().items()
    )


def test_logprob_uses_exact_same_gaussian_as_sampling_and_keeps_latent_unclipped(base):
    actor = policy(base, min_denoising_std=1.0, eta=0.0)
    obs = torch.zeros(2, 2, 207)
    sample = actor.sample_chain(obs, generator=torch.Generator().manual_seed(42))
    assert sample.chains.shape == (2, 3, 8, 35)
    assert sample.chains[:, -1].abs().max() > 1
    assert sample.actions.abs().max() <= 1
    for index in range(2):
        ids = torch.full((2,), index, dtype=torch.long)
        mean, std = actor.transition(obs, sample.chains[:, index], ids)
        expected = (
            -0.5 * ((sample.chains[:, index + 1] - mean) / std).square()
            - std.log()
            - 0.5 * math.log(2 * math.pi)
        )
        torch.testing.assert_close(
            actor.log_probability(obs, sample.chains[:, index], sample.chains[:, index + 1], ids),
            expected,
        )
    first = actor.sample_chain(obs, generator=torch.Generator().manual_seed(17))
    second = actor.sample_chain(obs, generator=torch.Generator().manual_seed(17))
    torch.testing.assert_close(first.chains, second.chains, rtol=0, atol=0)


def test_frozen_reference_kl_starts_at_zero_and_penalizes_denoiser_drift(base):
    actor = policy(base)
    obs, previous = torch.randn(3, 2, 207), torch.randn(3, 8, 35)
    ids, lengths = torch.tensor([0, 1, 1]), torch.tensor([1, 2, 2])
    assert actor.anchor_kl(obs, previous, ids, lengths) == 0
    frozen = copy.deepcopy(actor.base_policy.state_dict())
    with torch.no_grad():
        actor.actor_ft.output.bias.add_(0.05)
    assert actor.anchor_kl(obs, previous, ids, lengths) > 0
    assert all(torch.equal(v, frozen[k]) for k, v in actor.base_policy.state_dict().items())


def test_ppo_surrogate_matches_pinned_official_loss_for_unclamped_logprobs():
    # Execute the official method from the checked-in text snapshot, independently
    # of the project's implementation; no Hydra/environment dependencies imported.
    text = Path("tests/reference/dppo_diffusion_ppo_cc7234a.txt").read_bytes()
    assert (
        hashlib.sha256(text).hexdigest()
        == "e6071bb23b426b0c75e347ccde71bb91e3a572de0b17f0a28fa294dc3f3ca563"
    )
    reference = ast.parse(text)
    node = next(
        n for n in reference.body if isinstance(n, ast.ClassDef) and n.name == "PPODiffusion"
    )
    method = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "loss")
    namespace = {"torch": torch, "math": math}
    exec(  # noqa: S102 - execute only the hash-pinned official loss in this regression test
        compile(
            ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
            "official_dppo_loss",
            "exec",
        ),
        namespace,
    )
    settings = DppoSettings(ft_denoising_steps=5, clip_ratio=0.02, clip_ratio_base=0.001)
    old = torch.linspace(-0.5, 0.5, 5)[:, None, None].expand(5, 4, 35)
    new = old + torch.tensor([-0.1, -0.01, 0.0, 0.02, 0.1])[:, None, None]
    advantage = torch.tensor([-2.0, 0.1, 3.0, -0.5, 1.0])
    indices = torch.arange(5)
    fake = SimpleNamespace(
        norm_adv=True,
        gamma_denoising=settings.gamma_denoising,
        ft_denoising_steps=5,
        clip_ploss_coef=settings.clip_ratio,
        clip_ploss_coef_base=settings.clip_ratio_base,
        clip_ploss_coef_rate=settings.clip_ratio_rate,
        clip_vloss_coef=None,
        clip_advantage_lower_quantile=0.0,
        clip_advantage_upper_quantile=1.0,
        device="cpu",
        get_logprobs_subsample=lambda *args, **kwargs: (new, torch.ones(5, 1)),
        critic=lambda obs: torch.zeros(5),
    )
    zeros = torch.zeros(5)
    expected = namespace["loss"](
        fake, {}, None, None, indices, zeros, zeros, advantage.clone(), old, reward_horizon=4
    )
    actual, metrics = denoising_ppo_loss(
        new.mean((-1, -2)), old.mean((-1, -2)), advantage, indices, settings
    )
    torch.testing.assert_close(actual, expected[0])
    assert float(metrics["approx_kl"]) == pytest.approx(expected[4], abs=1e-6)


def test_single_denoising_step_and_single_sample_loss_are_finite():
    loss, metrics = denoising_ppo_loss(
        torch.zeros(1),
        torch.zeros(1),
        torch.ones(1),
        torch.zeros(1, dtype=torch.long),
        DppoSettings(ft_denoising_steps=1),
    )
    assert torch.isfinite(loss) and metrics["ratio_mean"] == 1


def test_prefix_reduction_excludes_unexecuted_suffix():
    x = torch.ones(2, 4, 35)
    x[0, 1:] = 1000
    x[1, 2:] = -1000
    torch.testing.assert_close(prefix_mean(x, torch.tensor([1, 2])), torch.ones(2))
    with pytest.raises(ValueError):
        prefix_mean(x, torch.tensor([0, 2]))


def test_gae_bootstraps_timeout_terminal_observation_but_not_reset_or_termination():
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    values = torch.zeros(2, 2)
    next_values = torch.tensor([[10.0, 100.0], [3.0, 4.0]])
    terminated = torch.tensor([[False, True], [False, False]])
    done = torch.tensor([[True, True], [False, False]])
    duration = torch.tensor([[2, 1], [1, 2]])
    advantage, returns = generalized_advantage(
        rewards, values, next_values, terminated, done, duration, 0.9, 0.95
    )
    torch.testing.assert_close(advantage[0], torch.tensor([1 + 0.9**2 * 10, 1]))
    torch.testing.assert_close(advantage[1], torch.tensor([2 + 0.9 * 3, 2 + 0.9**2 * 4]))
    torch.testing.assert_close(returns, advantage)


class FakeStand:
    device, num_envs, dt = "cpu", 2, 0.02

    def __init__(self):
        self.clock = torch.zeros(2, dtype=torch.long)
        self.needs_reset = torch.zeros(2, dtype=torch.bool)
        self.resets = torch.zeros(2, dtype=torch.long)

    def observation(self):
        return self.clock[:, None].expand(-1, 207).float() / 10

    def reset(self, ids):
        self.needs_reset[ids] = False
        self.clock[ids] = 0
        self.resets[ids] += 1
        return self.observation()

    def step(self, action):
        assert not self.needs_reset.any(), "A terminated world was stepped before reset"
        self.clock += 1
        ended = torch.tensor([self.clock[0] >= 1, False])
        self.needs_reset |= ended
        return (
            self.observation(),
            torch.tensor([0.2, 1.0]),
            ended,
            torch.zeros(2, dtype=torch.bool),
            {
                "episode_seconds": self.clock * self.dt,
                "net_crank_turns": self.clock.float(),
                "contact_constraint_failure": ended,
            },
        )


def test_collector_does_not_execute_stale_suffix_across_reset_or_mix_history(base):
    actor, env = policy(base), FakeStand()
    collector = ChunkCollector(env, actor, seed=42, gamma=0.9)
    batch, episodes = collector.collect(3)
    assert (batch["durations"][:, 0] == 1).all()
    assert (batch["durations"][:3, 1] == 2).all()
    assert not batch["valid"][3:, 1].any()
    assert env.resets.tolist() == [7, 1]
    assert collector.transitions == 12 and len(episodes) == 6
    assert int(batch["durations"].sum()) == collector.transitions
    torch.testing.assert_close(collector.history[0], torch.zeros(2, 207))
    torch.testing.assert_close(collector.history[1, :, 0], torch.tensor([0.5, 0.6]))


def test_collector_bootstraps_timeout_from_terminal_history_before_reset(base, monkeypatch):
    class TimeoutStand(FakeStand):
        def step(self, action):
            observation, reward, ended, _, info = super().step(action)
            return observation, reward, torch.zeros_like(ended), ended, info

    actor = policy(base)
    monkeypatch.setattr(actor, "value", lambda observations: observations[:, -1, 0])
    collector = ChunkCollector(TimeoutStand(), actor, seed=42, gamma=0.9)
    batch, _ = collector.collect(1)
    assert batch["done"][0, 0] and not batch["terminated"][0, 0]
    assert batch["next_values"][0, 0] == pytest.approx(0.1)
    assert collector.history[0, -1, 0] == 0
    _, returns = generalized_advantage(
        batch["rewards"],
        batch["values"],
        batch["next_values"],
        batch["terminated"],
        batch["done"],
        batch["durations"],
        0.9,
        0.95,
    )
    assert returns[0, 0] == pytest.approx(0.2 + 0.9 * 0.1)


def test_collector_keeps_live_worlds_full_16_step_action_sequence():
    from bicycle_sim.rl.pedaling_dppo import DppoSample

    class RecordingStand(FakeStand):
        def __init__(self):
            super().__init__()
            self.actions = []

        def step(self, action):
            self.actions.append(action.clone())
            return super().step(action)

    class QueuePolicy:
        settings = SimpleNamespace(observation_horizon=2, execution_horizon=16)

        def sample_chain(self, observations, **kwargs):
            n = len(observations)
            actions = torch.arange(1, 65).float()[None, :, None].expand(n, 64, 35) / 100
            return DppoSample(actions, torch.zeros(n, 3, 64, 35))

        def chain_log_probabilities(self, observations, chains):
            return chains[:, 1:]

        def value(self, observations):
            return observations[:, -1, 0]

    env = RecordingStand()
    collector = ChunkCollector(env, QueuePolicy(), seed=42, gamma=0.9)
    batch, episodes = collector.collect(2)
    actual = torch.stack(env.actions)
    torch.testing.assert_close(actual[:, 1, 0], torch.arange(1, 17).float().repeat(2) / 100)
    torch.testing.assert_close(actual[:, 0, 0], torch.full((32,), 0.01))
    assert batch["durations"][:2, 1].tolist() == [16, 16]
    assert int(batch["valid"][:, 1].sum()) == 2
    assert not batch["boundary_cut"].any()
    assert collector.transitions == int(batch["durations"].sum()) == 64
    assert len(episodes) == 32


def test_async_timeout_and_batch_boundary_bootstrap_and_padding_mask(base, monkeypatch):
    class TimeoutStand(FakeStand):
        def step(self, action):
            assert not self.needs_reset.any()
            self.clock += 1
            ended = torch.tensor([self.clock[0] >= 3, False])
            self.needs_reset |= ended
            return (
                self.observation(),
                torch.tensor([0.2, 1.0]),
                torch.zeros_like(ended),
                ended,
                {
                    "episode_seconds": self.clock * self.dt,
                    "net_crank_turns": self.clock.float(),
                    "contact_constraint_failure": torch.zeros_like(ended),
                },
            )

    actor = policy(base)
    actor.settings = replace(actor.settings, execution_horizon=4)
    monkeypatch.setattr(actor, "value", lambda obs: obs[:, -1, 0])
    collector = ChunkCollector(TimeoutStand(), actor, seed=42, gamma=0.9)
    batch, _ = collector.collect(2)
    assert batch["durations"][:, 0].tolist() == [3, 3, 2]
    assert batch["durations"][:, 1].tolist() == [4, 4, 0]
    assert batch["boundary_cut"][:, 0].tolist() == [False, False, True]
    assert not batch["done"][-1, 0] and not batch["valid"][-1, 1]
    torch.testing.assert_close(batch["next_values"][:, 0], torch.tensor([0.3, 0.3, 0.2]))
    # Poison tail padding: it must neither leak through GAE nor enter PPO.
    for key in ("rewards", "values", "next_values", "observations", "chains", "old_log_probs"):
        batch[key][~batch["valid"]] = float("nan")
    advantages, returns = generalized_advantage(
        batch["rewards"],
        batch["values"],
        batch["next_values"],
        batch["terminated"],
        batch["done"],
        batch["durations"],
        0.9,
        0.95,
        valid=batch["valid"],
    )
    assert torch.isfinite(advantages[batch["valid"]]).all()
    torch.testing.assert_close(returns[:, 0], torch.tensor([0.7607, 0.7607, 0.542]))
    # Restore the real critic for an actual masked update.
    monkeypatch.undo()
    cfg = DppoTrainSettings(epochs=1, batch_size=10, critic_warmup_iterations=1)
    ao, co = make_optimizers(actor, cfg)
    metrics = update_policy(
        actor, batch, ao, co, cfg, iteration=1, generator=torch.Generator().manual_seed(5)
    )
    assert math.isfinite(metrics["value_loss"])
    assert metrics["actual_control_transitions"] == 16
    assert metrics["rollout_boundary_short_prefixes"] == 1
    assert metrics["mean_execution_prefix"] == pytest.approx(16 / 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires actual CUDA/Warp dynamics")
def test_gpu_six_phase_cold_resets_preserve_other_worlds_and_zero_velocities():
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    cfg = json.loads(
        Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text()
    ) | {"num_envs": 6}
    with shared_cuda_stream("cuda:0"):
        stand = PedalingDppoStand(RiderGpuEnv(cfg, device="cuda:0"))
        ids = torch.arange(6, device="cuda:0")
        obs = stand.reset(ids)
        assert obs.shape == (6, 207) and not stand.env.v.any()
        torch.testing.assert_close(stand.env.q, stand.starts, rtol=0, atol=0)
        before = stand.env.q.clone()
        stand.monitor.each_unloaded_s.fill_(0.1)
        stand.reset(torch.tensor([1, 5], device="cuda:0"))
        torch.testing.assert_close(stand.env.q[[0, 2, 3, 4]], before[[0, 2, 3, 4]], rtol=0, atol=0)
        torch.testing.assert_close(
            stand.monitor.each_unloaded_s[0], torch.full((2,), 0.1, device="cuda:0")
        )
        assert not stand.monitor.each_unloaded_s[1].any()


def test_actual_on_policy_update_preserves_frozen_base_and_has_critic_only_warmup(base):
    actor, env = policy(base), FakeStand()
    collector = ChunkCollector(env, actor, seed=42, gamma=0.999)
    cfg = DppoTrainSettings(
        num_envs=2,
        iterations=2,
        rollout_chunks=3,
        epochs=1,
        batch_size=12,
        critic_warmup_iterations=1,
    )
    ao, co = make_optimizers(actor, cfg)
    frozen = copy.deepcopy(actor.base_policy.state_dict())
    initial = copy.deepcopy(actor.actor_ft.state_dict())
    critic = copy.deepcopy(actor.critic.state_dict())
    batch, _ = collector.collect(3)
    metrics = update_policy(
        actor, batch, ao, co, cfg, iteration=1, generator=torch.Generator().manual_seed(1)
    )
    assert not metrics["actor_updated"] and metrics["critic_optimizer_steps"] > 0
    assert all(torch.equal(initial[k], v) for k, v in actor.actor_ft.state_dict().items())
    assert any(not torch.equal(critic[k], v) for k, v in actor.critic.state_dict().items())
    batch, _ = collector.collect(3)
    metrics = update_policy(
        actor, batch, ao, co, cfg, iteration=2, generator=torch.Generator().manual_seed(1)
    )
    assert metrics["actor_updated"]
    assert any(not torch.equal(initial[k], v) for k, v in actor.actor_ft.state_dict().items())
    assert all(torch.equal(frozen[k], v) for k, v in actor.base_policy.state_dict().items())


def test_checkpoint_keeps_base_normalization_ft_schedule_and_updated_actor(base, tmp_path):
    actor = policy(base)
    with torch.no_grad():
        actor.actor_ft.output.bias.add_(0.01)
    path = tmp_path / "final.pt"
    torch.save(checkpoint_payload(actor, iteration=3, transitions=100), path)
    restored = load_dppo(path, "cpu")
    obs, noise = torch.randn(1, 2, 207), torch.randn(1, 8, 35)
    torch.testing.assert_close(
        actor.sample(obs, initial_noise=noise),
        restored.sample(obs, initial_noise=noise),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="schedule"):
        restored.sample(obs, inference_steps=2)


@pytest.mark.parametrize(
    "change",
    [
        {"ft_denoising_steps": 0},
        {"min_denoising_std": 0},
        {"eta": 2},
        {"clip_ratio": 2},
        {"gamma_denoising": 0},
        {"anchor_coefficient": -1},
    ],
)
def test_invalid_dppo_parameters_fail_before_training(change):
    with pytest.raises(ValueError):
        DppoSettings(**change)


def test_cuda_unavailable_never_silently_trains_on_cpu(tmp_path, monkeypatch):
    from bicycle_sim.cli import train_pedaling_dppo as cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "new"
    monkeypatch.setattr(sys, "argv", ["train", "--run", str(tmp_path), "--output", str(output)])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2 and not output.exists()


@pytest.mark.parametrize("load_course", [False, True])
@pytest.mark.parametrize("exploration_only", [False, True])
def test_explicit_native_cpu_diagnostic_updates_and_exports_without_gpu_claims(
    tmp_path, monkeypatch, load_course, exploration_only
):
    from bicycle_sim.cli import train_pedaling_dppo as cli

    source = tmp_path / "source"
    source.mkdir()
    ds = DiffusionSettings(
        prediction_horizon=64,
        execution_horizon=4,
        diffusion_steps=8,
        inference_steps=4,
        channels=8,
        embedding_dim=16,
    )
    base = PedalingDiffusion(ds)
    torch.save(
        {"policy_family": DP_FAMILY, "settings": asdict(ds), "policy": base.state_dict()},
        source / "final.pt",
    )
    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())
    (source / "run.json").write_text(json.dumps({"policy_family": DP_FAMILY, "environment": cfg}))
    np.savez(
        source / "training_labels.npz",
        observations=np.zeros((8, 207), np.float32),
        actions=np.zeros((8, 35), np.float32),
    )
    settings = tmp_path / "dppo.json"
    settings.write_text(
        json.dumps({"policy": {"ft_denoising_steps": 2, "critic_hidden": 16}, "training": {}})
    )
    output = tmp_path / "diagnostic"
    argv = [
        "train",
        "--run",
        str(source),
        "--config",
        str(settings),
        "--output",
        str(output),
        "--cpu-diagnostic",
    ]
    if load_course:
        argv.extend(
            ["--load-kind", "trainer", "--load-scale", "0.5", "--motion-reward", "--phases", "0"]
        )
    if exploration_only:
        argv.extend(["--preflight-only", "--preflight-exploration-only"])
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    completion = json.loads((output / "completion.json").read_text())
    if exploration_only:
        assert (
            completion["finished"]
            and completion["actor_updates"] == completion["critic_updates"] == 0
        )
        initial = load_dppo(output / "initial.pt", "cpu")
        final = load_dppo(output / "best.pt", "cpu")
        assert all(torch.equal(v, final.state_dict()[k]) for k, v in initial.state_dict().items())
        assert not (output / "optimizer_final.pt").exists()
        assert not (output / "evaluation/iteration0000_ddim").exists()
        result = json.loads(
            (output / "evaluation/iteration0000_exploration/results.json").read_text()
        )
        assert result["sampling_mode"] == "exploration"
        assert (
            result["dppo_sampling_settings"]["min_denoising_std"]
            == initial.dppo_settings.min_denoising_std
        )
        return
    assert (
        completion["finished"]
        and completion["actor_updates"] > 0
        and completion["critic_updates"] > 0
    )
    assert completion["smoke_only"]
    meta = json.loads((output / "run.json").read_text())
    assert meta["precision_protocol"] == "ieee_fp32_v1"
    assert meta["precision"]["matmul"] == meta["precision"]["convolution"] == "ieee"
    assert meta["probability_preflight"]["passed"]
    assert (output / "probability_preflight.json").exists()
    assert meta["backend"] == "native_cpu_diagnostic" and not meta["contact_work_reward"]
    assert not meta["cuda_preflight"]["gpu_convolution_checked"]
    initial = load_dppo(output / "initial.pt", "cpu")
    final = load_dppo(output / "final.pt", "cpu")
    assert not meta["actor_transfer"]
    assert all(
        torch.equal(v, initial.base_policy.state_dict()[k]) for k, v in base.state_dict().items()
    )
    assert all(
        torch.equal(v, initial.actor_ft.state_dict()[k])
        for k, v in base.denoiser.state_dict().items()
    )
    if load_course:
        assert meta["environment"]["d_load"] == {"kind": "trainer", "scale": 0.5}
        assert meta["initial_phases_deg"] == [0]
    assert all(
        torch.equal(v, final.base_policy.state_dict()[k])
        for k, v in initial.base_policy.state_dict().items()
    )
    assert any(
        not torch.equal(v, final.actor_ft.state_dict()[k])
        for k, v in initial.actor_ft.state_dict().items()
    )
    with np.load(output / "evaluation/iteration0000_ddim/cohort_trajectory.npz") as trajectory:
        assert not any("power" in k or "work" in k for k in trajectory.files)
        assert {"roll_rad", "speed_mps", "desired_steer_rad"} <= set(trajectory.files)
    assert (output / "evaluation/iteration0000_ddim/scene.xml").exists()


@pytest.mark.parametrize("execution_horizon", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize(
    "continue_after_contact_failure,use_promotion_profile", [(False, False), (True, False), (False, True)]
)
def test_parallel_evaluator_keeps_live_world_chunk_clock_and_first_episode_mask(
    tmp_path, execution_horizon, continue_after_contact_failure, use_promotion_profile
):
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.rl.pedaling_dppo import DppoSample
    from bicycle_sim.rl.pedaling_dppo_evaluation import evaluate_policy

    class Stand:
        backend, device, num_envs, dt = "native", "cpu", 2, 0.02

        def __init__(self):
            self.terminate_on_contact_failure = not continue_after_contact_failure
            self.supported_road = use_promotion_profile
            self.cfg = {"speed_objective": {
                "target_mps": 2, "reward_sigma_mps": 0.75, "minimum_mps": 1.5,
                "maximum_mps": 2.5, "startup_grace_seconds": 4,
                "success_fraction": 0.9, "success_fraction_after_grace": 0.85,
                "success_tail_seconds": 5,
            }}
            model = mujoco.MjModel.from_xml_string(
                '<mujoco><worldbody><body><joint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
            )
            self.env = SimpleNamespace(
                m=model,
                q=torch.zeros(2, 1),
                v=torch.ones(2, 1),
                previous=torch.zeros(2, 35),
                leg_target=torch.zeros(2, 1),
                leg_limits=torch.zeros(1, 2),
                maps={"leg_q": [0]},
                support_forces=torch.ones(2, 3) * 10,
                finger_forces=torch.ones(2, 6) * 10,
                spins=[0],
                crank_q=0,
                steer_q=0,
                crank_act=0,
                assistance=torch.zeros(2),
                frame=0,
                max_steps=2 * execution_horizon + 1,
                sim=SimpleNamespace(data=SimpleNamespace(
                    actuator_force=torch.zeros(2, 1), xfrc_applied=torch.zeros(2, 1, 6)
                )),
                contact_geometry=SimpleNamespace(
                    measure=lambda *a: {
                        "hand_region": torch.ones(2, 2),
                        "foot_pose": torch.ones(2, 2),
                        "hand_pose": torch.ones(2, 2),
                    }
                ),
                state=lambda: (torch.eye(3).expand(2, 3, 3), torch.zeros(2, 3), torch.zeros(2, 3)),
            )
            self.clock = torch.zeros(2, dtype=torch.long)
            self.reset_count = self.clock.clone()
            self.initialization = [{"phase_deg": 0}, {"phase_deg": 60}]
            self.monitor = SimpleNamespace(
                settings=PedalingMpcSettings(),
                metrics=lambda: {
                    "correct_foot_loaded_fraction": torch.ones(2, 2),
                    "hand_opposed_substep_fraction": torch.ones(2, 2),
                    "max_foot_position_error_m": torch.tensor(
                        [[0.07 if self.clock[0] == 1 else 0.0, 0.0], [0.0, 0.0]]
                    ),
                    "max_both_unloaded_s": torch.zeros(2),
                    "max_each_unloaded_s": torch.zeros(2, 2),
                    "max_hand_ungrasped_s": torch.zeros(2, 2),
                    "contact_constraint_failure": torch.tensor([self.clock[0] > 0, False]),
                },
            )
            self.received = []

        def reset(self, ids):
            self.clock[ids] = 0
            self.env.q[ids] = 0
            return torch.zeros(2, 207)

        def step(self, actions):
            self.received.append(actions.clone())
            self.clock += 1
            self.env.q += 0.1
            self.env.previous = actions.clone()
            return (
                torch.zeros(2, 207),
                torch.ones(2),
                torch.tensor([self.terminate_on_contact_failure, False]),
                self.clock >= self.env.max_steps,
                {},
            )

    class QueuedPolicy:
        settings = SimpleNamespace(
            observation_horizon=2, prediction_horizon=64, execution_horizon=execution_horizon
        )

        def sample_chain(self, observations, **kwargs):
            actions = (torch.arange(64, dtype=torch.float32)[None, :, None] + 1).expand(
                len(observations), 64, 35
            ) * 0.01
            return DppoSample(actions, torch.zeros(len(observations), 3, 64, 35))

    stand = Stand()
    promotion = (
        json.loads(Path("configs/rl/d_pedaling_balance_grouped_curriculum_v2.json").read_text())["promotion_profiles"]["supported"]
        if use_promotion_profile else None
    )
    evaluate_policy(
        QueuedPolicy(), stand, steps=stand.env.max_steps, seed=42, output=tmp_path / "evaluation",
        promotion_profile=promotion,
        world_seeds=[123, 456] if use_promotion_profile else None,
    )
    torch.testing.assert_close(
        torch.stack(stand.received)[:, 1, 0],
        (torch.arange(stand.env.max_steps) % execution_horizon + 1).float() * 0.01,
    )
    with np.load(tmp_path / "evaluation/cohort_trajectory.npz") as track:
        assert track["valid_first_episode"][:, 0].sum() == (
            stand.env.max_steps + 1 if continue_after_contact_failure else 2
        )
        assert track["valid_first_episode"][:, 1].sum() == stand.env.max_steps + 1
    with np.load(tmp_path / "evaluation/first_decision.npz") as decision:
        assert decision["observations"].shape == (2, 207)
        assert decision["history"].shape == (2, 2, 207)
        assert decision["initial_noise"].shape == (2, 64, 35)
        if use_promotion_profile:
            np.testing.assert_array_equal(decision["world_seeds"], [123, 456])
        np.testing.assert_allclose(decision["executed_actions"], 0.01)
        np.testing.assert_array_equal(decision["qpos"], 0)
    frozen = json.loads((tmp_path / "evaluation/results.json").read_text())["episodes"][0]
    if use_promotion_profile:
        assert frozen["promotion_criteria"]["required_net_crank_turns"] == 7.0
        assert frozen["evaluation_criteria"]["required_net_crank_turns"] == 8
    assert frozen["evaluation_criteria"]["duration_s"] == pytest.approx(
        stand.env.max_steps * stand.dt if continue_after_contact_failure else 0.02
    )
    if continue_after_contact_failure:
        assert frozen["survived_horizon"]
        assert not frozen["evaluation_criteria"]["passed"]
        recovery = frozen["recovery_diagnostic"]
        assert recovery["contact_violation_events"] == 1
        assert recovery["recovered_events"] == int(stand.env.max_steps >= 26)
    assert frozen["evaluation_criteria"]["net_crank_turns"] == pytest.approx(
        (stand.env.max_steps if continue_after_contact_failure else 1) * 0.1 / (2 * math.pi)
    )
    assert frozen["sampled_action_chunks"] == (
        math.ceil(stand.env.max_steps / execution_horizon) if continue_after_contact_failure else 1
    )
    live = json.loads((tmp_path / "evaluation/results.json").read_text())["episodes"][1]
    assert live["sampled_action_chunks"] == math.ceil(stand.env.max_steps / execution_horizon)
    assert live["mean_executed_prefix_steps"] == pytest.approx(
        stand.env.max_steps / live["sampled_action_chunks"]
    )
