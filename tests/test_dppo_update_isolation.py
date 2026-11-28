"""Actor KL stops must preserve the complete critic budget and expose the stopping evidence."""

import copy
import json
from pathlib import Path

import pytest
import torch

from bicycle_sim.rl import pedaling_dppo_update as update
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, PedalingDiffusion
from bicycle_sim.rl.pedaling_dppo import DppoSettings, PedalingDppo, prefix_mean
from bicycle_sim.rl.pedaling_dppo_rollout import ChunkCollector


def test_new_recipe_changes_only_actor_learning_rate():
    original = json.loads(
        Path("configs/rl/d_pedaling_dppo_supported_road_grouped.json").read_text()
    )
    revised = json.loads(Path("configs/rl/d_pedaling_dppo_unassisted_update_v2.json").read_text())
    assert revised["training"]["actor_lr"] == 1e-6
    revised["training"]["actor_lr"] = original["training"]["actor_lr"]
    assert revised == original


@pytest.fixture
def data():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    base = PedalingDiffusion(
        DiffusionSettings(
            prediction_horizon=8,
            execution_horizon=4,
            diffusion_steps=8,
            inference_steps=4,
            channels=8,
            embedding_dim=16,
        )
    )
    policy = PedalingDppo(
        base,
        DppoSettings(
            ft_denoising_steps=2,
            critic_hidden=16,
            arm_noise_scale=0.25,
            hand_noise_scale=0.025,
            leg_noise_scale=0.025,
            waist_noise_scale=0.125,
        ),
    )

    class Stand:
        device, num_envs, dt = "cpu", 2, 0.02
        clock = 0

        def reset(self, ids):
            return torch.zeros(2, 207)

        def step(self, actions):
            self.clock += 1
            return (
                torch.full((2, 207), self.clock / 10),
                torch.tensor([0.2, 1.0]),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                {},
            )

    batch, _ = ChunkCollector(Stand(), policy, seed=42, gamma=0.999).collect(3)
    settings = update.DppoTrainSettings(epochs=3, batch_size=3, critic_warmup_iterations=1)
    return policy, batch, settings


def test_critic_warmup_keeps_actor_and_reference_unchanged_and_fills_budget(data):
    policy, batch, settings = data
    actor_before = copy.deepcopy(policy.actor_ft.state_dict())
    frozen_before = copy.deepcopy(policy.base_policy.state_dict())
    critic_before = copy.deepcopy(policy.critic.state_dict())
    ao, co = update.make_optimizers(policy, settings)
    m = update.update_policy(
        policy, batch, ao, co, settings, iteration=1, generator=torch.Generator().manual_seed(7)
    )
    assert m["actor_optimizer_steps"] == 0 and m["first_actor_step"] is None
    assert m["critic_optimizer_steps"] == m["planned_critic_optimizer_steps"] == 12
    assert m["kl_stop"] is None and not m["kl_early_stop"]
    assert all(torch.equal(v, policy.actor_ft.state_dict()[k]) for k, v in actor_before.items())
    assert all(torch.equal(v, policy.base_policy.state_dict()[k]) for k, v in frozen_before.items())
    assert any(not torch.equal(v, policy.critic.state_dict()[k]) for k, v in critic_before.items())


@pytest.mark.parametrize("stop_source", ["after_first_actor_step", "before_actor_step"])
def test_kl_stop_freezes_actor_but_critic_finishes_all_epochs_and_logs_trigger(
    data, monkeypatch, stop_source
):
    policy, batch, settings = data
    ao, co = update.make_optimizers(policy, settings)
    frozen_before = copy.deepcopy(policy.base_policy.state_dict())
    snapshot = {}

    def probe(*args):
        snapshot.update(copy.deepcopy(policy.actor_ft.state_dict()))
        return {
            "approx_kl": 0.2 if stop_source == "after_first_actor_step" else 0.0,
            "clip_fraction": 1.0 if stop_source == "after_first_actor_step" else 0.0,
            "ratio_mean": 1.0,
        }

    monkeypatch.setattr(update, "first_actor_step_report", probe)
    original_loss = update.denoising_ppo_loss
    calls = []

    def loss(*args):
        result, diagnostics = original_loss(*args)
        calls.append(1)
        if stop_source == "before_actor_step" and len(calls) == 2:
            diagnostics = diagnostics | {
                "approx_kl": torch.tensor(0.2),
                "clip_fraction": torch.tensor(1.0),
            }
        return result, diagnostics

    monkeypatch.setattr(update, "denoising_ppo_loss", loss)
    m = update.update_policy(
        policy, batch, ao, co, settings, iteration=2, generator=torch.Generator().manual_seed(7)
    )
    assert m["actor_optimizer_steps"] == 1
    assert m["critic_optimizer_steps"] == m["planned_critic_optimizer_steps"] == 12
    assert m["kl_early_stop"] and m["kl_stop"]["source"] == stop_source
    assert m["kl_stop"]["approx_kl"] == pytest.approx(0.2)
    assert m["kl_stop"]["clip_fraction"] == 1.0
    assert m["max_checked_approx_kl"] == pytest.approx(0.2)
    assert m["max_checked_clip_fraction"] == 1.0
    assert m["approx_kl"] > 0 and m["clip_fraction"] > 0  # triggering check is not dropped
    assert len(calls) == (1 if stop_source == "after_first_actor_step" else 2)
    assert all(torch.equal(v, policy.actor_ft.state_dict()[k]) for k, v in snapshot.items())
    assert all(torch.equal(v, policy.base_policy.state_dict()[k]) for k, v in frozen_before.items())
    assert m["pre_update_clip_fraction"] == 0


def test_real_first_step_probe_uses_same_chain_and_records_gaussian_mean_shift(data):
    policy, batch, _ = data
    obs = batch["observations"].flatten(0, 1)
    chains = batch["chains"].flatten(0, 1)
    durations = batch["durations"].flatten()
    indices = torch.zeros(len(obs), dtype=torch.long)
    before_chain = chains.clone()
    with torch.no_grad():
        mean, std = policy.transition(obs, chains[:, 0], indices)
        old = prefix_mean(
            policy.log_probability(obs, chains[:, 0], chains[:, 1], indices), durations
        )
    advantages = torch.arange(len(obs), dtype=torch.float32)
    rng_before = torch.random.get_rng_state().clone()
    zero = update.first_actor_step_report(
        policy,
        obs,
        chains[:, 0],
        chains[:, 1],
        indices,
        durations,
        old,
        mean,
        std,
        advantages,
    )
    assert zero["clip_fraction"] == zero["max_abs_log_ratio"] == 0
    assert zero["gaussian_kl_per_coordinate"] == pytest.approx(0, abs=1e-7)
    assert zero["leg_mean_shift_std_rms"] == 0
    with torch.no_grad():
        policy.actor_ft.output.bias.add_(0.01)
    moved = update.first_actor_step_report(
        policy,
        obs,
        chains[:, 0],
        chains[:, 1],
        indices,
        durations,
        old,
        mean,
        std,
        advantages,
    )
    assert moved["gaussian_kl_per_coordinate"] > 0 and moved["leg_mean_shift_std_rms"] > 0
    assert torch.equal(chains, before_chain)
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_first_step_probe_ignores_unexecuted_prediction_suffix(data, monkeypatch):
    policy, batch, _ = data
    obs = batch["observations"].flatten(0, 1)
    chains = batch["chains"].flatten(0, 1)
    durations = batch["durations"].flatten()
    indices = torch.zeros(len(obs), dtype=torch.long)
    with torch.no_grad():
        mean, std = policy.transition(obs, chains[:, 0], indices)
        old = prefix_mean(
            policy.log_probability(obs, chains[:, 0], chains[:, 1], indices), durations
        )
    shifted = mean.clone()
    shifted[:, policy.settings.execution_horizon :] += 100.0
    monkeypatch.setattr(policy, "transition", lambda *args: (shifted, std))
    report = update.first_actor_step_report(
        policy,
        obs,
        chains[:, 0],
        chains[:, 1],
        indices,
        durations,
        old,
        mean,
        std,
        torch.arange(len(obs), dtype=torch.float32),
    )
    assert report["max_abs_log_ratio"] == report["clip_fraction"] == 0
    assert report["gaussian_kl_per_coordinate"] == pytest.approx(0, abs=1e-7)
    assert report["leg_mean_shift_std_rms"] == 0
