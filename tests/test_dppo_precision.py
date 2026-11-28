"""Strict precision covers whole invocations; zero-update mismatches block optimization."""

import copy

import pytest
import torch

from bicycle_sim.cli.train_pedaling_dppo import probability_preflight, run
from bicycle_sim.rl.dppo_precision import (
    check_probability_consistency,
    precision_mode,
    precision_settings,
)
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, PedalingDiffusion
from bicycle_sim.rl.pedaling_dppo import DppoSettings, PedalingDppo
from bicycle_sim.rl.pedaling_dppo_rollout import ChunkCollector
from bicycle_sim.rl.pedaling_dppo_update import DppoTrainSettings, make_optimizers, update_policy


@pytest.fixture
def policy():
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
    return PedalingDppo(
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


def test_strict_precision_wraps_entire_run_and_restores_after_exception(monkeypatch):
    from bicycle_sim.cli import train_pedaling_dppo as cli

    previous = precision_settings()

    def body(*args):
        state = precision_settings()
        assert state["matmul"] == state["convolution"] == "ieee"
        raise RuntimeError("intentional")

    monkeypatch.setattr(cli, "run_ieee", body)
    with pytest.raises(RuntimeError, match="intentional"):
        run(None, None, None)
    assert precision_settings() == previous


def test_startup_probe_preserves_weights_global_rng_and_gradients(policy):
    observations = torch.randn(3, 2, 207)
    before = copy.deepcopy(policy.state_dict())
    rng = torch.random.get_rng_state().clone()
    with precision_mode("ieee"):
        report = probability_preflight(
            policy, observations, DppoTrainSettings(num_envs=3, batch_size=16)
        )
    assert report["passed"] and report["optimizer_updates"] == 0
    assert [c["capture_batch"] for c in report["cases"]] == [1, 3]
    assert all(c["clip_fraction"] == 0 for c in report["cases"])
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert all(torch.equal(v, policy.state_dict()[k]) for k, v in before.items())
    assert all(p.grad is None for p in policy.parameters())


@pytest.mark.parametrize("delta", [0.002, float("nan")])
def test_inconsistent_density_fails_with_report(delta):
    with pytest.raises(RuntimeError, match="Zero-update probability consistency failed"):
        check_probability_consistency(torch.zeros(8), torch.full((8,), delta), 0.001)


def test_real_update_rejects_corrupted_old_logp_before_any_optimizer_step(policy, monkeypatch):
    class Stand:
        device, num_envs, dt = "cpu", 2, 0.02

        def reset(self, ids):
            return torch.zeros(2, 207)

        def step(self, action):
            return (
                torch.zeros(2, 207),
                torch.ones(2),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                {},
            )

    batch, _ = ChunkCollector(Stand(), policy, seed=42, gamma=0.999).collect(2)
    batch["old_log_probs"] += 0.01
    cfg = DppoTrainSettings(epochs=1, batch_size=8, critic_warmup_iterations=0)
    actor_optimizer, critic_optimizer = make_optimizers(policy, cfg)
    steps = []
    monkeypatch.setattr(actor_optimizer, "step", lambda: steps.append("actor"))
    monkeypatch.setattr(critic_optimizer, "step", lambda: steps.append("critic"))
    before = copy.deepcopy(policy.state_dict())
    with pytest.raises(RuntimeError, match="Zero-update probability consistency failed"):
        update_policy(
            policy,
            batch,
            actor_optimizer,
            critic_optimizer,
            cfg,
            iteration=1,
            generator=torch.Generator().manual_seed(7),
        )
    assert steps == []
    assert all(torch.equal(v, policy.state_dict()[k]) for k, v in before.items())
