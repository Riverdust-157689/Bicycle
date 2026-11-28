"""Queue-length ablations preserve denoiser outputs, weights and experiment controls."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bicycle_sim.cli import benchmark_road_execution_horizon as cli
from bicycle_sim.cli.train_pedaling_dppo import (
    override_evaluation_execution,
    set_policy_execution_horizon,
)
from bicycle_sim.rl.pedaling_diffusion import FAMILY, DiffusionSettings, PedalingDiffusion
from bicycle_sim.rl.pedaling_dppo import DppoSettings, PedalingDppo


@pytest.mark.parametrize("dppo", [False, True])
def test_training_queue_setting_preserves_full_prediction_and_transfers(dppo):
    torch.set_num_threads(1)
    base = PedalingDiffusion(
        DiffusionSettings(channels=8, embedding_dim=16, diffusion_steps=8, inference_steps=4)
    )
    actor = PedalingDppo(base, DppoSettings(ft_denoising_steps=2)) if dppo else base
    obs, latent = torch.randn(2, 2, 207), torch.randn(2, 64, 35)
    before = actor.sample(obs, initial_noise=latent)
    set_policy_execution_horizon(actor, 16)
    torch.testing.assert_close(before, actor.sample(obs, initial_noise=latent), rtol=0, atol=0)
    assert actor.settings.execution_horizon == 16
    if dppo:
        assert actor.base_policy.settings.execution_horizon == 16
    set_policy_execution_horizon(actor, None)
    assert actor.settings.execution_horizon == 16


def test_noisy_sampling_changes_actions_but_not_weights_or_first_chunk_across_lengths():
    torch.set_num_threads(1)
    base = PedalingDiffusion(
        DiffusionSettings(channels=8, embedding_dim=16, diffusion_steps=8, inference_steps=4)
    )
    actor = PedalingDppo(base, DppoSettings(ft_denoising_steps=2, critic_hidden=16))
    state = {k: v.clone() for k, v in actor.state_dict().items()}
    observation, noise = torch.randn(2, 2, 207), torch.randn(2, 64, 35)
    deterministic = actor.sample_chain(observation, initial_noise=noise, explore=False).actions
    outputs = []
    for horizon in [4, 8, 16]:
        override_evaluation_execution(actor, horizon, preflight_only=True)
        outputs.append(
            actor.sample_chain(
                observation,
                initial_noise=noise,
                generator=torch.Generator().manual_seed(2026),
                explore=True,
            ).actions
        )
    assert not torch.equal(outputs[0], deterministic)
    assert all(torch.equal(outputs[0], y) for y in outputs)
    assert all(torch.equal(v, actor.state_dict()[k]) for k, v in state.items())


def test_exploration_only_flag_cannot_start_optimization(tmp_path, monkeypatch, capsys):
    from bicycle_sim.cli import train_pedaling_dppo as train

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--run",
            str(tmp_path),
            "--output",
            str(tmp_path / "output"),
            "--preflight-exploration-only",
        ],
    )
    with pytest.raises(SystemExit):
        train.main()
    assert "requires --preflight-only" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("dppo", [False, True])
@pytest.mark.parametrize("horizon", [16, 32])
def test_execution_override_keeps_full_prediction_identical_and_is_evaluation_only(dppo, horizon):
    torch.set_num_threads(1)
    actor = PedalingDiffusion(
        DiffusionSettings(channels=8, embedding_dim=16, diffusion_steps=8, inference_steps=4)
    )
    if dppo:
        actor = PedalingDppo(actor, DppoSettings(ft_denoising_steps=2, critic_hidden=16))
    observation, noise = torch.randn(2, 2, 207), torch.randn(2, 64, 35)
    before = {k: v.clone() for k, v in actor.state_dict().items()}
    with torch.no_grad():
        expected = actor.sample(observation, initial_noise=noise)
        override_evaluation_execution(actor, horizon, preflight_only=True)
        actual = actor.sample(observation, initial_noise=noise)
    assert actor.settings.execution_horizon == horizon and actor.settings.prediction_horizon == 64
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    assert all(torch.equal(v, actor.state_dict()[k]) for k, v in before.items())
    if dppo:
        assert actor.base_policy.settings.execution_horizon == horizon
    with pytest.raises(ValueError, match="preflight"):
        override_evaluation_execution(actor, 4, preflight_only=False)
    for invalid in [0, 65, True]:
        with pytest.raises(ValueError):
            override_evaluation_execution(actor, invalid, preflight_only=True)


@pytest.mark.parametrize("exploration", [False, True])
def test_benchmark_interleaves_fixed_actor_zero_update_jobs_and_resumes(
    tmp_path, monkeypatch, exploration
):
    source = tmp_path / "actor"
    source.mkdir()
    torch.save(
        {"policy_family": FAMILY, "settings": {"prediction_horizon": 64, "observation_horizon": 2}},
        source / "best.pt",
    )
    (source / "run.json").write_text("{}")
    args = SimpleNamespace(
        run=source,
        checkpoint="best.pt",
        output=tmp_path / "ablation",
        seed=42,
        device="cuda:0",
        repeats=2,
        execution_horizons=[1, 4, 8],
        prepare_only=False,
        resume=False,
        exploration=exploration,
        exploration_config=Path("configs/rl/d_pedaling_dppo_supported_road.json"),
    )
    calls = []

    def child(command, check):
        assert check and "--preflight-only" in command
        horizon = int(command[command.index("--evaluation-execution-horizon") + 1])
        calls.append(horizon)
        assert command[command.index("--seed") + 1] == "42"
        if exploration:
            assert "--preflight-exploration-only" in command
            assert "--skip-exploration-preflight" not in command
        folder = Path(command[command.index("--output") + 1])
        evaluation = folder / (
            "evaluation/iteration0000_exploration"
            if exploration
            else "evaluation/iteration0000_ddim"
        )
        evaluation.mkdir(parents=True)
        episodes = [
            {
                "first_two_turns": {"qualified_demonstration": i < 2},
                "whole_horizon_passed": i < 1,
                "survived_horizon": i < 2,
                "mean_executed_prefix_steps": float(horizon),
                "startup_protocol": {"net_crank_turns": float(i + 1), "duration_s": 20.0},
            }
            for i in range(3)
        ]
        (evaluation / "results.json").write_text(
            json.dumps(
                {
                    "execution_horizon": horizon,
                    "control_dt_s": 0.02,
                    "wall_seconds": 1.0,
                    "episodes": episodes,
                    "sampling_mode": "exploration" if exploration else "deterministic_ddim",
                    "dppo_sampling_settings": json.loads(args.exploration_config.read_text())[
                        "policy"
                    ],
                }
            )
        )
        (folder / "completion.json").write_text(
            json.dumps({"finished": True, "actor_updates": 0, "critic_updates": 0})
        )

    monkeypatch.setattr(cli.subprocess, "run", child)
    cli.run(args)
    assert calls == [1, 4, 8, 1, 4, 8]
    result = json.loads((args.output / "comparison.json").read_text())
    assert result["finished"] and result["actor_updates"] == 0
    assert result["sampling_mode"] == ("exploration" if exploration else "deterministic_ddim")
    for group in result["groups"]:
        assert (
            group["episodes"] == 6
            and group["first_two_turns_passed"] == 4
            and group["full_net8_qualified"] == 2
        )
        assert group["median_net_crank_turns"] == 2.0
    args.resume = True
    cli.run(args)
    assert len(calls) == 6
