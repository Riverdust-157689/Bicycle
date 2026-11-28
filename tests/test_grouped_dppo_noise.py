"""Group covariance, shared sampling likelihood, legacy checkpoints and GPU-only comparisons."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim.cli import benchmark_road_grouped_noise as cli
from bicycle_sim.rl.pedaling_diffusion import FAMILY, DiffusionSettings, PedalingDiffusion
from bicycle_sim.rl.pedaling_dppo import DppoSettings, PedalingDppo, checkpoint_payload, load_dppo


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


@pytest.mark.parametrize("eta", [0.0, 1.0])
@pytest.mark.parametrize("contact_scale", [0.025, 0.005, 0.0025])
def test_grouped_noise_scales_full_variance_and_preserves_mean_and_ddim(base, eta, contact_scale):
    obs, latent = torch.randn(2, 2, 207), torch.randn(2, 8, 35)
    plain = PedalingDppo(base, DppoSettings(ft_denoising_steps=2, eta=eta))
    grouped = PedalingDppo(
        base,
        DppoSettings(
            ft_denoising_steps=2,
            eta=eta,
            arm_noise_scale=0.25,
            hand_noise_scale=contact_scale,
            leg_noise_scale=contact_scale,
            waist_noise_scale=0.125,
        ),
    )
    scales = torch.tensor([0.25] * 14 + [contact_scale] * 6 + [contact_scale] * 12 + [0.125] * 3)
    ids = torch.tensor([0, 1])
    mean, std = plain.transition(obs, latent, ids)
    group_mean, group_std = grouped.transition(obs, latent, ids)
    torch.testing.assert_close(group_mean, mean, rtol=0, atol=0)
    torch.testing.assert_close(group_std, std * scales)
    torch.testing.assert_close(
        grouped.sample(obs, initial_noise=latent),
        base.sample(obs, initial_noise=latent),
        rtol=0,
        atol=0,
    )
    before = {k: v.clone() for k, v in grouped.state_dict().items()}
    samples = [
        p.sample_chain(
            obs,
            initial_noise=latent,
            generator=torch.Generator().manual_seed(123),
            explore=True,
        )
        for p in (plain, grouped)
    ]
    torch.testing.assert_close(samples[0].chains[:, 0], samples[1].chains[:, 0], rtol=0, atol=0)
    m, s = plain.transition(obs, samples[0].chains[:, 0], torch.zeros(2, dtype=torch.long))
    # The FIRST stochastic transition shares the mean and independent draws;
    # later means may differ through the shared denoiser's channel coupling.
    torch.testing.assert_close(
        samples[1].chains[:, 1] - m,
        (samples[0].chains[:, 1] - m) * scales,
        rtol=2e-3,
        atol=2e-7,
    )
    expected = torch.distributions.Normal(m, s * scales).log_prob(samples[1].chains[:, 1])
    actual = grouped.log_probability(
        obs,
        samples[1].chains[:, 0],
        samples[1].chains[:, 1],
        torch.zeros(2, dtype=torch.long),
    )
    torch.testing.assert_close(actual, expected)
    (-actual.mean()).backward()
    assert all(
        torch.isfinite(p.grad).all() for p in grouped.actor_ft.parameters() if p.grad is not None
    )
    assert all(torch.equal(v, grouped.state_dict()[k]) for k, v in before.items())


@pytest.mark.parametrize("value", [0, -0.1, float("nan"), float("inf"), True])
def test_group_noise_cannot_create_degenerate_or_invalid_gaussian(value):
    with pytest.raises(ValueError):
        DppoSettings(leg_noise_scale=value)


def test_legacy_checkpoint_loads_unit_scales_and_grouped_checkpoint_roundtrips(base, tmp_path):
    for grouped in (False, True):
        actor = PedalingDppo(
            base, DppoSettings(ft_denoising_steps=2, leg_noise_scale=0.025 if grouped else 1.0)
        )
        payload = checkpoint_payload(actor, iteration=0, transitions=0)
        assert not any("action_noise_scale" in key for key in payload["policy"])
        if not grouped:
            for key in list(payload["dppo"]):
                if key.endswith("_noise_scale"):
                    del payload["dppo"][key]
        path = tmp_path / f"grouped{grouped}.pt"
        torch.save(payload, path)
        loaded = load_dppo(path, "cpu")
        assert loaded.dppo_settings == actor.dppo_settings
        obs = torch.randn(1, 2, 207)
        samples = [
            p.sample_chain(obs, generator=torch.Generator().manual_seed(5)).chains
            for p in (actor, loaded)
        ]
        torch.testing.assert_close(*samples, rtol=0, atol=0)


@pytest.mark.parametrize(
    "profiles",
    [
        ["ddim", "isotropic", "uniform_small", "grouped"],
        ["grouped", "grouped_contact_div5", "grouped_contact_div10"],
    ],
)
def test_grouped_comparison_is_zero_update_interleaved_and_resumable(
    tmp_path, monkeypatch, profiles
):
    source = tmp_path / "source"
    source.mkdir()
    torch.save(
        {"policy_family": FAMILY, "settings": {"prediction_horizon": 64}}, source / "best.pt"
    )
    (source / "run.json").write_text("{}")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"policy": {}, "training": {}}))
    args = SimpleNamespace(
        run=source,
        checkpoint="best.pt",
        config=config,
        output=tmp_path / "out",
        execution_horizon=16,
        repeats=2,
        profiles=profiles,
        seed=42,
        device="cuda:0",
        resume=False,
        prepare_only=False,
    )
    calls = []

    def child(cmd, check):
        assert check and "--preflight-only" in cmd
        assert cmd[cmd.index("--evaluation-execution-horizon") + 1] == "16"
        folder = Path(cmd[cmd.index("--output") + 1])
        name = folder.parent.name
        calls.append(name)
        assert ("--preflight-exploration-only" in cmd) == (name != "ddim")
        settings = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text())["policy"]
        if name == "grouped":
            assert settings["leg_noise_scale"] == 0.025 and settings["arm_noise_scale"] == 0.25
        mode = "ddim" if name == "ddim" else "exploration"
        evaluation = folder / f"evaluation/iteration0000_{mode}"
        evaluation.mkdir(parents=True)
        result = {
            "execution_horizon": 16,
            "prediction_horizon": 64,
            "control_dt_s": 0.02,
            "wall_seconds": 1.0,
            "sampling_mode": "deterministic_ddim" if name == "ddim" else mode,
            "dppo_sampling_settings": settings,
            "initial_phases_deg": [0.0],
            "balance_support_scale": 1.0,
            "episodes": [
                {
                    "first_two_turns": None,
                    "whole_horizon_passed": False,
                    "survived_horizon": False,
                    "mean_executed_prefix_steps": 16,
                    "startup_protocol": {
                        "duration_s": 1.0,
                        "net_crank_turns": 0.1,
                        "failed_gates": ["contact_constraints"],
                    },
                }
            ]
            * 3,
        }
        (evaluation / "results.json").write_text(json.dumps(result))
        np.savez(
            evaluation / "first_decision.npz",
            predicted_actions=np.zeros((3, 64, 35)),
            initial_noise=np.zeros((3, 64, 35)),
            observations=np.zeros((3, 207)),
        )
        (folder / "completion.json").write_text(
            json.dumps(
                {
                    "finished": True,
                    "preflight_only": True,
                    "actor_updates": 0,
                    "critic_updates": 0,
                }
            )
        )

    monkeypatch.setattr(cli.subprocess, "run", child)
    cli.run(args)
    assert calls == args.profiles * 2
    result = json.loads((args.output / "comparison.json").read_text())
    assert result["finished"] and result["actor_updates"] == result["critic_updates"] == 0
    assert len(result["groups"]) == len(profiles)
    assert all(g["failed_contact_gate_count"] == 6 for g in result["groups"])
    args.resume = True
    cli.run(args)
    assert len(calls) == 2 * len(profiles)
    torch.save(
        {"policy_family": FAMILY, "settings": {"prediction_horizon": 64}, "changed": True},
        source / "best.pt",
    )
    with pytest.raises(ValueError, match="changed"):
        cli.run(args)


def test_gpu_comparison_has_no_implicit_cpu_physics_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2 and not output.exists()
