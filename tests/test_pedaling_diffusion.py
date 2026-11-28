"""Temporal alignment, diffusion math and complete offline-to-controller contracts."""

import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim.rl.pedaling_diffusion import (
    FAMILY,
    DiffusionController,
    DiffusionSettings,
    PedalingDiffusion,
    build_windows,
    load_diffusion,
    sequence_group_loss,
)


def small_settings(**overrides):
    return DiffusionSettings(
        **(
            {
                "prediction_horizon": 8,
                "execution_horizon": 2,
                "diffusion_steps": 8,
                "inference_steps": 4,
                "channels": 8,
                "embedding_dim": 16,
            }
            | overrides
        )
    )


def test_window_alignment_keeps_cold_start_and_never_crosses_episode_or_source_gap():
    s = small_settings(prediction_horizon=4)
    data = {
        "episode_id": np.r_[np.zeros(6, dtype=int), np.ones(10, dtype=int)],
        "source_step": np.r_[np.arange(6), np.arange(4), np.arange(7, 13)],
    }
    w = build_windows(data, s)
    np.testing.assert_array_equal(w["anchor_indices"], [0, 1, 2, 6, 10, 11, 12])
    np.testing.assert_array_equal(w["observation_indices"][0], [0, 0])
    np.testing.assert_array_equal(w["observation_indices"][1], [0, 1])
    np.testing.assert_array_equal(w["action_indices"][0], [0, 1, 2, 3])
    for obs, action in zip(w["observation_indices"], w["action_indices"], strict=True):
        assert len(np.unique(data["episode_id"][action])) == 1
        assert np.all(np.diff(data["source_step"][action]) == 1)
        assert obs[-1] == action[0]
        assert data["episode_id"][obs[0]] == data["episode_id"][action[0]]
        assert data["source_step"][obs[-1]] - data["source_step"][obs[0]] in (0, 1)
    assert w["observation_indices"][4].tolist() == [10, 10]


def test_short_segments_cannot_create_padded_future_teacher_actions():
    data = {"episode_id": np.zeros(7, dtype=int), "source_step": np.arange(7)}
    with pytest.raises(ValueError, match="No complete"):
        build_windows(data, small_settings())


@pytest.mark.parametrize(
    "change",
    [
        {"prediction_horizon": 6},
        {"execution_horizon": 9},
        {"inference_steps": 9},
        {"observation_horizon": 0},
        {"channels": 7},
        {"action_dim": 34},
    ],
)
def test_invalid_diffusion_contracts_fail_early(change):
    with pytest.raises(ValueError):
        small_settings(**change)


def test_ddim_reverse_step_recovers_known_clean_action_with_oracle_noise():
    policy = PedalingDiffusion(small_settings())
    clean = torch.linspace(-0.7, 0.7, 2 * 8 * 35).reshape(2, 8, 35)
    noise = torch.randn_like(clean)
    for time, previous in [(7, 5), (3, 0), (0, -1)]:
        a = policy.alpha_bar[time]
        noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
        restored = policy.reverse_step(noisy, noise, time, previous)
        ap = policy.alpha_bar[previous] if previous >= 0 else torch.tensor(1.0)
        expected = ap.sqrt() * clean + (1 - ap).sqrt() * noise
        torch.testing.assert_close(restored, expected, atol=3e-5, rtol=2e-5)
    assert bool((torch.diff(policy.alpha_bar) < 0).all())
    assert bool((policy.alpha_bar > 0).all())


def test_sampler_repeats_for_fixed_latent_and_keeps_absolute_physical_action_bounds():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    policy = PedalingDiffusion(small_settings())
    policy.action_mean.fill_(0.8)
    policy.action_scale.fill_(0.05)
    observation = torch.randn(2, 2, 207)
    latent = torch.randn(2, 8, 35)
    a = policy.sample(observation, initial_noise=latent)
    b = policy.sample(observation, initial_noise=latent)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert a.shape == (2, 8, 35) and torch.isfinite(a).all()
    assert a.abs().max() <= 1


def test_execution_prefix_updates_observation_history_on_every_step_and_resets(monkeypatch):
    policy = PedalingDiffusion(small_settings(execution_horizon=4))
    recorded = []

    def sample(observations, **kwargs):
        recorded.append(observations.clone())
        return torch.arange(8)[None, :, None].expand(1, 8, 35) / 10

    monkeypatch.setattr(policy, "sample", sample)
    controller = DiffusionController(policy)
    returned = [float(controller.action(torch.full((1, 207), float(i)))[0, 0]) for i in range(5)]
    np.testing.assert_allclose(returned, [0, 0.1, 0.2, 0.3, 0])
    assert controller.sampled_chunks == 2
    torch.testing.assert_close(recorded[0][0, :, 0], torch.tensor([0.0, 0.0]))
    torch.testing.assert_close(recorded[1][0, :, 0], torch.tensor([3.0, 4.0]))
    controller.reset()
    assert not controller.pending and not controller.history and controller.sampled_chunks == 0
    controller.action(torch.full((1, 207), 9.0))
    torch.testing.assert_close(recorded[-1][0, :, 0], torch.tensor([9.0, 9.0]))


@pytest.mark.parametrize("action_normalization", ["dataset", "physical"])
def test_training_export_and_best_match_fixed_held_out_execution_prefix_error(
    tmp_path, monkeypatch, action_normalization
):
    from bicycle_sim.cli.train_pedaling_diffusion import train, validation_indices

    source = tmp_path / "data"
    source.mkdir()
    (source / "scene.xml").write_text("<mujoco/>")
    (source / "manifest.json").write_text(json.dumps({"leg_limits_rad": [[-1, 1]] * 12}))
    rng = np.random.default_rng(42)

    def data(ids, shift):
        return {
            "observations": rng.normal(shift, 1, (12 * len(ids), 207)).astype(np.float32),
            "actions": rng.uniform(-0.3, 0.3, (12 * len(ids), 35)).astype(np.float32),
            "episode_id": np.repeat(ids, 12),
            "source_step": np.tile(np.arange(12), len(ids)),
            "sampling_weight": np.full(12 * len(ids), 1 / (12 * len(ids))),
        }

    training, validation = data([0, 2], 0), data([1], 5)
    audit = {
        "episodes": [
            {"episode_id": e, "kind": "six_phase_startup", "label": str(e)} for e in (0, 2)
        ]
    }
    args = SimpleNamespace(
        dataset=source,
        output=tmp_path / "il",
        device="cpu",
        seed=42,
        threads=1,
        learning_rate=1e-4,
        warmup_updates=1,
        updates=6,
        batch_size=4,
        validation_samples=3,
        ema_decay=0.999,
        save_every=2,
        eval_every=2,
        log_every=3,
        action_normalization=action_normalization,
    )
    s = small_settings()
    train(args, training, validation, {}, audit, {}, s)
    history = json.loads((args.output / "training_history.json").read_text())
    evaluated = [r for r in history if r["validation_evaluated"]]
    assert [r["update"] for r in evaluated] == [2, 4, 6]
    best = min(evaluated, key=lambda r: r["validation_execution_group_loss"])
    result = json.loads((args.output / "results.json").read_text())
    assert result["best_validation_update"] == best["update"]
    assert result["training_windows"] == 10 and result["validation_windows"] == 5
    assert set(result["checkpoints"]) == {
        "checkpoint_2.pt",
        "checkpoint_4.pt",
        "checkpoint_6.pt",
        "best.pt",
        "final.pt",
    }
    checkpoint = torch.load(args.output / "best.pt", weights_only=True)
    assert "optimizer" not in checkpoint and checkpoint["policy_family"] == FAMILY
    policy = load_diffusion(args.output / "best.pt", "cpu")
    assert checkpoint["update"] == best["update"]
    torch.testing.assert_close(
        policy.observation_mean, torch.from_numpy(training["observations"]).mean(0)
    )
    actions = torch.from_numpy(training["actions"])
    if action_normalization == "physical":
        torch.testing.assert_close(policy.action_mean, torch.zeros(35))
        torch.testing.assert_close(policy.action_scale, torch.ones(35))
    else:
        torch.testing.assert_close(policy.action_mean, (actions.amax(0) + actions.amin(0)) / 2)
        torch.testing.assert_close(
            policy.action_scale, ((actions.amax(0) - actions.amin(0)) / 2).clamp_min(0.05)
        )
    assert float(((actions - policy.action_mean) / policy.action_scale).abs().max()) <= 1 + 1e-6
    w = build_windows(validation, s)
    selected = validation_indices(w, 3)
    generator = torch.Generator().manual_seed(args.seed + 10001)
    torch.randint(s.diffusion_steps, (len(w["anchor_indices"]),), generator=generator)
    torch.randn((len(w["anchor_indices"]), s.prediction_horizon, 35), generator=generator)
    initial_noise = torch.randn((len(selected), s.prediction_horizon, 35), generator=generator)
    prediction = policy.sample(
        torch.from_numpy(validation["observations"])[w["observation_indices"][selected]],
        initial_noise=initial_noise,
    )
    target = torch.from_numpy(validation["actions"])[w["action_indices"][selected, :2]]
    measured = float(sequence_group_loss(prediction[:, :2], target))
    assert measured == pytest.approx(best["validation_execution_group_loss"], rel=1e-6, abs=1e-8)
    final = load_diffusion(args.output / "final.pt", "cpu")
    periodic = load_diffusion(args.output / "checkpoint_6.pt", "cpu")
    assert all(
        torch.equal(final.state_dict()[k], periodic.state_dict()[k]) for k in final.state_dict()
    )
    if action_normalization == "physical":
        parent = load_diffusion(args.output / "best.pt", "cpu")
        args.initialize_from = args.output / "best.pt"
        args.output = tmp_path / "warm"
        args.updates = 2
        args.deduplicate_windows = True
        args.window_sampling = "correction-floor"
        # New OOD observations and valid corrections beyond the original demonstrated action range.
        training["observations"][12:] += 5
        training["actions"][12:] = 0.9
        original_adam = torch.optim.AdamW
        inherited = []

        def check_optimizer(parameters, **kwargs):
            parameters = list(parameters)
            for loaded, saved in zip(parameters, parent.parameters(), strict=True):
                assert torch.equal(loaded, saved)
            inherited.append(True)
            return original_adam(parameters, **kwargs)

        def no_refit(*unused):
            raise AssertionError("Continuation must not refit normalization")

        monkeypatch.setattr(torch.optim, "AdamW", check_optimizer)
        monkeypatch.setattr(PedalingDiffusion, "fit_normalization", no_refit)
        train(args, training, validation, {}, audit, {}, s)
        assert inherited == [True]
        warmed = load_diffusion(args.output / "final.pt", "cpu")
        for name in ("observation_mean", "observation_scale", "action_mean", "action_scale"):
            assert torch.equal(getattr(warmed, name), getattr(parent, name))
        assert any(
            not torch.equal(a, b)
            for a, b in zip(warmed.parameters(), parent.parameters(), strict=True)
        )
        init = json.loads((args.output / "run.json").read_text())["initialization"]
        assert init["zero_update_output_max_error"] == 0
        assert init["kind"] == "best_actor_warm_start"


def test_explicit_cuda_training_never_starts_cpu_or_creates_output(tmp_path, monkeypatch):
    from bicycle_sim.cli import train_pedaling_diffusion as cli

    monkeypatch.setattr(cli.torch.cuda, "is_available", lambda: False)
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["train", "--output", str(output), "--device", "cuda:0"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2 and not output.exists()


def test_weights_only_loader_rejects_other_policy_family(tmp_path):
    file = tmp_path / "wrong.pt"
    torch.save({"policy": {}, "settings": asdict(small_settings())}, file)
    with pytest.raises(ValueError, match="Not a pedaling diffusion"):
        load_diffusion(file, "cpu")
