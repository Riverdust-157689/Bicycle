"""Likelihood audit reuses samples, detects mismatches, and never updates a policy."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from bicycle_sim.cli import audit_dppo_probability as cli
from bicycle_sim.rl.dppo_precision import precision_mode, precision_settings
from bicycle_sim.rl.dppo_probability_audit import (
    capture,
    compare,
    density,
    layouts,
    recompute,
    state_digest,
    storage_replay,
)
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, PedalingDiffusion
from bicycle_sim.rl.pedaling_dppo import DppoSettings, PedalingDppo, checkpoint_payload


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
    return (
        PedalingDppo(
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
        .requires_grad_(False)
        .eval()
    )


def test_recomputation_uses_saved_samples_and_no_random_draws(policy):
    observations = torch.randn(3, 2, 207)
    before = state_digest(policy)
    data = capture(policy, observations, seed=17)
    assert len(data["indices"]) == 6
    true_logp = density(data["reference_mean"], data["reference_std"], data["following"])
    torch.testing.assert_close(data["old_log_probs"], true_logp, atol=0.001, rtol=0.001)
    with patch("torch.randn", side_effect=AssertionError("Probability recompute resampled noise")):
        for batches in layouts(data["indices"], 3, 7, seed=42).values():
            for enabled in (False, True):
                result = recompute(policy, data, batches, grad_enabled=enabled)
                assert result["finite"] and result["recompute_rng_unchanged"]
                assert result["clip_fraction"]["0.001"] == 0
                assert all(
                    not p.requires_grad and p.grad is None for p in policy.actor_ft.parameters()
                )
    assert state_digest(policy) == before


def test_comparison_detects_probability_mismatch_and_localizes_group(policy):
    data = capture(policy, torch.zeros(3, 2, 207), seed=17)
    bad = data["old_log_probs"].clone()
    bad[..., 20:32] += 0.1
    result = compare(data["old_log_probs"], bad, data["durations"])
    assert result["clip_fraction"]["0.001"] == 1
    assert result["groups"]["leg"]["clip_fraction_0_001"] == 1
    assert result["groups"]["arm"]["clip_fraction_0_001"] == 0


def test_grad_enabled_probe_really_matches_training_forward_without_backward(policy):
    data = capture(policy, torch.zeros(3, 2, 207), seed=17)
    original = policy.transition
    observed = []

    def traced(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append((torch.is_grad_enabled(), result[0].requires_grad))
        return result

    batches = layouts(data["indices"], 3, 7, seed=42)["large_batch_mixed_time"]
    with patch.object(policy, "transition", side_effect=traced):
        recompute(policy, data, batches, grad_enabled=True)
    assert observed and all(enabled and tracked for enabled, tracked in observed)
    assert all(not p.requires_grad and p.grad is None for p in policy.actor_ft.parameters())


def test_real_collector_storage_replay_masks_padding_without_updates(policy):
    before = state_digest(policy)
    result = storage_replay(policy, torch.zeros(3, 2, 207), seed=42, minibatch_size=7)
    assert result["physical_simulation"] is False and result["synthetic_episode_boundaries"]
    assert result["padded_positions"] > 0
    assert result["control_steps_replayed"] == 12
    assert result["clip_fraction"]["0.001"] == 0
    assert state_digest(policy) == before


def test_precision_flags_restore_even_on_failure():
    before = precision_settings()
    with pytest.raises(RuntimeError, match="intentional"), precision_mode("ieee") as current:
        assert current["matmul"] == current["convolution"] == "ieee"
        raise RuntimeError("intentional")
    assert precision_settings() == before


def test_cpu_cli_writes_auditable_artifacts_without_modifying_source(policy, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    checkpoint = source / "initial.pt"
    torch.save(checkpoint_payload(policy, iteration=0, transitions=0), checkpoint)
    decision = source / "evaluation/iteration0000_ddim/first_decision.npz"
    decision.parent.mkdir(parents=True)
    np.savez(decision, history=np.zeros((3, 2, 207), np.float32))
    np.savez(source / "preflight_inputs.npz", observations=np.zeros((8, 207), np.float32))
    content = checkpoint.read_bytes()
    output = tmp_path / "audit"
    cli.run(
        SimpleNamespace(
            run=source,
            checkpoint="initial.pt",
            history=None,
            output=output,
            device="cpu",
            threads=1,
            cpu_diagnostic=True,
            capture_batches=[1, 3],
            minibatch_size=7,
            precisions=["default", "ieee"],
            seed=42,
            skip_storage_replay=False,
        )
    )
    result = json.loads((output / "results.json").read_text())
    assert result["finished"] and result["cpu_diagnostic_only"]
    assert result["weights_unchanged"] and result["source_file_unchanged"]
    assert not result["live_training_modified"] and not result["physical_simulation"]
    assert result["actor_updates"] == result["critic_updates"] == 0
    assert len(result["cases"]) == 4
    assert len(list(output.glob("capture_*.npz"))) == 4
    assert checkpoint.read_bytes() == content
    assert (output / "results.md").exists()


def test_gpu_audit_never_silently_falls_back_to_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["audit", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2 and not output.exists()
