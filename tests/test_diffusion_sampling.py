"""Acceleration emphasis changes anchors, not labels, normalization or noise RNG."""

import numpy as np
import pytest
import torch

from bicycle_sim.rl.diffusion_sampling import WindowSampler, deduplicate_windows
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, build_windows


def windows():
    return build_windows(
        {"episode_id": np.zeros(1000), "source_step": np.arange(1000)}, DiffusionSettings()
    )


def test_balanced_batch_has_half_anchors_before_6s_and_keeps_full_future():
    w = windows()
    original = w["action_indices"].copy()
    sampler = WindowSampler(w, dt=0.02, device="cpu", seed=42, mode="acceleration-balanced")
    assert sampler.audit["early_windows"] == 300
    assert sampler.audit["later_windows"] == 637
    for _ in range(100):
        ids = sampler.sample(128).numpy()
        assert (w["source_step"][ids] < 300).sum() == 64
        assert np.all((ids >= 0) & (ids < 937))
    np.testing.assert_array_equal(w["action_indices"], original)
    assert w["action_indices"][299, -1] == 362  # No artificial truncation at 6s.


def test_uniform_is_natural_distribution_and_sampling_rng_is_isolated():
    w = windows()
    a = WindowSampler(w, dt=0.02, device="cpu", seed=42)
    b = WindowSampler(w, dt=0.02, device="cpu", seed=42, mode="acceleration-balanced")
    torch.manual_seed(123)
    state = torch.random.get_rng_state().clone()
    ids = a.sample(100000).numpy()
    b.sample(128)
    torch.testing.assert_close(state, torch.random.get_rng_state())
    assert abs(float((ids < 300).mean()) - 300 / 937) < 0.01
    b2 = WindowSampler(w, dt=0.02, device="cpu", seed=42, mode="acceleration-balanced")
    b3 = WindowSampler(w, dt=0.02, device="cpu", seed=42, mode="acceleration-balanced")
    torch.testing.assert_close(b2.sample(128), b3.sample(128))


@pytest.mark.parametrize(
    "change",
    [
        {"dt": 0},
        {"acceleration_seconds": float("nan")},
        {"fraction": 1},
        {"mode": "unknown"},
        {"acceleration_seconds": 30},
    ],
)
def test_invalid_or_empty_stratum_is_rejected(change):
    kwargs = {"dt": 0.02, "device": "cpu", "seed": 42, "mode": "acceleration-balanced"}
    with pytest.raises(ValueError):
        WindowSampler(windows(), **(kwargs | change))


def test_ab_jobs_only_change_training_sampler_and_output_locations(tmp_path):
    from types import SimpleNamespace

    from bicycle_sim.cli.compare_road_dp_il import jobs

    args = SimpleNamespace(
        output=tmp_path, dataset=tmp_path / "dataset", device="cuda:0", seed=42, updates=100000
    )
    a, ae = jobs(args, "A_uniform")
    b, be = jobs(args, "B_acceleration50")
    for flag in (
        "--seed",
        "--updates",
        "--prediction-horizon",
        "--execution-horizon",
        "--save-every",
        "--eval-every",
        "--acceleration-seconds",
        "--acceleration-fraction",
    ):
        assert a[a.index(flag) + 1] == b[b.index(flag) + 1]
    for command in ae + be:
        assert "--preflight-only" in command
        assert command[command.index("--load-scale") + 1] == "1"
        assert command[command.index("--balance-support-scale") + 1] == "1"
        assert command[command.index("--phases") + 1] == "0"


@pytest.mark.parametrize("corrections", [0, 8, 20, 35, 100])
def test_correction_floor_only_overrides_uniform_sampling_below_minimum(corrections):
    w = {
        "anchor_indices": np.arange(100),
        "episode_id": np.r_[np.zeros(100 - corrections), np.ones(corrections)],
        "source_step": np.arange(100),
    }
    floor = WindowSampler(w, dt=0.02, device="cpu", seed=42, mode="correction-floor", fraction=0.2)
    uniform = WindowSampler(w, dt=0.02, device="cpu", seed=42)
    if 0 < corrections < 20:
        for _ in range(50):
            ids = floor.sample(128).numpy()
            assert np.count_nonzero(w["episode_id"][ids]) == 26
        assert floor.audit["resampling_applied"]
    else:
        # Same uniform distribution and identical sampled indices, including all/none correction.
        torch.testing.assert_close(floor.sample(100000), uniform.sample(100000))
        assert not floor.audit["resampling_applied"]
    assert floor.audit["natural_correction_fraction"] == corrections / 100
    assert floor.audit["correction_sampling_fraction"] == (
        max(0.2, corrections / 100) if corrections else 0
    )


def test_exact_window_dedup_keeps_different_history_and_different_future_labels():
    settings = DiffusionSettings(prediction_horizon=4)
    observations = np.arange(8 * 207, dtype=np.float32).reshape(8, 207)
    actions = np.arange(8 * 35, dtype=np.float32).reshape(8, 35)
    arrays = {
        "observations": np.tile(observations, (4, 1)),
        "actions": np.tile(actions, (4, 1)),
        "episode_id": np.repeat(np.arange(4), 8),
        "source_step": np.tile(np.arange(8), 4),
    }
    # Third copy has a distinct observation history; fourth has distinct future action labels.
    arrays["observations"][16:24] += 1
    arrays["actions"][24:32] += 1
    windows = build_windows(arrays, settings)
    unique, audit = deduplicate_windows(windows, arrays)
    assert audit["input_windows"] == 20
    assert audit["removed_windows"] == 5
    assert np.bincount(unique["episode_id"], minlength=4).tolist() == [5, 0, 5, 5]
    for key in windows:
        np.testing.assert_array_equal(unique[key], windows[key][np.r_[0:5, 10:20]])
