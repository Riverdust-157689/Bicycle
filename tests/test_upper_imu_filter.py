"""Verify causality, angular wrap and physical lag of received-sample smoothing."""

import math

import torch

from bicycle_sim.rl.upper_imu_filter import UpperImuFilter, filter_spec


def test_raw_profiles_preserve_all_features_exactly():
    f = UpperImuFilter(["ideal", "noise", "noise_delay20"], 2)
    for _ in range(4):
        raw = torch.randn(6, 14)
        torch.testing.assert_close(f.apply(raw), raw, atol=0, rtol=0)


def test_initialization_uses_first_received_sample():
    f = UpperImuFilter(["upper_noise_ema20"], 1)
    raw = torch.zeros(1, 14)
    raw[0, :2] = torch.tensor([0.73, -0.42])
    torch.testing.assert_close(f.apply(raw), raw)
    torch.testing.assert_close(f.apply(raw), raw)


def test_step_response_matches_closed_form_and_keeps_unused_channels():
    f = UpperImuFilter(["noise_ema20", "noise_ema40"], 1)
    raw = torch.zeros(2, 14)
    f.apply(raw)
    raw[:, :2] = torch.tensor([0.5, 1.0])
    raw[:, 2:] = 7
    for count in range(1, 8):
        result = f.apply(raw)
        expected = torch.tensor([1 - math.exp(-count * 0.02 / tau) for tau in (0.02, 0.04)])
        torch.testing.assert_close(result[:, 0], 0.5 * expected)
        torch.testing.assert_close(result[:, 1], expected)
        torch.testing.assert_close(result[:, 2:], raw[:, 2:], atol=0, rtol=0)


def test_roll_filter_takes_short_path_across_pi():
    f = UpperImuFilter(["noise_ema40"], 1)
    raw = torch.zeros(1, 14)
    raw[0, 0] = (math.pi - 0.01) / 0.1
    f.apply(raw)
    raw[0, 0] = (-math.pi + 0.01) / 0.1
    roll = float(f.apply(raw)[0, 0] * 0.1)
    assert abs(roll) > 3.1


def test_low_frequency_delay_matches_sinusoidal_response():
    for profile in ["noise_ema20", "noise_ema40"]:
        spec = filter_spec(profile)
        f = UpperImuFilter([profile], 1)
        t = torch.arange(2000) * 0.02
        x = torch.sin(2 * math.pi * 0.5 * t)
        y = []
        for value in x:
            raw = torch.zeros(1, 14)
            raw[0, 1] = value
            y.append(f.apply(raw)[0, 1])
        y = torch.stack(y)[500:]
        angle = 2 * math.pi * 0.5 * t[500:]
        lag = math.atan2(float(-(y * angle.cos()).sum()), float((y * angle.sin()).sum())) / (
            2 * math.pi * 0.5
        )
        assert abs(lag - spec["low_frequency_group_delay_s"]) < 0.0005
