"""Causal first-order smoothing of measured upper-BC roll and roll-rate inputs only."""

import math

import torch

FILTER_TAU = {
    "upper_noise_ema20": 0.02,
    "upper_noise_ema40": 0.04,
    "noise_ema20": 0.02,
    "noise_ema40": 0.04,
    "noise_delay20_ema20": 0.02,
    "noise_delay20_ema40": 0.04,
}


def filter_spec(profile, dt=0.02):
    tau = FILTER_TAU.get(profile, 0.0)
    alpha = -math.expm1(-dt / tau) if tau else 1.0
    return {
        "time_constant_s": tau,
        "alpha": alpha,
        "low_frequency_group_delay_s": dt * (1 - alpha) / alpha,
        "initialization": "first received observation, no truth initialization",
    }


class UpperImuFilter:
    """No access to simulation state; initialize and update from received samples.

    Roll innovations follow the shortest arc; angular rate is smoothed linearly.
    Input/output retain the frozen upper policy's 14D feature order and scaling.
    """

    def __init__(self, profiles, pairs, *, dt=0.02, device="cpu"):
        specs = [filter_spec(p, dt) for p in profiles for _ in range(pairs)]
        self.alpha = torch.tensor([s["alpha"] for s in specs], device=device)[:, None]
        self.enabled = torch.tensor([s["time_constant_s"] > 0 for s in specs], device=device)
        self.state = None
        self.calls = 0

    def apply(self, raw_input):
        if raw_input.shape != (len(self.alpha), 14) or not torch.isfinite(raw_input).all():
            raise ValueError("Expected finite received upper observations")
        measured = raw_input[:, :2].clone()
        measured[:, 0] *= 0.1
        if self.state is None:
            self.state = measured.clone()
        else:
            difference = measured - self.state
            difference[:, 0] = torch.atan2(difference[:, 0].sin(), difference[:, 0].cos())
            self.state += self.alpha * difference
            self.state[:, 0] = torch.atan2(self.state[:, 0].sin(), self.state[:, 0].cos())
        result = raw_input.clone()
        filtered = self.state.clone()
        filtered[:, 0] /= 0.1
        result[:, :2] = torch.where(self.enabled[:, None], filtered, raw_input[:, :2])
        self.calls += 1
        return result
