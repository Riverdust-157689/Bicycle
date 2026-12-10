"""Steering excitation timing and feedback coordinates have explicit units/signs."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_road_arm_steering import reference_command


def test_pulse_is_zero_outside_window_and_matches_signed_peak():
    state = [torch.zeros(1) for _ in range(5)]
    for amplitude in [0.02, -0.05]:
        case = {"kind": "pulse", "start_s": 5.0, "duration_s": 2.0, "amplitude_rad": amplitude}
        for time in [0.0, 4.99, 5.0, 7.0, 8.0]:
            assert abs(float(reference_command(case, time, *state))) < 1e-8
        torch.testing.assert_close(reference_command(case, 6.0, *state), torch.tensor([amplitude]))


def test_heading_feedback_uses_wrapped_error_and_declared_damping():
    case = {"kind": "feedback", "heading_gain": 0.4, "steer_gain": 0.5, "steer_rate_gain": 0.1}
    a = reference_command(
        case,
        0.0,
        torch.zeros(2),
        torch.zeros(2),
        torch.tensor([0.1, 2 * torch.pi + 0.1]),
        torch.full((2,), 0.02),
        torch.full((2,), 0.03),
    )
    torch.testing.assert_close(a, torch.full((2,), -0.053), atol=2e-7, rtol=0)


def test_nominal_and_table_zero_do_not_inject_reference_under_tilt():
    state = [torch.tensor([0.2, -0.2]) for _ in range(5)]
    for kind in ["nominal", "table_zero"]:
        assert not reference_command({"kind": kind}, 10.0, *state).any()
