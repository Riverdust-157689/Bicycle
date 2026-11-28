"""Physical lateral lean, coordinate invariance and correction diagnostics."""

import math

import numpy as np
import pytest
import torch

from bicycle_sim.control.body_posture import (
    PostureRecoveryMonitor,
    body_posture,
    summarize_body_posture,
    summarize_posture_recovery,
)
from bicycle_sim.control.unassisted_joint_mpc import JointBalanceSettings


def rotation(axis, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float64)
    if axis == "y":
        return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float64)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float64)


def test_lean_detects_twisted_forward_lean_even_with_zero_euler_roll():
    # yaw=-20, pitch=30, roll=0 still gives a real sideways up-axis component.
    body = rotation("z", -20) @ rotation("y", 30)
    lean, _ = body_posture(
        torch.eye(3, dtype=torch.float64)[None],
        body[None, None],
        torch.zeros(1, 1, 3, dtype=torch.float64),
        torch.zeros(1, 3, dtype=torch.float64),
    )
    euler_roll = torch.atan2(body[2, 1], body[2, 2])
    assert euler_roll == 0
    assert math.degrees(float(lean[0, 0])) == pytest.approx(11.170229, abs=1e-5)


def test_posture_is_invariant_to_common_rotation_and_translation():
    frame = rotation("x", 3)
    bodies = torch.stack([rotation("x", 7), rotation("z", -20) @ rotation("y", 30)])
    position = torch.tensor([[0.1, 0.03, 0.4], [0.2, -0.04, 0.7]], dtype=torch.float64)
    origin = torch.tensor([1.0, -3, 0.5], dtype=torch.float64)
    expected = body_posture(frame[None], bodies[None], (position + origin)[None], origin[None])
    common = rotation("z", 80) @ rotation("y", -10)
    translation = torch.tensor([5.0, 4, 1], dtype=torch.float64)
    actual = body_posture(
        (common @ frame)[None],
        (common @ bodies)[None],
        ((common @ (position + origin).T).T + translation)[None],
        (common @ origin + translation)[None],
    )
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e)


def test_posture_report_distinguishes_returning_and_growing_lean():
    rows = [
        {
            "pelvis_torso_lateral_lean_error_rad": np.radians([a, b]),
            "pelvis_torso_lateral_displacement_m": [0, 0.02],
        }
        for a, b in [(10, 6), (8, 8), (4, 10), (0, 12)]
    ]
    report = summarize_body_posture(rows, 1.0)
    assert report["returning_fraction_when_outside_5deg"] == [1.0, 0.0]
    assert report["fraction_within_5deg"] == [0.5, 0.0]
    assert report["hard_gate"] is False
    assert summarize_body_posture([], 0.02) is None


def test_recovery_cost_has_deadband_grace_and_grows_only_for_persistent_excess():
    settings = JointBalanceSettings(body_recovery_weight=1)
    monitor = PostureRecoveryMonitor(1, "cpu")
    # 5 degrees lean / 10 degrees yaw are truly free, even over many seconds.
    errors = torch.tensor([[[settings.body_lean_tolerance_rad, settings.body_yaw_tolerance_rad]]])
    errors = errors.expand(1, 2, 2)
    for _ in range(200):
        assert monitor.update(errors, 0.02, settings).item() == 0
    assert not monitor.active.any()
    errors = errors * 2
    for _ in range(37):  # 0.74s, still inside the requested 0.75s grace.
        assert monitor.update(errors, 0.02, settings).item() == 0
    first = monitor.update(errors, 0.02, settings).item()
    later = monitor.update(errors, 0.02, settings).item()
    assert 0 < first < later
    for _ in range(300):
        rate = monitor.update(errors, 0.02, settings).item()
    assert rate == pytest.approx(settings.body_recovery_max_gain)


def test_change_of_sign_and_brief_recentering_do_not_restart_grace():
    settings = JointBalanceSettings(body_recovery_weight=1)
    monitor = PostureRecoveryMonitor(1, "cpu")
    positive = torch.tensor([[[0.2, 0.3], [0.2, 0.3]]])
    for _ in range(40):
        monitor.update(positive, 0.02, settings)
    assert monitor.update(-positive, 0.02, settings).item() > 0
    before = monitor.age.clone()
    assert monitor.update(positive * 0, 0.02, settings).item() == 0
    assert (monitor.age > before).all()
    assert monitor.update(positive, 0.02, settings).item() > 0
    # Must settle within 3deg/6deg for >=0.15s to finish the excursion.
    for _ in range(7):
        monitor.update(positive * 0, 0.02, settings)
    assert monitor.active.all()
    monitor.update(positive * 0, 0.02, settings)
    assert not monitor.active.any()
    assert monitor.age.max() == 0
    assert (monitor.recovered_duration > 0.75).all()
    assert monitor.update(positive, 0.02, settings).item() == 0


def test_predictions_inherit_history_and_do_not_mutate_execution_or_other_candidates():
    settings = JointBalanceSettings(body_recovery_weight=1)
    execution = PostureRecoveryMonitor(1, "cpu")
    errors = torch.ones(1, 2, 2) * 0.3
    for _ in range(35):
        execution.update(errors, 0.02, settings)
    original = {k: getattr(execution, k).clone() for k in execution.buffers}
    rollout = PostureRecoveryMonitor(3, "cpu")
    rollout.reset_from(execution)
    candidates = errors.expand(3, -1, -1).clone()
    candidates[1] = 0
    first = [rollout.update(candidates, 0.02, settings).clone() for _ in range(5)]
    assert first[-1][0] > 0 and first[-1][1] == 0 and first[-1][2] > 0
    for key, expected in original.items():
        torch.testing.assert_close(getattr(execution, key), expected)
    # Re-evaluating a candidate starts from the same real age, not its old prediction.
    rollout.reset_from(execution)
    second = [rollout.update(candidates, 0.02, settings).clone() for _ in range(5)]
    torch.testing.assert_close(torch.stack(first), torch.stack(second))


def test_recovery_report_includes_completed_and_pending_excursions():
    settings = JointBalanceSettings(body_recovery_weight=1)
    monitor = PostureRecoveryMonitor(1, "cpu")
    rows = []
    errors = torch.ones(1, 2, 2) * 0.3
    for step in range(55):
        current = errors.clone()
        if step >= 40:
            current[:, 0] = 0  # pelvis recovers; torso remains out of alignment
        monitor.update(current, 0.02, settings)
        rows.append({k: v[0].numpy().copy() for k, v in monitor.metrics().items()})
    report = summarize_posture_recovery(rows)
    assert report["completed_recovery_count"] == [[1, 1], [0, 0]]
    assert report["final_unrecovered"] == [[False, False], [True, True]]
    assert report["max_continuous_outside_s"][0][0] == pytest.approx(0.8)
    assert report["final_unrecovered_duration_s"][1][0] == pytest.approx(1.1)
