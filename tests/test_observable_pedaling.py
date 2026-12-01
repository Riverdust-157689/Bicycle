"""CPU checks for observable SAC initialization and physical reward/load invariants."""

import numpy as np
import torch
from gymnasium.spaces import Box

from bicycle_sim.rl.leg_student import LegStudent, save_student
from bicycle_sim.rl.observable_pedaling import (
    DEFAULTS,
    StudentPolicy,
    dissipative_load,
    extra_reward,
)


def test_brake_can_only_oppose_motion():
    omega = torch.tensor([-5.0, -0.1, 0.0, 0.1, 5.0])
    torque = dissipative_load(omega, torch.ones(5, dtype=torch.bool), 1.0, 0.5)
    assert (torque * omega <= 0).all() and torque.abs().max() <= 1
    assert not dissipative_load(omega, torch.zeros(5, dtype=torch.bool), 1.0, 0.5).any()


def test_static_contact_does_not_win_moving_contact_reward():
    n = 2
    bonus, _ = extra_reward(
        torch.ones(n) * 4,
        torch.ones(n) * 4,
        torch.ones(n, 2),
        torch.tensor([0.0, 3.7]),
        torch.zeros(n),
        0.02,
    )
    assert bonus[1] > bonus[0]


def test_upper_supply_and_negative_pedaling_are_penalized():
    good, _ = extra_reward(
        torch.ones(1) * 4,
        torch.ones(1) * 4,
        torch.ones(1, 2),
        torch.ones(1) * 3,
        torch.zeros(1),
        0.02,
    )
    bad, _ = extra_reward(
        -torch.ones(1) * 4,
        torch.ones(1) * 4,
        torch.ones(1, 2),
        torch.ones(1) * 3,
        torch.ones(1) * 50,
        0.02,
    )
    assert good.item() > bad.item()


def test_actor_starts_exactly_at_student_and_only_head_has_gradients(tmp_path):
    torch.manual_seed(12)
    student = LegStudent(torch.zeros(190), torch.ones(190))
    file = tmp_path / "model.pt"
    save_student(file, student, {"feature_order": [str(i) for i in range(190)]})
    obs = Box(-np.inf, np.inf, shape=(190,), dtype=np.float32)
    act = Box(-1, 1, shape=(13,), dtype=np.float32)
    policy = StudentPolicy(obs, act, "cpu", file, DEFAULTS)
    x = torch.randn(5, 190)
    torch.testing.assert_close(policy.net.actions(x), student.actions(x), atol=0, rtol=0)
    policy.net.actions(x).sum().backward()
    assert policy.net.net[0].weight.grad is None
    assert policy.net.net[-1].weight.grad is not None
    assert policy.log_std.requires_grad
