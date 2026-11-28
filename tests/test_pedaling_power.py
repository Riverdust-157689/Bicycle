"""Work on the crank coordinate alone is not articulated pedal contact work."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bicycle_sim.control.pedaling_power import PedalingPowerMonitor, contact_work_components


def example(pedal_speed):
    # At a near-dead-center position the contact point can lie behind the
    # crank axis while the pedal bearing is ahead. A level pedal has qdot_p=-qdot_c.
    forces = torch.tensor([[[0.0, 0.0, -100.0], [0.0, 0.0, -100.0]]])
    return contact_work_components(
        forces,
        torch.tensor([[-2.0, -2.0]]),
        torch.zeros(1, 3),
        torch.tensor([[[0.02, 0.1, 0.0], [0.02, -0.1, 0.0]]]),
        torch.tensor([[0.0, 1.0, 0.0]]),
        torch.ones(1),
        torch.full((1, 2), pedal_speed),
        0.02,
    )


def test_crank_proxy_can_be_negative_while_physical_pedal_contact_power_is_positive():
    result = example(-1.0)
    # Historical crank work is -2*.02=-.04 J. Missing spin work is +.08 J.
    torch.testing.assert_close(result["audit_pedal_spin_work_J"], torch.full((1, 2), 0.08))
    torch.testing.assert_close(result["audit_fixed_frame_contact_work_J"], torch.full((1, 2), 0.04))
    torch.testing.assert_close(result["audit_orbital_crank_work_J"], torch.full((1, 2), 0.04))


def test_locked_relative_pedal_has_no_missing_coordinate_work():
    result = example(0.0)
    assert torch.equal(result["audit_pedal_spin_work_J"], torch.zeros(1, 2))
    torch.testing.assert_close(
        result["audit_fixed_frame_contact_work_J"], torch.full((1, 2), -0.04)
    )


def test_decomposition_matches_contact_point_velocity_with_independent_pedal_spin():
    rng = np.random.default_rng(42)
    forces = torch.from_numpy(rng.normal(size=(7, 2, 3)).astype(np.float32))
    bearing = torch.from_numpy(rng.normal(size=(7, 2, 3)).astype(np.float32))
    point = bearing + torch.from_numpy(rng.normal(size=(7, 2, 3)).astype(np.float32))
    axis = torch.tensor([[0.0, 1.0, 0.0]]).expand(7, -1)
    wc = torch.linspace(-2, 3, 7)
    wp = torch.from_numpy(rng.normal(size=(7, 2)).astype(np.float32))
    torque = (torch.cross(point, forces, dim=-1) * axis[:, None]).sum(-1)
    result = contact_work_components(
        forces, torque, torch.zeros(7, 3), bearing, axis, wc, wp, 0.002
    )
    velocity = torch.cross(axis[:, None].expand_as(point), point, dim=-1) * wc[:, None, None]
    velocity += torch.cross(axis[:, None].expand_as(point), point - bearing, dim=-1) * wp[..., None]
    expected = (forces * velocity).sum(-1) * 0.002
    torch.testing.assert_close(
        result["audit_fixed_frame_contact_work_J"], expected, atol=2e-8, rtol=2e-5
    )


def test_optional_monitor_preserves_old_metrics_and_records_substep_identity_on_native_cpu():
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = json.loads(
        Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text()
    ) | {"num_envs": 1}
    env = NativePedalingIlEnv(cfg, build_rider_model(cfg))
    monitor = PedalingPowerMonitor(env, PedalingMpcSettings())
    monitor.begin_step()
    env.step(torch.zeros(1, 35), substep_callback=monitor.sample_gpu)
    metrics = monitor.metrics()
    assert monitor.elapsed == pytest.approx(env.dt)
    torch.testing.assert_close(
        metrics["audit_fixed_frame_contact_work_J"],
        metrics["correct_foot_work_J"] + metrics["audit_pedal_spin_work_J"],
        atol=2e-5,
        rtol=1e-5,
    )
    assert float(metrics["audit_crank_damping_work_J"][0]) <= 0
    assert metrics["audit_fixed_frame_contact_work_J"].shape == (1, 2)
    assert torch.isfinite(metrics["audit_fixed_frame_contact_work_J"]).all()
    monitor.begin_step()
    assert torch.equal(monitor.metrics()["audit_pedal_spin_work_J"], torch.zeros(1, 2))
