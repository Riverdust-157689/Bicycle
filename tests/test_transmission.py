"""Mechanical regression tests for the unilateral solver-based freewheel."""

import copy
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.control.transmission_audit import audit_model, audit_native, audit_warp
from bicycle_sim.models.transmission import (
    apply_transmission,
    freewheel_rear_torque,
    validate_transmission,
)
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

CFG = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
SETTINGS = CFG["transmission"]


def indices(m):
    return [int(m.joint(n).dofadr[0]) for n in ("crank_spin", "rear_wheel_spin")]


def test_isolated_drive_coast_backpedal_reengagement_and_step_size():
    report = audit_native(SETTINGS)
    assert report["passed"], report
    assert report["drive_step_size_relative_error"] < 0.001


@pytest.mark.parametrize("crank,rear", [(1, 0), (10, 0), (3, 5), (-2, -10)])
def test_reaction_is_unilateral_geared_and_unpowered(crank, rear):
    m = audit_model(SETTINGS)
    d = mujoco.MjData(m)
    c, r = indices(m)
    d.qvel[c], d.qvel[r] = crank, rear
    d.ctrl[:] = 100
    mujoco.mj_forward(m, d)
    assert d.qfrc_constraint[r] > 0
    assert freewheel_rear_torque(m, d) == pytest.approx(d.qfrc_constraint[r])
    assert d.qfrc_constraint[c] == pytest.approx(-2 * d.qfrc_constraint[r])
    assert np.dot(d.qfrc_constraint, d.qvel) <= 0
    np.testing.assert_array_equal(d.qfrc_actuator, 0)
    # An engagement impulse must not add kinetic energy.
    mujoco.mj_energyVel(m, d)
    initial = d.energy[1]
    mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    mujoco.mj_energyVel(m, d)
    assert d.energy[1] <= initial + 1e-8


def test_rear_load_is_reflected_to_crank_instead_of_overwriting_speed():
    m = audit_model(SETTINGS)
    c, r = indices(m)
    results = []
    for load in (0, 2):
        d = mujoco.MjData(m)
        d.qvel[c], d.qvel[r] = 3.7, 7.4
        d.qfrc_applied[c], d.qfrc_applied[r] = 4, -load
        for _ in range(100):
            mujoco.mj_step(m, d)
        results.append(d.qvel[[c, r]].copy())
        assert abs(2 * d.qvel[c] - d.qvel[r]) < 0.002
        assert d.qfrc_constraint[c] == pytest.approx(-2 * d.qfrc_constraint[r])
    assert results[1][0] < results[0][0] - 1
    assert results[1][1] < results[0][1] - 2


def test_shaft_phase_does_not_store_chain_slack_or_position_energy():
    m = audit_model(SETTINGS)
    c, r = indices(m)
    results = []
    for turns in (0, 10000, -10000):
        d = mujoco.MjData(m)
        d.qpos[m.joint("crank_spin").qposadr[0]] = turns * 2 * math.pi
        d.qpos[m.joint("rear_wheel_spin").qposadr[0]] = -turns * 2 * math.pi
        d.qfrc_applied[c] = 4
        for _ in range(100):
            mujoco.mj_step(m, d)
        results.append(d.qvel[[c, r]].copy())
    np.testing.assert_allclose(results[1:], np.tile(results[0], (2, 1)), rtol=1e-6)


def test_revision_is_explicit_preserves_pose_controls_and_changes_fingerprint():
    old = copy.deepcopy(CFG)
    old.pop("transmission")
    legacy = build_rider_model(old)
    revised = build_rider_model(CFG)
    a, b = legacy[0], revised[0]
    assert (a.nq, a.nv, a.nu, a.neq) == (b.nq, b.nv, b.nu, b.neq)
    assert a.names == b.names
    np.testing.assert_array_equal(legacy[1], revised[1])
    np.testing.assert_array_equal(legacy[2], revised[2])
    assert model_fingerprint(a) != model_fingerprint(b)
    assert apply_transmission(a, old) is a
    assert b.tendon_limited[b.tendon("chain_slip").id]
    assert not b.actuator_biasprm[b.actuator("freewheel").id].any()
    before = model_fingerprint(b)
    b.tendon_solimp_lim[b.tendon("chain_slip").id, 0] = 0.99
    assert model_fingerprint(b) != before


@pytest.mark.parametrize(
    "change",
    [
        {"model": "velocity_servo"},
        {"impedance": 1},
        {"impedance": float("nan")},
        {"rear_wheel_revolutions_per_crank_revolution": 0},
        {"extra": 1},
    ],
)
def test_reject_invalid_transmission(change):
    with pytest.raises(ValueError):
        validate_transmission(SETTINGS | change)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires actual CUDA, no CPU fallback")
def test_actual_warp_unilateral_solver():
    report = audit_warp(SETTINGS, "cuda:0")
    assert report["passed"], report


def test_batched_reaction_telemetry_ignores_contact_rows_and_unused_slots():
    from types import SimpleNamespace

    m = audit_model(SETTINGS)
    tid = m.tendon("chain_slip").id
    kind = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON)
    data = SimpleNamespace(
        efc_type=torch.tensor([[kind, kind, 0], [kind, 0, kind]]),
        efc_id=torch.tensor([[tid, tid, tid], [tid, tid, tid]]),
        efc_force=torch.tensor([[3.0, 99.0, 12.0], [4.0, 20.0, 99.0]]),
        nefc=torch.tensor([1, 2]),
    )
    torch.testing.assert_close(freewheel_rear_torque(m, data), torch.tensor([3.0, 4.0]))
