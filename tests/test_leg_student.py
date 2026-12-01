"""Protect the deployment observation boundary and teacher/student control isolation."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import pytest
import torch

from bicycle_sim.rl.energy_audit import actuator_groups
from bicycle_sim.rl.leg_student import (
    LegDispatch,
    LegStudent,
    load_student,
    observable_leg_state,
    save_student,
)


def sensor_context():
    root = Path(__file__).resolve().parents[1]
    model = mujoco.MjModel.from_xml_path(str(root / "demos/zero_support_riding/model.xml"))
    torch.manual_seed(12)
    n = 3
    robot = [
        i for i in range(model.nu) if model.actuator(i).name not in ("freewheel", "crank_drive")
    ]
    joints = model.actuator_trnid[robot, 0]
    legs = actuator_groups(model)["legs"]
    gyro = model.sensor("bike_gyro")
    q = torch.randn(n, model.nq) * 0.1
    v = torch.randn(n, model.nv) * 0.1
    q[:, :7] = torch.nan
    v[:, :6] = torch.nan
    pelvis = model.joint("floating_base_joint")
    q[:, int(pelvis.qposadr[0]) : int(pelvis.qposadr[0]) + 7] = torch.nan
    v[:, int(pelvis.dofadr[0]) : int(pelvis.dofadr[0]) + 6] = torch.nan
    for side in ("left", "right"):
        j = model.joint(side + "_pedal_spin")
        q[:, j.qposadr] = torch.nan
        v[:, j.dofadr] = torch.nan
    data = SimpleNamespace(
        xmat=torch.eye(3).reshape(1, 1, 9).repeat(n, model.nbody, 1),
        sensordata=torch.zeros(n, model.nsensordata),
    )
    inner = SimpleNamespace(
        q=q,
        v=v,
        q0=torch.zeros(model.nq),
        frame=model.body("bike_frame").id,
        sim=SimpleNamespace(data=data),
        gyro_slice=slice(int(gyro.adr[0]), int(gyro.adr[0]) + 3),
        maps={
            "robot_q": torch.tensor(model.jnt_qposadr[joints]),
            "robot_v": torch.tensor(model.jnt_dofadr[joints]),
        },
        crank_q=int(model.joint("crank_spin").qposadr[0]),
        steer_q=int(model.joint("steer").qposadr[0]),
        steer_v=int(model.joint("steer").dofadr[0]),
        spins=torch.tensor(
            [
                model.joint(k).dofadr[0]
                for k in ("crank_spin", "rear_wheel_spin", "front_wheel_spin")
            ]
        ),
        previous=torch.zeros(n, 35),
        offset=torch.zeros(n, 14),
        closure=torch.zeros(n, 6),
        cfg={"arm_offset_limit_rad": 0.3},
        leg_target=torch.tensor(model.actuator_ctrlrange[legs].mean(-1)).float().repeat(n, 1),
        leg_limits=torch.tensor(model.actuator_ctrlrange[legs]).float(),
        waist_offset=torch.zeros(n, 3),
        waist_scale=torch.ones(3) * 0.4,
        assistance=torch.zeros(n),
    )
    leg = SimpleNamespace(
        inner=inner,
        phase=torch.zeros(n),
        origin_crank=torch.tensor(0.0),
        previous=torch.zeros(n, 13),
        cadence=torch.ones(n) * 3.7,
        cfg={"support_strength": 0.0, "max_phase_lead_rad": 0.9, "target_speed_mps": 2.0},
    )
    return leg


def test_observer_ignores_missing_pelvis_pedal_and_world_velocity():
    leg = sensor_context()
    # Forbidden states are NaN or entirely absent: contacts, foot geometry and linear velocity.
    x = observable_leg_state(leg)
    assert x.shape == (3, 190) and torch.isfinite(x).all()
    leg.inner.q[:, leg.inner.maps["robot_q"][0]] += 0.1
    assert not torch.equal(x, observable_leg_state(leg))


def test_student_only_dispatch_does_not_read_teacher_inputs_or_call_teacher():
    leg = sensor_context()
    model = LegStudent(torch.zeros(190), torch.ones(190)).eval()

    class Forbidden(torch.nn.Module):
        def forward(self, x):
            raise AssertionError("Teacher called in student-only control")

    dispatch = LegDispatch(leg, Forbidden(), model, teacher_count=0)
    torch.testing.assert_close(
        dispatch(torch.zeros(3, 227)), dispatch(torch.full((3, 227), torch.nan)), atol=0, rtol=0
    )


def test_normalization_and_file_reload_preserve_actions(tmp_path):
    torch.manual_seed(42)
    model = LegStudent(torch.randn(190), torch.rand(190) + 0.1).eval()
    path = tmp_path / "model.pt"
    save_student(path, model, {"joint_names": [str(i) for i in range(12)]})
    other, _ = load_student(path)
    x = torch.randn(5, 190)
    torch.testing.assert_close(model.actions(x), other.actions(x), atol=0, rtol=0)
    assert (other.actions(x).abs() <= 1).all()


def test_incompatible_input_and_support_are_rejected():
    model = LegStudent(torch.zeros(190), torch.ones(190))
    with pytest.raises(ValueError):
        model(torch.zeros(1, 227))
    leg = sensor_context()
    leg.cfg["support_strength"] = 1.0
    with pytest.raises(ValueError):
        observable_leg_state(leg)
