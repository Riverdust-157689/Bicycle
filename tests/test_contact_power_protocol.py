"""Physical point velocities, reward routing and versioned startup acceptance."""

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.control.pedaling_startup import qualify_startup
from bicycle_sim.rl.contact_power import (
    CONTACT_POINT_POWER,
    CONTACT_WORK_KEY,
    POWER_DISABLED,
    pedal_point_velocity,
    power_definition,
)


def config():
    return json.loads(
        Path("configs/rl/bicycle_d_stationary_trainer_absolute_contact_power_ppo.json").read_text()
    ) | {"num_envs": 1}


def test_moving_rotated_free_base_point_velocity_matches_mujoco_jacobian():
    m = mujoco.MjModel.from_xml_string("""<mujoco><option gravity="0 0 0"/>
      <worldbody><body name="base" pos="1 2 3" quat=".9238795 .1 .2 .3">
        <freejoint/><geom type="sphere" size=".1" mass="1" contype="0"/>
        <body name="crank" pos=".2 0 .3"><joint name="c" axis="0 1 0"/>
          <geom type="sphere" size=".05" mass="1" contype="0"/>
          <body name="pedal" pos=".17 .08 0"><joint name="p" axis="0 1 0"/>
            <geom type="box" size=".05 .03 .01" mass="1" contype="0"/>
          </body></body></body></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    d.qpos[7:] = [0.7, -1.2]
    d.qvel[:] = np.linspace(-1.2, 1.7, m.nv)
    mujoco.mj_forward(m, d)
    point = d.xpos[m.body("pedal").id] + np.array([0.035, -0.01, 0.02])
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jp, jr, point, m.body("pedal").id)
    tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)[None]
    actual = pedal_point_velocity(
        tensor(point),
        tensor(d.xpos[m.body("base").id]),
        tensor(d.qvel[:3]),
        tensor(d.xmat[m.body("base").id].reshape(3, 3) @ d.qvel[3:6]),
        tensor(d.xanchor[m.joint("c").id]),
        tensor(d.xaxis[m.joint("c").id]),
        torch.tensor([d.qvel[6]]),
        tensor(d.xanchor[m.joint("p").id]),
        torch.tensor([d.qvel[7]]),
    )
    np.testing.assert_allclose(actual[0].numpy(), jp @ d.qvel, atol=1e-12, rtol=1e-12)


def test_d_rewards_ignore_retired_power_inputs_and_legacy_weights():
    from bicycle_sim.rl.d_curriculum import riding_reward

    cfg = config()
    cfg["d_contact_reward"]["foot_power_weight"] = 1e9
    cfg["d_curriculum"].update(foot_power_weight=1e9, foot_power_scale_W=30)
    state = {
        "foot_pose": torch.ones(2, 2),
        "hand_pose": torch.ones(2, 2),
        "hand_region": torch.ones(2, 2),
        "tracking_cost": torch.zeros(2),
        "limit_cost": torch.zeros(2),
        "limit_fraction": torch.zeros(2),
    }

    def calculate(power, version):
        terms = {}
        result = riding_reward(
            torch.eye(3).expand(2, 3, 3),
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.zeros(2, 35),
            torch.zeros(2, 35),
            torch.full((2, 2), 10.0),
            torch.full((2, 6), 10.0),
            torch.full((2,), cfg["crank_speed_rad_s"]),
            power,
            1.0,
            cfg | {"d_reward_version": version},
            contact_state=state,
            terms=terms,
        )
        assert not any("power" in k or "work" in k for k in terms)
        return result[0]

    for version in (1, 2):
        expected = calculate(None, version)
        for power in (torch.tensor([1e20, -1e20]), torch.full((2,), float("nan"))):
            torch.testing.assert_close(calculate(power, version), expected)
        assert torch.isfinite(expected).all()


def test_point_power_excludes_wrong_surface_and_handles_reversed_geom_order():
    from bicycle_sim.control.pedaling_contact import surface_contact_loads

    # First two contacts are the same correct sole/platform contact with
    # opposite geom order. Remaining contacts must contribute no power.
    geom = torch.tensor([[0, 2], [2, 0], [1, 2], [0, 2], [0, 2], [0, 2], [0, 2]])
    position = torch.tensor([[0.1, 0, 0.01]]).expand(7, -1).clone()
    position[3, 2] = -0.01  # underside
    position[4, 0] = 0.3  # outside broad face
    frame = torch.tensor([[[0.0, 0, -1], [1, 0, 0], [0, -1, 0]]]).expand(7, -1, -1).clone()
    frame[1, 0] *= -1
    frame[5, 0] *= -1  # upward normal on pedal
    loads, torques, forces, powers = surface_contact_loads(
        geom=geom,
        frame=frame,
        position=position,
        force=torch.tensor([[10.0, 0, 0, 0, 0, 0]]).expand(7, -1),
        slots=torch.zeros(7, dtype=torch.long),
        valid=torch.tensor([True, True, True, True, True, True, False]),
        feet=torch.tensor([0, 1]),
        pedals=torch.tensor([2, 3]),
        pedal_rotation=torch.eye(3).expand(1, 2, 3, 3),
        pedal_position=torch.zeros(1, 2, 3),
        pedal_halfsize=torch.tensor([[0.2, 0.1, 0.01], [0.2, 0.1, 0.01]]),
        crank_position=torch.zeros(1, 3),
        crank_axis=torch.tensor([[0.0, 1, 0]]),
        worlds=1,
        face_tolerance_m=0.002,
        edge_tolerance_m=0.002,
        include_force_vectors=True,
        power_context={
            "base_position": torch.zeros(1, 3),
            "base_linear_velocity": torch.zeros(1, 3),
            "base_angular_velocity": torch.zeros(1, 3),
            "crank_speed": torch.tensor([-2.0]),
            "pedal_position": torch.zeros(1, 2, 3),
            "pedal_relative_speed": torch.tensor([[4.0, 0.0]]),
        },
    )
    torch.testing.assert_close(loads, torch.tensor([[20.0, 0]]))
    torch.testing.assert_close(torques, torch.tensor([[2.0, 0]]))
    torch.testing.assert_close(forces, torch.tensor([[[0.0, 0, -20], [0, 0, 0]]]))
    torch.testing.assert_close(powers, torch.tensor([[4.0, 0]]))


def rows():
    return [
        {
            "crank_before_rad": i * math.pi,
            "crank_after_rad": (i + 1) * math.pi,
            "crank_speed_rad_s": 2.0,
            "correct_foot_work_J": np.array([-0.5, -0.5]),
            CONTACT_WORK_KEY: np.array([0.5, -0.1]),
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "terminated": False,
            "contact_constraint_failure": False,
            "motor_torque_Nm": 0.0,
            "hand_region": np.ones(2),
            "max_foot_position_error_m": np.zeros(2),
        }
        for i in range(4)
    ]


def test_qualification_requires_contacts_and_turns_without_measuring_work():
    data = rows()
    for row in data:
        del row[CONTACT_WORK_KEY]
        del row["correct_foot_work_J"]
    corrected = qualify_startup(data, PedalingMpcSettings(), 0.02, "gpu")
    assert corrected["qualified_demonstration"]
    assert not corrected["work_is_acceptance_gate"]
    assert "each_correct_foot_work_J" not in corrected
    data[0]["contact_constraint_failure"] = True
    assert not qualify_startup(data, PedalingMpcSettings(), 0.02, "gpu")["qualified_demonstration"]


def test_new_mode_validates_schema_and_has_identical_physics_to_legacy():
    from bicycle_sim.rl.pedaling_corrections import physical_config
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    new = config()
    old = {k: v for k, v in new.items() if k != "d_contact_power_definition"}
    assert power_definition(old) == POWER_DISABLED
    assert physical_config(old) == physical_config(new)
    assert model_fingerprint(build_rider_model(old)[0]) == model_fingerprint(
        build_rider_model(new)[0]
    )
    with pytest.raises(ValueError, match="Unknown"):
        power_definition(new | {"d_contact_power_definition": "typo"})


def test_online_monitor_does_not_initialize_work_even_with_old_checkpoint_config():
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = config() | {"d_contact_power_definition": CONTACT_POINT_POWER}
    env = NativePedalingIlEnv(cfg, build_rider_model(cfg))
    assert env.contact_power_monitor is None
    monitor = PedalingContactMonitor(1, "cpu", PedalingMpcSettings())
    observation, *_ = env.step(torch.zeros(1, 35), substep_callback=monitor.sample_gpu)
    assert observation.shape == (1, 207)
    assert monitor.elapsed == pytest.approx(env.dt)
    assert not any("work" in k or "power" in k for k in monitor.metrics())
    assert not monitor.work_J.any()


def test_partial_reset_keeps_other_worlds_contact_and_power_history():
    from bicycle_sim.control.pedaling_native_audit import NativeBatch
    from bicycle_sim.control.pedaling_power import PedalingPowerMonitor
    from bicycle_sim.rl.rider_model import build_rider_model

    env = NativeBatch(config(), build_rider_model(config()), 2)
    monitor = PedalingPowerMonitor(env, PedalingMpcSettings())
    monitor.contact_point_work.fill_(4)
    monitor.each_unloaded_s.fill_(0.2)
    monitor.failed.fill_(True)
    monitor.force_impulse_Ns.fill_(3)
    monitor.previous_velocity.fill_(5)
    monitor.reset_worlds(torch.tensor([0]))
    assert not monitor.contact_point_work[0].any() and not monitor.failed[0]
    assert not monitor.force_impulse_Ns[0].any()
    torch.testing.assert_close(monitor.contact_point_work[1], torch.full((2,), 4.0))
    torch.testing.assert_close(monitor.each_unloaded_s[1], torch.full((2,), 0.2))
    assert monitor.failed[1] and bool((monitor.previous_velocity[1] == 5).all())
