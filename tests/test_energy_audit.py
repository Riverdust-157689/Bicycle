"""Check energy attribution against native mechanics, including the freewheel sign."""

import copy
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.rl.deployment_observations import write_observation_contract
from bicycle_sim.rl.energy_audit import (
    actuator_groups,
    assert_xml_roundtrip_match,
    mechanical_energy,
    transmission_matrix,
)


def drivetrain():
    return mujoco.MjModel.from_xml_string("""<mujoco><option gravity="0 0 0"/>
      <worldbody><body><joint name="crank" axis="0 1 0"/><geom type="sphere" size=".1"/></body>
      <body pos="1 0 0"><joint name="rear" axis="0 1 0"/><geom type="sphere" size=".1"/></body></worldbody>
      <tendon><fixed name="slip"><joint joint="crank" coef="2"/><joint joint="rear" coef="-1"/></fixed></tendon>
      <actuator><general name="freewheel" tendon="slip" gainprm="0" biastype="affine" biasprm="0 0 -.5"
      forcelimited="true" forcerange="-10 0"/><motor name="crank_drive" joint="crank" gear="2"/></actuator></mujoco>""")


def test_transmission_power_matches_generalized_joint_power():
    model = drivetrain()
    data = mujoco.MjData(model)
    data.qvel[:] = [4, 2]
    data.ctrl[1] = 2
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(transmission_matrix(model) @ data.qvel, data.actuator_velocity)
    assert data.actuator_force @ data.actuator_velocity == pytest.approx(
        data.qfrc_actuator @ data.qvel
    )


def test_positive_rear_transfer_is_not_free_energy():
    model = drivetrain()
    data = mujoco.MjData(model)
    data.qvel[:] = [4, 2]
    mujoco.mj_forward(model, data)
    force = data.actuator_force[0]
    rear_work_rate = -force * data.qvel[1]
    total_freewheel_power = force * data.actuator_velocity[0]
    assert rear_work_rate == pytest.approx(6)
    assert total_freewheel_power == pytest.approx(-18)


def test_native_energy_includes_gravity_spring_and_armature():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body pos="0 0 1">
      <joint type="slide" axis="0 0 1" stiffness="5" armature=".3"/>
      <geom type="sphere" size=".1" mass="2"/></body></worldbody></mujoco>""")
    values = mechanical_energy(model, np.array([[0.0], [0.2]]), np.array([[0.0], [0.7]]))
    assert values[1, 0] - values[0, 0] == pytest.approx(2 * 9.81 * 0.2 + 0.5 * 5 * 0.2**2)
    assert values[1, 1] == pytest.approx(0.5 * (2 + 0.3) * 0.7**2)


def test_groups_cover_all_current_rider_actuators():
    xml = Path(__file__).resolve().parents[1] / "demos/zero_support_riding/model.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    groups = actuator_groups(model)
    assert {k: len(v) for k, v in groups.items()} == {
        "legs": 12,
        "arms": 14,
        "waist": 3,
        "fingers": 14,
        "freewheel": 1,
        "crank_motor": 1,
    }


def test_zeroed_gain_and_bias_remove_force_without_removing_passive_damping():
    model = drivetrain()
    model.dof_damping[0] = 0.5
    data = mujoco.MjData(model)
    data.qvel[:] = [4, 2]
    data.ctrl[1] = 2
    model.actuator_gainprm[1] = 0
    model.actuator_biasprm[1] = 0
    mujoco.mj_forward(model, data)
    assert data.actuator_force[1] == 0
    assert data.qfrc_passive[0] == pytest.approx(-2)


def test_joint_limit_means_raw_actuator_power_is_not_delivered_power():
    model = mujoco.MjModel.from_xml_string(
        """<mujoco><option gravity="0 0 0"/>
      <worldbody><body><joint type="slide" actuatorfrclimited="true" actuatorfrcrange="-1 1"/>
      <geom type="sphere" size=".1" mass="1"/></body></worldbody>
      <actuator><motor joint=""/></actuator></mujoco>""".replace(
            "<joint type=", '<joint name="joint" type='
        ).replace('joint=""', 'joint="joint"')
    )
    data = mujoco.MjData(model)
    data.ctrl[0] = 100
    data.qvel[0] = 2
    mujoco.mj_forward(model, data)
    assert data.actuator_force[0] * data.actuator_velocity[0] == pytest.approx(200)
    assert data.qfrc_actuator @ data.qvel == pytest.approx(2)


def test_xml_rounding_tolerance_preserves_live_model_and_rejects_mass_changes():
    live = drivetrain()
    recorded = copy.copy(live)
    original = live.geom_pos.copy()
    recorded.geom_pos[0, 0] += 5e-8
    assert assert_xml_roundtrip_match(live, recorded)["geom_pos"] == pytest.approx(5e-8)
    np.testing.assert_array_equal(live.geom_pos, original)
    recorded.body_mass[1] += 0.1
    with pytest.raises(AssertionError):
        assert_xml_roundtrip_match(live, recorded)


def test_observation_contract_matches_deployed_network_input_shapes(tmp_path):
    root = Path(__file__).resolve().parents[1]
    bundle = root / "demos/zero_support_riding"
    model = mujoco.MjModel.from_xml_path(str(bundle / "model.xml"))
    legs = actuator_groups(model)["legs"]
    inner = SimpleNamespace(
        model=model,
        maps={"robot_q": np.arange(43), "leg_act": legs},
        observe=lambda: np.zeros((1, 207)),
    )
    env = SimpleNamespace(
        inner=inner,
        model=model,
        upper=SimpleNamespace(
            leg_env=SimpleNamespace(
                num_observations=227, cfg={"bc_model_dir": str(bundle / "policies/leg_bc")}
            )
        ),
    )
    contract = write_observation_contract(env, tmp_path)
    state = torch.load(bundle / "policies/leg_sac/agent.pt", map_location="cpu", weights_only=False)
    assert contract["leg_sac"]["input_dim"] == state["policy"]["net.0.weight"].shape[1]
    bc = torch.load(bundle / "policies/leg_bc/model.pt", map_location="cpu", weights_only=True)
    assert contract["leg_bc"]["input_dim"] == bc["input_dim"]
    assert contract["leg_sac"]["hardware_or_estimator_decision_dimensions"] == 37
    assert (tmp_path / "leg_sac_observations.csv").exists()
