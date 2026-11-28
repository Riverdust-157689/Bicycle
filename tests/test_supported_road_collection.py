"""Road teacher load, support isolation, time budget and real-motion qualification."""

import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    PedalingSamplingMpc,
    hold_actions,
    require_planning_forces,
    validate_planning_environment,
)
from bicycle_sim.control.pedaling_native_audit import NativeBatch, NativeClone, tensor
from bicycle_sim.control.supported_road_collection import qualify_road
from bicycle_sim.rl.d_curriculum import curriculum_scales, roll_support
from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

CFG = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())
SETTINGS = PedalingMpcSettings(
    **json.loads(Path("configs/planning/d_supported_road_cem.json").read_text())
)


@pytest.fixture(scope="module")
def built():
    return build_rider_model(CFG)


def test_road_teacher_restores_actual_ground_and_removes_stand_damping(built):
    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())
    stand = build_rider_model(cfg)[0]
    road = built[0]
    assert road.neq == 0 and stand.neq == 1
    assert road.npair == stand.npair + 2
    assert road.nexclude == stand.nexclude - 2
    crank = int(road.joint("crank_spin").dofadr[0])
    assert stand.dof_damping[crank] - road.dof_damping[crank] == pytest.approx(0.1)
    # Match released-frame road physics, with the explicit transmission revision.
    cfg.pop("d_stationary_trainer")
    cfg["initial_roll_rad"] = 0.0
    cfg["transmission"] = CFG["transmission"]
    assert model_fingerprint(build_rider_model(cfg)[0]) == model_fingerprint(road)
    assert curriculum_scales(0, CFG)[0] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"d_stationary_trainer": {"crank_damping_Nm_s_rad": 0.1}},
        {"d_curriculum_fixed_transitions": 1},
        {"d_load": {"kind": "road", "scale": 0.5}},
        {"initial_speed_mps": 1.0},
        {"crank_assistance_override": 1.0},
        {"wheel_ground_rolling_friction_m": 0.0},
    ],
)
def test_reject_disguised_road_support_or_load(change):
    with pytest.raises(ValueError):
        validate_planning_environment(CFG | change)


def good_rows(n=1000):
    return [
        {
            "crank_before_rad": i * 0.074,
            "crank_after_rad": (i + 1) * 0.074,
            "crank_speed_rad_s": 3.7,
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "contact_constraint_failure": False,
            "hand_region": np.ones(2),
            "hand_opposition": np.ones(2, dtype=bool),
            "foot_normal_N": np.full(2, 100.0),
            "motor_torque_Nm": 0.0,
            "terminated": False,
            "truncated": i == n - 1,
            "forward_speed_mps": 2.0,
            "frame_position_before_m": np.array([i * 0.04, 0, 0]),
            "frame_position_world_m": np.array([(i + 1) * 0.04, 0, 0]),
        }
        for i in range(n)
    ]


def test_only_complete_moving_contact_safe_road_data_qualify():
    rows = good_rows()
    result = qualify_road(rows, SETTINGS, CFG, 0.02, 1000)
    assert result["qualified_demonstration"] and result["road"]["speed_qualified"]
    assert result["road"]["world_forward_displacement_m"] == pytest.approx(40)
    assert not result["contact_work_statistics"] and not result["free_riding_success"]
    assert not qualify_road(rows[:400], SETTINGS, CFG, 0.02, 1000)["qualified_demonstration"]
    assert not qualify_road(rows, SETTINGS, CFG, 0.02, 1000, gpu=False)["qualified_demonstration"]
    assert not qualify_road(rows, SETTINGS, CFG, 0.02, 1000, error="timeout")[
        "qualified_demonstration"
    ]
    stuck = copy.deepcopy(rows)
    for row in stuck:
        row["frame_position_world_m"] = np.zeros(3)
        row["frame_position_before_m"] = np.zeros(3)
    assert "road_forward_motion" in qualify_road(stuck, SETTINGS, CFG, 0.02, 1000)["failed_gates"]
    rows[40]["contact_constraint_failure"] = True
    assert not qualify_road(rows, SETTINGS, CFG, 0.02, 1000)["qualified_demonstration"]
    empty = qualify_road([], SETTINGS, CFG, 0.02, 1000)
    assert not empty["qualified_demonstration"] and empty["road"]["forward_distance_m"] == 0


class NativeRoadBatch(NativeBatch):
    state = RiderGpuEnv.state

    def __init__(self, cfg, built, worlds):
        super().__init__(cfg, built, worlds)
        self.q0 = tensor(built[1])
        self.frame = self.m.body("bike_frame").id
        gyro = int(self.m.sensor("bike_gyro").adr[0])
        self.gyro_slice = slice(gyro, gyro + 3)

    def before_physics_step(self):
        rotation, _, omega = self.state()
        torque, _ = roll_support(rotation, omega, 1.0, self.cfg["d_curriculum"])
        for i, data in enumerate(self.data):
            data.xfrc_applied[self.frame, :3] = 0
            data.xfrc_applied[self.frame, 3:] = torque[i].numpy()


def test_native_road_rollouts_use_same_roll_aid_and_stop_on_deadline(built):
    settings = replace(
        SETTINGS, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=1
    )
    source, target = NativeRoadBatch(CFG, built, 1), NativeRoadBatch(CFG, built, 4)
    planner = PedalingSamplingMpc(source, target, settings, clone_factory=NativeClone)
    before = source.q.clone()
    planner.clone.capture()
    actions = hold_actions(source).expand(4, 4, 35).clone()
    planner.evaluate(actions)
    torch.testing.assert_close(source.q, before)
    assert torch.isfinite(planner.last_evaluation["raw_cost"]).all()
    assert {"vehicle_speed", "heading", "lateral_position"} <= planner.last_evaluation[
        "cost_terms"
    ].keys()
    require_planning_forces(target)
    assert target.sim.data.xfrc_applied[..., :3].abs().max() == 0
    assert target.sim.data.actuator_force[:, target.crank_act].abs().max() == 0
    assert not any("work" in k or "power" in k for k in planner.last_evaluation["cost_terms"])
    with pytest.raises(TimeoutError):
        planner.plan(deadline=time.monotonic() - 1)
    with pytest.raises(TimeoutError):
        planner.evaluate(actions, deadline=time.monotonic() - 1)
    torch.testing.assert_close(source.q, before)
    target.sim.data.xfrc_applied[:, target.frame, 2] = 1
    with pytest.raises(RuntimeError, match="propulsion"):
        require_planning_forces(target)


def test_partial_collection_saves_absolute_actions_and_rejects_timeout(
    tmp_path, built, monkeypatch
):
    from bicycle_sim.cli import collect_supported_road_mpc as cli
    from bicycle_sim.control.pedaling_dataset import build_start, install_start
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv

    settings = replace(
        SETTINGS, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2
    )
    env = NativePedalingIlEnv(CFG, built)
    rollout = NativeRoadBatch(CFG, built, 4)
    planner = PedalingSamplingMpc(env, rollout, settings, clone_factory=NativeClone)
    monkeypatch.setattr(
        cli, "install_start", lambda e, q, c, _backend: install_start(e, q, c, "native")
    )
    monkeypatch.setattr(planner, "check_clone_consistency", planner.clone.capture)
    q, ctrl, _ = build_start(built, 0)
    result = cli.collect_attempt(
        tmp_path / "short",
        env,
        planner,
        q,
        ctrl,
        {"phase_deg": 0, "seed": 19},
        deadline=time.monotonic() + 60,
        requested_steps=4,
    )
    assert result["executed_steps"] == 4
    assert not result["qualified_demonstration"]
    with np.load(tmp_path / "short" / "demonstrations.npz") as data:
        assert data["actions"].shape == (4, 35)
        assert not data["qualified_demonstration"].any()
        assert np.abs(data["qvel_before"][0]).max() == 0
        limits = built[0].actuator_ctrlrange[built[3]["leg_act"]]
        np.testing.assert_allclose(
            data["actions"][:, 20:32],
            2 * (data["leg_target_after"] - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1,
            atol=2e-6,
        )
        assert not any("work" in key or "power" in key for key in data.files)
    assert (tmp_path / "short" / "scene.mjb").exists()
    before = env.q.clone()
    timed_out = cli.collect_attempt(
        tmp_path / "timeout",
        env,
        planner,
        q,
        ctrl,
        {"phase_deg": 60, "seed": 20},
        deadline=time.monotonic() - 1,
        requested_steps=1000,
        scene_path=tmp_path / "short" / "scene.mjb",
    )
    assert not timed_out["qualified_demonstration"]
    assert timed_out["executed_steps"] == 0 and "TimeoutError" in timed_out["error"]
    torch.testing.assert_close(env.q, before)
    assert (tmp_path / "timeout" / "results.json").exists()
    assert (tmp_path / "short" / "scene.mjb").samefile(tmp_path / "timeout" / "scene.mjb")

    # Charge unsuccessful/incomplete planning, rather than hiding its wall cost.
    clock = [100.0]
    monkeypatch.setattr(cli.time, "monotonic", lambda: clock[0])

    def fail_plan(**kwargs):
        clock[0] += 5.0
        raise TimeoutError("diagnostic deadline")

    monkeypatch.setattr(planner, "plan", fail_plan)
    interrupted_plan = cli.collect_attempt(
        tmp_path / "planning_timeout",
        env,
        planner,
        q,
        ctrl,
        {"phase_deg": 0, "seed": 20},
        deadline=200.0,
        requested_steps=1000,
        scene_path=tmp_path / "short" / "scene.mjb",
    )
    assert interrupted_plan["planning_seconds"] == 5.0
    assert not interrupted_plan["qualified_demonstration"]


def test_crank_cadence_is_evaluated_independently_of_vehicle_speed():
    rows = good_rows()
    for row in rows:
        row["forward_speed_mps"] = 0.97
        row["rear_wheel_speed_rad_s"] = 7.4
    result = qualify_road(rows, SETTINGS, CFG, 0.02, 1000)
    assert result["qualified_demonstration"]
    assert not result["road"]["speed_qualified"]
    assert not result["road"]["tail_speed_is_acceptance_gate"]
    assert result["pedaling"]["mean_tail_crank_speed_rad_s"] == pytest.approx(3.7)
    assert result["transmission"]["max_positive_drive_slip_rad_s"] == 0
    for row in rows[-250:]:
        row["crank_speed_rad_s"] = 0
        row["forward_speed_mps"] = 2
    assert "pedaling_cadence" in qualify_road(rows, SETTINGS, CFG, 0.02, 1000)["failed_gates"]


def test_wheel_overrun_is_valid_transmission_diagnostic():
    rows = good_rows()
    for row in rows:
        row["rear_wheel_speed_rad_s"] = 10
    report = qualify_road(rows, SETTINGS, CFG, 0.02, 1000)
    assert report["transmission"]["rear_overrun_fraction"] == 1
    assert report["transmission"]["max_positive_drive_slip_rad_s"] == 0
