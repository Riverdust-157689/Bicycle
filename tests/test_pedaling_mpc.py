"""Planning invariants, real stand action execution and demonstration provenance."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from bicycle_sim.cli.collect_pedaling_mpc import qualify_episode, save_collection
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    expand_knots,
    hold_actions,
    kinematic_seed,
    proposal_candidates,
    shift_plan,
    update_elites,
    validate_planning_environment,
)
from bicycle_sim.rl.d_curriculum import rate_position_targets
from bicycle_sim.rl.rider_model import build_rider_model

CFG = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_ppo.json").read_text())


@pytest.fixture(scope="module")
def stand():
    return build_rider_model(CFG)


@pytest.fixture
def seed_env(stand):
    m, q, ctrl, maps = stand
    return SimpleNamespace(
        device="cpu",
        cfg=CFG,
        dt=m.opt.timestep * CFG["control_decimation"],
        length=torch.zeros(1, dtype=torch.long),
        q=torch.tensor(q[None], dtype=torch.float32),
        crank_q=int(m.joint("crank_spin").qposadr[0]),
        leg_target=torch.tensor(ctrl[maps["leg_act"]][None], dtype=torch.float32),
        leg_limits=torch.tensor(m.actuator_ctrlrange[maps["leg_act"]], dtype=torch.float32),
        maps={"leg_table": torch.tensor(maps["leg_table"], dtype=torch.float32)},
        offset=torch.zeros(1, 14),
        closure=torch.full((1, 6), CFG["hand_nominal_closure"]),
        waist_offset=torch.zeros(1, 3),
        waist_scale=torch.tensor(CFG["waist_offset_limit_rad"]),
    )


@pytest.mark.parametrize(
    "change",
    [
        {"candidates": 3},
        {"horizon_steps": 0},
        {"knots": 1},
        {"iterations": 0},
        {"execute_steps": 65},
        {"leg_noise": 0},
        {"arm_noise": float("nan")},
        {"structured_fraction": 1.1},
        {"structured_residual_scale": 0.0},
        {"reference_blend_s": 0.0},
        {"phase_speed_noise_fraction": 0.0},
        {"phase_lead_noise_rad": 0.0},
        {"elite_fraction": 0},
        {"smoothing": 1},
        {"min_demo_seconds": 0},
        {"terminal_foot_error_m": 0.061},
        {"min_demo_both_hands_opposed_fraction": 1.1},
    ],
)
def test_reject_invalid_planner_settings(change):
    with pytest.raises(ValueError):
        replace(PedalingMpcSettings(), **change)


def test_teacher_requires_fixed_stand_zero_speed_and_no_motor():
    validate_planning_environment(CFG)
    for change in [
        {"d_stationary_trainer": None},
        {"crank_assistance_override": 1},
        {"initial_speed_mps": 2},
        {"initial_crank_speed_rad_s": 1},
        {"leg_control_mode": "direct_position"},
        {"d_curriculum_fixed_transitions": 1},
    ]:
        with pytest.raises(ValueError):
            validate_planning_environment({**CFG, **change})


def test_seed_respects_rate_and_ranges_without_moving_the_plant(seed_env):
    env = seed_env
    before_q, before_target = env.q.clone(), env.leg_target.clone()
    seed = kinematic_seed(env, PedalingMpcSettings(), 32)
    assert seed.shape == (32, 35) and torch.isfinite(seed).all() and seed.abs().max() <= 1
    target = env.leg_target.clone()
    for action in seed:
        new = rate_position_targets(
            target, action[None, 20:32], env.leg_limits, env.cfg["leg_target_rate_rad_s"], env.dt
        )
        assert (new - target).abs().max() <= env.cfg["leg_target_rate_rad_s"] * env.dt + 1e-6
        assert torch.all(new >= env.leg_limits[:, 0]) and torch.all(new <= env.leg_limits[:, 1])
        target = new
    assert not torch.equal(target, before_target)
    torch.testing.assert_close(env.q, before_q, rtol=0, atol=0)
    torch.testing.assert_close(env.leg_target, before_target, rtol=0, atol=0)


def test_hold_action_preserves_offsets_not_only_zero(seed_env):
    env = seed_env
    env.offset.fill_(0.1)
    env.closure.fill_(0.95)
    env.waist_offset.fill_(0.05)
    action = hold_actions(env)
    torch.testing.assert_close(action[:14] * env.cfg["arm_offset_limit_rad"], env.offset[0])
    torch.testing.assert_close(
        env.cfg["hand_nominal_closure"] + action[14:20] * env.cfg["hand_closure_action_scale"],
        env.closure[0],
    )
    torch.testing.assert_close(action[32:] * env.waist_scale, env.waist_offset[0])
    assert not action[20:32].any()


def test_samples_are_smooth_and_search_all_full_body_channels(seed_env):
    s = replace(PedalingMpcSettings(), candidates=8, knots=3)
    seed = kinematic_seed(seed_env, s, 9)
    mean, std = torch.zeros(3, 35), torch.full((3, 35), 0.1)
    knots, actions = proposal_candidates(
        mean, std, seed, hold_actions(seed_env), s, torch.Generator().manual_seed(42)
    )
    torch.testing.assert_close(actions[1], seed)
    torch.testing.assert_close(actions[2], hold_actions(seed_env).expand_as(seed))
    assert torch.all(knots[3:].std(dim=(0, 1)) > 0)
    expanded = expand_knots(knots, 9)
    torch.testing.assert_close(expanded[:, 0], knots[:, 0])
    torch.testing.assert_close(expanded[:, -1], knots[:, -1])
    shifted = shift_plan(actions[3], 4)
    torch.testing.assert_close(shifted[:5], actions[3, 4:])
    torch.testing.assert_close(shifted[-4:], actions[3, -1:].expand(4, -1))


def test_invalid_candidates_and_hold_do_not_contaminate_elite_mean():
    s = replace(PedalingMpcSettings(), candidates=4, knots=2, elite_fraction=0.5, smoothing=0)
    residual = torch.stack([torch.full((2, 35), v) for v in [100.0, 1.0, -999.0, 2.0]])
    mean, std = torch.zeros(2, 35), torch.ones(2, 35)
    next_mean, next_std = update_elites(
        residual, torch.tensor([float("inf"), 2.0, -10.0, 1.0]), mean, std, std, s
    )
    torch.testing.assert_close(next_mean, torch.full_like(mean, 2))
    assert next_std.min() >= s.minimum_std_fraction
    m, st = update_elites(residual, torch.full((4,), float("inf")), mean, std, std, s)
    torch.testing.assert_close(m, mean)
    torch.testing.assert_close(st, std)


def test_seed_is_executed_through_real_unassisted_contact_dynamics(stand, seed_env):
    m, q, ctrl, maps = stand
    seed = kinematic_seed(seed_env, PedalingMpcSettings(), 20)
    endings = []
    for actions in (torch.zeros_like(seed), seed):
        d = mujoco.MjData(m)
        d.qpos[:], d.ctrl[:] = q, ctrl
        target = seed_env.leg_target.clone()
        for action in actions:
            target = rate_position_targets(
                target,
                action[None, 20:32],
                seed_env.leg_limits,
                CFG["leg_target_rate_rad_s"],
                seed_env.dt,
            )
            d.ctrl[maps["leg_act"]] = target[0].numpy()
            for _ in range(CFG["control_decimation"]):
                mujoco.mj_step(m, d)
                assert d.actuator_force[m.actuator("crank_drive").id] == 0
                assert not d.xfrc_applied.any() and not d.qfrc_applied.any()
        assert np.isfinite(d.qpos).all() and not d.warning.number.any()
        endings.append(d.qpos.copy())
    # The planned seed actually moves the robot through PD and contacts, rather
    # than writing a desired crank coordinate into the state.
    assert np.linalg.norm(endings[0] - endings[1]) > 1e-4
    assert m.neq == 1 and m.eq_obj1id[0] == 0 and m.eq_obj2id[0] == m.body("bike_frame").id


def demo_rows():
    return [
        {
            "episode_id": 0,
            "crank_before_rad": 2 * np.pi * 1.2 * i / 250,
            "crank_after_rad": 2 * np.pi * 1.2 * (i + 1) / 250,
            "foot_power_W": 5.0,
            "correct_foot_work_J": np.ones(2) * 0.05,
            "correct_foot_loaded_fraction": np.ones(2),
            "hand_opposed_substep_fraction": np.ones(2),
            "contact_constraint_failure": False,
            "crank_speed_rad_s": 1.5,
            "hand_region": np.ones(2),
            "hand_opposition": np.ones(2, dtype=bool),
            "foot_normal_N": np.ones(2) * 20,
            "motor_torque_Nm": 0.0,
            "terminated": False,
        }
        for i in range(250)
    ]


def test_demo_gate_rejects_stationary_motor_driven_or_ungrasped_attempts():
    rows, s = demo_rows(), PedalingMpcSettings()
    assert qualify_episode(rows, s, 0.02)["qualified_demonstration"]
    for changes in [
        {"crank_before_rad": 0.0, "crank_after_rad": 0.0},
        {"motor_torque_Nm": 1.0},
        {"hand_region": np.zeros(2)},
        {"hand_opposition": np.zeros(2, dtype=bool)},
        {"correct_foot_loaded_fraction": np.zeros(2)},
        {"hand_opposed_substep_fraction": np.zeros(2)},
        {"contact_constraint_failure": True},
        {"crank_speed_rad_s": -1.0},
        {"foot_normal_N": np.zeros(2)},
        {"terminated": True},
    ]:
        altered = [{**r, **changes} for r in rows]
        assert not qualify_episode(altered, s, 0.02)["qualified_demonstration"]
    assert not qualify_episode(rows[:4], s, 0.02)["qualified_demonstration"]


def test_partial_collection_cannot_be_used_as_qualified_demonstrations(tmp_path):
    rows, s = demo_rows(), PedalingMpcSettings()
    reports = [{**qualify_episode(rows, s, 0.02), "episode_id": 0}]
    save_collection(
        tmp_path,
        [],
        rows,
        reports,
        [],
        finished=False,
        stop_reason="interrupted",
        settings=s,
        dt=0.02,
    )
    with np.load(tmp_path / "demonstrations.npz") as data:
        assert len(data["qualified_demonstration"]) == 250
        assert not data["qualified_demonstration"].any()
    result = json.loads((tmp_path / "results.json").read_text())
    assert not result["finished"] and result["qualified_transitions"] == 0
    assert not result["episodes"][0]["qualified_demonstration"]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires actual CUDA/Warp contact dynamics"
)
def test_gpu_clone_restores_solver_controller_state_and_does_not_mutate_execution():
    from bicycle_sim.control.pedaling_mpc import (
        ENV_BUFFERS,
        PedalingSamplingMpc,
        repeated_rollout_diagnostics,
    )
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    with shared_cuda_stream("cuda:0"), torch.no_grad():
        cfg = {**CFG, "num_envs": 1}
        execution = RiderGpuEnv(cfg)
        rollout = RiderGpuEnv({**cfg, "num_envs": 4})
        settings = replace(
            PedalingMpcSettings(),
            candidates=4,
            horizon_steps=4,
            knots=2,
            iterations=1,
            execute_steps=2,
        )
        execution.step(torch.zeros(1, 35, device="cuda:0"))
        planner = PedalingSamplingMpc(execution, rollout, settings)
        assert planner.check_clone_consistency()["execution_unchanged"]
        before_q, before_v = execution.q.clone(), execution.v.clone()
        before_buffers = {k: getattr(execution, k).clone() for k in ENV_BUFFERS}
        planner.clone.capture()
        planner.clone.restore()
        torch.testing.assert_close(rollout.q, execution.q.expand_as(rollout.q), rtol=0, atol=0)
        torch.testing.assert_close(
            rollout.observe(),
            execution.observe().expand_as(rollout.observe()),
            atol=2e-5,
            rtol=2e-5,
        )
        action = torch.zeros(4, 4, 35, device="cuda:0")
        planner.evaluate(action)
        first = planner.last_evaluation
        planner.evaluate(action)
        second = planner.last_evaluation
        assert repeated_rollout_diagnostics(first, second)["repeated_rollouts_agree"]
        # Compare the optimized substep monitor against the former full
        # support/wheel summary path, from the same restored physics state.
        planner.rollout_contacts.include_support_metrics = True
        try:
            planner.evaluate(action)
            full_metrics = planner.last_evaluation
        finally:
            planner.rollout_contacts.include_support_metrics = False
        assert repeated_rollout_diagnostics(first, full_metrics)["repeated_rollouts_agree"]
        reference = {
            **{
                key: first[key][:1].expand_as(first[key])
                for key in ("raw_cost", "progress_cost_phase_sensitivity")
            },
            "predicted_phases": first["predicted_phases"][:, :1].expand_as(
                first["predicted_phases"]
            ),
            **{
                key: {name: value[:1].expand_as(value) for name, value in first[key].items()}
                for key in ("cost_terms", "rejections")
            },
        }
        assert repeated_rollout_diagnostics(reference, first)["repeated_rollouts_agree"]
        plan, report = planner.plan()
        assert plan is not None and plan.shape == (2, 35)
        assert report["iterations"][0]["valid_candidates"] > 0
        torch.testing.assert_close(execution.q, before_q, rtol=0, atol=0)
        torch.testing.assert_close(execution.v, before_v, rtol=0, atol=0)
        for k, v in before_buffers.items():
            torch.testing.assert_close(getattr(execution, k), v, rtol=0, atol=0)


def test_progress_objective_does_not_reward_overspeed():
    from bicycle_sim.control.pedaling_mpc import progress_cost

    s = PedalingMpcSettings()
    costs = progress_cost(torch.tensor([-1.0, 0.0, 1.0, 2.0, 4.0]), torch.tensor(1.0), s)
    assert costs[0] > costs[1] > costs[2]
    assert costs[2] == costs[3] == costs[4] == 0


def test_surface_contacts_exclude_wrong_foot_underside_and_edge():
    from bicycle_sim.control.pedaling_contact import surface_contact_loads

    # Sole0/pedal2: top face and downward force. Other contacts are invalid.
    geom = torch.tensor([[0, 2], [1, 2], [0, 2], [0, 2], [0, 2]])
    position = torch.tensor(
        [[0.1, 0, 0.01], [0.1, 0, 0.01], [0.1, 0, -0.01], [0.3, 0, 0.01], [0.1, 0, 0.01]]
    )
    frame = torch.tensor([[[0.0, 0, -1], [1, 0, 0], [0, -1, 0]]]).expand(5, -1, -1).clone()
    frame[-1, 0] *= -1  # Upward force cannot count as pressing the top surface.
    loads, torque = surface_contact_loads(
        geom=geom,
        frame=frame,
        position=position,
        force=torch.tensor([[10.0, 0, 0, 0, 0, 0]]).expand(5, -1),
        slots=torch.zeros(5, dtype=torch.long),
        valid=torch.ones(5, dtype=torch.bool),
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
    )
    torch.testing.assert_close(loads, torch.tensor([[10.0, 0]]))
    torch.testing.assert_close(torque, torch.tensor([[1.0, 0]]))


def test_loss_timers_cross_control_boundaries_but_allow_alternating_load():
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor

    s = PedalingMpcSettings()
    monitor = PedalingContactMonitor(2, "cpu", s)
    common = {
        "torques": torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
        "speed": torch.tensor([2.0, 2.0]),
        "foot_error_m": torch.zeros(2, 2),
        "hand_opposed": torch.ones(2, 2, dtype=torch.bool),
        "dt": 0.002,
    }
    # World0 alternates load; world1 loses both feet across multiple control steps.
    for step in range(3):
        monitor.begin_step()
        for substep in range(10):
            loads = torch.tensor([[20.0, 0.0], [0.0, 0.0]])
            if (step * 10 + substep) % 2:
                loads[0] = loads[0].flip(0)
            monitor.record(loads=loads, **common)
    assert not monitor.failed[0] and monitor.failed[1]
    assert monitor.both_unloaded_s[1] > s.max_both_unloaded_s
    clone = PedalingContactMonitor(4, "cpu", s)
    source = PedalingContactMonitor(1, "cpu", s)
    source.both_unloaded_s.fill_(0.03)
    clone.reset(source)
    torch.testing.assert_close(clone.both_unloaded_s, torch.full((4,), 0.03))


def test_substep_monitor_keeps_positive_and_negative_work_separate():
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor

    monitor = PedalingContactMonitor(1, "cpu", PedalingMpcSettings(), measure_work=True)
    common = {
        "loads": torch.ones(1, 2) * 20,
        "speed": torch.ones(1) * 2,
        "foot_error_m": torch.zeros(1, 2),
        "hand_opposed": torch.ones(1, 2, dtype=torch.bool),
        "dt": 0.002,
    }
    monitor.record(torques=torch.tensor([[3.0, 1.0]]), **common)
    monitor.record(torques=torch.tensor([[-1.0, -2.0]]), **common)
    metrics = monitor.metrics()
    torch.testing.assert_close(metrics["correct_foot_work_J"], torch.tensor([[0.008, -0.004]]))
    assert metrics["correct_foot_positive_work_J"].sum() > 0
    assert metrics["correct_foot_negative_work_J"].sum() > 0


def test_demo_gate_rejects_historical_endpoint_only_data():
    rows = demo_rows()
    for row in rows:
        del row["correct_foot_loaded_fraction"]
    result = qualify_episode(rows, PedalingMpcSettings(), 0.02)
    assert not result["qualified_demonstration"]
    assert not result["contact_constraints_satisfied"]


def test_native_rollout_ignores_retired_work_weights_and_preserves_contact_costs(stand):
    from bicycle_sim.control.pedaling_mpc import PedalingSamplingMpc
    from bicycle_sim.control.pedaling_native_audit import NativeBatch, NativeClone

    settings = PedalingMpcSettings(
        candidates=4,
        horizon_steps=4,
        knots=2,
        execute_steps=1,
        iterations=1,
        foot_power_weight=1000,
        negative_foot_power_weight=1000,
    )
    execution, rollout = NativeBatch(CFG, stand, 1), NativeBatch(CFG, stand, 4)
    planner = PedalingSamplingMpc(execution, rollout, settings, clone_factory=NativeClone)
    planner.clone.capture()
    actions = torch.zeros(4, 4, 35)
    before = planner.evaluate(actions)
    assert not any("work" in k or "power" in k for k in planner.last_evaluation)
    terms = planner.last_evaluation["cost_terms"]
    assert {"speed", "reverse_speed", "foot_load", "hand_opposition"} <= terms.keys()
    assert not any("work" in k or "power" in k for k in terms)
    planner.settings = replace(settings, foot_power_weight=0, negative_foot_power_weight=0)
    torch.testing.assert_close(planner.evaluate(actions), before)
    assert not any("work" in k or "power" in k for k in planner.candidate_diagnostics(0))
    assert not any("work" in k or "power" in k for k in planner.feasibility_summary(before))


def test_repeatability_is_independent_of_hold_feasibility():
    from bicycle_sim.control.pedaling_mpc import repeated_rollout_diagnostics

    # A hold can fail a contact constraint identically on both restored worlds.
    first = {
        "raw_cost": torch.tensor([1.2, 1.4]),
        "predicted_phases": torch.tensor([[0.1, 0.1], [0.2, 0.2]]),
        "rejections": {"terminal_foot_position": torch.tensor([True, False])},
    }
    second = {
        key: value.clone() if torch.is_tensor(value) else {k: v.clone() for k, v in value.items()}
        for key, value in first.items()
    }
    assert repeated_rollout_diagnostics(first, second)["repeated_rollouts_agree"]
    # Masking both costs with infinity must not hide a repeatability error.
    second["raw_cost"][0] += 0.02
    report = repeated_rollout_diagnostics(first, second)
    assert not report["repeated_cost_agrees"] and not report["repeated_rollouts_agree"]


@pytest.mark.parametrize("mismatch", ["phase", "constraint", "nan"])
def test_repeatability_reports_dynamics_constraint_and_nonfinite_mismatches(mismatch):
    from bicycle_sim.control.pedaling_mpc import repeated_rollout_diagnostics

    first = {
        "raw_cost": torch.tensor([1.0]),
        "predicted_phases": torch.tensor([[0.1], [0.2]]),
        "rejections": {"hand_ungrasped": torch.tensor([False])},
    }
    second = {
        "raw_cost": first["raw_cost"].clone(),
        "predicted_phases": first["predicted_phases"].clone(),
        "rejections": {"hand_ungrasped": first["rejections"]["hand_ungrasped"].clone()},
    }
    if mismatch == "phase":
        second["predicted_phases"][1] += 0.01
    elif mismatch == "constraint":
        second["rejections"]["hand_ungrasped"][0] = True
    else:
        first["raw_cost"][0] = second["raw_cost"][0] = float("nan")
    assert not repeated_rollout_diagnostics(first, second)["repeated_rollouts_agree"]


def startup_repeatability_pair():
    # Match the failing four-step GPU smoke: tiny phase variation becomes a
    # 100x larger progress-cost variation at the 0.02 rad denominator floor.
    phase = torch.tensor([0.0042297244])
    first_progress = 2 * (1 - phase / 0.02)
    second_phase = phase - 2.8759241e-6
    second_progress = 2 * (1 - second_phase / 0.02)
    runs = []
    for q, progress in ((phase, first_progress), (second_phase, second_progress)):
        other = torch.tensor([0.0035888])
        runs.append(
            {
                "raw_cost": other + progress,
                "cost_terms": {"progress": progress, "speed": other},
                "predicted_phases": torch.stack((phase / 2, q)),
                "progress_cost_phase_sensitivity": torch.tensor([100.0]),
                "rejections": {"contact_failure": torch.tensor([False])},
            }
        )
    return runs


def test_startup_repeatability_accepts_phase_amplification_without_relaxing_trajectory():
    from bicycle_sim.control.pedaling_mpc import repeated_rollout_diagnostics

    first, second = startup_repeatability_pair()
    assert not torch.isclose(first["raw_cost"], second["raw_cost"], atol=1e-4, rtol=1e-4).all()
    report = repeated_rollout_diagnostics(first, second)
    assert report["repeated_rollouts_agree"]
    assert not report["repeated_raw_cost_agrees"]
    assert report["repeated_nonprogress_cost_agrees"]
    assert report["repeated_progress_cost_max_allowance"] == pytest.approx(0.00028759, abs=1e-7)


@pytest.mark.parametrize("origin", [0.0, 2 * np.pi / 3, 20 * np.pi, 1000.0])
@pytest.mark.parametrize("phase_error,expected", [(4.5438879e-5, True), (2e-4, False)])
def test_repeatability_phase_bound_is_independent_of_crank_origin(origin, phase_error, expected):
    from bicycle_sim.control.pedaling_mpc import repeated_rollout_diagnostics

    # Reproduce the zero-phase startup scale: 4.54e-5 rad of GPU variation
    # changes progress cost by about .00454, but no contact decision changes.
    runs = []
    for progress in (0.0017661288, 0.0017661288 - phase_error):
        progress = torch.tensor([progress], dtype=torch.float64)
        other = torch.tensor([0.0493], dtype=torch.float64)
        cost = 2 * (1 - progress / 0.02)
        runs.append(
            {
                "raw_cost": cost + other,
                "cost_terms": {"progress": cost, "other": other},
                "progress_cost_phase_sensitivity": torch.tensor([100.0], dtype=torch.float64),
                "predicted_phases": torch.stack(
                    (torch.tensor([0.001], dtype=torch.float64), progress)
                )
                + origin,
                "rejections": {"contact_failure": torch.tensor([False])},
            }
        )
    report = repeated_rollout_diagnostics(*runs)
    assert report["repeated_crank_phase_agrees"] is expected
    assert report["repeated_rollouts_agree"] is expected
    assert report["repeated_comparison_tolerances"]["crank_phase_rtol"] == 0


def test_nonfinite_phase_is_never_a_repeatability_match():
    from bicycle_sim.control.pedaling_mpc import repeated_rollout_diagnostics

    first, second = startup_repeatability_pair()
    first["predicted_phases"][0] = float("inf")
    second["predicted_phases"][0] = float("inf")
    assert not repeated_rollout_diagnostics(first, second)["repeated_crank_phase_agrees"]


def test_gpu_restore_clears_scratch_then_restores_source_warmstart(monkeypatch):
    import sys

    from bicycle_sim.control.pedaling_mpc import GpuPlanningClone

    calls = []
    sim = SimpleNamespace(
        wp_model=object(), wp_data=object(), data=SimpleNamespace(overflow=torch.ones(1))
    )

    def reset():
        calls.append("reset")
        sim.warmstart = 0

    def forward():
        calls.append("forward")
        sim.warmstart = 99

    def set_state(*args):
        calls.append("set_state")
        sim.warmstart = 42

    sim.reset, sim.forward = reset, forward
    target = SimpleNamespace(sim=sim, offset=torch.zeros(4, 14))
    clone = GpuPlanningClone.__new__(GpuPlanningClone)
    clone.target, clone.target_state, clone.sig = target, object(), 1
    clone.python_state, clone.speed_state, clone.clock = (
        {"offset": torch.full((1, 14), 0.02)},
        {},
        123,
    )
    monkeypatch.setitem(sys.modules, "mujoco_warp", SimpleNamespace(set_state=set_state))
    clone.restore()
    assert calls == ["reset", "set_state", "forward", "set_state"]
    assert sim.warmstart == 42
    assert target.training_transitions == 123
    assert not sim.data.overflow.any()
    torch.testing.assert_close(target.offset, torch.full((4, 14), 0.02))


@pytest.mark.parametrize("mismatch", ["other_cost", "progress_cost", "sensitivity", "phase", "nan"])
def test_phase_sensitive_cost_gate_still_rejects_real_mismatches(mismatch):
    from bicycle_sim.control.pedaling_mpc import repeated_rollout_diagnostics

    first, second = startup_repeatability_pair()
    if mismatch == "other_cost":
        # Even a cancellation that leaves total cost unchanged must fail.
        second["cost_terms"]["speed"] += 0.01
        second["cost_terms"]["progress"] -= 0.01
    elif mismatch == "progress_cost":
        second["cost_terms"]["progress"] += 0.01
        second["raw_cost"] += 0.01
    elif mismatch == "sensitivity":
        second["progress_cost_phase_sensitivity"] *= 2
    elif mismatch == "phase":
        second["predicted_phases"][-1] += 0.01
    else:
        first["cost_terms"]["speed"][0] = second["cost_terms"]["speed"][0] = float("nan")
    report = repeated_rollout_diagnostics(first, second)
    assert not report["repeated_rollouts_agree"]
    if mismatch == "other_cost":
        assert not report["repeated_nonprogress_cost_agrees"]
    elif mismatch == "phase":
        assert not report["repeated_crank_phase_agrees"]


def test_structured_reference_respects_rate_limits_and_preserves_execution(seed_env, stand):
    from bicycle_sim.control.pedaling_proposals import structured_action_sequences
    from bicycle_sim.rl.rider_gpu_env import phase_reference

    env = seed_env
    env.q[0, env.crank_q] = 3.8
    env.v = torch.zeros(1, stand[0].nv)
    env.spins = torch.tensor([int(stand[0].joint("crank_spin").dofadr[0])])
    env.leg_target[0] = phase_reference(env.q[0, env.crank_q], env.maps["leg_table"])
    env.leg_target[0, 3] += 0.06
    before_q, before_target = env.q.clone(), env.leg_target.clone()
    actions = structured_action_sequences(
        env, PedalingMpcSettings(), 64, torch.zeros(3, 9), hold_actions(env)
    )
    target = env.leg_target.expand(3, -1).clone()
    for t in range(64):
        updated = rate_position_targets(
            target, actions[:, t, 20:32], env.leg_limits, env.cfg["leg_target_rate_rad_s"], env.dt
        )
        assert (updated - target).abs().max() <= env.cfg["leg_target_rate_rad_s"] * env.dt + 1e-6
        assert torch.all(updated >= env.leg_limits[:, 0]) and torch.all(
            updated <= env.leg_limits[:, 1]
        )
        target = updated
    assert torch.isfinite(actions).all() and actions.abs().max() <= 1
    torch.testing.assert_close(env.q, before_q, atol=0, rtol=0)
    torch.testing.assert_close(env.leg_target, before_target, atol=0, rtol=0)


def test_structured_anchors_survive_cem_and_remaining_samples_search_every_action(seed_env, stand):
    from bicycle_sim.control.pedaling_proposals import decode_parameters, sample_structured

    env, s = seed_env, PedalingMpcSettings()
    env.v = torch.zeros(1, stand[0].nv)
    env.spins = torch.tensor([int(stand[0].joint("crank_spin").dofadr[0])])
    noise = torch.full((s.knots, 35), 0.1)
    args = (env, s, 32, 24, torch.full((9,), 2.0), torch.ones(9), noise, hold_actions(env))
    parameters, actions = sample_structured(*args, torch.Generator().manual_seed(123))
    again, repeated = sample_structured(*args, torch.Generator().manual_seed(123))
    torch.testing.assert_close(parameters, again, atol=0, rtol=0)
    torch.testing.assert_close(actions, repeated, atol=0, rtol=0)
    decoded = decode_parameters(parameters, s)
    torch.testing.assert_close(
        decoded["speed_fractions"][2:14, 0],
        torch.tensor([0.35] * 3 + [0.60] * 3 + [0.85] * 3 + [1.10] * 3),
    )
    torch.testing.assert_close(
        decoded["phase_lead_rad"][2:14], torch.tensor([0.0, 0.08, 0.16] * 4), atol=1e-7, rtol=1e-6
    )
    assert (actions[14:].std(dim=(0, 1)) > 0).all()
    assert not torch.allclose(actions[2, :, 20:32], actions[11, :, 20:32])


def test_structured_elites_exclude_invalid_paths_and_keep_search_variance():
    from bicycle_sim.control.pedaling_proposals import update_parameter_elites

    s = replace(PedalingMpcSettings(), smoothing=0)
    parameters = torch.stack((torch.zeros(9), torch.full((9,), 2.0), torch.full((9,), 100.0)))
    mean, std = torch.zeros(9), torch.ones(9)
    updated, spread = update_parameter_elites(
        parameters, torch.tensor([2.0, 1.0, torch.inf]), mean, std, s
    )
    torch.testing.assert_close(updated, torch.ones(9))
    assert (spread >= s.minimum_std_fraction).all()
    unchanged, original_spread = update_parameter_elites(
        parameters, torch.full((3,), torch.inf), mean, std, s
    )
    torch.testing.assert_close(unchanged, mean)
    torch.testing.assert_close(original_spread, std)


@pytest.mark.parametrize("remaining_steps", [1000, 4])
def test_native_mixed_planner_reports_cost_identity_and_preserves_execution(stand, remaining_steps):
    from bicycle_sim.cli.audit_pedaling_mpc import make_probe

    m, q, ctrl, maps = stand
    settings = replace(PedalingMpcSettings(), candidates=8, horizon_steps=8, iterations=2)
    track = {
        "time_s": np.array([0.0]),
        "action": np.zeros((1, 35)),
        "qpos": q[None].copy(),
        "qvel": np.zeros((1, m.nv)),
        "leg_executed_target_rad": ctrl[maps["leg_act"]][None].copy(),
        "max_both_unloaded_s": np.zeros(1),
        "max_each_unloaded_s": np.zeros((1, 2)),
        "max_hand_ungrasped_s": np.zeros((1, 2)),
    }
    planner = make_probe(CFG, settings, stand, track, 0.0, 42)
    planner.execution.length.fill_(planner.execution.max_steps - remaining_steps)
    before_q, before_target = planner.execution.q.clone(), planner.execution.leg_target.clone()
    actions, report = planner.plan()
    assert actions.shape == (4, 35)
    assert report["horizon_steps"] == min(settings.horizon_steps, remaining_steps)
    for iteration in report["iterations"]:
        assert sum(row["candidates"] for row in iteration["family_feasibility"].values()) == 8
        assert iteration["structured_nominal_diagnostics"] is not None
        for key in ("seed_diagnostics", "hold_diagnostics", "best_diagnostics"):
            diagnostic = iteration[key]
            assert sum(diagnostic["cost_terms"].values()) == pytest.approx(
                diagnostic["raw_cost"], abs=2e-6, rel=2e-6
            )
    assert report["best_candidate_origin"] in (
        "warm",
        "kinematic",
        "hold",
        "structured",
        "residual",
    )
    torch.testing.assert_close(planner.execution.q, before_q, atol=0, rtol=0)
    torch.testing.assert_close(planner.execution.leg_target, before_target, atol=0, rtol=0)
    assert not planner.execution.sim.data.actuator_force[:, planner.execution.crank_act].any()


def test_native_probe_reconstructs_recorded_full_body_controller_targets(stand):
    from bicycle_sim.cli.audit_pedaling_mpc import make_probe
    from bicycle_sim.control.pedaling_native_audit import NativeBatch

    source = NativeBatch(CFG, stand, 1)
    records = []
    action = torch.linspace(-0.2, 0.2, 35)[None]
    for step in range(5):
        if step:
            source.step(action)
        records.append(
            {
                "time_s": step * source.dt,
                "action": action[0].numpy().copy() if step else np.zeros(35),
                "qpos": source.q[0].numpy().copy(),
                "qvel": source.v[0].numpy().copy(),
                "leg_executed_target_rad": source.leg_target[0].numpy().copy(),
                "max_both_unloaded_s": 0.0,
                "max_each_unloaded_s": np.zeros(2),
                "max_hand_ungrasped_s": np.zeros(2),
            }
        )
    track = {key: np.array([row[key] for row in records]) for key in records[0]}
    settings = replace(PedalingMpcSettings(), candidates=4, horizon_steps=4)
    restored = make_probe(CFG, settings, stand, track, 0.08, 42).execution
    for name in ("q", "v", "offset", "closure", "leg_target", "waist_offset", "previous", "length"):
        torch.testing.assert_close(getattr(restored, name), getattr(source, name), rtol=0, atol=0)
    np.testing.assert_allclose(restored.data[0].ctrl, source.data[0].ctrl, rtol=0, atol=1e-7)


def test_substep_contact_read_keeps_forces_and_grips_without_boundary_summaries(monkeypatch):
    import mujoco_warp as mjwarp

    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    summaries = []
    env = SimpleNamespace(
        _forces=torch.zeros(4, 6),
        _contact_ids_wp=None,
        _forces_wp=None,
        _contact_slots=torch.arange(4),
        grips=[3, 4],
        finger_lut=torch.tensor([0, 4, -1, -1, -1, -1, -1]),
        finger_forces=torch.zeros(2, 6),
        num_envs=2,
        whole_body=True,
        m=SimpleNamespace(ngeom=7),
        sim=SimpleNamespace(
            wp_model=None,
            wp_data=None,
            data=SimpleNamespace(
                contact=SimpleNamespace(
                    geom=torch.tensor([[3, 0], [4, 1], [0, 5], [5, 6]]),
                    worldid=torch.tensor([0, 1, 0, 1]),
                ),
                nacon=torch.tensor([4]),
            ),
        ),
        update_support_contacts=lambda *_: summaries.append("support"),
        update_wheel_contacts=lambda *_: summaries.append("wheel"),
    )

    def read_forces(*_):
        env._forces[:, 0] = torch.tensor([4.0, 7.0, 11.0, 13.0])

    monkeypatch.setattr(mjwarp, "contact_force", read_forces)
    RiderGpuEnv.update_finger_contacts(env)
    expected_grips, expected_forces = env.finger_forces.clone(), env._forces.clone()
    assert summaries == ["support", "wheel"]
    assert expected_grips[0, 0] == 4 and expected_grips[1, 4] == 7
    summaries.clear()
    RiderGpuEnv.update_finger_contacts(env, include_support_metrics=False)
    assert summaries == []
    torch.testing.assert_close(env.finger_forces, expected_grips, rtol=0, atol=0)
    torch.testing.assert_close(env._forces, expected_forces, rtol=0, atol=0)


@pytest.mark.parametrize("source", [None, "assistance", "motor", "cartesian", "generalized"])
def test_combined_unassisted_guard_checks_every_source(source):
    from bicycle_sim.control.pedaling_mpc import require_unassisted

    env = SimpleNamespace(
        assistance=torch.zeros(2),
        crank_act=0,
        sim=SimpleNamespace(
            data=SimpleNamespace(
                actuator_force=torch.zeros(2, 1),
                xfrc_applied=torch.zeros(2, 3, 6),
                qfrc_applied=torch.zeros(2, 4),
            )
        ),
    )
    if source is not None:
        buffer = {
            "assistance": env.assistance,
            "motor": env.sim.data.actuator_force,
            "cartesian": env.sim.data.xfrc_applied,
            "generalized": env.sim.data.qfrc_applied,
        }[source]
        buffer.flatten()[-1] = -0.01
        with pytest.raises(RuntimeError, match="assistance or an applied external wrench"):
            require_unassisted(env)
    else:
        require_unassisted(env)
