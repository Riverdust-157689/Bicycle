"""Collect actual fixed-stand pedaling transitions using GPU sampling MPC.

The teacher proposes around a kinematic plan, evaluates candidate actions in
cloned contact dynamics, and executes only a tested prefix in a separate world.
Failed attempts are preserved, but explicitly excluded from qualified demos.
"""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, validate_planning_environment


def qualify_episode(rows, settings, dt):
    if not rows:
        return {"qualified_demonstration": False, "reason": "no_executed_transitions"}
    duration = len(rows) * dt
    first, last = rows[0], rows[-1]
    turns = float((last["crank_after_rad"] - first["crank_before_rad"]) / (2 * math.pi))
    contact_metrics_present = all(
        "correct_foot_loaded_fraction" in r
        and "hand_opposed_substep_fraction" in r
        and "contact_constraint_failure" in r
        for r in rows
    )
    correct_feet = np.mean(
        [r.get("correct_foot_loaded_fraction", np.zeros(2)) for r in rows], axis=0
    )
    correct_grasp = np.mean(
        [r.get("hand_opposed_substep_fraction", np.zeros(2)) for r in rows], axis=0
    )
    contact_safe = contact_metrics_present and not any(
        r.get("contact_constraint_failure", True) for r in rows
    )
    forward = float(np.mean([r["crank_speed_rad_s"] > 0.2 for r in rows]))
    hands = float(np.mean([np.all(r["hand_region"] >= 1 - 1e-6) for r in rows]))
    grasp = float(np.mean([np.all(r["hand_opposition"]) for r in rows]))
    feet = np.mean([r["foot_normal_N"] > 1 for r in rows], axis=0)
    max_motor = float(max(abs(r["motor_torque_Nm"]) for r in rows))
    complete = not any(r["terminated"] for r in rows)
    gates = {
        "physical_safety": complete,
        "contact_constraints": contact_safe,
        "duration": duration >= settings.min_demo_seconds - 1e-6,
        "net_turns": turns >= settings.min_demo_net_turns,
        "correct_surface_load": bool(
            np.all(correct_feet >= settings.min_demo_each_foot_loaded_fraction)
        ),
        "substep_hand_opposition": bool(
            np.all(correct_grasp >= settings.min_demo_both_hands_opposed_fraction)
        ),
        "forward_rotation": forward >= settings.min_demo_forward_fraction,
        "hand_regions": hands >= settings.min_demo_hand_region_fraction,
        "hand_opposition": grasp >= settings.min_demo_both_hands_opposed_fraction,
        "raw_foot_load": bool(np.all(feet >= settings.min_demo_each_foot_loaded_fraction)),
        "zero_crank_motor": max_motor < 1e-6,
    }
    qualified = all(gates.values())
    return {
        "qualified_demonstration": bool(qualified),
        "failed_gates": [key for key, passed in gates.items() if not passed],
        "duration_s": duration,
        "net_crank_turns": turns,
        "work_is_acceptance_gate": False,
        "each_correct_foot_loaded_fraction": correct_feet.tolist(),
        "each_hand_opposed_substep_fraction": correct_grasp.tolist(),
        "contact_constraints_satisfied": bool(contact_safe),
        "forward_rotation_fraction": forward,
        "both_hands_in_region_fraction": hands,
        "both_hands_opposed_fraction": grasp,
        "each_foot_loaded_fraction": feet.tolist(),
        "max_crank_motor_torque_Nm": max_motor,
        "physical_failure": not complete,
    }


def save_collection(
    output, frames, transitions, reports, plans, *, finished, stop_reason, settings, dt
):
    """Save partial data too. Only complete, qualified episodes get usable labels."""
    reports = [
        {**r, "qualified_demonstration": bool(finished and r["qualified_demonstration"])}
        for r in reports
    ]
    if frames:
        np.savez_compressed(
            output / "trajectory.npz", **{k: np.asarray([r[k] for r in frames]) for k in frames[0]}
        )
    if transitions:
        qualified = {r["episode_id"] for r in reports if r["qualified_demonstration"]}
        np.savez_compressed(
            output / "demonstrations.npz",
            **{
                **{k: np.asarray([r[k] for r in transitions]) for k in transitions[0]},
                "qualified_demonstration": np.asarray(
                    [finished and r["episode_id"] in qualified for r in transitions], dtype=bool
                ),
            },
        )
    (output / "results.json").write_text(
        json.dumps(
            {
                "finished": finished,
                "stop_reason": stop_reason,
                "episodes": reports,
                "executed_transitions": len(transitions),
                "qualified_episodes": sum(bool(r["qualified_demonstration"]) for r in reports)
                if finished
                else 0,
                "qualified_transitions": sum(
                    r["episode_id"]
                    in {e["episode_id"] for e in reports if e["qualified_demonstration"]}
                    for r in transitions
                )
                if finished
                else 0,
                "control_dt_s": dt,
                "qualification_settings": {
                    k: v
                    for k, v in asdict(settings).items()
                    if k.startswith(("min_demo_", "max_", "terminal_")) and "work" not in k
                },
                "contact_work_statistics": False,
                "contact_work_reward": False,
                "planner_evaluation_version": 4,
                "free_riding_success": False,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    (output / "plans.json").write_text(json.dumps(plans, indent=2, allow_nan=False) + "\n")


def capture_frame(env, episode, *, terminated=False, truncated=False, contact_metrics=None):
    import torch

    from bicycle_sim.rl.pedaling_load import wheel_load_record

    state = env.contact_geometry.measure(
        env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
    )
    R, velocity, omega = env.state()
    values = {
        "qpos": env.q[0],
        "qvel": env.v[0],
        "action": env.previous[0],
        "support_normal_force_N": env.support_forces[0],
        "finger_normal_force_N": env.finger_forces[0],
        "d_hand_region_score": state["hand_region"][0],
        "d_foot_pose_quality": state["foot_pose"][0],
        "d_grasp_pose_quality": state["hand_pose"][0],
        "leg_executed_target_rad": env.leg_target[0],
        "pedal_joint_angle_rad": env.q[0, env.maps["pedal_q"]],
        "pedal_joint_velocity_rad_s": env.v[0, env.maps["pedal_v"]],
        "crank_speed_rad_s": env.v[0, env.spins[0]],
        "crank_assistance": env.assistance[0],
        "motor_torque_Nm": env.sim.data.actuator_force[0, env.crank_act],
        "motor_power_W": env.sim.data.actuator_force[0, env.crank_act] * env.v[0, env.spins[0]],
        "foot_to_crank_torque_Nm": env.pedal_torque[0],
        "roll_rad": torch.atan2(R[0, 2, 1], R[0, 2, 2]),
        "roll_rate_rad_s": omega[0, 0],
        "speed_mps": velocity[0, 0],
        "actual_steer_rad": env.q[0, env.steer_q],
        **{k: v[0] for k, v in wheel_load_record(env).items()},
    }
    if contact_metrics is not None:
        values.update({key: value[0] for key, value in contact_metrics.items()})
    return {
        **{k: v.detach().cpu().numpy().copy() for k, v in values.items()},
        "episode_id": episode,
        "time_s": float(env.length[0]) * env.dt,
        "desired_steer_rad": float("nan"),
        "terminated": terminated,
        "truncated": truncated,
    }


def run_collection(args, cfg, settings):
    import mujoco
    import torch

    from bicycle_sim.control.pedaling_mpc import PedalingSamplingMpc, require_unassisted
    from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    setup_started = time.monotonic()
    execution = RiderGpuEnv({**cfg, "num_envs": 1}, device=args.device)
    rollout = RiderGpuEnv({**cfg, "num_envs": settings.candidates}, device=args.device)
    if execution.num_actions != 35 or execution.num_observations != 207:
        raise RuntimeError("Teacher must preserve the 35-action/207-observation interface")
    if args.steps > execution.max_steps:
        raise ValueError("--steps must not exceed the configured episode horizon")
    mujoco.mj_saveLastXML(str(args.output / "scene.xml"), execution.m)
    frames, transitions, reports, plans = [], [], [], []
    finished, stop_reason = False, "interrupted"
    planner = PedalingSamplingMpc(execution, rollout, settings, seed=args.seed)
    for monitor in (planner.execution_contacts, planner.rollout_contacts):
        monitor.include_support_metrics = args.full_substep_metrics
    contact_keys = planner.execution_contacts.metrics().keys()
    stage = "setup"
    started = time.monotonic()
    setup_seconds = started - setup_started
    execution_recording_seconds = 0.0
    try:
        if args.smoke:
            stage = "clone_check"
            try:
                planner.check_clone_consistency()
            finally:
                (args.output / "clone_check.json").write_text(
                    json.dumps(planner.last_clone_check, indent=2) + "\n"
                )
        for episode in range(args.episodes):
            execution.sim.reset()
            execution.reset(torch.arange(1, device=args.device))
            planner.warm_actions = None
            planner.warm_parameters = None
            planner.execution_contacts.reset()
            frames.append(
                capture_frame(
                    execution, episode, contact_metrics=planner.execution_contacts.metrics()
                )
            )
            episode_rows = []
            halted = False
            while int(execution.length[0]) < args.steps:
                stage = "candidate_rollout"
                plan_started = time.monotonic()
                actions, plan = planner.plan()
                plan["planning_wall_seconds"] = time.monotonic() - plan_started
                plans.append({"episode_id": episode, "step": int(execution.length[0]), **plan})
                if actions is None:
                    stop_reason = plan["reason"]
                    halted = True
                    break
                count = min(len(actions), args.steps - int(execution.length[0]))
                execution_started = time.monotonic()
                for prefix_step, action in enumerate(actions[:count]):
                    observation = execution.observe()[0].cpu().numpy().copy()
                    q_before = execution.q[0].cpu().numpy().copy()
                    v_before = execution.v[0].cpu().numpy().copy()
                    leg_before = execution.leg_target[0].cpu().numpy().copy()
                    stage = "execution"
                    next_obs, _, terminated, truncated, info = planner.execute(action[None])
                    require_unassisted(execution)
                    frame = capture_frame(
                        execution,
                        episode,
                        terminated=bool(terminated[0, 0]),
                        truncated=bool(truncated[0, 0]),
                        contact_metrics={key: info[key] for key in contact_keys},
                    )
                    frames.append(frame)
                    transition = {
                        "episode_id": episode,
                        "step": int(execution.length[0]) - 1,
                        "observations": observation,
                        "actions": action.cpu().numpy().copy(),
                        "next_observations": next_obs[0].cpu().numpy().copy(),
                        "qpos_before": q_before,
                        "qvel_before": v_before,
                        "qpos_after": frame["qpos"],
                        "qvel_after": frame["qvel"],
                        "leg_target_before": leg_before,
                        "leg_target_after": frame["leg_executed_target_rad"],
                        "crank_before_rad": float(q_before[execution.crank_q]),
                        "crank_after_rad": float(frame["qpos"][execution.crank_q]),
                        "crank_speed_rad_s": float(info["crank_speed_rad_s"][0]),
                        "foot_normal_N": frame["support_normal_force_N"][1:],
                        "hand_region": frame["d_hand_region_score"],
                        "hand_opposition": (
                            (frame["finger_normal_force_N"].reshape(2, 3)[:, 0] > 0.5)
                            & (frame["finger_normal_force_N"].reshape(2, 3)[:, 1:] > 0.5).any(-1)
                        ),
                        "motor_torque_Nm": float(frame["motor_torque_Nm"]),
                        "terminated": bool(terminated[0, 0]),
                        "truncated": bool(truncated[0, 0]),
                        "prediction_error_crank_rad": float(frame["qpos"][execution.crank_q])
                        - plan["predicted_execution_crank_rad"][prefix_step],
                        **{
                            key: value[0].detach().cpu().numpy().copy()
                            for key, value in info.items()
                            if key in contact_keys
                        },
                    }
                    transitions.append(transition)
                    episode_rows.append(transition)
                    if transition["contact_constraint_failure"]:
                        stop_reason = "execution_contact_constraint_failed"
                        halted = True
                        break
                    if transition["terminated"] or transition["truncated"]:
                        halted = True
                        break
                execution_recording_seconds += time.monotonic() - execution_started
                if args.progress_every and len(plans) % args.progress_every == 0:
                    print(
                        json.dumps(
                            {
                                "episode": episode,
                                "time_s": float(execution.length[0]) * execution.dt,
                                "net_turns": (
                                    float(execution.q[0, execution.crank_q])
                                    - float(execution.q0[execution.crank_q])
                                )
                                / (2 * math.pi),
                                "wall_seconds": round(time.monotonic() - started, 1),
                                "best_cost": plan.get("best_cost"),
                            }
                        ),
                        flush=True,
                    )
                if halted:
                    break
            report = qualify_episode(episode_rows, settings, execution.dt)
            # A planning failure is an incomplete attempt, even if an earlier prefix looked good.
            report.update(
                episode_id=episode, requested_steps_completed=len(episode_rows) == args.steps
            )
            if len(episode_rows) < args.steps:
                report["qualified_demonstration"] = False
                report.setdefault("failed_gates", []).append("requested_steps_incomplete")
            reports.append(report)
            print(json.dumps(report), flush=True)
            if stop_reason in ("all_candidates_failed", "execution_contact_constraint_failed"):
                break
        finished = len(reports) == args.episodes and stop_reason not in (
            "all_candidates_failed",
            "execution_contact_constraint_failed",
        )
        if finished:
            stop_reason = "requested_collection_complete"
    except RiderPhysicsError as exc:
        stop_reason = "physics_failure"
        (args.output / "physics_failure.json").write_text(
            json.dumps({"stage": stage, **exc.report}, indent=2) + "\n"
        )
        np.savez_compressed(
            args.output / "physics_failure_states.npz",
            **{k: v.detach().cpu().numpy() for k, v in exc.states.items()},
        )
        raise
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        raise
    except Exception as exc:
        stop_reason = "collection_error"
        (args.output / "collection_error.json").write_text(
            json.dumps({"stage": stage, "type": type(exc).__name__, "message": str(exc)}, indent=2)
            + "\n"
        )
        raise
    finally:
        collection_seconds = time.monotonic() - started
        saving_started = time.monotonic()
        save_collection(
            args.output,
            frames,
            transitions,
            reports,
            plans,
            finished=finished,
            stop_reason=stop_reason,
            settings=settings,
            dt=execution.dt,
        )
        planning_seconds = sum(plan.get("planning_wall_seconds", 0.0) for plan in plans)
        evaluation_rounds = sum(len(plan.get("iterations", [])) for plan in plans)
        # Wall timers include GPU waits within each phase. This is not a
        # CUDA kernel profile, and historical runs have no comparable timer.
        (args.output / "performance.json").write_text(
            json.dumps(
                {
                    "scope": "Host wall time including GPU waits; not kernel profiling",
                    "setup_wall_seconds": setup_seconds,
                    "collection_wall_seconds_excluding_setup_and_save": collection_seconds,
                    "planning_wall_seconds": planning_seconds,
                    "execution_and_recording_wall_seconds": execution_recording_seconds,
                    "save_wall_seconds": time.monotonic() - saving_started,
                    "plans": len(plans),
                    "mean_plan_wall_seconds": planning_seconds / len(plans) if plans else None,
                    "evaluation_rounds": evaluation_rounds,
                    "candidate_worlds_per_batch": settings.candidates,
                    "batched_candidate_physics_steps": sum(
                        len(plan.get("iterations", []))
                        * plan.get("horizon_steps", settings.horizon_steps)
                        * cfg["control_decimation"]
                        for plan in plans
                    ),
                    "executed_simulation_seconds": len(transitions) * execution.dt,
                    "rollout_simulation_cuda_graph": bool(rollout.sim.use_cuda_graph),
                    "device_name": torch.cuda.get_device_name(args.device),
                    "substep_support_summaries_skipped": not args.full_substep_metrics,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/rl/bicycle_d_stationary_trainer_ppo.json")
    )
    parser.add_argument(
        "--planner-config", type=Path, default=Path("configs/planning/d_pedaling_cem.json")
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=250, help="Control steps per episode, 250=5s")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--horizon-steps", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--execute-steps", type=int)
    parser.add_argument("--trainer-damping", type=float)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--full-substep-metrics",
        action="store_true",
        help="Timing baseline: also compute unused seat/all-foot/wheel summaries every physics substep",
    )
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    cfg["seed"] = args.seed
    settings_dict = json.loads(args.planner_config.read_text())
    for key in ("candidates", "horizon_steps", "iterations", "execute_steps"):
        value = getattr(args, key)
        if value is not None:
            settings_dict[key] = value
    if args.smoke:
        settings_dict.update(candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2)
        args.steps, args.episodes = 4, 1
    if args.steps < 1 or args.episodes < 1 or args.progress_every < 0:
        parser.error("steps/episodes must be positive; progress-every must be nonnegative")
    if args.trainer_damping is not None:
        if cfg.get("d_stationary_trainer") is None:
            parser.error("--trainer-damping requires a stationary trainer")
        cfg["d_stationary_trainer"]["crank_damping_Nm_s_rad"] = args.trainer_damping
    try:
        settings = PedalingMpcSettings(**settings_dict)
        validate_planning_environment(cfg)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new output directory")
    import torch

    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        parser.error("Requires visible CUDA; CPU fallback is not used")
    from bicycle_sim.rl.cuda_context import shared_cuda_stream

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "environment": {**cfg, "num_envs": 1},
        "planner": asdict(settings),
        "controller": "cem_sampling_mpc",
        "planner_evaluation_version": 3,
        "backend": "mjlab/MuJoCo-Warp",
        "learning": False,
        "hand_control_enabled": True,
        "whole_body_control": True,
        "leg_control_mode": "rate_position",
        "observe_pedal_joints": True,
        "record_env": 0,
        "record_all_envs": False,
        "seed": args.seed,
        "smoke_only": args.smoke,
        "full_substep_metrics": args.full_substep_metrics,
        "requested_episodes": args.episodes,
        "requested_steps_per_episode": args.steps,
        "num_actions": 35,
        "num_observations": 207,
        "execution_worlds": 1,
        "rollout_worlds": settings.candidates,
        "assistance": [
            "world-to-frame weld only; no robot connections",
            "zero crank/road motor torque",
        ],
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path("src/bicycle_sim").rglob("*.py"))
        },
        "reference_sha256": hashlib.sha256(
            Path(cfg["whole_body_reference_path"]).read_bytes()
        ).hexdigest(),
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    with shared_cuda_stream(args.device), torch.no_grad():
        finished = run_collection(args, cfg, settings)
    if not finished:
        parser.exit(
            1, "Collection stopped before completion; inspect results.json and plans.json.\n"
        )


if __name__ == "__main__":
    main()
