"""One budgeted zero-aid trajectory, seeded by a supported motion prior."""

import argparse
import json
import math
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.collect_supported_road_mpc import save_rows, write_json
from bicycle_sim.cli.evaluate_pedaling_il import frame
from bicycle_sim.control.arm_compliance import summarize_arm_diagnostics
from bicycle_sim.control.balance_mpc import unassisted_config
from bicycle_sim.control.lookup_balance import rolling_start_velocity
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    validate_planning_environment,
)
from bicycle_sim.control.pedaling_snapshot import capture_boundary, save_snapshot
from bicycle_sim.control.unassisted_joint_mpc import (
    PROTOCOL,
    CollectedMotionPrior,
    JointBalanceSettings,
    UnassistedJointMpc,
    qualify_joint_expert,
)
from bicycle_sim.rl.dppo_precision import precision_mode
from bicycle_sim.rl.pedaling_mixed import digest
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
from bicycle_sim.rl.riding_speed import validate_speed_objective

DEFAULT_SOURCE = Path("output/phase2/d_supported_steering_screen_1mps_v1_r1/straight")


def collect(args, cfg, built, settings, balance, prior, metadata, started):
    deadline = started + args.budget_seconds
    context = nullcontext()
    if args.backend == "gpu":
        from bicycle_sim.rl.cuda_context import shared_cuda_stream

        context = shared_cuda_stream(args.device)
    rows, frames, plans = [], [], []
    error, stage, planner, env = None, "environment", None, None
    physical_seconds = planning_seconds = 0.0
    with precision_mode("ieee"), context, torch.no_grad():
        torch.set_num_threads(1)
        try:
            if args.backend == "gpu":
                from bicycle_sim.control.transmission_audit import require_gpu_transmission_audit
                from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

                require_gpu_transmission_audit(cfg, args.device, args.output)
                env = RiderGpuEnv(cfg, device=args.device)
                rollout = RiderGpuEnv(cfg | {"num_envs": settings.candidates}, device=args.device)
                clone_factory = None
            else:
                from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
                from bicycle_sim.control.pedaling_native_audit import NativeClone

                env = NativePedalingIlEnv(cfg, built)
                rollout = NativePedalingIlEnv(cfg, built, worlds=settings.candidates)
                clone_factory = NativeClone
            if model_fingerprint(env.m) != model_fingerprint(built[0]):
                raise ValueError("Execution model differs from the recorded model")
            if time.monotonic() >= deadline:
                raise TimeoutError("Budget exhausted during environment construction")
            q, ctrl, _ = build_start(built, 0)
            velocity, _ = rolling_start_velocity(env.m, q, args.initial_speed_mps)
            install_start(env, q, ctrl, args.backend, initial_qvel=velocity)
            planner = UnassistedJointMpc(
                env,
                rollout,
                built,
                settings,
                balance,
                prior,
                seed=args.seed,
                clone_factory=clone_factory,
                require_repeatability=False,
            )
            planner.reset_feedback()
            steps = round(args.episode_seconds / env.dt)

            def capture(physical=False, truncated=False, hard=False):
                sample = frame(
                    env, planner.execution_contacts, terminated=physical, truncated=truncated
                )
                sample.pop("foot_to_crank_torque_Nm", None)
                sample.pop("correct_foot_mean_crank_torque_Nm", None)
                sample["legacy_reference_contact_flag"] = sample.pop("contact_constraint_failure")
                sample["hard_contact_failure"] = hard
                sample.update(
                    {
                        k: v[0].cpu().numpy().copy()
                        for k, v in planner.extra_execution_fields().items()
                    }
                )
                return sample

            frames.append(capture())
            save_snapshot(
                args.output / "start_state.npz",
                capture_boundary(env, planner.execution_contacts, args.backend),
            )
            stage = "clone_check"
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "initial_speed_mps": float(env.state()[1][0, 0]),
                        "crank_initial_speed_rad_s": float(env.v[0, env.spins[0]]),
                        "support_scale": 0,
                        "budget_remaining_s": max(0, deadline - time.monotonic()),
                    }
                ),
                flush=True,
            )
            planner.check_clone_consistency()
            pending = []
            for step in range(steps):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Collection wall-time budget exhausted")
                if not pending:
                    stage = "planning"
                    print(
                        json.dumps(
                            {
                                "stage": stage,
                                "step": step,
                                "seconds": step * env.dt,
                                "net_crank_turns": (
                                    float(env.q[0, env.crank_q]) - float(q[env.crank_q])
                                )
                                / (2 * math.pi),
                                "speed_mps": float(env.state()[1][0, 0]),
                                "budget_remaining_s": max(0, deadline - time.monotonic()),
                            }
                        ),
                        flush=True,
                    )
                    tick = time.monotonic()
                    try:
                        actions, plan = planner.plan(deadline=deadline)
                    finally:
                        duration = time.monotonic() - tick
                        planning_seconds += duration
                    plan = {"step": step, "planning_wall_seconds": duration, **plan}
                    plans.append(plan)
                    with (args.output / "plans.jsonl").open("a") as f:
                        f.write(json.dumps(plan, allow_nan=False) + "\n")
                    if actions is None:
                        error = plan.get("reason", "all_candidates_failed")
                        break
                    pending = list(actions)
                    np.savez_compressed(
                        args.output / "latest_plan.npz", search_parameters=actions.cpu().numpy()
                    )
                stage = "execution"
                observation = env.observe()[0].cpu().numpy().copy()
                q_before, v_before = env.q[0].cpu().numpy().copy(), env.v[0].cpu().numpy().copy()
                leg_before = env.leg_target[0].cpu().numpy().copy()
                tick = time.monotonic()
                _, _, terminated, truncated, _ = planner.execute(pending.pop(0)[None])
                physical_seconds += time.monotonic() - tick
                physical = bool(planner.candidate_physical_failure(env, terminated)[0])
                metrics = planner.execution_contacts.metrics()
                hard = bool(planner.candidate_contact_failure(env, metrics)[0])
                sample = capture(physical, bool(truncated[0, 0]), hard)
                frames.append(sample)
                geometry = env.contact_geometry.measure(
                    env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
                )
                row = {
                    "episode_id": 0,
                    "step": step,
                    "observations": observation,
                    "actions": env.previous[0].cpu().numpy().copy(),
                    "next_observations": env.observe()[0].cpu().numpy().copy(),
                    "qpos_before": q_before,
                    "qvel_before": v_before,
                    "qpos_after": sample["qpos"],
                    "qvel_after": sample["qvel"],
                    "leg_target_before": leg_before,
                    "leg_target_after": sample["leg_executed_target_rad"],
                    "crank_before_rad": float(q_before[env.crank_q]),
                    "crank_after_rad": float(env.q[0, env.crank_q]),
                    "crank_speed_rad_s": float(env.v[0, env.spins[0]]),
                    "forward_speed_mps": float(env.state()[1][0, 0]),
                    "hand_region": geometry["hand_region"][0].cpu().numpy().copy(),
                    "motor_torque_Nm": float(sample["motor_torque_Nm"]),
                    "hard_contact_failure": hard,
                    "terminated": physical,
                    "truncated": bool(truncated[0, 0]),
                    "roll_rad": float(sample["roll_rad"]),
                    "roll_rate_rad_s": float(sample["roll_rate_rad_s"]),
                    **{
                        k: v[0].cpu().numpy().copy()
                        for k, v in metrics.items()
                        if k
                        not in ("correct_foot_mean_crank_torque_Nm", "contact_constraint_failure")
                    },
                    **{
                        k: v[0].cpu().numpy().copy()
                        for k, v in planner.extra_execution_fields().items()
                    },
                }
                rows.append(row)
                if physical or hard:
                    error = "physical_failure" if physical else "hard_contact_failure"
                    break
                if bool(truncated[0, 0]):
                    break
                if (step + 1) % settings.execute_steps == 0:
                    print(
                        json.dumps(
                            {
                                "stage": "execution",
                                "step": step + 1,
                                "seconds": (step + 1) * env.dt,
                                "net_crank_turns": (row["crank_after_rad"] - float(q[env.crank_q]))
                                / (2 * math.pi),
                                "roll_deg": math.degrees(row["roll_rad"]),
                                "roll_rate_rad_s": row["roll_rate_rad_s"],
                                "pelvis_torso_lateral_lean_error_deg": np.degrees(
                                    row["pelvis_torso_lateral_lean_error_rad"]
                                ).tolist(),
                                "pelvis_torso_lateral_displacement_cm": (
                                    100 * row["pelvis_torso_lateral_displacement_m"]
                                ).tolist(),
                                "pelvis_torso_relative_yaw_error_deg": np.degrees(
                                    row["pelvis_torso_relative_yaw_error_rad"]
                                ).tolist(),
                                "body_recovery_age_s": {
                                    body: {
                                        "lean": round(float(row["body_recovery_age_s"][i, 0]), 3),
                                        "yaw": round(float(row["body_recovery_age_s"][i, 1]), 3),
                                    }
                                    for i, body in enumerate(("pelvis", "torso"))
                                },
                                "speed_mps": row["forward_speed_mps"],
                                "desired_steer_deg": math.degrees(float(row["desired_steer_rad"])),
                                "actual_steer_deg": math.degrees(float(env.q[0, env.steer_q])),
                                "each_foot_loaded": row["correct_foot_loaded_fraction"].tolist(),
                                "planning_seconds": planning_seconds,
                            }
                        ),
                        flush=True,
                    )
        except KeyboardInterrupt:
            error = "interrupted"
            raise
        except (ValueError, RuntimeError, FloatingPointError, TimeoutError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            dt = built[0].opt.timestep * cfg["control_decimation"]
            clone = getattr(planner, "last_clone_check", {}) if planner else {}
            result = qualify_joint_expert(
                rows,
                cfg,
                dt,
                round(args.episode_seconds / dt),
                gpu=args.backend == "gpu",
                clone_verified=bool(clone.get("passed")),
                error=error,
                smoke=args.smoke,
            )
            result.update(
                stage="finished",
                error_stage=stage if error else None,
                wall_seconds=time.monotonic() - started,
                planning_seconds=planning_seconds,
                physics_execution_seconds=physical_seconds,
                replans=len(plans),
                requested_initial_speed_mps=args.initial_speed_mps,
                initial_forward_speed_mps=float(frames[0]["speed_mps"]) if frames else None,
                initial_crank_speed_rad_s=float(frames[0]["crank_speed_rad_s"]) if frames else None,
                arm_contact_diagnostics=summarize_arm_diagnostics(rows),
                final_roll_deg=math.degrees(float(frames[-1]["roll_rad"])) if frames else None,
            )
            if result["body_recovery_diagnostics"] is not None:
                result["body_recovery_diagnostics"]["settings"] = {
                    key: value
                    for key, value in asdict(balance).items()
                    if key.startswith("body_recovery_")
                    or key
                    in (
                        "body_lean_tolerance_rad",
                        "body_yaw_tolerance_rad",
                        "body_lean_scale_rad",
                        "body_yaw_scale_rad",
                    )
                }
            for row in rows:
                row["qualified_demonstration"] = result["qualified_demonstration"]
            save_rows(args.output / "trajectory.npz", frames)
            save_rows(args.output / "demonstrations.npz", rows)
            write_json(args.output / "results.json", result)
            write_json(args.output / "clone_check.json", clone)
            if planner and env:
                save_snapshot(
                    args.output / "stopped_state.npz",
                    capture_boundary(env, planner.execution_contacts, args.backend),
                )
            print(
                json.dumps(
                    {
                        "stage": "finished",
                        "duration_s": result["duration_s"],
                        "net_crank_turns": result["net_crank_turns"],
                        "qualified_demonstration": result["qualified_demonstration"],
                        "failed_gates": result["failed_gates"],
                        "error": error,
                        "wall_seconds": result["wall_seconds"],
                    }
                ),
                flush=True,
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Previously collected supported motion used as a search reference",
    )
    p.add_argument(
        "--planner-config", type=Path, default=Path("configs/planning/d_unassisted_joint_cem.json")
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backend", choices=("gpu", "native"), default="gpu")
    p.add_argument("--initial-speed-mps", type=float, default=1.0)
    p.add_argument("--episode-seconds", type=float, default=8.0)
    p.add_argument("--budget-seconds", type=float, default=1800.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Explicit C12/one-iteration diagnostic; retain configured horizon/execution, never qualified",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    started = time.monotonic()
    if args.output.exists():
        p.error("Use a new output directory")
    if (
        not all(
            math.isfinite(v) and v > 0
            for v in (args.episode_seconds, args.budget_seconds, args.initial_speed_mps)
        )
        or args.seed < 0
    ):
        p.error("Need finite positive speed/duration/budget and a nonnegative seed")
    if not args.smoke and args.episode_seconds < 8:
        p.error("Demonstrations require at least 8 seconds; shorter runs need --smoke")
    if args.backend == "native" and not (args.prepare_only or args.smoke):
        p.error("Native physics is only an explicit --smoke diagnostic")
    if (
        not args.prepare_only
        and args.backend == "gpu"
        and (not args.device.startswith("cuda") or not torch.cuda.is_available())
    ):
        p.error("Requires visible CUDA; no implicit CPU fallback")
    device = "cpu" if args.prepare_only or args.backend == "native" else args.device
    prior = CollectedMotionPrior(args.source, device)
    source_result = prior.metadata["source_result"]
    if (
        abs(source_result["initial_forward_speed_mps"] - args.initial_speed_mps) > 1e-6
        or source_result["initial_crank_speed_rad_s"] != 0
    ):
        p.error("Use an expert with matching cold-start vehicle speed and zero crank speed")
    cfg = unassisted_config(prior.environment)
    source_seconds = float(cfg["episode_seconds"])
    source_failure_penalty = cfg["failure_penalty"]
    # Preserve the shared reward validator's per-horizon bound. Joint MPC uses
    # its own costs and discards this environment reward; DP only fits actions.
    cfg["failure_penalty"] *= max(1.0, args.episode_seconds / source_seconds)
    objective = dict(cfg["speed_objective"])
    objective["startup_grace_seconds"] = min(
        objective.get("startup_grace_seconds", 0), args.episode_seconds / 2
    )
    objective["success_tail_seconds"] = min(
        objective["success_tail_seconds"], args.episode_seconds - objective["startup_grace_seconds"]
    )
    validate_speed_objective(objective, args.episode_seconds)
    cfg.update(
        episode_seconds=args.episode_seconds, speed_objective=objective, num_envs=1, seed=args.seed
    )
    validate_planning_environment(cfg)
    recipe = json.loads(args.planner_config.read_text())
    settings = PedalingMpcSettings(**recipe["planner"])
    balance = JointBalanceSettings(**recipe["balance"])
    if settings.heading_weight or settings.lateral_position_weight:
        p.error("Balance must retain freedom to turn")
    if args.smoke:
        settings = replace(settings, candidates=12, iterations=1)
    built = build_rider_model(cfg)
    saved = mujoco.MjModel.from_binary_path(str(args.source / "scene.mjb"))
    if built[0].neq or model_fingerprint(built[0]) != model_fingerprint(saved):
        p.error("Zero-aid experiment must retain source road/robot physics without welds")
    dt = built[0].opt.timestep * cfg["control_decimation"]
    if (
        round(args.episode_seconds / dt) < 1
        or abs(round(args.episode_seconds / dt) * dt - args.episode_seconds) > 1e-6
    ):
        p.error("Duration must be on a control boundary")
    q, _, init = build_start(built, 0)
    if not np.allclose(q, prior.initial_q, atol=2e-5, rtol=0):
        p.error("Source motion prior does not share this cold-start pose")
    _, moving = rolling_start_velocity(built[0], q, args.initial_speed_mps)
    init.update(moving)
    args.output.mkdir(parents=True)
    mujoco.mj_saveModel(built[0], str(args.output / "scene.mjb"))
    shutil.copyfile(args.source / "scene.xml", args.output / "scene.xml")
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "planner": asdict(settings),
        "balance": asdict(balance),
        "backend": "not_run_preparation"
        if args.prepare_only
        else (
            "mjlab/MuJoCo-Warp" if args.backend == "gpu" else "native_cpu_unassisted_joint_smoke"
        ),
        "prepare_only": args.prepare_only,
        "smoke_only": args.smoke,
        "whole_body_control": True,
        "physical_balance_support": False,
        "runtime_zero_force_assertions": False,
        "frame_fixed": False,
        "crank_motor_assistance": 0,
        "steer_motor_assistance": 0,
        "road_load_scale": 1,
        "initial_speed_mps": args.initial_speed_mps,
        "initialization": init,
        "task_variant": "moving_start",
        "episode_seconds": args.episode_seconds,
        "environment_reward_duration_scaling": {
            "source_seconds": source_seconds,
            "source_failure_penalty": source_failure_penalty,
            "effective_failure_penalty": cfg["failure_penalty"],
            "used_for_mpc_scoring": False,
        },
        "budget_seconds": args.budget_seconds,
        "seed": args.seed,
        "motion_prior": prior.metadata,
        "reference_foot_error_is_hard_gate": False,
        "parameterization": "18 variables per knot: steer, phase lead, cadence, 12 leg offsets, 3 waist offsets",
        "leg_and_waist_actions": "original absolute target definition; fully recomputed from each actual/predicted state",
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "training_started": False,
        "full_lookahead_near_collection_end": True,
        "source_sha256": {
            str(path): digest(path)
            for path in (
                Path(__file__),
                Path("src/bicycle_sim/control/unassisted_joint_mpc.py"),
                Path("src/bicycle_sim/control/pedaling_mpc.py"),
                Path("src/bicycle_sim/control/steering_disturbance.py"),
                Path("src/bicycle_sim/rl/rider_gpu_env.py"),
            )
        },
    }
    write_json(args.output / "run.json", metadata)
    print(
        json.dumps(
            {
                "stage": "configured",
                "initial_speed_mps": args.initial_speed_mps,
                "support_scale": 0,
                "horizon_steps": settings.horizon_steps,
                "execute_steps": settings.execute_steps,
                "candidates": settings.candidates,
                "iterations": settings.iterations,
                "budget_seconds": args.budget_seconds,
                "source": str(args.source),
            }
        ),
        flush=True,
    )
    if args.prepare_only:
        return
    result = collect(args, cfg, built, settings, balance, prior, metadata, started)
    if result["error"] is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
