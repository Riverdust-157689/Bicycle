"""Budgeted multi-phase zero-speed road MPC, with roll support and full road load."""

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.evaluate_pedaling_il import frame
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    PedalingSamplingMpc,
    validate_planning_environment,
)
from bicycle_sim.control.supported_road_collection import PROTOCOL, qualify_road
from bicycle_sim.tracking.reference import digest


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def save_rows(path, rows):
    if rows:
        np.savez_compressed(path, **{k: np.asarray([row[k] for row in rows]) for k in rows[0]})


def collect_attempt(
    path,
    env,
    planner,
    q,
    ctrl,
    metadata,
    *,
    deadline,
    requested_steps,
    scene_path=None,
    backend="gpu",
    qualifier=None,
    initial_qvel=None,
):
    path.mkdir()
    write_json(path / "run.json", metadata)
    if scene_path is None:
        mujoco.mj_saveModel(env.m, str(path / "scene.mjb"))
    else:
        # A sweep uses identical physics for every case; avoid writing the same
        # large compiled scene once per short diagnostic.
        try:
            (path / "scene.mjb").hardlink_to(scene_path)
        except OSError:
            shutil.copyfile(scene_path, path / "scene.mjb")
    monitor = planner.execution_contacts
    monitor.reset()
    planner.warm_actions = planner.warm_parameters = None
    initial_speed = None
    initial_forward_speed = initial_crank_speed = None
    frames, rows, plans = [], [], []
    error, stage = None, "clone_check"
    started, planning_seconds = time.monotonic(), 0.0

    def progress():
        elapsed = time.monotonic() - started
        sim_seconds = len(rows) * env.dt
        remaining_steps = requested_steps - len(rows)
        remaining_estimate = elapsed / len(rows) * remaining_steps if rows else None
        phase = float(env.q[0, env.crank_q])
        speed = float(env.state()[1][0, 0])
        record = {
            "phase_deg": metadata["phase_deg"],
            "seed": metadata["seed"],
            "stage": stage,
            "executed_steps": len(rows),
            "simulated_seconds": sim_seconds,
            "wall_seconds": elapsed,
            "remaining_budget_seconds": max(0.0, deadline - time.monotonic()),
            "planning_seconds": planning_seconds,
            "replans": len(plans),
            "requested_simulated_seconds": requested_steps * env.dt,
            "estimated_seconds_to_requested_duration": remaining_estimate,
            "estimated_seconds_to_20s": remaining_estimate
            if abs(requested_steps * env.dt - 20) < 1e-6
            else None,
            "net_crank_turns": (phase - float(q[env.crank_q])) / (2 * math.pi)
            if math.isfinite(phase)
            else None,
            "forward_speed_mps": speed if math.isfinite(speed) else None,
            "error": error,
        }
        extra = planner.extra_execution_fields()
        if "desired_steer_rad" in extra:
            record.update(
                desired_steer_deg=math.degrees(float(extra["desired_steer_rad"][0])),
                actual_steer_deg=math.degrees(float(extra["actual_steer_rad"][0])),
                max_arm_ik_error_cm=100 * float(extra["arm_ik_position_error_m"].max()),
                each_hand_peak_net_force_N=extra["hand_peak_net_force_N"][0].cpu().tolist(),
                roll_deg=math.degrees(
                    float(torch.atan2(env.state()[0][0, 2, 1], env.state()[0][0, 2, 2]))
                ),
            )
        write_json(path / "progress.json", record)
        print(json.dumps({"branch": str(path), **record}), flush=True)

    try:
        if time.monotonic() >= deadline:
            raise TimeoutError("Collection wall-time budget exhausted")
        stage = "initialization"
        if initial_qvel is None:
            install_start(env, q, ctrl, backend)
        else:
            install_start(env, q, ctrl, backend, initial_qvel=initial_qvel)
        planner.reset_feedback()
        initial_speed = float(env.v.abs().max())
        initial_forward_speed = float(env.state()[1][0, 0])
        initial_crank_speed = float(env.v[0, env.spins[0]])
        first_frame = frame(env, monitor)
        first_frame.pop("foot_to_crank_torque_Nm", None)
        first_frame.update(
            {
                k: v[0].detach().cpu().numpy().copy()
                for k, v in planner.extra_execution_fields().items()
            }
        )
        frames.append(first_frame)
        stage = "clone_check"
        planner.check_clone_consistency()
        progress()
        pending = []
        for step in range(requested_steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("Collection wall-time budget exhausted")
            if not pending:
                stage = "planning"
                tick = time.monotonic()
                try:
                    actions, plan = planner.plan(deadline=deadline)
                finally:
                    # Include a timed-out/interrupted planning call in the cost.
                    duration = time.monotonic() - tick
                    planning_seconds += duration
                plans.append({"step": step, "planning_wall_seconds": duration, **plan})
                with (path / "plans.jsonl").open("a") as log:
                    log.write(json.dumps(plans[-1], allow_nan=False) + "\n")
                if actions is None:
                    error = plan.get("reason", "all_candidates_failed")
                    break
                pending = list(actions)
            stage = "execution"
            observation = env.observe()[0].cpu().numpy().copy()
            q_before, v_before = env.q[0].cpu().numpy().copy(), env.v[0].cpu().numpy().copy()
            leg_before = env.leg_target[0].cpu().numpy().copy()
            _, _, terminated, truncated, _ = planner.execute(pending.pop(0)[None])
            sample = frame(
                env, monitor, terminated=bool(terminated[0, 0]), truncated=bool(truncated[0, 0])
            )
            sample.pop("foot_to_crank_torque_Nm", None)
            extra = {
                k: v[0].detach().cpu().numpy().copy()
                for k, v in planner.extra_execution_fields().items()
            }
            sample.update(extra)
            frames.append(sample)
            metrics = {k: v[0].detach().cpu().numpy().copy() for k, v in monitor.metrics().items()}
            rows.append(
                {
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
                    "crank_after_rad": float(sample["qpos"][env.crank_q]),
                    "crank_speed_rad_s": float(sample["crank_speed_rad_s"]),
                    "rear_wheel_speed_rad_s": float(
                        sample["qvel"][int(env.m.joint("rear_wheel_spin").dofadr[0])]
                    ),
                    "motor_torque_Nm": float(sample["motor_torque_Nm"]),
                    "hand_region": sample["d_hand_region_score"],
                    "hand_opposition": metrics["hand_opposed_substep_fraction"] >= 1 - 1e-6,
                    "foot_normal_N": metrics["correct_foot_mean_normal_N"],
                    "forward_speed_mps": float(sample["speed_mps"]),
                    "frame_position_before_m": q_before[:3],
                    "frame_position_world_m": sample["qpos"][:3],
                    "roll_rad": float(sample["roll_rad"]),
                    "support_torque_world_Nm": env.sim.data.xfrc_applied[0, env.frame, 3:]
                    .cpu()
                    .numpy()
                    .copy(),
                    "terminated": sample["terminated"],
                    "truncated": sample["truncated"],
                    **metrics,
                    **extra,
                }
            )
            if rows[-1]["terminated"] or bool(monitor.failed[0]):
                error = "physical_or_contact_failure"
                break
            if rows[-1]["truncated"]:
                break
            if (step + 1) % planner.settings.execute_steps == 0:
                progress()
    except KeyboardInterrupt:
        error = "interrupted"
        raise
    except (RuntimeError, ValueError, FloatingPointError, TimeoutError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        result = (qualifier or qualify_road)(
            rows,
            planner.settings,
            env.cfg,
            env.dt,
            requested_steps,
            error=error,
            gpu=env.device.startswith("cuda"),
        )
        result.update(
            phase_deg=metadata["phase_deg"],
            seed=metadata["seed"],
            initial_velocity_max=initial_speed,
            initial_forward_speed_mps=initial_forward_speed,
            initial_crank_speed_rad_s=initial_crank_speed,
            executed_steps=len(rows),
            error_stage=stage if error else None,
            wall_seconds=time.monotonic() - started,
            planning_seconds=planning_seconds,
            replans=len(plans),
        )
        for row in rows:
            row["qualified_demonstration"] = result["qualified_demonstration"]
        save_rows(path / "trajectory.npz", frames)
        save_rows(path / "demonstrations.npz", rows)
        write_json(path / "plans.json", plans)
        write_json(path / "clone_check.json", getattr(planner, "last_clone_check", {}))
        write_json(path / "results.json", result)
        stage = "finished"
        progress()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/bicycle_d_supported_road_mpc.json")
    )
    p.add_argument(
        "--planner-config", type=Path, default=Path("configs/planning/d_supported_road_cem.json")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--phases-deg", nargs="+", type=float, default=[0, 60, 120, 180, 240, 300])
    p.add_argument("--budget-seconds", type=float, default=21600)
    p.add_argument("--attempt-budget-seconds", type=float, default=3600)
    p.add_argument("--max-attempts", type=int, default=18)
    p.add_argument("--episode-seconds", type=float, default=20)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Keep finished attempts; remaining budget is cumulative",
    )
    p.add_argument(
        "--prepare-only", action="store_true", help="CPU geometry/IK checks only; no demonstrations"
    )
    p.add_argument(
        "--smoke", action="store_true", help="One short GPU interface check, never qualified data"
    )
    args = p.parse_args()
    started = time.monotonic()
    if (
        any(
            not math.isfinite(v) or v <= 0
            for v in (args.budget_seconds, args.attempt_budget_seconds, args.episode_seconds)
        )
        or args.max_attempts < 1
    ):
        p.error("Budgets, episode duration and attempt count must be positive")
    if any(not math.isfinite(v) or not 0 <= v < 360 for v in args.phases_deg) or len(
        set(args.phases_deg)
    ) != len(args.phases_deg):
        p.error("Starting phases must be finite, unique angles in [0,360)")
    cfg = json.loads(args.config.read_text())
    cfg.update(num_envs=1, seed=args.seed, episode_seconds=args.episode_seconds)
    settings = PedalingMpcSettings(**json.loads(args.planner_config.read_text()))
    validate_planning_environment(cfg)
    if cfg.get("pedaling_planning_mode") != "supported_road":
        p.error("This collection suite requires the explicit supported-road planning mode")
    if args.smoke:
        settings = replace(
            settings, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2
        )
        args.max_attempts = 1
    if args.episode_seconds != 20 and not args.smoke:
        p.error(
            "Production trajectories must request 20 seconds; use --smoke for short diagnostics"
        )
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        p.error("Use an empty output directory, or --resume to keep attempts")
    if not args.prepare_only and (
        not args.device.startswith("cuda") or not torch.cuda.is_available()
    ):
        p.error("Requires visible CUDA; no CPU collection fallback")
    from bicycle_sim.rl.rider_model import build_rider_model

    built = build_rider_model(cfg)
    if built[0].neq:
        raise ValueError("Supported road must have no frame/rider welds")
    checks, cases = [], {}
    for phase in args.phases_deg:
        try:
            q, ctrl, report = build_start(built, phase)
            cases[phase] = q, ctrl
            checks.append({"prepared": True, **report})
        except (ValueError, RuntimeError) as exc:
            checks.append({"prepared": False, "phase_deg": phase, "error": str(exc)})
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "planner": asdict(settings),
        "phases_deg": args.phases_deg,
        "seed": args.seed,
        "budget_seconds": args.budget_seconds,
        "attempt_budget_seconds": args.attempt_budget_seconds,
        "max_attempts": args.max_attempts,
        "episode_seconds": args.episode_seconds,
        "backend": "mjlab/MuJoCo-Warp",
        "balance_support_kind": "roll_pd_torque_only",
        "frame_fixed": False,
        "crank_motor_assistance": 0,
        "road_load_scale": 1.0,
        "old_demonstrations_used": False,
        "augmentation": [],
        "num_actions": 35,
        "num_observations": 207,
        "leg_control_mode": "direct_position",
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "smoke_only": args.smoke,
        "prepare_only": args.prepare_only,
        "source_sha256": {
            str(path): digest(path)
            for path in (
                Path(__file__),
                Path("src/bicycle_sim/control/pedaling_mpc.py"),
                Path("src/bicycle_sim/control/supported_road_collection.py"),
                Path("src/bicycle_sim/control/transmission_audit.py"),
                Path("src/bicycle_sim/models/transmission.py"),
                Path("src/bicycle_sim/rl/rider_model.py"),
            )
        },
    }
    if args.resume:
        saved = json.loads((args.output / "run.json").read_text())
        if {k: v for k, v in saved.items() if k != "source_sha256"} != {
            k: v for k, v in metadata.items() if k != "source_sha256"
        }:
            raise ValueError(
                "Resume requires identical environment, planner, phase list, budget and seed"
            )
        manifest = json.loads((args.output / "manifest.json").read_text())
    else:
        write_json(args.output / "run.json", metadata)
        manifest = {"attempts": [], "budget_used_seconds": 0.0, "finished": False}
    write_json(
        args.output / "initialization_checks.json", {"cases": checks, "gpu_validated": False}
    )
    if args.prepare_only:
        print(
            json.dumps({"stage": "prepared_only", "cases": checks, "gpu_validated": False}),
            flush=True,
        )
        write_json(args.output / "manifest.json", manifest)
        return
    previous_seconds = manifest["budget_used_seconds"]
    deadline = started + max(0, args.budget_seconds - previous_seconds)
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    interrupted, collection_error = False, None
    manifest.setdefault("sessions", []).append(
        {"source_sha256": metadata["source_sha256"], "budget_used_at_start": previous_seconds}
    )
    write_json(args.output / "manifest.json", manifest)
    try:
        if time.monotonic() >= deadline:
            return
        with shared_cuda_stream(args.device), torch.no_grad():
            torch.set_num_threads(1)
            torch.manual_seed(args.seed)
            from bicycle_sim.control.transmission_audit import require_gpu_transmission_audit

            require_gpu_transmission_audit(cfg, args.device, args.output)
            env = RiderGpuEnv(cfg, device=args.device)
            rollout = RiderGpuEnv(cfg | {"num_envs": settings.candidates}, device=args.device)
            if env.num_actions != 35 or env.num_observations != 207:
                raise ValueError("Road collection requires the 35-action/207-observation interface")
            print(
                json.dumps(
                    {
                        "stage": "collection_started",
                        "budget_seconds": args.budget_seconds,
                        "budget_used_before_session": previous_seconds,
                        "attempt_budget_seconds": args.attempt_budget_seconds,
                        "frame_fixed": bool(env.m.neq),
                        "balance_support": cfg["d_curriculum"],
                        "crank_motor_assistance": cfg["crank_assistance_override"],
                        "road_rolling_coefficient_m": cfg["wheel_ground_rolling_friction_m"],
                        "road_load_scale": 1.0,
                        "phases_deg": args.phases_deg,
                        "episode_seconds": args.episode_seconds,
                        "candidates": settings.candidates,
                        "horizon_steps": settings.horizon_steps,
                        "horizon_seconds": settings.horizon_steps * env.dt,
                        "execute_steps": settings.execute_steps,
                        "iterations": settings.iterations,
                        "old_demonstrations_used": False,
                    }
                ),
                flush=True,
            )
            planner = PedalingSamplingMpc(
                env, rollout, settings, seed=args.seed, require_repeatability=False
            )
            while len(manifest["attempts"]) < args.max_attempts and time.monotonic() < deadline:
                index = len(manifest["attempts"])
                phase = args.phases_deg[index % len(args.phases_deg)]
                attempt_seed = args.seed + index
                path = args.output / f"attempt{index:03d}_phase{phase:06.1f}_seed{attempt_seed}"
                record = {
                    "index": index,
                    "phase_deg": phase,
                    "seed": attempt_seed,
                    "path": str(path),
                }
                if path.exists():
                    result = (
                        json.loads((path / "results.json").read_text())
                        if (path / "results.json").exists()
                        else {"qualified_demonstration": False, "error": "interrupted_before_save"}
                    )
                elif phase not in cases:
                    result = {
                        "qualified_demonstration": False,
                        "error": "initialization_not_prepared",
                    }
                else:
                    planner.generator.manual_seed(attempt_seed)
                    manifest["in_progress"] = record
                    write_json(args.output / "manifest.json", manifest)
                    result = collect_attempt(
                        path,
                        env,
                        planner,
                        *cases[phase],
                        metadata
                        | {
                            "phase_deg": phase,
                            "seed": attempt_seed,
                            "controller": "cem_sampling_mpc",
                        },
                        deadline=min(deadline, time.monotonic() + args.attempt_budget_seconds),
                        requested_steps=4 if args.smoke else round(args.episode_seconds / env.dt),
                    )
                manifest["attempts"].append({**record, "result": result})
                manifest.pop("in_progress", None)
                manifest["budget_used_seconds"] = previous_seconds + time.monotonic() - started
                write_json(args.output / "manifest.json", manifest)
                print(
                    json.dumps({"stage": "attempt_finished", **record, "result": result}),
                    flush=True,
                )
    except KeyboardInterrupt:
        interrupted = True
    except Exception as exc:
        collection_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        pending = manifest.pop("in_progress", None)
        if pending is not None:
            result_path = Path(pending["path"]) / "results.json"
            result = (
                json.loads(result_path.read_text())
                if result_path.exists()
                else {
                    "qualified_demonstration": False,
                    "error": collection_error or "interrupted_before_save",
                }
            )
            manifest["attempts"].append({**pending, "result": result})
        manifest.update(
            budget_used_seconds=previous_seconds + time.monotonic() - started,
            finished=not interrupted and collection_error is None,
            error=collection_error,
            stop_reason="collection_error"
            if collection_error is not None
            else "interrupted"
            if interrupted
            else "budget_exhausted"
            if time.monotonic() >= deadline
            else "max_attempts_reached",
            qualified_trajectories=sum(
                bool(a["result"]["qualified_demonstration"]) for a in manifest["attempts"]
            ),
        )
        write_json(args.output / "manifest.json", manifest)
        print(
            json.dumps(
                {
                    "stage": "collection_finished",
                    "attempts": len(manifest["attempts"]),
                    **{k: v for k, v in manifest.items() if k not in ("attempts", "sessions")},
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
