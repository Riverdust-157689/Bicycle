"""Offline free-riding demonstrations: IL legs + steering/waist MPC + arm IK."""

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
from bicycle_sim.control.balance_mpc import (
    PROTOCOL,
    BalanceMpcSettings,
    BalanceSamplingMpc,
    HandlebarIK,
    LowerBodyNominal,
    NativeBalanceBatch,
    deadline_check,
    hard_contact_failure,
    unassisted_config,
)
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_snapshot import capture_boundary, save_snapshot
from bicycle_sim.rl.dppo_precision import precision_mode
from bicycle_sim.rl.pedaling_diffusion import FAMILY, load_diffusion, preflight_cuda_diffusion
from bicycle_sim.rl.pedaling_mixed import PROTOCOL as DATASET_PROTOCOL
from bicycle_sim.rl.pedaling_mixed import digest
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

DEFAULT_IL = Path("runs/d_road_A_auto_il_v2_early_recovery_seed42/round002/il")


def qualify(rows, cfg, dt, requested_steps, *, gpu, clone_verified, error, min_turns=8.0):
    """Strict final data gates, independent of the planner's soft balance costs."""
    duration = len(rows) * dt
    turns = (
        (rows[-1]["crank_after_rad"] - rows[0]["crank_before_rad"]) / (2 * math.pi) if rows else 0.0
    )
    speeds = np.array([r["forward_speed_mps"] for r in rows])
    in_band = (speeds >= cfg["speed_objective"]["minimum_mps"]) & (
        speeds <= cfg["speed_objective"]["maximum_mps"]
    )
    # Use the requested clock, so an early-failed rollout cannot shorten its tail.
    indices = np.arange(1, len(rows) + 1)
    eligible = indices * dt > 4.0 + 1e-7
    tail = indices > requested_steps - round(5.0 / dt)
    eligible_fraction = float(in_band[eligible].mean()) if eligible.any() else 0.0
    tail_fraction = float(in_band[tail].mean()) if tail.any() else 0.0
    loaded = (
        np.mean([r["correct_foot_loaded_fraction"] for r in rows], axis=0) if rows else np.zeros(2)
    )
    hands = (
        np.mean([r["hand_opposed_substep_fraction"] for r in rows], axis=0) if rows else np.zeros(2)
    )
    forward = float(np.mean([r["crank_speed_rad_s"] > 0.2 for r in rows])) if rows else 0.0
    reverse = sum(max(0, r["crank_before_rad"] - r["crank_after_rad"]) for r in rows) / (
        2 * math.pi
    )
    distance = sum(r["forward_speed_mps"] * dt for r in rows)
    maximum_motor = max([abs(r["motor_torque_Nm"]) for r in rows], default=0.0)
    maximum_wrench = max([r["max_applied_wrench"] for r in rows], default=0.0)
    gates = {
        "gpu_physics": gpu,
        "clone_verified": clone_verified,
        "no_collection_error": error is None,
        "complete_20_seconds": len(rows) == requested_steps and abs(duration - 20.0) < 1e-6,
        "no_physical_failure": bool(rows) and not any(r["terminated"] for r in rows),
        "no_contact_loss": bool(rows) and not any(r["hard_contact_failure"] for r in rows),
        "net_crank_turns_at_least_8": turns >= min_turns,
        "speed_after_4s_at_least_85_percent": eligible_fraction >= 0.85,
        "speed_final_5s_at_least_90_percent": tail_fraction >= 0.9,
        "each_foot_loaded_at_least_40_percent": bool((loaded >= 0.4).all()),
        "each_hand_opposed_at_least_60_percent": bool((hands >= 0.6).all()),
        "forward_crank_fraction_at_least_80_percent": forward >= 0.8,
        "reverse_at_most_quarter_turn": reverse <= 0.25,
        "forward_distance_at_least_1m": distance >= 1.0,
        "no_motor_or_external_wrench": maximum_motor <= 1e-6 and maximum_wrench <= 1e-6,
    }
    if clone_verified is None:
        # Non-planning controllers can share motion/contact qualification;
        # they have no planning clone to certify.
        del gates["clone_verified"]
    return {
        "protocol": PROTOCOL,
        "qualified_demonstration": all(gates.values()),
        "gates": gates,
        "failed_gates": [key for key, passed in gates.items() if not passed],
        "duration_s": duration,
        "net_crank_turns": turns,
        "speed_in_band_fraction_after_4s": eligible_fraction,
        "speed_in_band_fraction_final_5s": tail_fraction,
        "each_foot_loaded_fraction": loaded.tolist(),
        "each_hand_opposed_fraction": hands.tolist(),
        "forward_crank_fraction": forward,
        "reverse_turns": reverse,
        "forward_distance_m": distance,
        "max_motor_torque_Nm": maximum_motor,
        "max_applied_wrench": maximum_wrench,
        "max_foot_reference_error_m": np.max(
            [r["max_foot_position_error_m"] for r in rows], axis=0
        ).tolist()
        if rows
        else None,
        "reference_foot_error_is_hard_gate": False,
        "physical_balance_support": False,
        "frame_fixed": False,
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "error": error,
    }


def export_dataset(path, rows, cfg, env):
    """Only a fully qualified GPU episode can reach this existing IL interface."""
    if not rows or not all(r["qualified_demonstration"] for r in rows):
        raise ValueError("Cannot export an unqualified attempt as expert labels")
    output = path / "dataset"
    output.mkdir()
    n = len(rows)
    np.savez_compressed(
        output / "labels.npz",
        observations=np.array([r["observations"] for r in rows], dtype=np.float32),
        actions=np.array([r["actions"] for r in rows], dtype=np.float32),
        episode_id=np.zeros(n, dtype=np.int64),
        source_step=np.arange(n),
        sampling_weight=np.full(n, 1 / n, dtype=np.float64),
    )
    shutil.copyfile(path / "scene.xml", output / "scene.xml")
    write_json(
        output / "run.json",
        {
            "protocol": DATASET_PROTOCOL,
            "environment": cfg,
            "transitions": n,
            "episode_count": 1,
            "episodes": [
                {
                    "episode_id": 0,
                    "kind": "unassisted_balance_mpc",
                    "label": path.name,
                    "rows": n,
                    "source_file": str((path / "demonstrations.npz").resolve()),
                    "source_run": str(path.resolve()),
                    "sha256": digest(path / "demonstrations.npz"),
                }
            ],
            "source_counts": {"unassisted_balance_mpc": n},
            "validation": "one episode; independent rollout validation still required",
            "old_demonstrations_used": False,
            "new_training_augmentation": [],
        },
    )
    write_json(
        output / "manifest.json",
        {
            "protocol": DATASET_PROTOCOL,
            "dt": env.dt,
            "leg_limits_rad": env.leg_limits.cpu().tolist(),
            "labels_sha256": digest(output / "labels.npz"),
            "scene_sha256": digest(output / "scene.xml"),
        },
    )


def collect(args, cfg, built, policy, settings, *, deadline):
    gpu = args.backend == "gpu"
    if gpu:
        from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

        env = RiderGpuEnv(cfg, device=args.device)
        rollout = RiderGpuEnv(cfg | {"num_envs": settings.candidates}, device=args.device)
        clone_factory = None
    else:
        from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
        from bicycle_sim.control.pedaling_native_audit import NativeClone

        env = NativePedalingIlEnv(cfg, built)
        rollout = NativeBalanceBatch.create(cfg, built, settings.candidates)
        clone_factory = NativeClone
    planner = BalanceSamplingMpc(
        env, rollout, built, settings, seed=args.seed, clone_factory=clone_factory
    )
    monitor = planner.execution_contacts
    q, ctrl, initialization = build_start(built, 0)
    install_start(env, q, ctrl, "gpu" if gpu else "native")
    if env.num_observations != 207 or env.num_actions != 35:
        raise ValueError("Teacher must preserve the existing 207/35 interface")
    nominal = LowerBodyNominal(policy, settings, seed=args.sampling_seed)
    requested = round(args.episode_seconds / env.dt)
    if requested < 1 or abs(requested * env.dt - args.episode_seconds) > 1e-6:
        raise ValueError("Episode duration must be an integer number of control steps")
    rows, frames, plans = [], [], []
    error, stage = None, "initialization"
    started = time.monotonic()
    current_plan = None
    plan_index = 0
    pending_event = None
    args.output.mkdir(parents=True)
    # Save the exact execution model, independent of the last XML compiled by a helper.
    mujoco.mj_saveModel(env.m, str(args.output / "scene.mjb"))
    # Source XML was fingerprint checked against built/environment models.
    # mj_saveLastXML is process-global and cannot reliably originate from MJB.
    shutil.copyfile(args.run / "scene.xml", args.output / "scene.xml")
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "planner": asdict(settings),
        "backend": "mjlab/MuJoCo-Warp" if gpu else "native_cpu_balance_audit",
        "gpu_validated": False,
        "diagnostic_only": not gpu or args.smoke,
        "source_il": str(args.run.resolve()),
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": digest(args.run / args.checkpoint),
        "model_fingerprint": model_fingerprint(env.m),
        "seed": args.seed,
        "sampling_seed": args.sampling_seed,
        "budget_seconds": args.budget_seconds,
        "episode_seconds": args.episode_seconds,
        "initialization": initialization,
        "whole_body_control": True,
        "observation_dim": 207,
        "action_dim": 35,
        "physical_balance_support": False,
        "crank_motor_assistance": 0,
        "frame_fixed": False,
        "road_load_scale": 1.0,
        "lower_prediction_steps": policy.settings.prediction_horizon,
        "lower_update_steps": settings.lower_update_steps,
        "candidate_lower_updates": "scheduled IL refreshes from predicted observations; common future latent draws; execution RNG untouched",
        "upper_prediction_steps": settings.horizon_steps,
        "upper_execute_steps": settings.execute_steps,
        "ik_update_steps": 1,
        "waist_owner": "IL nominal plus MPC roll correction only",
        "fingers": "IL nominal",
        "real_time_required": False,
        "foot_reference_error_is_hard_gate": False,
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "source_sha256": {
            str(p): digest(p)
            for p in (
                Path(__file__),
                Path("src/bicycle_sim/control/balance_mpc.py"),
                Path("src/bicycle_sim/control/pedaling_mpc.py"),
                Path("src/bicycle_sim/control/pedaling_contact.py"),
                Path("src/bicycle_sim/rl/rider_gpu_env.py"),
            )
        },
    }
    write_json(args.output / "run.json", metadata)

    def progress(extra=None):
        speed = float(env.state()[1][0, 0])
        rotation = env.state()[0]
        item = {
            "stage": stage,
            "step": len(rows),
            "simulated_seconds": len(rows) * env.dt,
            "wall_seconds": time.monotonic() - started,
            "remaining_budget_seconds": max(0, deadline - time.monotonic()),
            "upper_replans": len(plans),
            "lower_updates": len(nominal.updates),
            "net_crank_turns": float(env.q[0, env.crank_q] - q[env.crank_q]) / (2 * math.pi),
            "roll_deg": math.degrees(float(torch.atan2(rotation[0, 2, 1], rotation[0, 2, 2]))),
            "speed_mps": speed,
            **(extra or {}),
        }
        write_json(args.output / "progress.json", item)
        print(json.dumps(item, ensure_ascii=False, allow_nan=False), flush=True)

    def record_frame(terminated=False, truncated=False, desired=None):
        item = frame(env, monitor, terminated=terminated, truncated=truncated)
        item.pop("foot_to_crank_torque_Nm", None)
        item.pop("correct_foot_mean_crank_torque_Nm", None)
        item["legacy_reference_contact_flag"] = item.pop("contact_constraint_failure")
        item["hard_contact_failure"] = False
        item["desired_steer_rad"] = float(env.q[0, env.steer_q]) if desired is None else desired
        return item

    try:
        deadline_check(deadline)
        frames.append(record_frame())
        save_snapshot(
            args.output / "start_state.npz",
            capture_boundary(env, monitor, "gpu" if gpu else "native"),
        )
        for step in range(requested):
            deadline_check(deadline)
            observation = env.observe().clone()
            nominal.observe(observation, step)
            if current_plan is None:
                forecast = nominal.forecast(step, pending_event)
                pending_event = None
                if not plans:
                    stage = "clone_check"
                    progress(
                        {
                            "upper_prediction_steps": settings.horizon_steps,
                            "upper_execute_steps": settings.execute_steps,
                            "lower_update_steps": settings.lower_update_steps,
                            "candidates": settings.candidates,
                            "cem_iterations": settings.iterations,
                            "physical_balance_support": False,
                        }
                    )
                    try:
                        planner.check_clone(forecast, deadline=deadline)
                    finally:
                        write_json(
                            args.output / "clone_check.json",
                            getattr(planner, "last_clone_check", {}),
                        )
                stage = "planning"
                progress()
                for retry in range(settings.lower_resamples_on_infeasible + 1):
                    tick = time.monotonic()
                    current_plan, report = planner.plan(
                        forecast,
                        deadline=deadline,
                        progress=progress,
                        lower_preview=nominal.preview(step),
                    )
                    report.update(
                        step=step,
                        lower_resample=retry,
                        planning_wall_seconds=time.monotonic() - tick,
                        lower_chunk_start=nominal.chunk_start,
                        lower_chunk_age_steps=step - nominal.chunk_start,
                    )
                    if current_plan is not None:
                        break
                    plans.append(report)
                    write_json(args.output / "plans.json", plans)
                    if retry < settings.lower_resamples_on_infeasible:
                        deadline_check(deadline)
                        forecast = nominal.forecast(
                            step, "infeasible_forecast_resample", force=True
                        )
                        progress({"lower_resample": retry + 1})
                plan_index = 0
                if current_plan is None:
                    error = report["reason"]
                    break
                report["adopted_steps"] = min(
                    settings.execute_steps, nominal.next_refresh_in(step), requested - step
                )
                plans.append(report)
                np.savez_compressed(
                    args.output / "latest_plan.npz",
                    controls=current_plan["controls"].cpu().numpy(),
                    nominal=current_plan["nominal"].cpu().numpy(),
                    step=step,
                    lower_chunk_start=nominal.chunk_start,
                )
                write_json(args.output / "plans.json", plans)
            stage = "execution"
            q_before, v_before = env.q[0].cpu().numpy().copy(), env.v[0].cpu().numpy().copy()
            leg_before = env.leg_target[0].cpu().numpy().copy()
            result, ik_errors = planner.execute(current_plan, plan_index)
            _, _, terminated, truncated, _info = result
            physical = bool(terminated[0, 0])
            if not gpu:
                rotation = env.state()[0]
                physical |= (
                    float(torch.acos(rotation[0, 2, 2].clamp(-1, 1))) > cfg["fall_angle_rad"]
                )
            timeout = bool(truncated[0, 0])
            desired = float(current_plan["controls"][plan_index, 0])
            sample = record_frame(physical, timeout, desired)
            frames.append(sample)
            geometry = env.contact_geometry.measure(
                env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
            )
            metrics = monitor.metrics()
            hard_failed = bool(hard_contact_failure(monitor, metrics, geometry, settings)[0])
            frames[-1]["hard_contact_failure"] = hard_failed
            wrench = max(
                float(env.sim.data.xfrc_applied.abs().max()),
                float(env.sim.data.qfrc_applied.abs().max()),
            )
            rows.append(
                {
                    "step": step,
                    "episode_id": 0,
                    "observations": observation[0].cpu().numpy().copy(),
                    "actions": env.previous[0].cpu().numpy().copy(),
                    "next_observations": env.observe()[0].cpu().numpy().copy(),
                    "qpos_before": q_before,
                    "qvel_before": v_before,
                    "qpos_after": sample["qpos"],
                    "qvel_after": sample["qvel"],
                    "leg_target_before": leg_before,
                    "leg_target_after": env.leg_target[0].cpu().numpy().copy(),
                    "crank_before_rad": float(q_before[env.crank_q]),
                    "crank_after_rad": float(sample["qpos"][env.crank_q]),
                    "crank_speed_rad_s": float(sample["crank_speed_rad_s"]),
                    "forward_speed_mps": float(sample["speed_mps"]),
                    "roll_rad": float(sample["roll_rad"]),
                    "roll_rate_rad_s": float(sample["roll_rate_rad_s"]),
                    "actual_steer_rad": float(sample["actual_steer_rad"]),
                    "desired_steer_rad": desired,
                    "motor_torque_Nm": float(sample["motor_torque_Nm"]),
                    "max_applied_wrench": wrench,
                    "hand_region": sample["d_hand_region_score"],
                    "ik_position_error_m": ik_errors[0, 0].cpu().numpy().copy(),
                    "ik_orientation_error_rad": ik_errors[0, 1].cpu().numpy().copy(),
                    "lower_chunk_start": nominal.chunk_start,
                    "upper_plan_id": len(plans) - 1,
                    "terminated": physical,
                    "truncated": timeout,
                    "hard_contact_failure": hard_failed,
                    # Legacy monitor flag is retained only as a clearly named diagnostic.
                    "legacy_reference_contact_flag": bool(monitor.failed[0]),
                    **{
                        k: v[0].cpu().numpy().copy()
                        for k, v in metrics.items()
                        if k
                        not in ("correct_foot_mean_crank_torque_Nm", "contact_constraint_failure")
                    },
                }
            )
            pending_event = planner.lower_refresh_event(current_plan, plan_index)
            plan_index += 1
            if physical or hard_failed:
                error = "physical_failure" if physical else "contact_loss"
                break
            if timeout:
                break
            event_eligible = (
                pending_event and step + 1 - nominal.chunk_start >= settings.lower_min_update_steps
            )
            if plan_index >= plans[-1]["adopted_steps"] or event_eligible:
                plans[-1]["actual_adopted_steps"] = plan_index
                plans[-1]["next_lower_event"] = pending_event
                current_plan = None
                progress()
    except KeyboardInterrupt:
        error = "interrupted"
        raise
    except (RuntimeError, ValueError, FloatingPointError, TimeoutError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        result = qualify(
            rows,
            cfg,
            env.dt,
            requested,
            gpu=gpu and not args.smoke,
            clone_verified=getattr(planner, "last_clone_check", {}).get("passed", False),
            error=error,
        )
        for row in rows:
            row["qualified_demonstration"] = result["qualified_demonstration"]
        result.update(
            wall_seconds=time.monotonic() - started,
            upper_replans=len(plans),
            lower_updates=len(nominal.updates),
            lower_update_log=nominal.updates,
            error_stage=stage if error else None,
        )
        metadata["gpu_validated"] = bool(
            gpu and rows and getattr(planner, "last_clone_check", {}).get("passed")
        )
        write_json(args.output / "run.json", metadata)
        save_rows(args.output / "trajectory.npz", frames)
        save_rows(args.output / "demonstrations.npz", rows)
        write_json(args.output / "plans.json", plans)
        write_json(args.output / "results.json", result)
        if rows:
            save_snapshot(
                args.output / "stopped_state.npz",
                capture_boundary(env, monitor, "gpu" if gpu else "native"),
            )
        if result["qualified_demonstration"]:
            export_dataset(args.output, rows, cfg, env)
        stage = "finished"
        progress(
            {
                "qualified_demonstration": result["qualified_demonstration"],
                "failed_gates": result["failed_gates"],
                "error": error,
            }
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_IL)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument(
        "--planner-config",
        type=Path,
        default=Path("configs/planning/d_unassisted_balance_cem.json"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--sampling-seed", type=int, default=42)
    p.add_argument("--episode-seconds", type=float, default=20.0)
    p.add_argument("--budget-seconds", type=float, default=3600.0)
    p.add_argument("--backend", choices=("gpu", "native"), default="gpu")
    p.add_argument(
        "--prepare-only", action="store_true", help="CPU model/6D IK checks only; no rollout"
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Eight candidates and one CEM iteration; retain configured horizons, never qualified data",
    )
    args = p.parse_args()
    if args.output.exists() or Path(args.checkpoint).name != args.checkpoint:
        p.error("Use a new output directory and a checkpoint filename")
    if any(not math.isfinite(x) or x <= 0 for x in (args.budget_seconds, args.episode_seconds)):
        p.error("Budgets and episode duration must be finite and positive")
    if not args.prepare_only and not args.smoke and args.episode_seconds != 20:
        p.error("Production collection requests 20 seconds; shorter runs require --smoke")
    if args.seed < 0 or args.sampling_seed < 0:
        p.error("Seeds must be nonnegative")
    if args.backend == "native" and not args.prepare_only and not args.smoke:
        p.error("Native CPU is an explicit smoke diagnostic only")
    if (
        not args.prepare_only
        and args.backend == "gpu"
        and (not args.device.startswith("cuda") or not torch.cuda.is_available())
    ):
        p.error("GPU collection requires visible CUDA; no implicit CPU fallback")
    started = time.monotonic()
    meta = json.loads((args.run / "run.json").read_text())
    if meta.get("policy_family") != FAMILY:
        p.error("Start from an IL diffusion checkpoint, not an RL actor")
    cfg = unassisted_config(meta["environment"])
    cfg.update(seed=args.seed, episode_seconds=args.episode_seconds)
    settings = BalanceMpcSettings(**json.loads(args.planner_config.read_text()))
    if args.smoke:
        settings = replace(settings, candidates=8, iterations=1)
    built = build_rider_model(cfg)
    if built[0].neq:
        p.error("No ideal hand connections, seat weld or fixed frame permitted")
    source_model = mujoco.MjModel.from_xml_path(str(args.run / "scene.xml"))
    if model_fingerprint(source_model) != model_fingerprint(built[0]):
        p.error("Source IL physical model differs from current model")
    if args.prepare_only:
        ik = HandlebarIK(built, cfg, settings)
        tests = []
        for steer in (-0.15, 0.0, 0.15):
            offset = np.zeros(14)
            for _ in range(20):
                arm, pos, rot = ik.solve(built[1], steer, np.zeros(3), offset, 0.02)
                offset = arm * cfg["arm_offset_limit_rad"]
            tests.append(
                {
                    "steer_rad": steer,
                    "position_error_m": pos.tolist(),
                    "orientation_error_rad": rot.tolist(),
                }
            )
        report = {
            "protocol": PROTOCOL,
            "gpu_validated": False,
            "rollout_performed": False,
            "physical_balance_support": False,
            "frame_fixed": False,
            "planner": asdict(settings),
            "ik_cases": tests,
        }
        args.output.mkdir(parents=True)
        write_json(args.output / "preparation.json", report)
        print(json.dumps(report, indent=2))
        return
    device = args.device if args.backend == "gpu" else "cpu"
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    policy = load_diffusion(args.run / args.checkpoint, device)
    if settings.horizon_steps > policy.settings.prediction_horizon:
        p.error("Upper lookahead exceeds the available IL forecast")
    if args.backend == "gpu":
        # Library/convolution failures must occur before creating output/worlds.
        sample = torch.zeros(1, policy.settings.observation_horizon, 207, device=device)
        target = torch.zeros(1, policy.settings.prediction_horizon, 35, device=device)
        preflight_cuda_diffusion(policy, sample, target)
        from bicycle_sim.rl.cuda_context import shared_cuda_stream

        context = shared_cuda_stream(args.device)
    else:
        context = nullcontext()
    with precision_mode("ieee"), context, torch.no_grad():
        result = collect(args, cfg, built, policy, settings, deadline=started + args.budget_seconds)
    if result["error"]:
        raise SystemExit(f"Collection stopped: {result['error']}; see {args.output}/results.json")


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.collect_balanced_road_mpc")
    main()
