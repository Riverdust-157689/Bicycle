"""Short paired supported-road expert collection with scripted real-arm turns."""

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.collect_supported_road_mpc import collect_attempt, write_json
from bicycle_sim.control.arm_compliance import summarize_arm_diagnostics
from bicycle_sim.control.lookup_balance import rolling_start_velocity
from bicycle_sim.control.pedaling_dataset import build_start
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, validate_planning_environment
from bicycle_sim.control.steering_disturbance import (
    PROTOCOL,
    SteeringDisturbanceMpc,
    SteeringDisturbanceSettings,
    TorsoFrameArmIK,
    qualify_disturbance,
)
from bicycle_sim.rl.dppo_precision import precision_mode
from bicycle_sim.rl.pedaling_mixed import digest
from bicycle_sim.rl.rider_model import build_rider_model
from bicycle_sim.rl.riding_speed import validate_speed_objective


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/bicycle_d_supported_road_mpc.json")
    )
    p.add_argument(
        "--planner-config",
        type=Path,
        default=Path("configs/planning/d_supported_road_disturbance_cem.json"),
    )
    p.add_argument(
        "--disturbance-config",
        type=Path,
        default=Path("configs/control/d_supported_steering_disturbance.json"),
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backend", choices=("gpu", "native"), default="gpu")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--cases", nargs="+", choices=("straight", "perturb"), default=["straight", "perturb"]
    )
    p.add_argument("--episode-seconds", type=float, default=8.0)
    p.add_argument(
        "--initial-speed-mps",
        type=float,
        default=1.0,
        help="Cold-start vehicle/rider speed only; matching wheel spin, crank at rest",
    )
    p.add_argument("--budget-seconds", type=float, default=1800.0)
    p.add_argument("--attempt-budget-seconds", type=float, default=900.0)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--smoke", action="store_true", help="Explicit C4/H4/E2 interface check; never IL data"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    started = time.monotonic()
    if args.output.exists() or len(set(args.cases)) != len(args.cases):
        p.error("Use a new output directory and distinct cases")
    if (
        any(
            not math.isfinite(v) or v <= 0
            for v in (args.episode_seconds, args.budget_seconds, args.attempt_budget_seconds)
        )
        or args.seed < 0
        or not math.isfinite(args.initial_speed_mps)
        or args.initial_speed_mps < 0
    ):
        p.error("Need positive finite durations/budgets and nonnegative seed/initial speed")
    if args.backend == "native" and not (args.prepare_only or args.smoke):
        p.error("Native execution is only an explicitly labelled --smoke diagnostic")
    if (
        not args.prepare_only
        and args.backend == "gpu"
        and (not args.device.startswith("cuda") or not torch.cuda.is_available())
    ):
        p.error("Requires visible CUDA; no CPU collection fallback")
    cfg = json.loads(args.config.read_text())
    # Validate the source recipe first; don't silently repair invalid inputs.
    validate_speed_objective(cfg["speed_objective"], cfg["episode_seconds"])
    speed_objective = dict(cfg["speed_objective"])
    speed_objective["startup_grace_seconds"] = min(
        speed_objective.get("startup_grace_seconds", 0), args.episode_seconds / 2
    )
    speed_objective["success_tail_seconds"] = min(
        speed_objective["success_tail_seconds"],
        args.episode_seconds - speed_objective["startup_grace_seconds"],
    )
    # The native diagnostic does not build EpisodeSpeedMetrics. Run the same
    # validation as RiderGpuEnv here, before audits, outputs or GPU allocation.
    validate_speed_objective(speed_objective, args.episode_seconds)
    cfg.update(num_envs=1, seed=args.seed, episode_seconds=args.episode_seconds)
    cfg["speed_objective"] = speed_objective
    validate_planning_environment(cfg)
    if cfg.get("pedaling_planning_mode") != "supported_road":
        p.error("Requires the explicit roll-supported road environment")
    settings = PedalingMpcSettings(**json.loads(args.planner_config.read_text()))
    if settings.heading_weight or settings.lateral_position_weight:
        p.error(
            "Scripted turns require heading/lateral-position costs = 0, not a straight-road objective"
        )
    disturbance = SteeringDisturbanceSettings(**json.loads(args.disturbance_config.read_text()))
    if not args.smoke and args.episode_seconds not in (8, 20):
        p.error("Use 8s screening or 20s collection; other lengths require --smoke")
    if "perturb" in args.cases and not args.smoke and args.episode_seconds < disturbance.end_s + 1:
        p.error("Leave at least 1s of recovery after the complete disturbance")
    if "perturb" in args.cases and disturbance.amplitude_deg <= 0:
        p.error("Perturb case requires a nonzero steering amplitude")
    if math.radians(disturbance.amplitude_deg) > cfg["steering_reference_limit_rad"]:
        p.error("Disturbance exceeds the configured steering limit")
    if args.smoke:
        settings = replace(
            settings, candidates=4, horizon_steps=4, knots=2, iterations=1, execute_steps=2
        )
    built = build_rider_model(cfg)
    if built[0].neq:
        p.error("No frame/rider welds are allowed")
    dt = built[0].opt.timestep * cfg["control_decimation"]
    steps = round(args.episode_seconds / dt)
    if steps < 1 or abs(steps * dt - args.episode_seconds) > 1e-6:
        p.error("Duration must be on a control boundary")
    q, ctrl, initialization = build_start(built, 0)
    velocity, moving_initialization = rolling_start_velocity(built[0], q, args.initial_speed_mps)
    initialization.update(moving_initialization)
    args.output.mkdir(parents=True)
    mujoco.mj_saveLastXML(str(args.output / "scene.xml"), built[0])
    mujoco.mj_saveModel(built[0], str(args.output / "scene.mjb"))
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "planner": asdict(settings),
        "disturbance": asdict(disturbance),
        "cases": args.cases,
        "seed": args.seed,
        "phase_deg": 0,
        "initialization": initialization,
        "episode_seconds": args.episode_seconds,
        "budget_seconds": args.budget_seconds,
        "attempt_budget_seconds": args.attempt_budget_seconds,
        "backend": "not_run_preparation"
        if args.prepare_only
        else ("mjlab/MuJoCo-Warp" if args.backend == "gpu" else "native_cpu_disturbance_smoke"),
        "prepare_only": args.prepare_only,
        "smoke_only": args.smoke,
        "whole_body_control": True,
        "physical_balance_support": True,
        "balance_support_kind": "roll_pd_torque_only",
        "frame_fixed": False,
        "road_load_scale": 1,
        "initial_speed_mps": args.initial_speed_mps,
        "task_variant": "moving_start" if args.initial_speed_mps else "zero_speed_start",
        "initial_state_override": moving_initialization,
        "vehicle_speed_reference": "linear ramp from actual cold-start speed to target speed",
        "crank_motor_assistance": 0,
        "steer_motor_assistance": 0,
        "arm_control": "online bounded IK in the actual torso frame; original joint servos",
        "searched_action_channels": "hand14:20, leg20:32, waist32:35; arms overwritten by IK",
        "lower_actions": "actual absolute targets after real-state MPC; not old replay labels",
        "reference_future": "known scripted commands, 64 samples; not added to the 207 actor input",
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "old_demonstrations_used": False,
        "training_started": False,
        "source_sha256": {
            str(path): digest(path)
            for path in (
                Path(__file__),
                Path("src/bicycle_sim/control/steering_disturbance.py"),
                Path("src/bicycle_sim/control/pedaling_mpc.py"),
                Path("src/bicycle_sim/cli/collect_supported_road_mpc.py"),
                Path("src/bicycle_sim/control/arm_compliance.py"),
                Path("src/bicycle_sim/control/lookup_balance.py"),
                Path("src/bicycle_sim/control/pedaling_dataset.py"),
            )
        },
    }
    write_json(args.output / "run.json", metadata)
    print(
        json.dumps(
            {
                "stage": "experiment_configured",
                "backend": metadata["backend"],
                "cases": args.cases,
                "episode_seconds": args.episode_seconds,
                "initial_speed_mps": args.initial_speed_mps,
                "candidates": settings.candidates,
                "horizon_steps": settings.horizon_steps,
                "execute_steps": settings.execute_steps,
                "roll_support": cfg["d_curriculum"],
                "amplitude_deg": disturbance.amplitude_deg,
                "budget_seconds": args.budget_seconds,
                "speed_startup_grace_seconds": speed_objective["startup_grace_seconds"],
                "speed_tail_seconds": speed_objective["success_tail_seconds"],
            }
        ),
        flush=True,
    )
    if args.prepare_only:
        # Validate the vectorized FK against native MuJoCo without physics steps.
        ik = TorsoFrameArmIK(built, cfg, disturbance, "cpu")
        data = mujoco.MjData(built[0])
        data.qpos[:] = q
        mujoco.mj_kinematics(built[0], data)
        positions, _, _, _ = ik.forward(
            torch.as_tensor(q[built[3]["arm_q"]][None], dtype=torch.float32)
        )
        R = data.xmat[ik.torso].reshape(3, 3)
        native = (R.T @ (data.site_xpos[ik.sites] - data.xpos[ik.torso]).T).T
        error = float(abs(positions[0].numpy() - native).max())
        if error > 2e-6:
            raise RuntimeError(f"Torso-frame FK does not agree with MuJoCo: {error}")
        write_json(
            args.output / "preparation.json",
            {"fk_max_error_m": error, "gpu_validated": False, "initialization": initialization},
        )
        print(
            json.dumps({"stage": "prepared_only", "fk_max_error_m": error, "gpu_validated": False}),
            flush=True,
        )
        return
    deadline = started + args.budget_seconds
    context = nullcontext()
    if args.backend == "gpu":
        from bicycle_sim.rl.cuda_context import shared_cuda_stream

        context = shared_cuda_stream(args.device)
    manifest = {"finished": False, "attempts": [], "budget_used_seconds": 0.0}
    write_json(args.output / "manifest.json", manifest)
    try:
        with precision_mode("ieee"), context, torch.no_grad():
            torch.set_num_threads(1)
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
            for case in args.cases:
                if time.monotonic() >= deadline:
                    manifest["stop_reason"] = "wall_budget_exhausted"
                    break
                wave = replace(disturbance, amplitude_deg=0) if case == "straight" else disturbance
                planner = SteeringDisturbanceMpc(
                    env,
                    rollout,
                    built,
                    settings,
                    wave,
                    seed=args.seed,
                    clone_factory=clone_factory,
                    require_repeatability=False,
                )
                path = args.output / case
                case_metadata = metadata | {"case": case, "disturbance": asdict(wave)}
                print(
                    json.dumps(
                        {"stage": "case_started", "case": case, "disturbance": asdict(wave)}
                    ),
                    flush=True,
                )

                def check(
                    rows, plan_settings, environment, step_dt, count, case_wave=wave, **kwargs
                ):
                    return qualify_disturbance(
                        rows,
                        plan_settings,
                        case_wave,
                        environment,
                        step_dt,
                        count,
                        smoke=args.smoke,
                        **kwargs,
                    )

                result = collect_attempt(
                    path,
                    env,
                    planner,
                    q,
                    ctrl,
                    case_metadata,
                    deadline=min(deadline, time.monotonic() + args.attempt_budget_seconds),
                    requested_steps=steps,
                    scene_path=args.output / "scene.mjb",
                    backend=args.backend,
                    qualifier=check,
                    initial_qvel=velocity if args.initial_speed_mps else None,
                )
                try:
                    (path / "scene.xml").hardlink_to(args.output / "scene.xml")
                except OSError:
                    import shutil

                    shutil.copyfile(args.output / "scene.xml", path / "scene.xml")
                rows = []
                if (path / "demonstrations.npz").is_file():
                    with np.load(path / "demonstrations.npz") as archive:
                        arrays = {k: archive[k].copy() for k in archive.files}
                    rows = [
                        {k: v[i] for k, v in arrays.items()} for i in range(len(arrays["actions"]))
                    ]
                checked = qualify_disturbance(
                    rows,
                    settings,
                    wave,
                    cfg,
                    dt,
                    steps,
                    error=result["error"],
                    gpu=args.backend == "gpu",
                    smoke=args.smoke,
                )
                result.update(checked)
                result.update(
                    task_variant=metadata["task_variant"],
                    requested_initial_speed_mps=args.initial_speed_mps,
                    arm_contact_diagnostics=summarize_arm_diagnostics(rows),
                    clone_verified=bool(getattr(planner, "last_clone_check", {}).get("passed")),
                )
                if not result["clone_verified"]:
                    result["failed_gates"].append("clone_check")
                    result.update(
                        screen_passed=False,
                        diagnostic_screen_passed_except_gpu=False,
                        qualified_demonstration=False,
                        data_usable_for_il=False,
                    )
                if rows:
                    arrays["qualified_demonstration"][:] = result["qualified_demonstration"]
                    np.savez_compressed(path / "demonstrations.npz", **arrays)
                write_json(path / "results.json", result)
                manifest["attempts"].append({"case": case, "path": str(path), **result})
                manifest["budget_used_seconds"] = time.monotonic() - started
                write_json(args.output / "manifest.json", manifest)
                print(
                    json.dumps(
                        {
                            "stage": "case_finished",
                            "case": case,
                            "seconds": result["duration_s"],
                            "net_crank_turns": result["net_crank_turns"],
                            "screen_passed": result["screen_passed"],
                            "steering": result["steering"],
                            "failed_gates": result["failed_gates"],
                        }
                    ),
                    flush=True,
                )
                if case == "straight" and not result["diagnostic_screen_passed_except_gpu"]:
                    manifest["stop_reason"] = (
                        "straight_control_failed; inspect before spending on perturbations"
                    )
                    break
    finally:
        manifest["budget_used_seconds"] = time.monotonic() - started
        manifest["all_cases_completed"] = len(manifest["attempts"]) == len(args.cases)
        manifest["finished"] = True
        manifest["status"] = "finished" if manifest["all_cases_completed"] else "stopped"
        write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
