"""Compare full IL with roll-feedback arm lookup + IL legs, hands and waist.

Single-world paired starts, original road load, zero support/propulsion. Report
closed-loop riding separately from synchronized controller latency.
"""

import argparse
import json
import math
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.collect_balanced_road_mpc import DEFAULT_IL, qualify
from bicycle_sim.cli.collect_supported_road_mpc import save_rows, write_json
from bicycle_sim.cli.evaluate_pedaling_il import frame
from bicycle_sim.control.arm_compliance import (
    ArmServoSettings,
    HandHandlebarMonitor,
    apply_arm_servo_settings,
    summarize_arm_diagnostics,
)
from bicycle_sim.control.balance_mpc import (
    BalanceMpcSettings,
    hard_contact_failure,
    unassisted_config,
)
from bicycle_sim.control.lookup_balance import (
    PROTOCOL,
    ArmTable,
    LookupBalanceController,
    LookupBalanceSettings,
    build_arm_table,
    latency_report,
    rolling_start_velocity,
)
from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_mpc import require_unassisted
from bicycle_sim.rl.dppo_precision import precision_mode
from bicycle_sim.rl.pedaling_diffusion import FAMILY, load_diffusion, preflight_cuda_diffusion
from bicycle_sim.rl.pedaling_mixed import digest
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def link_file(source, target):
    try:
        target.hardlink_to(source)
    except OSError:
        shutil.copyfile(source, target)


def run_trial(
    path,
    env,
    built,
    policy,
    table,
    settings,
    metadata,
    *,
    mode,
    seed,
    steps,
    warmup,
    terminate_on_contact_failure=False,
    initial_speed_mps=0.0,
):
    backend = "gpu" if env.device.startswith("cuda") else "native"
    cfg = env.cfg
    q, ctrl, init = build_start(built, 0)
    if initial_speed_mps:
        velocity, moving_init = rolling_start_velocity(env.m, q, initial_speed_mps)
        install_start(env, q, ctrl, backend, initial_qvel=velocity)
        init.update(moving_init)
    else:
        install_start(env, q, ctrl, backend)
    if hasattr(env, "training_transitions"):
        env.training_transitions = 0
    monitor_settings = BalanceMpcSettings()
    monitor = PedalingContactMonitor(1, env.device, monitor_settings)
    env._planning_pedal_halfsize = torch.as_tensor(
        env.m.geom_size[env.contact_geometry.pedals], device=env.device, dtype=torch.float32
    )
    controller = LookupBalanceController(policy, table, settings, seed=seed)
    hand_monitor = HandHandlebarMonitor(env)
    feedback = mode == "lookup"
    # Warm only compute caches, then reset IL history and its private RNG.
    warmup_times = []
    for _ in range(warmup):
        controller.reset()
        synchronize(env.device)
        tick = time.perf_counter()
        rotation, _, omega = env.state()
        controller.action(env.observe(), rotation, omega, feedback=feedback)
        synchronize(env.device)
        warmup_times.append(time.perf_counter() - tick)
    controller.reset()
    path.mkdir()
    link_file(path.parent / "scene.xml", path / "scene.xml")
    link_file(path.parent / "scene.mjb", path / "scene.mjb")
    write_json(
        path / "run.json", metadata | {"mode": mode, "sampling_seed": seed, "initialization": init}
    )
    print(
        json.dumps(
            {
                "stage": "trial_started",
                "mode": mode,
                "seed": seed,
                "initial_speed_mps": float(env.state()[1][0, 0]),
                "initial_crank_speed_rad_s": float(env.v[0, env.spins[0]]),
                "balance_support_scale": 0.0,
                "crank_motor_assistance": 0.0,
            }
        ),
        flush=True,
    )
    rows, frames, inputs, latencies, updates = [], [], [], [], []
    error = None
    started = time.perf_counter()
    physical_seconds = 0.0
    native_ground_failure = False

    def capture(desired=float("nan"), raw=float("nan"), terminated=False, truncated=False):
        item = frame(env, monitor, terminated=terminated, truncated=truncated)
        item.pop("foot_to_crank_torque_Nm", None)
        item.pop("correct_foot_mean_crank_torque_Nm", None)
        item["legacy_reference_contact_flag"] = item.pop("contact_constraint_failure")
        item.update(
            desired_steer_rad=desired,
            diagnostic_pd_steer_rad=float(
                np.clip(
                    raw, -cfg["steering_reference_limit_rad"], cfg["steering_reference_limit_rad"]
                )
            ),
            raw_desired_steer_rad=raw,
            **{k: v[0].cpu().numpy().copy() for k, v in hand_monitor.metrics(env).items()},
        )
        return item

    def sample_contacts(current, speed_before):
        nonlocal native_ground_failure
        monitor.sample_gpu(current, speed_before)
        hand_monitor.sample_gpu(current)
        if backend == "native":
            floor = env.m.geom("ground").id
            tires = {env.m.geom(f"{side}_wheel_tire").id for side in ("rear", "front")}
            native_ground_failure |= any(
                c.dist <= 0
                and floor in (c.geom1, c.geom2)
                and (c.geom2 if c.geom1 == floor else c.geom1) not in tires
                for c in env.data[0].contact
            )

    try:
        frames.append(capture())
        for step in range(steps):
            count = controller.il.sampled_chunks
            synchronize(env.device)
            tick = time.perf_counter()
            observation = env.observe()
            rotation, _, omega = env.state()
            action, nominal, reference, raw = controller.action(
                observation, rotation, omega, feedback=feedback
            )
            synchronize(env.device)
            latency = time.perf_counter() - tick
            update = controller.il.sampled_chunks > count
            latencies.append(latency)
            updates.append(update)
            if update:
                inputs.append(
                    {
                        "step": step,
                        "history": torch.stack(tuple(controller.il.history), 1)[0]
                        .cpu()
                        .numpy()
                        .copy(),
                        "initial_noise": controller.il.last_noise[0].cpu().numpy().copy(),
                        "predicted_actions": controller.il.last_chunk[0].cpu().numpy().copy(),
                    }
                )
            phase = float(env.q[0, env.crank_q])
            monitor.begin_step()
            hand_monitor.begin_step()
            tick = time.perf_counter()
            _, _, terminated, truncated, _ = env.step(action, substep_callback=sample_contacts)
            synchronize(env.device)
            physical_seconds += time.perf_counter() - tick
            require_unassisted(env)
            R, velocity, _ = env.state()
            physical = bool(terminated[0, 0]) or native_ground_failure
            physical |= float(torch.acos(R[0, 2, 2].clamp(-1, 1))) > cfg["fall_angle_rad"]
            metrics = monitor.metrics()
            geometry = env.contact_geometry.measure(
                env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
            )
            hard = bool(hard_contact_failure(monitor, metrics, geometry, monitor_settings)[0])
            desired = float(reference[0]) if feedback else float("nan")
            frames.append(capture(desired, float(raw[0]), physical, bool(truncated[0, 0])))
            rows.append(
                {
                    "step": step,
                    "observations": observation[0].cpu().numpy().copy(),
                    "actions": env.previous[0].cpu().numpy().copy(),
                    "il_actions": nominal[0].cpu().numpy().copy(),
                    "next_observations": env.observe()[0].cpu().numpy().copy(),
                    "crank_before_rad": phase,
                    "crank_after_rad": float(env.q[0, env.crank_q]),
                    "crank_speed_rad_s": float(env.v[0, env.spins[0]]),
                    "forward_speed_mps": float(velocity[0, 0]),
                    "motor_torque_Nm": float(env.sim.data.actuator_force[0, env.crank_act]),
                    "max_applied_wrench": max(
                        float(env.sim.data.xfrc_applied.abs().max()),
                        float(env.sim.data.qfrc_applied.abs().max()),
                    ),
                    "terminated": physical,
                    "truncated": bool(truncated[0, 0]),
                    "hard_contact_failure": hard,
                    "hand_region": geometry["hand_region"][0].cpu().numpy().copy(),
                    "control_latency_ms": latency * 1000,
                    "il_update": update,
                    **{k: v[0].cpu().numpy().copy() for k, v in hand_monitor.metrics(env).items()},
                    **{
                        k: v[0].cpu().numpy().copy()
                        for k, v in metrics.items()
                        if k
                        not in ("correct_foot_mean_crank_torque_Nm", "contact_constraint_failure")
                    },
                }
            )
            if physical or (hard and terminate_on_contact_failure):
                error = "physical_failure" if physical else "contact_loss"
                break
            if truncated[0, 0]:
                break
            if (step + 1) % 100 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "rollout",
                            "mode": mode,
                            "seed": seed,
                            "seconds": (step + 1) * env.dt,
                            "net_crank_turns": (
                                rows[-1]["crank_after_rad"] - rows[0]["crank_before_rad"]
                            )
                            / (2 * math.pi),
                            "speed_mps": float(velocity[0, 0]),
                        }
                    ),
                    flush=True,
                )
    except KeyboardInterrupt:
        error = "interrupted"
        raise
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        result = qualify(
            rows, cfg, env.dt, steps, gpu=backend == "gpu", clone_verified=None, error=error
        )
        result.update(
            protocol=PROTOCOL,
            mode=mode,
            sampling_seed=seed,
            backend=metadata["backend"],
            gpu_validated=backend == "gpu",
            il_chunks=controller.il.sampled_chunks,
            wall_seconds=time.perf_counter() - started,
            physics_with_contact_monitor_seconds=physical_seconds,
            latency=latency_report(
                latencies,
                dt=env.dt,
                execution_steps=settings.lower_execution_steps,
                update_mask=updates,
            )
            if latencies
            else None,
            warmup_compute_ms=[x * 1000 for x in warmup_times],
            final_roll_deg=math.degrees(frames[-1]["roll_rad"]) if frames else None,
            termination_kind=error,
            contact_termination_enabled=terminate_on_contact_failure,
            first_contact_failure_s=next(
                ((i + 1) * env.dt for i, row in enumerate(rows) if row["hard_contact_failure"]),
                None,
            ),
            planning_clones_applicable=False,
            initial_forward_speed_mps=float(frames[0]["speed_mps"]) if frames else None,
            requested_initial_speed_mps=initial_speed_mps,
            initial_crank_speed_rad_s=float(frames[0]["crank_speed_rad_s"]) if frames else None,
            final_forward_speed_mps=float(frames[-1]["speed_mps"]) if frames else None,
            task_variant="moving_start" if initial_speed_mps else "zero_speed_start",
            arm_servo_override=metadata.get("arm_servo_override"),
            arm_contact_diagnostics=summarize_arm_diagnostics(rows),
            arm_contact_diagnostics_first_second=summarize_arm_diagnostics(
                rows[: round(1 / env.dt)]
            ),
            arm_contact_diagnostics_before_first_contact_failure=summarize_arm_diagnostics(
                rows[
                    : next((i for i, r in enumerate(rows) if r["hard_contact_failure"]), len(rows))
                ]
            ),
        )
        save_rows(path / "trajectory.npz", frames)
        save_rows(path / "transitions.npz", rows)
        save_rows(path / "policy_inputs.npz", inputs)
        write_json(path / "results.json", result)
        print(
            json.dumps(
                {
                    "stage": "trial_finished",
                    "mode": mode,
                    "seed": seed,
                    "duration_s": result["duration_s"],
                    "net_crank_turns": result["net_crank_turns"],
                    "initial_speed_mps": result["initial_forward_speed_mps"],
                    "final_speed_mps": result["final_forward_speed_mps"],
                    "termination_kind": error,
                    "each_hand_peak_net_force_N": result["arm_contact_diagnostics"][
                        "each_hand_peak_net_force_N"
                    ]
                    if result["arm_contact_diagnostics"]
                    else None,
                    "controller_timing_ms": {
                        "il_update_mean": result["latency"]["il_update_ticks"]["mean_ms"]
                        if result["latency"]
                        else None,
                        "between_updates_mean": result["latency"]["between_il_update_ticks"][
                            "mean_ms"
                        ]
                        if result["latency"] and result["latency"]["between_il_update_ticks"]
                        else None,
                    },
                }
            ),
            flush=True,
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_IL)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument(
        "--controller-config", type=Path, default=Path("configs/control/d_lookup_balance_il.json")
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--arm-servo-config",
        type=Path,
        help="Opt-in arm/wrist stiffness and actuator torque limits; fingers/IL actions unchanged",
    )
    p.add_argument("--backend", choices=("gpu", "native"), default="gpu")
    p.add_argument("--sampling-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--controllers", choices=("il", "lookup"), nargs="+", default=["il", "lookup"])
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument(
        "--initial-speed-mps",
        type=float,
        default=0.0,
        help="Once-only forward coasting speed; rider and wheels match, crank starts at zero",
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument(
        "--terminate-on-contact-failure",
        action="store_true",
        help="Optional strict cutoff; default records contact faults and continues until physical termination",
    )
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or Path(args.checkpoint).name != args.checkpoint:
        p.error("Use a new output directory and a checkpoint filename")
    if (
        not math.isfinite(args.seconds)
        or args.seconds <= 0
        or not math.isfinite(args.initial_speed_mps)
        or args.initial_speed_mps < 0
        or args.warmup < 0
        or min(args.sampling_seeds) < 0
        or len(set(args.sampling_seeds)) != len(args.sampling_seeds)
        or len(set(args.controllers)) != len(args.controllers)
    ):
        p.error(
            "Need positive duration, nonnegative initial speed/warmup and distinct seeds/controllers"
        )
    if (
        not args.prepare_only
        and args.backend == "gpu"
        and (not args.device.startswith("cuda") or not torch.cuda.is_available())
    ):
        p.error(
            "GPU evaluation requires visible CUDA; use --backend native explicitly for CPU diagnostics"
        )
    meta = json.loads((args.run / "run.json").read_text())
    if meta.get("policy_family") != FAMILY:
        p.error("Expected the original diffusion IL policy")
    cfg = unassisted_config(meta["environment"])
    cfg.update(episode_seconds=args.seconds, seed=2026)
    settings = LookupBalanceSettings(**json.loads(args.controller_config.read_text()))
    built = build_rider_model(cfg)
    saved = mujoco.MjModel.from_xml_path(str(args.run / "scene.xml"))
    if model_fingerprint(saved) != model_fingerprint(built[0]):
        p.error("Source IL scene differs from current physical model")
    source_fingerprint = model_fingerprint(built[0])
    arm_settings = (
        ArmServoSettings(**json.loads(args.arm_servo_config.read_text()))
        if args.arm_servo_config is not None
        else None
    )
    arm_override = (
        apply_arm_servo_settings(built[0], built[3], arm_settings)
        if arm_settings is not None
        else None
    )
    tick = time.perf_counter()
    table, calibration = build_arm_table(built, cfg, settings)
    calibration["offline_build_seconds"] = time.perf_counter() - tick
    print(json.dumps({"stage": "lookup_calibrated", **calibration}), flush=True)
    steps = round(args.seconds / (built[0].opt.timestep * cfg["control_decimation"]))
    if (
        steps < 1
        or abs(steps * built[0].opt.timestep * cfg["control_decimation"] - args.seconds) > 1e-6
    ):
        p.error("Duration must fall on a control boundary")
    device = args.device if args.backend == "gpu" else "cpu"
    policy = None
    context = nullcontext()
    if not args.prepare_only:
        torch.set_num_threads(1)
        policy = load_diffusion(args.run / args.checkpoint, device)
        if settings.lower_execution_steps > policy.settings.prediction_horizon:
            p.error("IL execution prefix exceeds prediction horizon")
        if args.backend == "gpu":
            preflight_cuda_diffusion(
                policy,
                torch.zeros(1, policy.settings.observation_horizon, 207, device=device),
                torch.zeros(1, policy.settings.prediction_horizon, 35, device=device),
            )
            from bicycle_sim.rl.cuda_context import shared_cuda_stream

            context = shared_cuda_stream(device)
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "arm_table.npz", **table)
    write_json(args.output / "arm_table.json", calibration)
    if arm_override is None:
        shutil.copyfile(args.run / "scene.xml", args.output / "scene.xml")
    else:
        # Save the actually changed gains/force limits for honest rendering and audit.
        mujoco.mj_saveLastXML(str(args.output / "scene.xml"), built[0])
    mujoco.mj_saveModel(built[0], str(args.output / "scene.mjb"))
    metadata = {
        "protocol": PROTOCOL,
        "environment": cfg,
        "controller_settings": asdict(settings),
        "arm_servo_config": str(args.arm_servo_config) if args.arm_servo_config else None,
        "arm_servo_override": arm_override,
        "source_model_fingerprint": source_fingerprint,
        "execution_model_fingerprint": model_fingerprint(built[0]),
        "initial_pose_revalidated_after_servo_change": False if arm_override else None,
        "backend": "not_run_preparation"
        if args.prepare_only
        else ("mjlab/MuJoCo-Warp" if args.backend == "gpu" else "native_cpu_lookup_balance"),
        "prepare_only": args.prepare_only,
        "gpu_validated": False,
        "checkpoint": str((args.run / args.checkpoint).resolve()),
        "checkpoint_sha256": digest(args.run / args.checkpoint),
        "whole_body_control": True,
        "physical_balance_support": False,
        "crank_motor_assistance": 0,
        "frame_fixed": False,
        "road_load_scale": 1,
        "initial_phase_deg": 0,
        "initial_speed_mps": args.initial_speed_mps,
        "task_variant": "moving_start" if args.initial_speed_mps else "zero_speed_start",
        "initial_state_override": {
            "vehicle_and_rider_speed_mps": args.initial_speed_mps,
            "wheel_spin": "speed / actual tire radius",
            "crank_speed_rad_s": 0,
            "applied": "cold reset only; model/training reset configuration is unchanged",
        },
        "lower_prediction_steps": policy.settings.prediction_horizon
        if policy is not None
        else None,
        "lower_execution_steps": settings.lower_execution_steps,
        "upper_update_steps": 1,
        "waist_and_hands": "original IL; only arms are replaced",
        "feedback_formula": "clip(-roll_gain*roll-roll_rate_gain*body_roll_rate)",
        "controllers": args.controllers,
        "sampling_seeds": args.sampling_seeds,
        "paired_trials": "same single world, cold start, weights and IL latent seed; GPU physics is nondeterministic",
        "runtime_optimization": False,
        "lookup_calibration": calibration,
        "timing_warmup_calls": args.warmup,
        "wall_clock_pacing": False,
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "contact_termination_enabled": args.terminate_on_contact_failure,
        "source_sha256": {
            str(path): digest(path)
            for path in (
                Path(__file__),
                Path("src/bicycle_sim/control/lookup_balance.py"),
                Path("src/bicycle_sim/control/pedaling_dataset.py"),
                Path("src/bicycle_sim/rl/pedaling_diffusion.py"),
                Path("src/bicycle_sim/rl/rider_gpu_env.py"),
                Path("src/bicycle_sim/control/arm_compliance.py"),
            )
        },
    }
    write_json(args.output / "run.json", metadata)
    if args.prepare_only:
        return
    trials = []
    with precision_mode("ieee"), context, torch.no_grad():
        if args.backend == "gpu":
            from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

            env = RiderGpuEnv(cfg, device=device, arm_servo_settings=arm_settings)
        else:
            from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv

            env = NativePedalingIlEnv(cfg, built)
        if model_fingerprint(env.m) != model_fingerprint(built[0]):
            raise RuntimeError("Execution model differs from the recorded arm-servo model")
        lookup = ArmTable(table, device)
        for seed in args.sampling_seeds:
            for mode in args.controllers:
                result = run_trial(
                    args.output / f"{mode}_seed{seed}",
                    env,
                    built,
                    policy,
                    lookup,
                    settings,
                    metadata,
                    mode=mode,
                    seed=seed,
                    steps=steps,
                    warmup=args.warmup,
                    terminate_on_contact_failure=args.terminate_on_contact_failure,
                    initial_speed_mps=args.initial_speed_mps,
                )
                trials.append(result)
                metadata["gpu_validated"] = args.backend == "gpu" and any(
                    x["duration_s"] > 0 for x in trials
                )
                write_json(args.output / "run.json", metadata)
                write_json(
                    args.output / "comparison.json",
                    {
                        "finished": len(trials) == len(args.controllers) * len(args.sampling_seeds),
                        "trials": trials,
                    },
                )


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.evaluate_lookup_balance_il")
    main()
