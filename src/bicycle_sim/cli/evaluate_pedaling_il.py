"""Closed-loop IL evaluation; stop and save at the first failure."""

import argparse
import hashlib
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.collect_pedaling_mpc import qualify_episode
from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, require_unassisted


def frame(env, monitor, *, terminated=False, truncated=False):
    geometry = env.contact_geometry.measure(
        env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
    )
    rotation, velocity, omega = env.state()
    metrics = monitor.metrics()
    values = {
        "qpos": env.q[0],
        "qvel": env.v[0],
        "action": env.previous[0],
        "support_normal_force_N": env.support_forces[0],
        "finger_normal_force_N": env.finger_forces[0],
        "d_hand_region_score": geometry["hand_region"][0],
        "d_foot_pose_quality": geometry["foot_pose"][0],
        "d_grasp_pose_quality": geometry["hand_pose"][0],
        "leg_executed_target_rad": env.leg_target[0],
        "pedal_joint_angle_rad": env.q[0, env.maps["pedal_q"]],
        "pedal_joint_velocity_rad_s": env.v[0, env.maps["pedal_v"]],
        "crank_speed_rad_s": env.v[0, env.spins[0]],
        "crank_assistance": env.assistance[0],
        "motor_torque_Nm": env.sim.data.actuator_force[0, env.crank_act],
        "foot_to_crank_torque_Nm": env.pedal_torque[0],
        "roll_rad": torch.atan2(rotation[0, 2, 1], rotation[0, 2, 2]),
        "roll_rate_rad_s": omega[0, 0],
        "speed_mps": velocity[0, 0],
        "actual_steer_rad": env.q[0, env.steer_q],
        **{key: value[0] for key, value in metrics.items()},
    }
    return {
        **{key: value.detach().cpu().numpy().copy() for key, value in values.items()},
        "episode_id": 0,
        "time_s": int(env.length[0]) * env.dt,
        "desired_steer_rad": float("nan"),
        "terminated": terminated,
        "truncated": truncated,
    }


def save_boundary(output, env, monitor, backend, observation):
    """Save integration/controller/contact state without stepping or resetting."""
    from bicycle_sim.control.pedaling_snapshot import capture_boundary, save_snapshot

    snapshot = capture_boundary(env, monitor, backend)
    snapshot["observation"] = observation.detach().cpu().numpy().copy()
    save_snapshot(output / "stopped_state.npz", snapshot)


def run(args, metadata):
    from gymnasium.spaces import Box

    from bicycle_sim.rl.rider_model import build_rider_model
    from bicycle_sim.rl.skrl_agents import Policy

    cfg = metadata["environment"] | {"num_envs": 1}
    from bicycle_sim.rl.contact_power import CONTACT_ONLY_PROTOCOL, POWER_DISABLED

    cfg["d_contact_power_definition"] = POWER_DISABLED
    settings = PedalingMpcSettings()
    if cfg.get("leg_control_mode") != "direct_position" or not cfg.get("d_stationary_trainer"):
        raise ValueError(
            "This entry requires a fixed stand; supported-road DPPO uses bicycle_sim.cli.validate_pedaling_dppo"
        )
    if args.backend == "native":
        from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv

        env = NativePedalingIlEnv(cfg, build_rider_model(cfg))
        device = "cpu"
    else:
        from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

        env = RiderGpuEnv(cfg, device=args.device)
        device = args.device
    if args.steps > env.max_steps:
        raise ValueError("Requested evaluation exceeds the episode horizon")
    checkpoint = args.run / args.checkpoint
    from bicycle_sim.rl.pedaling_diffusion import FAMILY, DiffusionController, load_diffusion
    from bicycle_sim.rl.pedaling_dppo import FAMILY as DPPO_FAMILY
    from bicycle_sim.rl.pedaling_dppo import load_dppo

    diffusion = None
    if metadata.get("policy_family") in (FAMILY, DPPO_FAMILY):
        if args.controller != "actor":
            raise ValueError("Diffusion evaluation supports actor only")
        if metadata["policy_family"] == DPPO_FAMILY:
            policy = load_dppo(checkpoint, device)
            policy.evaluation_exploration = getattr(args, "dppo_exploration", False)
        else:
            if getattr(args, "dppo_exploration", False):
                raise ValueError("Exploration evaluation requires a DPPO checkpoint")
            policy = load_diffusion(checkpoint, device)
        diffusion = DiffusionController(
            policy,
            seed=getattr(args, "sampling_seed", 42),
            execution_horizon=getattr(args, "execution_horizon", None),
            inference_steps=getattr(args, "inference_steps", None),
        )
    else:
        policy = Policy(
            Box(-np.inf, np.inf, (207,), np.float32),
            Box(-1, 1, (35,), np.float32),
            device,
            cfg["hidden_dims"],
            raw_gaussian=True,
        ).to(device)
        policy.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)["policy"]
        )
        policy.eval()
    teacher = None
    if args.controller == "teacher":
        with np.load(args.run / "dataset_absolute.npz") as archive:
            teacher = torch.as_tensor(archive["actions"], device=device)
        if args.steps > len(teacher):
            raise ValueError("Not enough recorded teacher actions for this replay")
    monitor = PedalingContactMonitor(1, device, settings)
    env._planning_pedal_halfsize = torch.as_tensor(
        env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=device
    )
    phase = getattr(args, "phase_deg", None)
    if phase is not None:
        from bicycle_sim.control.pedaling_dataset import build_start, install_start

        q, ctrl, initialization = build_start(build_rider_model(cfg), phase)
        install_start(env, q, ctrl, args.backend)
        monitor.reset()
    else:
        initialization = None
    from bicycle_sim.control.pedaling_snapshot import capture_boundary, save_snapshot

    if any(
        not np.isfinite(t)
        or t <= 0
        or abs(t / env.dt - round(t / env.dt)) > 1e-5
        or round(t / env.dt) > args.steps
        for t in getattr(args, "snapshot_times", [])
    ):
        raise ValueError(
            "Snapshot times must be positive control boundaries within requested steps"
        )
    snapshot_steps = {round(t / env.dt) for t in getattr(args, "snapshot_times", [])}
    saved_snapshots = []
    sampled_chunks = []
    frames, rows, observations, predictions = [frame(env, monitor)], [], [], []
    stop_reason, physical_error = "requested_steps_complete", None
    mujoco.mj_saveLastXML(str(args.output / "scene.xml"), env.m)
    started = time.monotonic()
    for step in range(args.steps):
        observation = env.observe()
        with torch.no_grad():
            if diffusion is None:
                raw_action = policy.compute({"states": observation}, "policy")[0]
            else:
                previous_chunks = diffusion.sampled_chunks
                raw_action = diffusion.action(observation)
                if diffusion.sampled_chunks != previous_chunks:
                    sampled_chunks.append(
                        {
                            "control_step": step,
                            "observations": torch.stack(tuple(diffusion.history), dim=1)[0]
                            .cpu()
                            .numpy()
                            .copy(),
                            "actions": diffusion.last_chunk[0].cpu().numpy().copy(),
                            "initial_noise": diffusion.last_noise[0].cpu().numpy().copy(),
                        }
                    )
            action = (
                teacher[step : step + 1] if args.controller == "teacher" else raw_action
            ).clamp(-1, 1)
        observations.append(observation[0].cpu().numpy().copy())
        predictions.append(raw_action[0].cpu().numpy().copy())
        crank_before = float(env.q[0, env.crank_q])
        internal_monitor = monitor is getattr(env, "contact_power_monitor", None)
        if not internal_monitor:
            monitor.begin_step()
        try:
            _, _, terminated, truncated, _ = env.step(
                action, substep_callback=None if internal_monitor else monitor.sample_gpu
            )
            require_unassisted(env)
        except (RuntimeError, FloatingPointError) as exc:
            physical_error, stop_reason = str(exc), "physics_failure"
            break
        sample = frame(
            env, monitor, terminated=bool(terminated[0, 0]), truncated=bool(truncated[0, 0])
        )
        frames.append(sample)
        fingers = sample["finger_normal_force_N"].reshape(2, 3) > 0.5
        row = {
            "crank_before_rad": crank_before,
            "crank_after_rad": float(env.q[0, env.crank_q]),
            "crank_speed_rad_s": float(sample["crank_speed_rad_s"]),
            "hand_region": sample["d_hand_region_score"],
            "hand_opposition": fingers[:, 0] & fingers[:, 1:].any(-1),
            "foot_normal_N": sample["support_normal_force_N"][1:],
            "motor_torque_Nm": float(sample["motor_torque_Nm"]),
            "terminated": bool(terminated[0, 0]),
            "truncated": bool(truncated[0, 0]),
            **{key: value[0].cpu().numpy().copy() for key, value in monitor.metrics().items()},
        }
        rows.append(row)
        boundary_step = step + 1
        if (
            boundary_step in snapshot_steps
            and not row["terminated"]
            and not bool(truncated[0, 0])
            and not bool(monitor.failed[0])
        ):
            path = args.output / f"boundary_{boundary_step:04d}.npz"
            save_snapshot(path, capture_boundary(env, monitor, args.backend))
            saved_snapshots.append(
                {
                    "step": boundary_step,
                    "file": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        if row["terminated"] or bool(monitor.failed[0]):
            stop_reason = (
                "physical_termination" if row["terminated"] else "contact_constraint_failure"
            )
            break
    # No auto-reset or recovery. Preserve the boundary for later investigation.
    save_boundary(args.output, env, monitor, args.backend, env.observe())
    np.savez_compressed(
        args.output / "trajectory.npz",
        **{key: np.asarray([row[key] for row in frames]) for key in frames[0]},
    )
    np.savez_compressed(
        args.output / "policy_inputs.npz",
        observations=np.asarray(observations),
        raw_predictions=np.asarray(predictions),
    )
    if sampled_chunks:
        np.savez_compressed(
            args.output / "sampled_chunks.npz",
            **{key: np.asarray([c[key] for c in sampled_chunks]) for key in sampled_chunks[0]},
        )
    if snapshot_steps:
        manifest = {
            "version": 1,
            "backend": args.backend,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "trajectory_sha256": hashlib.sha256(
                (args.output / "trajectory.npz").read_bytes()
            ).hexdigest(),
            "policy_inputs_sha256": hashlib.sha256(
                (args.output / "policy_inputs.npz").read_bytes()
            ).hexdigest(),
            "requested_steps": sorted(snapshot_steps),
            "snapshots": saved_snapshots,
            "missing_steps": sorted(snapshot_steps - {r["step"] for r in saved_snapshots}),
        }
        (args.output / "boundary_snapshots.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = qualify_episode(rows, settings, env.dt)
    from bicycle_sim.control.pedaling_startup import qualify_startup

    summary["startup_protocol"] = qualify_startup(
        rows, settings, env.dt, args.backend, error=physical_error
    )
    first_crossing = next(
        (
            i + 1
            for i, row in enumerate(rows)
            if row["crank_after_rad"] - rows[0]["crank_before_rad"] >= 4 * math.pi
        ),
        None,
    )
    summary["first_two_turns"] = (
        qualify_startup(rows[:first_crossing], settings, env.dt, args.backend)
        if first_crossing is not None
        else None
    )
    summary["qualified_demonstration"] = summary["startup_protocol"]["qualified_demonstration"]
    summary["failed_gates"] = summary["startup_protocol"]["failed_gates"]
    summary.update(
        {
            "controller": args.controller,
            "power_definition": POWER_DISABLED,
            "qualification_protocol": CONTACT_ONLY_PROTOCOL,
            "contact_work_statistics": False,
            "contact_work_reward": False,
            "backend": args.backend,
            "requested_steps": args.steps,
            "executed_steps": len(rows),
            "requested_steps_completed": len(rows) == args.steps,
            "stop_reason": stop_reason,
            "physics_error": physical_error,
            "physical_failure": summary.get("physical_failure", False)
            or physical_error is not None,
            "wall_seconds": time.monotonic() - started,
            "free_riding_success": False,
            "native_result_is_gpu_validation": False,
            "net_crank_turns_from_saved_poses": float(
                (frames[-1]["qpos"][env.crank_q] - frames[0]["qpos"][env.crank_q]) / (2 * math.pi)
            ),
        }
    )
    if stop_reason == "physics_failure":
        summary["qualified_demonstration"] = False
    if diffusion is not None:
        from dataclasses import asdict

        summary["diffusion_sampling"] = {
            "policy_family": metadata["policy_family"],
            "dppo_exploration": getattr(policy, "evaluation_exploration", False),
            "settings": asdict(policy.settings),
            "sampling_seed": diffusion.seed,
            "execution_horizon": diffusion.execution_horizon,
            "inference_steps": diffusion.inference_steps,
            "sampled_chunks": diffusion.sampled_chunks,
            "sampling_seconds": diffusion.sampling_seconds,
            "control_dt_s": env.dt,
            "prediction_seconds": policy.settings.prediction_horizon * env.dt,
            "execution_seconds": diffusion.execution_horizon * env.dt,
            "deterministic_ddim_given_initial_noise": not getattr(
                policy, "evaluation_exploration", False
            ),
            "sampling_seed_controls_denoising_noise": getattr(
                policy, "evaluation_exploration", False
            ),
            "gpu_physics_deterministic": False,
        }
    run_meta = {
        **metadata,
        "backend": "native_cpu_il_rollout" if args.backend == "native" else "mjlab/MuJoCo-Warp",
        "controller": (
            "diffusion_ddim_receding_horizon"
            if diffusion is not None
            else "ppo_mean_policy"
            if args.controller == "actor"
            else "recorded_absolute_teacher_actions"
        ),
        "source_il_run": str(args.run),
        "checkpoint": str(checkpoint),
        "evaluation": True,
        "environment": cfg,
        "learning": False,
        "power_definition": POWER_DISABLED,
        "qualification_protocol": summary["qualification_protocol"],
        "initialization": initialization,
    }
    (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    (args.output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--backend", choices=("gpu", "native"), default="gpu")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--controller", choices=("actor", "teacher"), default="actor")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--phase-deg",
        type=float,
        help="Nominal IK cold start at this crank phase; all velocities zero",
    )
    parser.add_argument(
        "--snapshot-times",
        type=float,
        nargs="*",
        default=[],
        help="Save complete safe actor boundaries during this actual rollout",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--power-definition",
        choices=("disabled",),
        default="disabled",
        help="Contact work statistics and rewards have been retired",
    )
    parser.add_argument(
        "--sampling-seed", type=int, default=42, help="Diffusion initial-noise stream"
    )
    parser.add_argument("--execution-horizon", type=int, help="Override diffusion execution prefix")
    parser.add_argument("--inference-steps", type=int, help="Override diffusion DDIM steps")
    parser.add_argument(
        "--dppo-exploration",
        action="store_true",
        help="Evaluate the stochastic DPPO training sampler without updates",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase_deg is not None and args.controller != "actor":
        parser.error(
            "Phase cold starts are for actor evaluation; recorded teacher replay keeps its original start"
        )
    if min(args.steps, args.threads) < 1 or (
        args.phase_deg is not None and not np.isfinite(args.phase_deg)
    ):
        parser.error("steps and threads must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new output directory")
    if args.backend == "gpu" and (
        not torch.cuda.is_available() or not args.device.startswith("cuda")
    ):
        parser.error(
            "GPU evaluation requires visible CUDA; explicitly use --backend native for a CPU diagnostic"
        )
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.run / "run.json").read_text())
    context = nullcontext()
    if args.backend == "gpu":
        from bicycle_sim.rl.cuda_context import shared_cuda_stream

        context = shared_cuda_stream(args.device)
    with context:
        run(args, metadata)


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.evaluate_pedaling_il")
    main()
