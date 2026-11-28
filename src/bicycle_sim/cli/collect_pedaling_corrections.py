"""Replay an IL failure, fork complete pre-failure states, collect MPC corrections."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.evaluate_pedaling_il import frame
from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_corrections import qualify_correction
from bicycle_sim.control.pedaling_mpc import (
    PedalingMpcSettings,
    PedalingSamplingMpc,
    require_unassisted,
)
from bicycle_sim.control.pedaling_snapshot import capture_boundary, restore_boundary, save_snapshot


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def save_rows(path, rows):
    if rows:
        np.savez_compressed(path, **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})


def run_branch(output, env, monitor, snapshot, args, policy, planner=None):
    output.mkdir()
    restore_report = restore_boundary(env, monitor, snapshot, args.backend)
    monitor.include_force_vectors = True
    save_snapshot(output / "start_state.npz", snapshot)
    root_meta = json.loads((args.output / "run.json").read_text())
    write_json(
        output / "run.json",
        root_meta
        | {
            "controller": "cem_sampling_mpc" if planner is not None else "ppo_mean_policy",
            "source_il_run": root_meta["source_rollout"],
            "backend": "native_cpu_il_rollout" if args.backend == "native" else "mjlab/MuJoCo-Warp",
            "whole_body_control": True,
            "training_method": "behavior_cloning" if planner is None else "sampling_mpc",
            "evaluation": True,
            "learning": False,
        },
    )
    mujoco.mj_saveLastXML(str(output / "scene.xml"), env.m)
    frames, rows, transitions, plans = [frame(env, monitor)], [], [], []
    pending, error, stop_reason = [], None, "requested_steps_complete"
    started = time.monotonic()
    for step in range(args.steps):
        if int(env.length[0]) >= env.max_steps:
            stop_reason = "episode_horizon_reached"
            break
        observation = env.observe().clone()
        before = env.leg_target.clone()
        phase = float(env.q[0, env.crank_q])
        try:
            if planner is None:
                with torch.no_grad():
                    action = policy.compute({"states": observation}, "policy")[0].clamp(-1, 1)
                monitor.begin_step()
                _, _, terminated, truncated, _ = env.step(
                    action, substep_callback=monitor.sample_gpu
                )
            else:
                if not pending:
                    actions, report = planner.plan()
                    plans.append({"step": step, **report})
                    # Persist rejected candidates too, including the all-infeasible case.
                    write_json(output / "plans.json", plans)
                    print(
                        json.dumps(
                            {
                                "branch": output.parent.name,
                                "step": step,
                                "best_cost": report.get("best_cost"),
                                "reason": report.get("reason"),
                                "elapsed_s": time.monotonic() - started,
                            }
                        ),
                        flush=True,
                    )
                    if actions is None:
                        stop_reason = "all_candidates_failed"
                        break
                    pending = list(actions)
                _, _, terminated, truncated, _ = planner.execute(pending.pop(0)[None])
            require_unassisted(env)
            sample = frame(
                env, monitor, terminated=bool(terminated[0, 0]), truncated=bool(truncated[0, 0])
            )
            # Joint torque and contact torque are separate; neither is inferred from work/omega.
            sample["leg_joint_position_rad"] = env.q[0, env.maps["leg_q"]].cpu().numpy().copy()
            sample["leg_actuator_torque_Nm"] = (
                env.sim.data.actuator_force[0, env.maps["leg_act"]].cpu().numpy().copy()
            )
            if len(frames) == 1:
                frames[0]["leg_joint_position_rad"] = frames[0]["qpos"][
                    env.maps["leg_q"].cpu().numpy()
                ]
                frames[0]["leg_actuator_torque_Nm"] = np.zeros(12)
            frames.append(sample)
            metrics = {k: v[0].cpu().numpy().copy() for k, v in monitor.metrics().items()}
            row = {
                "crank_before_rad": phase,
                "crank_after_rad": float(env.q[0, env.crank_q]),
                "crank_speed_rad_s": float(sample["crank_speed_rad_s"]),
                "motor_torque_Nm": float(sample["motor_torque_Nm"]),
                "hand_region": sample["d_hand_region_score"],
                "terminated": bool(terminated[0, 0]),
                "truncated": bool(truncated[0, 0]),
                **metrics,
            }
            rows.append(row)
            transitions.append(
                {
                    "observations": observation[0].cpu().numpy().copy(),
                    "next_observations": env.observe()[0].cpu().numpy().copy(),
                    "actions": env.previous[0].cpu().numpy().copy(),
                    "leg_target_before": before[0].cpu().numpy().copy(),
                    "leg_target_after": env.leg_target[0].cpu().numpy().copy(),
                    "step": step,
                    **row,
                }
            )
            if row["terminated"] or row["truncated"] or bool(monitor.failed[0]):
                stop_reason = "physical_or_contact_failure"
                break
        except (RuntimeError, FloatingPointError) as exc:
            error, stop_reason = str(exc), "physics_or_planning_failure"
            break
    report = qualify_correction(
        rows, monitor.settings, env.dt, args.steps, backend=args.backend, error=error
    )
    if planner is None:
        report["accepted_correction"] = False
        report["failed_gates"].append("actor_is_diagnostic_only")
    report.update(
        controller="actor" if planner is None else "mpc_absolute",
        stop_reason=stop_reason,
        restore_check=restore_report,
        wall_seconds=time.monotonic() - started,
    )
    save_rows(output / "trajectory.npz", frames)
    save_rows(output / "transitions.npz", transitions)
    save_snapshot(output / "stopped_state.npz", capture_boundary(env, monitor, args.backend))
    write_json(output / "results.json", report)
    write_json(output / "plans.json", plans)
    return report


def collect(args):
    from gymnasium.spaces import Box

    from bicycle_sim.rl.rider_model import build_rider_model
    from bicycle_sim.rl.skrl_agents import Policy

    source_meta = json.loads((args.source_rollout / "run.json").read_text())
    if source_meta.get("controller") != "ppo_mean_policy":
        raise ValueError("Source must be a deterministic actor evaluation")
    cfg = source_meta["environment"] | {"num_envs": 1}
    built = build_rider_model(cfg)
    if args.backend == "native":
        from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
        from bicycle_sim.control.pedaling_native_audit import NativeBatch, NativeClone

        env = NativePedalingIlEnv(cfg, built)
        rollout = NativeBatch(cfg, built, args.candidates)
        clone_factory = NativeClone
    else:
        from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

        env = RiderGpuEnv(cfg, device=args.device)
        rollout = RiderGpuEnv(cfg | {"num_envs": args.candidates}, device=args.device)
        clone_factory = None
    settings = PedalingMpcSettings(
        candidates=args.candidates,
        horizon_steps=args.horizon_steps,
        iterations=args.iterations,
        execute_steps=args.execute_steps,
    )
    monitor = PedalingContactMonitor(1, env.device, settings)
    monitor.include_force_vectors = True
    env._planning_pedal_halfsize = torch.as_tensor(
        env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=env.device
    )
    policy = Policy(
        Box(-np.inf, np.inf, (207,), np.float32),
        Box(-1, 1, (35,), np.float32),
        env.device,
        cfg["hidden_dims"],
        raw_gaussian=True,
    ).to(env.device)
    checkpoint = Path(source_meta["checkpoint"])
    policy.load_state_dict(
        torch.load(checkpoint, map_location=env.device, weights_only=True)["policy"]
    )
    policy.eval()
    with np.load(args.source_rollout / "trajectory.npz") as data:
        source = {k: data[k] for k in data.files}
    with np.load(args.source_rollout / "policy_inputs.npz") as data:
        source_obs = data["observations"]
    anchors = sorted({round(t / env.dt) for t in args.anchor_times})
    if (
        not anchors
        or anchors[0] < 1
        or anchors[-1] >= len(source["qpos"])
        or any(abs(t / env.dt - round(t / env.dt)) > 1e-5 for t in args.anchor_times)
    ):
        raise ValueError("Anchors must be positive control boundaries within the source rollout")
    if anchors[-1] + args.steps >= env.max_steps:
        raise ValueError("Correction would reach/exceed the episode reset horizon")
    if args.backend == "gpu" and source_meta.get("backend") != "mjlab/MuJoCo-Warp":
        raise ValueError("GPU corrections require a GPU source rollout")
    metadata = {
        "format_version": 1,
        "controller": "mpc_absolute_correction_collection",
        "backend": args.backend,
        "environment": cfg,
        "settings": asdict(settings),
        "source_rollout": str(args.source_rollout),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "source_trajectory_sha256": hashlib.sha256(
            (args.source_rollout / "trajectory.npz").read_bytes()
        ).hexdigest(),
        "control_dt_s": env.dt,
        "requested_steps": args.steps,
        "leg_limits_rad": env.leg_limits.cpu().numpy().tolist(),
        "label_contract": "executed absolute full-body action; nonzero takeover history retained",
        "seed": args.seed,
    }
    write_json(args.output / "run.json", metadata)
    mujoco.mj_saveLastXML(str(args.output / "scene.xml"), env.m)
    write_json(
        args.output / "results.json",
        {
            "finished": False,
            "stop_reason": "replaying_source",
            "branches": [],
            "accepted_branches": 0,
        },
    )
    snapshots, replay_reports = {}, []
    if (args.source_rollout / "boundary_snapshots.json").exists():
        from bicycle_sim.control.pedaling_snapshot import load_recorded_boundaries

        snapshots, replay_reports = load_recorded_boundaries(
            args.source_rollout, env, monitor, anchors, args.backend, checkpoint
        )
        write_json(args.output / "replay_check.json", replay_reports)
    else:
        for step in range(1, anchors[-1] + 1):
            monitor.begin_step()
            _, _, terminated, truncated, _ = env.step(
                torch.as_tensor(source["action"][step : step + 1], device=env.device),
                substep_callback=monitor.sample_gpu,
            )
            require_unassisted(env)
            if bool(terminated.any() or truncated.any() or monitor.failed.any()):
                raise RuntimeError(f"Replay failed before safe takeover at {step * env.dt:.3f}s")
            if step in anchors:
                error = {
                    "step": step,
                    "time_s": step * env.dt,
                    "qpos_max_error": float(
                        np.abs(env.q[0].cpu().numpy() - source["qpos"][step]).max()
                    ),
                    "qvel_max_error": float(
                        np.abs(env.v[0].cpu().numpy() - source["qvel"][step]).max()
                    ),
                    "target_max_error": float(
                        np.abs(
                            env.leg_target[0].cpu().numpy()
                            - source["leg_executed_target_rad"][step]
                        ).max()
                    ),
                    "observation_max_error": float(
                        np.abs(env.observe()[0].cpu().numpy() - source_obs[step]).max()
                    )
                    if step < len(source_obs)
                    else None,
                }
                replay_reports.append(error)
                write_json(args.output / "replay_check.json", replay_reports)
                # CPU and GPU contact trajectories may differ: never call a CPU replay a GPU reproduction.
                if args.backend == "gpu" and (
                    error["qpos_max_error"] > args.max_replay_pose_error
                    or error["target_max_error"] > 1e-5
                ):
                    raise RuntimeError(
                        "Replay diverged from source. Do not raise the tolerance: rerun evaluate_pedaling_il "
                        "with --snapshot-times at the desired anchors, then collect from that new rollout. "
                        "See replay_check.json for errors."
                    )
                snapshots[step] = capture_boundary(env, monitor, args.backend)
    branches = []
    for step, snapshot in snapshots.items():
        branch_dir = args.output / f"anchor_{step:04d}"
        branch_dir.mkdir()
        actor = run_branch(branch_dir / "actor", env, monitor, snapshot, args, policy)
        restore_boundary(env, monitor, snapshot, args.backend)
        planner = PedalingSamplingMpc(
            env, rollout, settings, seed=args.seed + step, clone_factory=clone_factory
        )
        planner.execution_contacts = monitor
        if args.backend == "gpu":
            try:
                write_json(branch_dir / "clone_check.json", planner.check_clone_consistency())
            except RuntimeError:
                write_json(
                    branch_dir / "clone_check.json",
                    getattr(planner, "last_clone_check", {"passed": False}),
                )
                raise
        teacher = run_branch(branch_dir / "teacher", env, monitor, snapshot, args, policy, planner)
        branch = {
            "id": branch_dir.name,
            "anchor_time_s": step * env.dt,
            "actor": actor,
            "teacher": teacher,
        }
        branches.append(branch)
        write_json(
            args.output / "results.json",
            {
                "finished": False,
                "branches": branches,
                "accepted_branches": sum(b["teacher"]["accepted_correction"] for b in branches),
            },
        )
        print(json.dumps(branch), flush=True)
    write_json(
        args.output / "results.json",
        {
            "finished": True,
            "branches": branches,
            "accepted_branches": sum(b["teacher"]["accepted_correction"] for b in branches),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-rollout", type=Path, required=True)
    parser.add_argument("--anchor-times", type=float, nargs="+", default=[2.4, 2.6, 2.7])
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--horizon-steps", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--execute-steps", type=int, default=4)
    parser.add_argument("--max-replay-pose-error", type=float, default=0.02)
    parser.add_argument("--backend", choices=("gpu", "native"), default="gpu")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(args.steps, args.threads, args.horizon_steps, args.iterations, args.execute_steps) < 1
        or args.candidates < 4
        or not np.isfinite(args.anchor_times).all()
        or not np.isfinite(args.max_replay_pose_error)
        or args.max_replay_pose_error <= 0
    ):
        parser.error("Invalid counts, anchors or replay tolerance")
    if args.backend == "gpu" and (
        not torch.cuda.is_available() or not args.device.startswith("cuda")
    ):
        parser.error(
            "GPU collection needs visible CUDA; native is explicitly diagnostic and cannot supply IL labels"
        )
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    context = nullcontext()
    if args.backend == "gpu":
        from bicycle_sim.rl.cuda_context import shared_cuda_stream

        context = shared_cuda_stream(args.device)
    try:
        with context:
            collect(args)
    except Exception as exc:
        result_path = args.output / "results.json"
        partial = json.loads(result_path.read_text()) if result_path.exists() else {"branches": []}
        write_json(
            result_path,
            partial | {"finished": False, "stop_reason": "collection_error", "error": str(exc)},
        )
        raise


if __name__ == "__main__":
    main()
