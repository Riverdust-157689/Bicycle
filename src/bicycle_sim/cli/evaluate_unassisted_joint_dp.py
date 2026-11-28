"""Evaluate joint-MPC DP at its recorded moving start, without physical assistance."""

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.cli.evaluate_pedaling_il import frame, save_boundary
from bicycle_sim.control.balance_mpc import contact_failures, validate_environment
from bicycle_sim.control.body_posture import PostureRecoveryMonitor, RiderPostureReference
from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
from bicycle_sim.control.pedaling_snapshot import configuration_digest, restore_boundary
from bicycle_sim.control.unassisted_joint_mpc import JointBalanceSettings, qualify_joint_expert
from bicycle_sim.rl.contact_power import POWER_DISABLED
from bicycle_sim.rl.dppo_precision import precision_mode
from bicycle_sim.rl.pedaling_diffusion import FAMILY, DiffusionController, load_diffusion
from bicycle_sim.rl.pedaling_mixed import digest


def inputs(args):
    meta = json.loads((args.run / "run.json").read_text())
    if meta.get("policy_family") != FAMILY or meta.get("task_variant") != "moving_start":
        raise ValueError("Expected a moving-start joint-MPC diffusion IL run")
    cfg = meta["environment"] | {"num_envs": 1}
    validate_environment(cfg)
    if cfg.get("d_contact_power_definition") != POWER_DISABLED:
        raise ValueError("Contact work must remain disabled")
    initial = meta["task_initialization"]
    start = Path(initial["start_state_file"])
    if digest(start) != initial["start_state_sha256"]:
        raise ValueError("Recorded initial state changed")
    with np.load(start, allow_pickle=False) as archive:
        snapshot = {k: archive[k].copy() for k in archive.files}
    if snapshot["configuration_digest"].item() != configuration_digest(cfg):
        raise ValueError("Evaluation environment differs from the collected moving start")
    source = json.loads((start.parent / "run.json").read_text())
    settings = PedalingMpcSettings(**source["planner"])
    balance = JointBalanceSettings(**source["balance"])
    dt = cfg["control_decimation"] * 0.002
    seconds = cfg["episode_seconds"] if args.episode_seconds is None else args.episode_seconds
    steps = round(seconds / dt) if math.isfinite(seconds) else 0
    execution = args.execution_horizon or meta["diffusion"]["execution_horizon"]
    if (
        seconds < 8
        or seconds > cfg["episode_seconds"]
        or abs(steps * dt - seconds) > 1e-6
        or steps < 1
        or not 1 <= execution <= meta["diffusion"]["prediction_horizon"]
    ):
        raise ValueError(
            "Use 8s to the saved episode horizon on 20ms boundaries and a valid prefix"
        )
    checkpoint = args.run / args.checkpoint
    plan = {
        "protocol": "unassisted_joint_dp_moving_start_evaluation_v1",
        "source_il_run": str(args.run),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint),
        "initialization": initial,
        "episode_seconds": seconds,
        "steps": steps,
        "execution_horizon": execution,
        "prediction_horizon": meta["diffusion"]["prediction_horizon"],
        "sampling_seeds": args.sampling_seeds,
        "physical_balance_support": False,
        "frame_fixed": False,
        "contact_work_statistics": False,
        "contact_work_reward": False,
        "reference_foot_error_is_hard_gate": False,
        "hard_contact_limits_s": {
            "both_feet_unloaded": settings.max_both_unloaded_s,
            "each_foot_unloaded": settings.max_each_unloaded_s,
            "hand_ungrasped": settings.max_hand_ungrasped_s,
        },
        "minimum_net_crank_turns": 2 * max(1, seconds / 8),
        "seed_scope": "DDIM initial noise; identical recorded start; GPU physics nondeterministic",
        "learning": False,
    }
    return meta, cfg, snapshot, settings, balance, plan


def trial(env, policy, snapshot, settings, balance, plan, seed, output):
    output.mkdir(parents=True)
    monitor = PedalingContactMonitor(1, env.device, settings)
    start_check = restore_boundary(env, monitor, snapshot, "gpu")
    env._planning_pedal_halfsize = torch.as_tensor(
        env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=env.device
    )
    actor = DiffusionController(policy, seed=seed, execution_horizon=plan["execution_horizon"])
    posture = RiderPostureReference(env)
    recovery = PostureRecoveryMonitor(1, env.device)

    def capture(physical=False, truncated=False, hard=False):
        sample = frame(env, monitor, terminated=physical, truncated=truncated)
        sample.pop("foot_to_crank_torque_Nm", None)
        sample.pop("correct_foot_mean_crank_torque_Nm", None)
        sample["legacy_reference_contact_flag"] = sample.pop("contact_constraint_failure")
        sample["hard_contact_failure"] = hard
        sample.update(
            {
                k: v[0].cpu().numpy().copy()
                for k, v in (posture.metrics(env) | recovery.metrics()).items()
            }
        )
        return sample

    frames, rows, observations, predictions = [capture()], [], [], []
    stop, error, failed_contacts = "requested_steps_complete", None, []
    started = time.monotonic()
    mujoco.mj_saveLastXML(str(output / "scene.xml"), env.m)
    try:
        for step in range(plan["steps"]):
            observation = env.observe()
            action = actor.action(observation).clamp(-1, 1)
            observations.append(observation[0].cpu().numpy().copy())
            predictions.append(action[0].cpu().numpy().copy())
            before = float(env.q[0, env.crank_q])
            monitor.begin_step()
            _, _, terminated, truncated, _ = env.step(action, substep_callback=monitor.sample_gpu)
            geometry = env.contact_geometry.measure(
                env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
            )
            metrics = monitor.metrics()
            failed_contacts = [
                k for k, v in contact_failures(metrics, geometry, settings).items() if bool(v[0])
            ]
            R = env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3)
            physical = (
                bool(terminated[0, 0])
                or float(torch.acos(R[0, 2, 2].clamp(-1, 1))) > env.cfg["fall_angle_rad"]
            )
            recovery.update(posture.angular_errors(env), env.dt, balance)
            sample = capture(physical, bool(truncated[0, 0]), bool(failed_contacts))
            frames.append(sample)
            rows.append(
                {
                    "crank_before_rad": before,
                    "crank_after_rad": float(env.q[0, env.crank_q]),
                    "crank_speed_rad_s": float(sample["crank_speed_rad_s"]),
                    "forward_speed_mps": float(sample["speed_mps"]),
                    "hand_region": sample["d_hand_region_score"],
                    **{
                        k: sample[k]
                        for k in (
                            "motor_torque_Nm",
                            "terminated",
                            "truncated",
                            "hard_contact_failure",
                            "correct_foot_loaded_fraction",
                            "hand_opposed_substep_fraction",
                        )
                    },
                    **{
                        k: sample[k]
                        for k in sample
                        if k.startswith(("pelvis_torso_", "body_recovery_"))
                    },
                }
            )
            if physical or failed_contacts:
                stop = "physical_termination" if physical else "hard_contact_failure"
            elif bool(truncated[0, 0]) and step + 1 < plan["steps"]:
                stop = "unexpected_time_limit"
            if (step + 1) % 100 == 0 or stop != "requested_steps_complete":
                print(
                    json.dumps(
                        {
                            "stage": "evaluation",
                            "seed": seed,
                            "seconds": round((step + 1) * env.dt, 2),
                            "requested_seconds": plan["episode_seconds"],
                            "net_crank_turns": (
                                rows[-1]["crank_after_rad"] - rows[0]["crank_before_rad"]
                            )
                            / (2 * math.pi),
                            "required_turns": plan["minimum_net_crank_turns"],
                            "speed_mps": rows[-1]["forward_speed_mps"],
                            "roll_deg": math.degrees(float(sample["roll_rad"])),
                            "stop_reason": stop,
                            "failed_contacts": failed_contacts,
                        }
                    ),
                    flush=True,
                )
            if stop != "requested_steps_complete":
                break
    except (RuntimeError, FloatingPointError) as exc:
        stop, error = "physics_or_policy_failure", str(exc)
    np.savez_compressed(
        output / "trajectory.npz", **{k: np.asarray([f[k] for f in frames]) for k in frames[0]}
    )
    np.savez_compressed(
        output / "policy_inputs.npz",
        observations=np.asarray(observations),
        raw_predictions=np.asarray(predictions),
    )
    save_boundary(output, env, monitor, "gpu", env.observe())
    # Reuse the exact demonstration contact/progress criteria. Actors do not clone
    # candidate worlds: replace that MPC-specific gate with a verified start restore.
    result = qualify_joint_expert(
        rows, env.cfg, env.dt, plan["steps"], gpu=True, clone_verified=True, error=error
    )
    result["gates"].pop("clone_verified")
    result["gates"].pop("not_smoke")
    result["gates"]["no_evaluation_error"] = result["gates"].pop("no_collection_error")
    result["gates"]["recorded_start_verified"] = start_check["integration_state_max_error"] == 0
    result["failed_gates"] = [k for k, v in result["gates"].items() if not v]
    result.pop("data_usable_for_il")
    result.pop("qualified_demonstration")
    result.update(
        protocol=plan["protocol"],
        qualified_rollout=not result["failed_gates"],
        initial_forward_speed_mps=plan["initialization"]["initial_forward_speed_mps"],
        executed_steps=len(rows),
        requested_steps=plan["steps"],
        requested_steps_completed=len(rows) == plan["steps"],
        stop_reason=stop,
        failed_contact_constraints=failed_contacts,
        sampling_seed=seed,
        execution_horizon=actor.execution_horizon,
        sampled_chunks=actor.sampled_chunks,
        sampling_seconds=actor.sampling_seconds,
        wall_seconds=time.monotonic() - started,
        start_restore_check=start_check,
    )
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--sampling-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--episode-seconds", type=float)
    p.add_argument("--execution-horizon", type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if (
        args.output.exists()
        or Path(args.checkpoint).name != args.checkpoint
        or min(args.sampling_seeds) < 0
        or len(set(args.sampling_seeds)) != len(args.sampling_seeds)
        or (args.execution_horizon is not None and args.execution_horizon < 1)
    ):
        p.error(
            "Use a new output, checkpoint filename, valid prefix and distinct nonnegative seeds"
        )
    meta, cfg, snapshot, settings, balance, plan = inputs(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        p.error("Requires visible CUDA; no CPU fallback")
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    args.output.mkdir(parents=True)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    results = []
    with precision_mode("ieee"), shared_cuda_stream(args.device), torch.no_grad():
        torch.set_num_threads(1)
        policy = load_diffusion(args.run / args.checkpoint, args.device)
        env = RiderGpuEnv(cfg, device=args.device)
        if env.m.neq or abs(env.dt * plan["steps"] - plan["episode_seconds"]) > 1e-6:
            raise ValueError("Unexpected constraints or simulation time step")
        for seed in args.sampling_seeds:
            output = args.output / f"seed{seed}"
            result = trial(env, policy, snapshot, settings, balance, plan, seed, output)
            (output / "run.json").write_text(
                json.dumps(
                    meta
                    | plan
                    | {
                        "environment": cfg,
                        "sampling_seed": seed,
                        "evaluation": True,
                        "backend": "mjlab/MuJoCo-Warp",
                    },
                    indent=2,
                )
                + "\n"
            )
            results.append(result)
            (args.output / "validation.json").write_text(
                json.dumps(
                    {
                        **plan,
                        "finished": len(results) == len(args.sampling_seeds),
                        "passed": sum(r["qualified_rollout"] for r in results),
                        "completed_trials": len(results),
                        "trials": results,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                json.dumps(
                    {
                        "stage": "trial_finished",
                        "seed": seed,
                        "qualified_rollout": result["qualified_rollout"],
                        "duration_s": result["duration_s"],
                        "net_crank_turns": result["net_crank_turns"],
                        "failed_gates": result["failed_gates"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    from bicycle_sim.cuda_libraries import ensure_pip_cuda_libraries

    ensure_pip_cuda_libraries("bicycle_sim.cli.evaluate_unassisted_joint_dp")
    main()
