"""Frozen 20/60-second paired BC/SAC rollouts with substep contact diagnostics."""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from gymnasium.spaces import Box

from bicycle_sim.rl.contact_review import SubstepContactReview
from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.pedaling_env import PedalingGpuEnv
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.skrl_agents import SquashedPolicy, deterministic_actions


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("tmp/pedaling_sac_phase09/final"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--support-strength", type=float, default=1)
    args = parser.parse_args()
    if args.output.exists() or args.seconds < 5 or not 1 <= args.pairs <= 32:
        parser.error("Use a new directory, at least five seconds, and 1..32 paired starts")
    if not 0 <= args.support_strength <= 1:
        parser.error("Support strength must be in [0,1]")
    if not torch.cuda.is_available():
        parser.error("Host CUDA access is required")
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text())["task"]
    cfg.update(
        num_envs=args.pairs * 2,
        episode_seconds=args.seconds,
        support_strength=args.support_strength,
    )
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    sources = [
        Path(__file__),
        Path("src/bicycle_sim/rl/contact_review.py"),
        Path("src/bicycle_sim/rl/pedaling_env.py"),
        Path("src/bicycle_sim/rl/rider_gpu_env.py"),
        Path(cfg["model_config"]),
        args.checkpoint / "agent.pt",
        args.checkpoint / "checkpoint.json",
        Path(cfg["bc_model_dir"]) / "model.pt",
        Path(cfg["bc_model_dir"]) / "preprocessing.json",
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (args.output / "sources").mkdir()
    for p in sources:
        if p.suffix in (".py", ".json"):
            shutil.copyfile(p, args.output / "sources" / p.name)
    write_json(
        args.output / "run.json",
        {
            "command": sys.argv,
            "task": cfg,
            "pairs": args.pairs,
            "evaluation_seed": args.seed,
            "checkpoint": str(args.checkpoint),
            "sha256": hashes,
            "controls": ["bc", "sac"],
            "weights_frozen": True,
            "substep_diagnostics": "500 Hz; cached step geometry and pre-impulse contact velocity",
        },
    )
    started = time.monotonic()
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env = PedalingGpuEnv(cfg)
        policy = SquashedPolicy(
            Box(-np.inf, np.inf, shape=(env.num_observations,), dtype=np.float32),
            Box(-1, 1, shape=(13,), dtype=np.float32),
            env.device,
            cfg["hidden_dims"],
        ).to(env.device)
        policy.load_state_dict(
            torch.load(args.checkpoint / "agent.pt", map_location=env.device, weights_only=False)[
                "policy"
            ]
        )
        policy.eval().requires_grad_(False)
        torch.manual_seed(args.seed)
        env.reset(torch.arange(env.num_envs, device=env.device))
        source = torch.arange(env.num_envs, device=env.device) % args.pairs
        for data in (env.inner.q, env.inner.v, env.inner.sim.data.ctrl[:]):
            data.copy_(data[source].clone())
        env.inner.sim.data.qacc_warmstart[:].zero_()
        env.inner.sim.forward()
        env.inner.update_finger_contacts()
        env.initial_position.copy_(env.inner.q[:, :3])
        env.initial_crank.copy_(env.inner.q[:, env.inner.crank_q])
        env.initial_forward.copy_(
            env.inner.sim.data.xmat[:, env.inner.frame].reshape(-1, 3, 3)[:, :, 0]
        )
        initial = {
            "qpos": env.inner.q.cpu().numpy().copy(),
            "qvel": env.inner.v.cpu().numpy().copy(),
            "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
        }
        for value in initial.values():
            np.testing.assert_array_equal(value[: args.pairs], value[args.pairs :])
        np.savez_compressed(args.output / "initial_states.npz", **initial)
        mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
        monitor = SubstepContactReview(env)
        original_substep = env.inner.physics_substep
        alignment = {}

        def observed_substep():
            q_before = env.inner.q.clone()
            v_before = env.inner.v.clone() if monitor.calls == 0 else None
            original_substep()
            if monitor.calls == 0:
                # Verify which cached pose/velocity the GPU contact arrays represent.
                cpu = mujoco.MjData(env.model)
                cpu.qpos[:] = q_before[0].cpu().numpy()
                cpu.qvel[:] = v_before[0].cpu().numpy()
                mujoco.mj_forward(env.model, cpu)
                gp = env.inner.sim.data.geom_xpos[0, monitor.soles].cpu().numpy()
                cp = cpu.geom_xpos[monitor.soles.cpu().numpy()]
                np.testing.assert_allclose(gp, cp, atol=2e-5, rtol=0)
                bodies = env.model.geom_bodyid[monitor.soles.cpu().numpy()]
                gv = (
                    env.inner.sim.data.cvel[0, torch.tensor(bodies, device=env.device)]
                    .cpu()
                    .numpy()
                )
                np.testing.assert_allclose(gv, cpu.cvel[bodies], atol=2e-4, rtol=0)
                alignment.update(
                    cached_geometry_matches_pre_step_qpos=True,
                    cached_velocity_matches_pre_step_qvel=True,
                    max_geometry_error_m=float(np.max(np.abs(gp - cp))),
                )
            monitor.observe(q_before)

        env.inner.physics_substep = observed_substep
        obs = env.observe()
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        rows, frames = [], []
        failure = None
        try:
            for step in range(env.inner.max_steps):
                action = deterministic_actions(policy, obs, "sac")
                action[: args.pairs] = 0
                alive = active.clone()
                monitor.begin_interval(alive)
                obs, _, terminated, truncated, info = env.step(action)
                R, _, _ = env.inner.state()
                assert env.inner.sim.data.xfrc_applied[:, :, :3].abs().max() == 0
                assert torch.isfinite(obs).all()
                frame = {
                    "qpos": env.inner.q.cpu().numpy().copy(),
                    "qvel": env.inner.v.cpu().numpy().copy(),
                    "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    "foot_force_N": info["foot_normal_force_N"].cpu().numpy().copy(),
                    "active": alive.cpu().numpy().copy(),
                    "speed_mps": info["forward_speed"].cpu().numpy().copy(),
                    "crank_turns": info["crank_net_turns"].cpu().numpy().copy(),
                    "foot_work_J": info["foot_net_work_J"].cpu().numpy().copy(),
                    "rear_work_J": info["rear_drive_work_J"].cpu().numpy().copy(),
                    "roll_rad": torch.atan2(R[:, 2, 1], R[:, 2, 2]).cpu().numpy().copy(),
                    "support_torque_Nm": info["support_torque_Nm"].cpu().numpy().copy(),
                }
                frame.update(
                    {key: value.cpu().numpy().copy() for key, value in monitor.interval.items()}
                )
                frames.append(frame)
                done = (terminated | truncated).flatten()
                for i in (done & active).nonzero().flatten().tolist():
                    length = len(frames)
                    tail_steps = min(length, round(10 / env.dt))
                    previous = frames[-tail_steps - 1] if length > tail_steps else None
                    seconds = tail_steps * env.dt
                    row = {
                        "world": i,
                        "sample": i % args.pairs,
                        "control": "bc" if i < args.pairs else "sac",
                        "seconds": info["episode_seconds"][i].item(),
                        "completed": bool(truncated[i]),
                        "qualified": bool(info["pedaling_success"][i]),
                        "end_speed_mps": info["forward_speed"][i].item(),
                        "crank_turns": info["crank_net_turns"][i].item(),
                        "reverse_rad": info["crank_reverse_rad"][i].item(),
                        "foot_work_J": info["foot_net_work_J"][i].item(),
                        "rear_work_J": info["rear_drive_work_J"][i].item(),
                        "in_band_fraction": info["speed_in_band_fraction"][i].item(),
                        "support_positive_work_J": info["support_positive_work_J"][i].item(),
                        "tail_seconds": seconds,
                        "tail_mean_speed_mps": float(
                            np.mean([f["speed_mps"][i] for f in frames[-tail_steps:]])
                        ),
                        "tail_foot_power_W": (
                            info["foot_net_work_J"][i].item()
                            - (float(previous["foot_work_J"][i]) if previous else 0)
                        )
                        / seconds,
                        "tail_rear_power_W": (
                            info["rear_drive_work_J"][i].item()
                            - (float(previous["rear_work_J"][i]) if previous else 0)
                        )
                        / seconds,
                        "max_abs_roll_rad": float(max(abs(f["roll_rad"][i]) for f in frames)),
                        "failures": {
                            k: bool(info[k][i])
                            for k in [
                                "tilt_failure",
                                "ground_failure",
                                "rider_failure",
                                "penetration_failure",
                            ]
                        },
                    }
                    row.update(monitor.summary(i))
                    rows.append(row)
                active &= ~done
                if not active.any():
                    break
                if done.any():
                    obs = env.reset(done.nonzero().flatten())
                if (step + 1) % 250 == 0:
                    print(
                        json.dumps(
                            {
                                "time_s": (step + 1) * env.dt,
                                "active": int(active.sum()),
                                "mean_active_speed_mps": info["forward_speed"][active]
                                .mean()
                                .item(),
                                "elapsed_s": time.monotonic() - started,
                            }
                        ),
                        flush=True,
                    )
        except (
            RiderPhysicsError,
            RuntimeError,
            ValueError,
            AssertionError,
            KeyboardInterrupt,
        ) as exc:
            failure = {
                "type": type(exc).__name__,
                "message": str(exc),
                "last_valid_time_s": len(frames) * env.dt,
            }
            if isinstance(exc, RiderPhysicsError):
                failure["physics_report"] = exc.report
                torch.save(exc.states, args.output / "physics_failure.pt")
            write_json(args.output / "interruption.json", failure)
        finally:
            env.inner.physics_substep = original_substep
        if frames:
            np.savez_compressed(
                args.output / "states.npz",
                **{k: np.stack([f[k] for f in frames]) for k in frames[0]},
                time_s=np.arange(1, len(frames) + 1) * env.dt,
            )
        np.savez_compressed(
            args.output / "substep_extrema.npz",
            max_gap_qpos=monitor.max_gap_pose.cpu().numpy(),
            max_separation_qpos=monitor.max_separation_pose.cpu().numpy(),
        )
        groups = []
        keys = [
            "seconds",
            "end_speed_mps",
            "crank_turns",
            "reverse_rad",
            "foot_work_J",
            "rear_work_J",
            "tail_mean_speed_mps",
            "tail_foot_power_W",
            "tail_rear_power_W",
            "in_band_fraction",
            "support_positive_work_J",
            "max_abs_roll_rad",
            "loaded_fraction_500Hz",
            "plane_gap_over_5mm_fraction_500Hz",
            "projection_separated_fraction_500Hz",
            "mean_loaded_preimpulse_tangent_speed_mps",
            "max_preimpulse_tangent_speed_mps",
        ]
        for control in ["bc", "sac"]:
            cohort = sorted([r for r in rows if r["control"] == control], key=lambda r: r["sample"])
            group = {
                "control": control,
                "episodes": len(cohort),
                "expected_episodes": args.pairs,
                "completed": sum(r["completed"] for r in cohort),
                "qualified": sum(r["qualified"] for r in cohort),
                "episodes_detail": cohort,
            }
            if cohort:
                group.update(
                    {
                        "mean_" + key: np.mean([r[key] for r in cohort], axis=0).tolist()
                        for key in keys
                    }
                )
                group["failure_counts"] = {
                    k: sum(r["failures"][k] for r in cohort) for k in cohort[0]["failures"]
                }
            groups.append(group)
        result = {
            "completed": failure is None and len(rows) == env.num_envs,
            "groups": groups,
            "seconds": args.seconds,
            "support_strength": args.support_strength,
            "autonomous_balance_evaluated": args.support_strength == 0,
            "physical_substeps_observed": monitor.calls,
            "expected_physical_substeps": len(frames) * env.inner.cfg["control_decimation"],
            "alignment": alignment,
            "elapsed_s": time.monotonic() - started,
            "source_files_unchanged": all(
                hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items()
            ),
        }
        write_json(args.output / "summary.json", result)
        print(json.dumps({k: v for k, v in result.items() if k != "groups"}), flush=True)
        for group in groups:
            print(
                json.dumps({k: v for k, v in group.items() if k != "episodes_detail"}), flush=True
            )
        if failure:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
