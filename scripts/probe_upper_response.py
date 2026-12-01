"""Free-frame +/- upper-body pulses with paired zero-command controls; no learning."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.upper_balance_env import UpperBalanceGpuEnv
from bicycle_sim.rl.upper_identification import response_estimate, smooth_pulse


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rl/upper_balance_sac.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--start", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=0.4)
    parser.add_argument("--tail", type=float, default=1.0)
    parser.add_argument("--amplitude", type=float, default=0.2)
    parser.add_argument("--support", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument(
        "--basis", type=Path, help="Probe a previously identified coordinated vector"
    )
    args = parser.parse_args()
    if (
        args.output.exists()
        or args.pairs < 1
        or not 0.01 <= args.amplitude <= 0.4
        or args.start < 0.3
        or args.duration < 0.1
    ):
        parser.error("Use a new directory, positive repeats, and a bounded, nontrivial pulse")
    if not torch.cuda.is_available():
        parser.error("Host CUDA access is required")
    variants = [
        {"name": "hold_A", "channel": None, "sign": 0},
        {"name": "hold_B", "channel": None, "sign": 0},
    ]
    if args.basis:
        vector = np.asarray(json.loads(args.basis.read_text())["steering_vector_normalized"])
        if (
            vector.shape != (17,)
            or not np.isfinite(vector).all()
            or np.abs(vector).max() > 1.000001
        ):
            parser.error("Invalid steering basis")
        directions = [vector]
    else:
        directions = list(np.eye(17))
    vectors = [np.zeros(17), np.zeros(17)]
    for channel, vector in enumerate(directions):
        for sign in [1, -1]:
            variants.append(
                {"name": f"channel{channel}_{sign:+d}", "channel": channel, "sign": sign}
            )
            vectors.append(sign * vector)
    cfg = json.loads(args.config.read_text())
    cfg.update(
        num_envs=len(variants) * args.pairs,
        initial_roll_rad=0.0,
        episode_seconds=args.start + args.duration + args.tail,
        support_strength=args.support,
    )
    if cfg["num_envs"] > 128:
        parser.error("Batch limited to 128 worlds")
    # The reused model's speed-metric window requires at least five seconds.
    cfg["episode_seconds"] = max(5.0, cfg["episode_seconds"])
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True)
    leg_task = json.loads((Path(cfg["leg_checkpoint"]) / "checkpoint.json").read_text())["task"]
    files = [
        Path(__file__),
        Path("src/bicycle_sim/rl/upper_identification.py"),
        Path("src/bicycle_sim/rl/upper_balance_env.py"),
        Path("src/bicycle_sim/rl/pedaling_env.py"),
        Path("src/bicycle_sim/rl/rider_gpu_env.py"),
        Path(leg_task["model_config"]),
        Path(cfg["leg_checkpoint"]) / "agent.pt",
        Path(cfg["leg_checkpoint"]) / "checkpoint.json",
        Path(leg_task["bc_model_dir"]) / "model.pt",
        Path(leg_task["bc_model_dir"]) / "preprocessing.json",
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (args.output / "sources").mkdir()
    for p in files:
        if p.suffix in (".py", ".json"):
            shutil.copyfile(p, args.output / "sources" / p.name)
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env = UpperBalanceGpuEnv(cfg)
        torch.manual_seed(args.seed)
        env.reset(torch.arange(env.num_envs, device=env.device))
        source = torch.arange(env.num_envs, device=env.device) % args.pairs
        for value in (env.inner.q, env.inner.v, env.inner.sim.data.ctrl[:]):
            value.copy_(value[source].clone())
        env.inner.sim.data.qacc_warmstart[:].zero_()
        env.inner.sim.forward()
        env.inner.update_finger_contacts()
        env.leg_env.initial_position.copy_(env.inner.q[:, :3])
        env.leg_env.initial_crank.copy_(env.inner.q[:, env.inner.crank_q])
        env.leg_env.initial_forward.copy_(
            env.inner.sim.data.xmat[:, env.inner.frame].reshape(-1, 3, 3)[:, :, 0]
        )
        initial = {
            "qpos": env.inner.q.cpu().numpy().copy(),
            "qvel": env.inner.v.cpu().numpy().copy(),
            "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
        }
        for value in initial.values():
            reshaped = value.reshape(len(variants), args.pairs, -1)
            np.testing.assert_array_equal(reshaped, np.broadcast_to(reshaped[0], reshaped.shape))
        np.savez_compressed(args.output / "initial_states.npz", **initial)
        mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
        write_json(
            args.output / "run.json",
            {
                "command": sys.argv,
                "task": cfg,
                "variants": variants,
                "vectors": np.asarray(vectors).tolist(),
                "pairs": args.pairs,
                "pulse_start": args.start,
                "pulse_duration": args.duration,
                "amplitude": args.amplitude,
                "seed": args.seed,
                "basis": str(args.basis) if args.basis else None,
                "joint_names": env.joint_names,
                "frozen_weights": True,
                "sha256": hashes,
            },
        )
        command_vectors = torch.tensor(
            np.asarray(vectors), dtype=torch.float32, device=env.device
        ).repeat_interleave(args.pairs, dim=0)
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        frames, episodes, failure = [], [], None
        try:
            steps = round((args.start + args.duration + args.tail) / env.dt)
            for step in range(steps):
                command_time = step * env.dt
                value = float(smooth_pulse(command_time, args.start, args.duration))
                action = command_vectors * (args.amplitude * value)
                alive = active.clone()
                _, _, terminated, truncated, info = env.step(action)
                R, _, omega = env.inner.state()
                assert env.inner.sim.data.xfrc_applied[:, :, :3].abs().max() == 0
                frame = {
                    "qpos": env.inner.q.cpu().numpy().copy(),
                    "qvel": env.inner.v.cpu().numpy().copy(),
                    "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    "action": action.cpu().numpy().copy(),
                    "active": alive.cpu().numpy().copy(),
                    "steer_rad": info["steer_angle"].cpu().numpy().copy(),
                    "steer_rate": env.inner.v[:, env.inner.steer_v].cpu().numpy().copy(),
                    "roll_rad": torch.atan2(R[:, 2, 1], R[:, 2, 2]).cpu().numpy().copy(),
                    "roll_rate": omega[:, 0].cpu().numpy().copy(),
                    "speed_mps": info["forward_speed"].cpu().numpy().copy(),
                    "foot_work_J": info["foot_net_work_J"].cpu().numpy().copy(),
                    "rear_work_J": info["rear_drive_work_J"].cpu().numpy().copy(),
                    "both_hands": info["both_hands_contact"].cpu().numpy().copy(),
                    "support_torque_Nm": info["support_torque_Nm"].cpu().numpy().copy(),
                }
                frames.append(frame)
                done = (terminated | truncated).flatten()
                for i in (done & active).nonzero().flatten().tolist():
                    episodes.append(
                        {
                            "world": i,
                            "time_s": info["episode_seconds"][i].item(),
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
                    )
                active &= ~done
                if not active.any():
                    break
                if done.any():
                    env.reset(done.nonzero().flatten())
        except (RiderPhysicsError, RuntimeError, ValueError, AssertionError) as exc:
            failure = {
                "type": type(exc).__name__,
                "message": str(exc),
                "last_valid_time_s": len(frames) * env.dt,
            }
            if isinstance(exc, RiderPhysicsError):
                failure["physics_report"] = exc.report
                torch.save(exc.states, args.output / "physics_failure.pt")
            write_json(args.output / "interruption.json", failure)
        arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]} if frames else {}
        times = np.arange(1, len(frames) + 1) * env.dt
        np.savez_compressed(args.output / "states.npz", **arrays, time_s=times)
        response = []
        if arrays:
            for i, variant in enumerate(variants):
                ids = slice(i * args.pairs, (i + 1) * args.pairs)
                base = slice(0, args.pairs)
                row = {
                    **variant,
                    "survived": int(active[ids].sum()),
                    "response_valid": bool(
                        arrays["active"][
                            times <= args.start + args.duration + 0.3 + 1e-8, ids
                        ].all()
                    ),
                    "both_hands_fraction": float(arrays["both_hands"][:, ids].mean()),
                    "end_foot_work_delta_J": float(
                        (arrays["foot_work_J"][-1, ids] - arrays["foot_work_J"][-1, base]).mean()
                    ),
                    "end_speed_delta_mps": float(
                        (arrays["speed_mps"][-1, ids] - arrays["speed_mps"][-1, base]).mean()
                    ),
                }
                for key in ["steer_rad", "roll_rad", "roll_rate"]:
                    mean, rms = response_estimate(
                        times, arrays[key][:, ids], arrays[key][:, base], args.start, args.duration
                    )
                    row[key + "_response_mean"] = float(mean.mean())
                    row[key + "_response_by_sample"] = mean.tolist()
                    row[key + "_response_rms"] = float(np.sqrt(np.mean(rms**2)))
                response.append(row)
        summary = {
            "completed": failure is None,
            "expected_steps": round((args.start + args.duration + args.tail) / env.dt),
            "steps": len(frames),
            "episodes_terminated": episodes,
            "responses": response,
            "source_files_unchanged": all(
                hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items()
            ),
        }
        write_json(args.output / "summary.json", summary)
        print(
            json.dumps({k: v for k, v in summary.items() if k != "responses"}, indent=2), flush=True
        )
        for row in response:
            print(json.dumps(row), flush=True)
        if failure:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
