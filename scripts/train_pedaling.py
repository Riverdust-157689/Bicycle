"""Bounded free-bike SAC pilot; zero-residual baseline, evaluation and full continuation."""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.pedaling_env import PedalingGpuEnv
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.skrl_agents import deterministic_actions, make_agent
from bicycle_sim.rl.training_checkpoint import load_training_checkpoint, save_training_checkpoint


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def episode_row(info, env_id, terminated, truncated):
    keys = [
        "episode_return",
        "episode_seconds",
        "forward_speed",
        "crank_net_turns",
        "crank_reverse_rad",
        "foot_net_work_J",
        "rear_drive_work_J",
        "support_positive_work_J",
        "foot_contact_fraction",
        "speed_in_band_fraction",
        "forward_displacement_m",
        "pedaling_success",
        "tilt_failure",
        "ground_failure",
        "rider_failure",
        "penetration_failure",
    ]
    row = {key: info[key][env_id].detach().cpu().tolist() for key in keys}
    row.update(
        env_id=env_id, terminated=bool(terminated[env_id]), time_limit=bool(truncated[env_id])
    )
    return row


def summarize(rows):
    if not rows:
        return {"episodes": 0}
    keys = [
        "episode_return",
        "episode_seconds",
        "forward_speed",
        "crank_net_turns",
        "crank_reverse_rad",
        "foot_net_work_J",
        "rear_drive_work_J",
        "support_positive_work_J",
        "foot_contact_fraction",
        "speed_in_band_fraction",
        "forward_displacement_m",
    ]
    result = {
        "episodes": len(rows),
        "qualified_successes": sum(r["pedaling_success"] for r in rows),
        "time_limit_count": sum(r["time_limit"] for r in rows),
    }
    result.update({"mean_" + k: np.mean([r[k] for r in rows], axis=0).tolist() for k in keys})
    result["failure_counts"] = {
        k: sum(r[k] for r in rows)
        for k in ["tilt_failure", "ground_failure", "rider_failure", "penetration_failure"]
    }
    return result


def evaluate(env, agent, output, *, zero=False):
    """Exactly the first episode of every environment; no survivor/restart selection."""
    torch.manual_seed(env.cfg["seed"] + 1000)
    obs = env.reset(torch.arange(env.num_envs, device=env.device))
    np.savez_compressed(
        output / "evaluation_initial_states.npz",
        qpos=env.inner.q.cpu().numpy(),
        qvel=env.inner.v.cpu().numpy(),
        ctrl=env.inner.sim.data.ctrl[:].cpu().numpy(),
    )
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    rows, frames, all_frames = [], [], []
    with torch.no_grad():
        for step in range(env.inner.max_steps):
            actions = (
                torch.zeros(env.num_envs, 13, device=env.device)
                if zero
                else deterministic_actions(agent.models["policy"], obs, "sac")
            )
            record = bool(active[0])
            alive_before = active.clone()
            obs, _, terminated, truncated, info = env.step(actions)
            all_frames.append(
                {
                    "qpos": env.inner.q.cpu().numpy().copy(),
                    "qvel": env.inner.v.cpu().numpy().copy(),
                    "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    "foot_force_N": info["foot_normal_force_N"].cpu().numpy().copy(),
                    "active": alive_before.cpu().numpy().copy(),
                }
            )
            if record:
                frames.append(
                    {
                        "time_s": (step + 1) * env.dt,
                        "qpos": env.inner.q[0].cpu().tolist(),
                        "qvel": env.inner.v[0].cpu().tolist(),
                        "ctrl": env.inner.sim.data.ctrl[0].cpu().tolist(),
                        "support_torque_Nm": info["support_torque_Nm"][0].item(),
                        "crank_net_turns": info["crank_net_turns"][0].item(),
                        "foot_normal_force_N": info["foot_normal_force_N"][0].cpu().tolist(),
                        "speed_mps": info["forward_speed"][0].item(),
                        "foot_net_work_J": info["foot_net_work_J"][0].item(),
                        "rear_drive_work_J": info["rear_drive_work_J"][0].item(),
                    }
                )
            done = (terminated | truncated).flatten()
            for i in (done & active).nonzero().flatten().tolist():
                rows.append(episode_row(info, i, terminated, truncated))
            active &= ~done
            if not active.any():
                break
            # Finished slots are reset but never counted again.
            obs = env.reset(done.nonzero().flatten()) if done.any() else obs
    report = summarize(rows)
    report.update(
        control="zero residual BC" if zero else "deterministic SAC residual",
        cohort="first episode of each environment",
        support_strength=env.cfg["support_strength"],
        autonomous_balance=False,
        episodes_detail=rows,
    )
    write_json(output / "evaluation.json", report)
    write_json(output / "trajectory_env0.json", frames)
    np.savez_compressed(
        output / "evaluation_states.npz",
        **{key: np.stack([frame[key] for frame in all_frames]) for key in all_frames[0]},
        time_s=np.arange(1, len(all_frames) + 1) * env.dt,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "episodes_detail"}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/rl/pedaling_residual_sac.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transitions", type=int, default=8192, help="Additional transitions")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument(
        "--smoke", action="store_true", help="Tiny replay/warmup; never a trained policy claim"
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--zero", action="store_true", help="Evaluate BC with no residual learning")
    args = parser.parse_args()
    if sum([bool(args.resume), bool(args.evaluate), args.zero]) > 1:
        parser.error("Choose only one of resume/evaluate/zero")
    if args.output.exists() or args.transitions <= 0:
        parser.error("Use a new output directory and positive transitions")
    if not torch.cuda.is_available():
        parser.error("This task requires host CUDA access")
    source = args.resume or args.evaluate
    metadata = json.loads((source / "checkpoint.json").read_text()) if source else None
    cfg = metadata["task"] if source else json.loads(args.config.read_text())
    if args.num_envs is not None:
        cfg["num_envs"] = args.num_envs
    smoke = metadata["smoke_only"] if source else args.smoke
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    files = [
        Path(__file__),
        Path(cfg["model_config"]),
        Path(cfg["bc_model_dir"]) / "model.pt",
        Path(cfg["bc_model_dir"]) / "preprocessing.json",
        Path("src/bicycle_sim/rl/pedaling_env.py"),
        Path("src/bicycle_sim/rl/rider_gpu_env.py"),
        Path("src/bicycle_sim/rl/skrl_agents.py"),
        Path("src/bicycle_sim/rl/training_checkpoint.py"),
    ]
    write_json(
        args.output / "run.json",
        {
            "command": sys.argv,
            "task": cfg,
            "smoke_only": smoke,
            "cuda_device": torch.cuda.get_device_name(),
            "source_checkpoint": str(source) if source else None,
            "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        },
    )
    start = time.monotonic()
    with shared_cuda_stream("cuda:0"):
        env = PedalingGpuEnv(cfg)
        import mujoco

        mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
        agent = make_agent(
            "sac", env, cfg, args.output, smoke=smoke, evaluation=bool(args.evaluate)
        )
        agent.cfg["experiment"]["checkpoint_interval"] = 0
        agent.cfg["experiment"]["write_interval"] = 0
        agent.checkpoint_interval = 0
        agent.write_interval = 0
        agent.init(trainer_cfg={"timesteps": max(1, math.ceil(args.transitions / env.num_envs))})
        previous_steps = 0
        if source:
            loaded = load_training_checkpoint(
                source, agent, restore_replay=bool(args.resume), restore_rng=bool(args.resume)
            )
            previous_steps = loaded["vector_steps"]
        if args.evaluate or args.zero:
            agent.set_running_mode("eval")
            evaluate(env, agent, args.output, zero=args.zero)
            return
        agent.set_running_mode("train")
        obs = env.reset(torch.arange(env.num_envs, device=env.device))
        initial_params = {
            k: v.detach().clone() for k, v in agent.models["policy"].state_dict().items()
        }
        steps = math.ceil(args.transitions / env.num_envs)
        final_step = previous_steps + steps
        rows = []
        completed_step = previous_steps
        failure = None
        try:
            with (args.output / "training.jsonl").open("w") as log:
                for step in range(previous_steps, final_step):
                    agent.pre_interaction(timestep=step, timesteps=final_step)
                    with torch.no_grad():
                        actions = agent.act(obs, timestep=step, timesteps=final_step)[0]
                        next_obs, reward, terminated, truncated, info = env.step(actions)
                        agent.record_transition(
                            states=obs,
                            actions=actions,
                            rewards=reward,
                            next_states=next_obs,
                            terminated=terminated,
                            truncated=truncated,
                            infos={},
                            timestep=step,
                            timesteps=final_step,
                        )
                    agent.post_interaction(timestep=step, timesteps=final_step)
                    completed_step = step + 1
                    done = (terminated | truncated).flatten().nonzero().flatten()
                    rows.extend(episode_row(info, i, terminated, truncated) for i in done.tolist())
                    obs = env.reset(done) if done.numel() else next_obs
                    if completed_step % 100 == 0 or completed_step == final_step:
                        row = {
                            "vector_steps": completed_step,
                            "transitions": completed_step * env.num_envs,
                            "elapsed_seconds": time.monotonic() - start,
                            "entropy_coefficient": agent.log_entropy_coefficient.exp().item(),
                            **summarize(rows),
                        }
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        print(json.dumps(row), flush=True)
                    if completed_step % 2000 == 0 and completed_step < final_step:
                        save_training_checkpoint(
                            args.output / f"checkpoint_{completed_step}",
                            agent,
                            cfg,
                            completed_step,
                            smoke_only=smoke,
                        )
        except (RiderPhysicsError, RuntimeError, ValueError, KeyboardInterrupt) as exc:
            failure = {
                "type": type(exc).__name__,
                "message": str(exc),
                "vector_steps": completed_step,
                "elapsed_seconds": time.monotonic() - start,
            }
            if isinstance(exc, RiderPhysicsError):
                failure["physics_report"] = exc.report
                torch.save(exc.states, args.output / "physics_failure.pt")
            write_json(args.output / "interruption.json", failure)
        save_training_checkpoint(
            args.output / "final", agent, cfg, completed_step, smoke_only=smoke
        )
        change = max(
            (v - initial_params[k]).abs().max().item()
            for k, v in agent.models["policy"].state_dict().items()
        )
        report = {
            "completed": failure is None,
            "smoke_only": smoke,
            "autonomous_balance": False,
            "vector_steps": completed_step,
            "new_transitions": (completed_step - previous_steps) * env.num_envs,
            "policy_max_parameter_change": change,
            "policy_updated": change > 0,
            "elapsed_seconds": time.monotonic() - start,
            "training_episodes": summarize(rows),
            "episodes_detail": rows,
        }
        write_json(args.output / "results.json", report)
        if failure is None:
            # Fresh episodes with a fixed seed, separate from stochastic training metrics.
            torch.manual_seed(cfg["seed"] + 1000)
            agent.set_running_mode("eval")
            evaluate(env, agent, args.output)
        if getattr(agent, "writer", None) is not None:
            agent.writer.close()
        print(json.dumps({k: v for k, v in report.items() if k != "episodes_detail"}), flush=True)
        if failure:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
