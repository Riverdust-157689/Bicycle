"""Train a real upper-body neural policy from a cloned balance initializer, then SAC."""

import argparse
import hashlib
import json
import math
import random
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.skrl_agents import deterministic_actions
from bicycle_sim.rl.steering_env import SteeringGpuEnv
from bicycle_sim.rl.steering_evaluation import evaluate_steering, write_json
from bicycle_sim.rl.steering_policy import (
    FEATURES,
    load_deployment,
    make_steering_agent,
    save_deployment,
)
from bicycle_sim.rl.training_checkpoint import load_training_checkpoint, save_training_checkpoint


def score(report, cfg):
    row = next(g for g in report["groups"] if g["control"] == "sac_nn")
    if cfg.get("selection_heading_priority", False):
        return (
            row["completed"],
            -row["mean_mean_abs_heading_error_rad"],
            -row["mean_mean_abs_lateral_m"],
            row["balance_power_passed"],
        )
    return (
        row["completed"],
        row["balance_power_passed"],
        -row["mean_mean_abs_heading_error_rad"],
        -row["mean_mean_abs_lateral_m"],
    )


def episode(info, i, truncated):
    seconds = float(info["episode_seconds"][i])
    return {
        "seconds": seconds,
        "completed": bool(truncated[i]),
        "return": float(info["steering_return"][i]),
        "mean_abs_heading_error_rad": float(info["heading_absolute_integral"][i])
        / max(seconds, 1e-6),
        "mean_abs_lateral_m": float(info["lateral_absolute_integral"][i]) / max(seconds, 1e-6),
        "max_abs_lateral_m": float(info["max_abs_lateral_m"][i]),
        "max_abs_roll_rad": float(info["max_abs_roll_rad"][i]),
        "foot_work_J": float(info["foot_net_work_J"][i]),
        "rear_work_J": float(info["rear_drive_work_J"][i]),
        "foot_contact_fraction": info["foot_contact_fraction"][i].cpu().tolist(),
    }


def interface(env):
    env.reset(torch.arange(env.num_envs, device=env.device))
    expected = deterministic_actions(env.upper.leg_policy, env.upper.leg_env.observe(), "sac")
    a = torch.linspace(-0.5, 0.5, env.num_envs, device=env.device)[:, None]
    _, r, _, _, _ = env.step(a)
    torch.testing.assert_close(env.upper.last_leg_actions, expected, atol=0, rtol=0)
    torch.testing.assert_close(env.upper.requested_upper, a * 0.8 * env.vector, atol=1e-7, rtol=0)
    assert env.upper.last_full_actions[:, 14:20].abs().max() == 0
    assert env.upper.last_full_actions[:, 32:35].abs().max() == 0
    assert (
        env.model.neq == 0
        and env.inner.sim.data.actuator_force[:, env.inner.crank_act].abs().max() == 0
    )
    assert r.isfinite().all()
    return {
        "passed": True,
        "observations": len(FEATURES),
        "network_actions": 1,
        "actuated_arm_joints": 14,
        "waist_and_fingers_nominal": True,
        "frozen_legs_unchanged_by_adapter": True,
        "support_strength": 0,
        "crank_motor": 0,
        "equality_constraints": 0,
        "joint_names": env.upper.joint_names,
        "feature_order": FEATURES,
        "command_limit": 0.8,
        "arm_target_offset_limit_rad": 0.12,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/upper_steering_residual_sac.json")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--transitions", type=int, default=32768)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    if args.output.exists() or args.transitions < 1:
        p.error("Use a new output and positive additional transition budget")
    if not torch.cuda.is_available():
        p.error("Host CUDA is required")
    cfg = (
        json.loads((args.resume / "checkpoint.json").read_text())["task"]
        if args.resume
        else json.loads(args.config.read_text())
    )
    if args.smoke:
        cfg.update(num_envs=4, episode_seconds=5.0)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    leg_task = json.loads((Path(cfg["leg_checkpoint"]) / "checkpoint.json").read_text())["task"]
    files = [
        Path(__file__),
        args.config,
        *[
            Path("src/bicycle_sim/rl") / f
            for f in (
                "steering_policy.py",
                "steering_env.py",
                "steering_evaluation.py",
                "upper_balance_env.py",
                "pedaling_env.py",
                "rider_gpu_env.py",
                "skrl_agents.py",
                "training_checkpoint.py",
            )
        ],
        Path(cfg["bc_checkpoint"]),
        Path(cfg["steering_basis"]),
        Path(cfg["leg_checkpoint"]) / "agent.pt",
        Path(cfg["leg_checkpoint"]) / "checkpoint.json",
        Path(leg_task["bc_model_dir"]) / "model.pt",
        Path(leg_task["bc_model_dir"]) / "preprocessing.json",
    ]
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (args.output / "sources").mkdir()
    for i, f in enumerate(files):
        if f.suffix in (".py", ".json"):
            shutil.copyfile(f, args.output / "sources" / f.name)
    write_json(
        args.output / "run.json",
        {
            "command": sys.argv,
            "task": cfg,
            "source_sha256": hashes,
            "resume": str(args.resume) if args.resume else None,
            "smoke_only": args.smoke,
            "bootstrap_time_limits": True,
        },
    )
    started = time.monotonic()

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    with shared_cuda_stream("cuda:0"):
        env = SteeringGpuEnv(cfg)
        with torch.no_grad():
            write_json(args.output / "interface.json", interface(env))
        base = torch.load(cfg["bc_checkpoint"], map_location="cpu", weights_only=True)
        agent = make_steering_agent(
            env, cfg, args.output, base["model_state_dict"], smoke=args.smoke
        )
        steps = math.ceil(args.transitions / env.num_envs)
        agent.init(trainer_cfg={"timesteps": steps})
        previous = (
            load_training_checkpoint(args.resume, agent)["vector_steps"] if args.resume else 0
        )
        agent.set_running_mode("train")
        obs = env.reset(torch.arange(env.num_envs, device=env.device))
        initial = {k: v.detach().clone() for k, v in agent.policy.state_dict().items()}
        save_deployment(
            args.output / "initializer.pt",
            agent.policy,
            cfg,
            env.upper.joint_names,
            env.vector.cpu().tolist(),
        )
        completed = previous
        best = None
        selection = []
        rows = []
        failure = None
        block = 1024 if not args.smoke else max(4, steps)
        final = previous + steps
        try:
            with (args.output / "training.jsonl").open("w") as log:
                for step in range(previous, final):
                    agent.pre_interaction(timestep=step, timesteps=final)
                    with torch.no_grad():
                        action = agent.act(obs, timestep=step, timesteps=final)[0]
                        nxt, reward, terminated, truncated, info = env.step(action)
                        # Bootstrap physical time limits from their final pre-reset state.
                        agent.record_transition(
                            states=obs,
                            actions=action,
                            rewards=reward,
                            next_states=nxt,
                            terminated=terminated,
                            truncated=torch.zeros_like(truncated),
                            infos={},
                            timestep=step,
                            timesteps=final,
                        )
                    agent.post_interaction(timestep=step, timesteps=final)
                    completed = step + 1
                    done = (terminated | truncated).flatten().nonzero().flatten()
                    rows.extend(episode(info, i, truncated) for i in done.tolist())
                    obs = env.reset(done) if done.numel() else nxt
                    if completed % 100 == 0 or completed == final:
                        recent = rows[-64:]
                        row = {
                            "vector_steps": completed,
                            "transitions": completed * env.num_envs,
                            "episodes": len(rows),
                            "recent_completed": sum(r["completed"] for r in recent),
                            "recent_count": len(recent),
                            "elapsed_s": time.monotonic() - started,
                            "entropy": float(agent.log_entropy_coefficient.detach().exp()),
                            "mean_recent_heading_rad": float(
                                np.mean([r["mean_abs_heading_error_rad"] for r in recent])
                            )
                            if recent
                            else None,
                        }
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        print(json.dumps(row), flush=True)
                    if completed % block == 0 or completed == final:
                        checkpoint = args.output / f"checkpoint_{completed}"
                        save_training_checkpoint(
                            checkpoint, agent, cfg, completed, smoke_only=args.smoke
                        )
                        save_deployment(
                            checkpoint / "upper_policy.pt",
                            agent.policy,
                            cfg,
                            env.upper.joint_names,
                            env.vector.cpu().tolist(),
                        )
                        with torch.no_grad():
                            report = evaluate_steering(
                                cfg,
                                agent.policy,
                                args.output / f"selection_eval_{completed}",
                                seconds=2 if args.smoke else 10,
                                pairs=2 if args.smoke else cfg.get("selection_pairs", 4),
                                seed=cfg["seed"] + 2000,
                                controls=("teacher_pd", "bc_nn", "sac_nn"),
                            )
                        rank = score(report, cfg)
                        selection.append({"checkpoint": str(checkpoint), "score": rank})
                        if best is None or rank > best[0]:
                            best = (rank, checkpoint)
                        obs = env.reset(torch.arange(env.num_envs, device=env.device))
        except (
            RuntimeError,
            ValueError,
            AssertionError,
            FloatingPointError,
            OSError,
            KeyboardInterrupt,
        ) as exc:
            failure = {"type": type(exc).__name__, "message": str(exc), "vector_steps": completed}
            if isinstance(exc, RiderPhysicsError):
                failure["physics_report"] = exc.report
                torch.save(exc.states, args.output / "physics_failure.pt")
            write_json(args.output / "interruption.json", failure)
        save_training_checkpoint(
            args.output / "final", agent, cfg, completed, smoke_only=args.smoke
        )
        save_deployment(
            args.output / "final/upper_policy.pt",
            agent.policy,
            cfg,
            env.upper.joint_names,
            env.vector.cpu().tolist(),
        )
        residual_change = max(
            (v - initial[k]).abs().max().item()
            for k, v in agent.policy.state_dict().items()
            if k.startswith("net.residual.")
        )
        base_unchanged = all(
            torch.equal(v, initial[k])
            for k, v in agent.policy.state_dict().items()
            if k.startswith("net.base.")
        )
        chosen = best[1] if best is not None else args.output / "final"
        shutil.copyfile(chosen / "upper_policy.pt", args.output / "upper_policy.pt")
        write_json(
            args.output / "selection.json",
            {
                "criterion": "completed, lower heading error, lower lateral displacement, power passed"
                if cfg.get("selection_heading_priority", False)
                else "completed, balance/power passed, lower mean absolute heading error, lower mean absolute lateral displacement",
                "evaluations": selection,
                "selected": str(chosen),
                "selection_seed": cfg["seed"] + 2000,
                "final_holdout_seed": cfg.get("holdout_seed", 10042),
            },
        )
        memory_leg = torch.load(
            Path(cfg["leg_checkpoint"]) / "agent.pt", map_location="cpu", weights_only=False
        )["policy"]
        memory_bc = torch.load(
            Path(leg_task["bc_model_dir"]) / "model.pt", map_location="cpu", weights_only=True
        )["model_state_dict"]
        frozen = {
            "base_bc_unchanged": base_unchanged,
            "leg_sac_unchanged": all(
                torch.equal(v.cpu(), memory_leg[k])
                for k, v in env.upper.leg_policy.state_dict().items()
            ),
            "leg_bc_unchanged": all(
                torch.equal(v.cpu(), memory_bc[k])
                for k, v in env.upper.leg_env.bc.state_dict().items()
            ),
            "source_and_disk_weights_unchanged": all(
                hashlib.sha256(Path(f).read_bytes()).hexdigest() == h for f, h in hashes.items()
            ),
        }
        frozen["passed"] = all(frozen.values())
        write_json(args.output / "frozen_weights_check.json", frozen)
        result = {
            "completed": failure is None,
            "smoke_only": args.smoke,
            "vector_steps": completed,
            "new_transitions": (completed - previous) * env.num_envs,
            "total_transitions": completed * env.num_envs,
            "residual_parameters_changed": residual_change > 0,
            "residual_max_parameter_change": residual_change,
            "bc_base_frozen": base_unchanged,
            "selected_checkpoint": str(chosen),
            "training_episodes": rows,
            "elapsed_training_s": time.monotonic() - started,
            "uses_analytic_balance_feedback_in_neural_control": False,
        }
        write_json(args.output / "results.json", result)
        if failure is None:
            with torch.no_grad():
                selected, _ = load_deployment(args.output / "upper_policy.pt", "cuda:0")
                evaluate_steering(
                    cfg,
                    selected,
                    args.output / "holdout",
                    seconds=2 if args.smoke else 30,
                    pairs=2 if args.smoke else 16,
                    seed=cfg.get("holdout_seed", 10042),
                )
        print(json.dumps({k: v for k, v in result.items() if k != "training_episodes"}, indent=2))
        if failure:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
