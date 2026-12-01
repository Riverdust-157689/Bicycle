"""First upper-body SAC experiment: frozen legs, paired evaluations and gated support."""

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.balance_curriculum import prepare_balance_resume
from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.skrl_agents import deterministic_actions
from bicycle_sim.rl.training_checkpoint import load_training_checkpoint, save_training_checkpoint
from bicycle_sim.rl.upper_balance_env import (
    UpperBalanceGpuEnv,
    curriculum_can_advance,
    make_balance_agent,
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def episode(env, info, i, truncated):
    return {
        "world": i,
        "seconds": info["episode_seconds"][i].item(),
        "completed": bool(truncated[i]),
        "balance_return": info["balance_return"][i].item(),
        "end_speed_mps": info["forward_speed"][i].item(),
        "speed_in_band_fraction": info["speed_in_band_fraction"][i].item(),
        "max_abs_roll_rad": info["max_abs_roll_rad"][i].item(),
        "both_hands_fraction": info["both_hands_fraction"][i].item(),
        "foot_work_J": info["foot_net_work_J"][i].item(),
        "rear_work_J": info["rear_drive_work_J"][i].item(),
        "crank_turns": info["crank_net_turns"][i].item(),
        "support_positive_work_J": info["support_positive_work_J"][i].item(),
        "pedaling_success": bool(info["pedaling_success"][i]),
        "failures": {
            k: bool(info[k][i])
            for k in ["tilt_failure", "ground_failure", "rider_failure", "penetration_failure"]
        },
    }


def summarize(rows):
    result = {"episodes": len(rows), "completed": sum(r["completed"] for r in rows)}
    if rows:
        for key in [
            "seconds",
            "balance_return",
            "end_speed_mps",
            "speed_in_band_fraction",
            "max_abs_roll_rad",
            "both_hands_fraction",
            "foot_work_J",
            "rear_work_J",
            "crank_turns",
            "support_positive_work_J",
        ]:
            result["mean_" + key] = float(np.mean([r[key] for r in rows]))
        result["failure_counts"] = {
            k: sum(r["failures"][k] for r in rows) for k in rows[0]["failures"]
        }
    return result


def interface_check(env):
    ids = torch.arange(env.num_envs, device=env.device)
    env.reset(ids)
    other = env.inner.q[1:].clone()
    env.reset(torch.tensor([0], device=env.device))
    torch.testing.assert_close(other, env.inner.q[1:], atol=0, rtol=0)
    before = env.leg_env.observe()
    expected_leg = deterministic_actions(env.leg_policy, before, "sac")
    action = torch.zeros(env.num_envs, 17, device=env.device)
    action[:, 0], action[:, 14] = 0.5, -0.5
    _, reward, _, _, _ = env.step(action)
    torch.testing.assert_close(expected_leg, env.last_leg_actions, atol=0, rtol=0)
    torch.testing.assert_close(
        env.last_full_actions[:, 0], torch.full((env.num_envs,), 0.15, device=env.device)
    )
    torch.testing.assert_close(
        env.last_full_actions[:, 32], torch.full((env.num_envs,), -0.2, device=env.device)
    )
    ctrl = env.inner.sim.data.ctrl[:]
    arm_delta = ctrl[:, env.inner.maps["arm_act"][0]] - env.inner.arm_nominal[0]
    torch.testing.assert_close(arm_delta, torch.full_like(arm_delta, 0.075), atol=1e-6, rtol=0)
    waist_delta = ctrl[:, env.inner.maps["waist_act"][0]] - env.inner.waist_nominal[0]
    torch.testing.assert_close(waist_delta, torch.full_like(waist_delta, -0.04), atol=1e-6, rtol=0)
    expected_hand = env.inner.ctrl0[env.inner.maps["hand_act"]].expand(env.num_envs, -1)
    torch.testing.assert_close(
        ctrl[:, env.inner.maps["hand_act"]], expected_hand, atol=1e-6, rtol=0
    )
    assert torch.isfinite(reward).all()
    assert env.inner.sim.data.xfrc_applied[:, :, :3].abs().max() == 0
    assert env.inner.sim.data.actuator_force[:, env.inner.crank_act].abs().max() <= 1e-6
    assert not any(p.requires_grad for p in env.leg_policy.parameters())
    assert not any(p.requires_grad for p in env.leg_env.bc.parameters())
    assert env.model.neq == 0 and env.model.joint("bike_root").type[0] == mujoco.mjtJoint.mjJNT_FREE
    env.reset(ids)
    return {
        "passed": True,
        "actions": 17,
        "observations": env.num_observations,
        "joint_names": env.joint_names,
        "partial_reset_isolated": True,
        "leg_prediction_unchanged_by_adapter": True,
        "fingers_fixed": True,
        "arm_target_offset_rad": 0.075,
        "waist_rate_limited_offset_rad": -0.04,
        "zero_crank_motor": True,
        "no_support_force": True,
    }


def evaluate(env, agent, output, strength, seed):
    output.mkdir(parents=True)
    old_strength = env.cfg["support_strength"]
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    pairs = env.cfg["eval_pairs"]
    assert env.num_envs == pairs * 2
    rows, frames = [], []
    try:
        env.set_support(strength)
        torch.manual_seed(seed)
        env.reset(torch.arange(env.num_envs, device=env.device))
        source = torch.arange(env.num_envs, device=env.device) % pairs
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
            np.testing.assert_array_equal(value[:pairs], value[pairs:])
        np.savez_compressed(output / "initial_states.npz", **initial)
        mujoco.mj_saveLastXML(str(output / "model.xml"), env.model)
        write_json(
            output / "run.json",
            {
                "task": env.cfg.copy(),
                "pairs": pairs,
                "seed": seed,
                "support_strength": strength,
                "controls": ["upper_hold", "upper_sac"],
                "leg_controller": env.cfg["leg_checkpoint"],
                "joint_names": env.joint_names,
            },
        )
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        obs = env.observe()
        with torch.no_grad():
            for step in range(env.inner.max_steps):
                action = deterministic_actions(agent.models["policy"], obs, "sac")
                action[:pairs] = 0
                alive = active.clone()
                obs, _, terminated, truncated, info = env.step(action)
                R, _, _ = env.inner.state()
                frame = {
                    "qpos": env.inner.q.cpu().numpy().copy(),
                    "qvel": env.inner.v.cpu().numpy().copy(),
                    "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    "active": alive.cpu().numpy().copy(),
                    "upper_action": action.cpu().numpy().copy(),
                    "leg_action": env.last_leg_actions.cpu().numpy().copy(),
                    "full_action": env.last_full_actions.cpu().numpy().copy(),
                    "roll_rad": torch.atan2(R[:, 2, 1], R[:, 2, 2]).cpu().numpy().copy(),
                    "steer_rad": info["steer_angle"].cpu().numpy().copy(),
                    "speed_mps": info["forward_speed"].cpu().numpy().copy(),
                    "foot_work_J": info["foot_net_work_J"].cpu().numpy().copy(),
                    "rear_work_J": info["rear_drive_work_J"].cpu().numpy().copy(),
                    "both_hands": info["both_hands_contact"].cpu().numpy().copy(),
                    "foot_force_N": info["foot_normal_force_N"].cpu().numpy().copy(),
                }
                frames.append(frame)
                done = (terminated | truncated).flatten()
                for i in (done & active).nonzero().flatten().tolist():
                    row = episode(env, info, i, truncated)
                    row.update(control="upper_hold" if i < pairs else "upper_sac", sample=i % pairs)
                    rows.append(row)
                active &= ~done
                if not active.any():
                    break
                obs = env.reset(done.nonzero().flatten()) if done.any() else obs
        groups = []
        for control in ["upper_hold", "upper_sac"]:
            cohort = sorted([r for r in rows if r["control"] == control], key=lambda r: r["sample"])
            groups.append(
                {
                    "control": control,
                    **summarize(cohort),
                    "promotion_passed": curriculum_can_advance(cohort, env.cfg),
                    "episodes_detail": cohort,
                }
            )
        report = {"support_strength": strength, "zero_support": strength == 0, "groups": groups}
        write_json(output / "evaluation.json", report)
        np.savez_compressed(
            output / "states.npz",
            **{k: np.stack([f[k] for f in frames]) for k in frames[0]},
            time_s=np.arange(1, len(frames) + 1) * env.dt,
        )
        print(
            json.dumps(
                {
                    "evaluation": str(output),
                    "support": strength,
                    "groups": [
                        {k: v for k, v in g.items() if k != "episodes_detail"} for g in groups
                    ],
                }
            ),
            flush=True,
        )
        return report
    finally:
        env.set_support(old_strength)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rl/upper_balance_sac.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transitions", type=int, default=32768)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.transitions < 1:
        parser.error("Choose a new directory and positive additional transitions")
    if not torch.cuda.is_available():
        parser.error("Host CUDA access is required")
    resume_meta = json.loads((args.resume / "checkpoint.json").read_text()) if args.resume else None
    cfg = resume_meta["task"] if resume_meta else json.loads(args.config.read_text())
    if resume_meta:
        if args.smoke and not resume_meta["smoke_only"]:
            parser.error("A real training checkpoint must keep its original replay configuration")
        args.smoke = resume_meta["smoke_only"]
        prepare_balance_resume(cfg, resume_meta, args.resume.parent)
    if args.smoke:
        cfg.update(num_envs=4, eval_pairs=2)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    leg_meta = json.loads((Path(cfg["leg_checkpoint"]) / "checkpoint.json").read_text())["task"]
    files = [
        Path(__file__),
        Path("src/bicycle_sim/rl/upper_balance_env.py"),
        Path("src/bicycle_sim/rl/balance_curriculum.py"),
        Path("src/bicycle_sim/rl/pedaling_env.py"),
        Path("src/bicycle_sim/rl/rider_gpu_env.py"),
        Path("src/bicycle_sim/rl/whole_body.py"),
        Path("src/bicycle_sim/rl/skrl_agents.py"),
        Path("src/bicycle_sim/rl/training_checkpoint.py"),
        Path(cfg["leg_checkpoint"]) / "agent.pt",
        Path(cfg["leg_checkpoint"]) / "checkpoint.json",
        Path(leg_meta["bc_model_dir"]) / "model.pt",
        Path(leg_meta["bc_model_dir"]) / "preprocessing.json",
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (args.output / "sources").mkdir()
    for p in files:
        if p.suffix in (".py", ".json"):
            shutil.copyfile(p, args.output / "sources" / p.name)
    write_json(
        args.output / "run.json",
        {
            "command": sys.argv,
            "initial_task": cfg.copy(),
            "sha256": hashes,
            "resume": str(args.resume) if args.resume else None,
            "smoke_only": args.smoke,
            "frozen_leg_checkpoint": cfg["leg_checkpoint"],
        },
    )
    started = time.monotonic()
    with shared_cuda_stream("cuda:0"):
        env = UpperBalanceGpuEnv(cfg)
        with torch.no_grad():
            write_json(args.output / "interface.json", interface_check(env))
        agent = make_balance_agent(env, cfg, args.output, smoke=args.smoke)
        steps = math.ceil(args.transitions / env.num_envs)
        agent.init(trainer_cfg={"timesteps": steps})
        previous_steps = 0
        if args.resume:
            previous_steps = load_training_checkpoint(args.resume, agent)["vector_steps"]
        agent.set_running_mode("train")
        obs = env.reset(torch.arange(env.num_envs, device=env.device))
        initial_policy = {
            k: v.detach().clone() for k, v in agent.models["policy"].state_dict().items()
        }
        final_step = previous_steps + steps
        completed_step, rows, history = previous_steps, [], cfg.setdefault("curriculum_history", [])
        block = max(1, math.ceil(cfg["stage_block_transitions"] / env.num_envs))
        failure = None
        try:
            with (args.output / "training.jsonl").open("w") as log:
                for step in range(previous_steps, final_step):
                    agent.pre_interaction(timestep=step, timesteps=final_step)
                    with torch.no_grad():
                        action = agent.act(obs, timestep=step, timesteps=final_step)[0]
                        next_obs, reward, terminated, truncated, info = env.step(action)
                        agent.record_transition(
                            states=obs,
                            actions=action,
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
                    for i in done.tolist():
                        rows.append(
                            {
                                **episode(env, info, i, truncated),
                                "support_strength": cfg["support_strength"],
                                "vector_steps": completed_step,
                            }
                        )
                    obs = env.reset(done) if done.numel() else next_obs
                    if completed_step % 100 == 0 or completed_step == final_step:
                        recent = rows[-64:]
                        row = {
                            "vector_steps": completed_step,
                            "transitions": completed_step * env.num_envs,
                            "support_strength": cfg["support_strength"],
                            "stage": cfg["support_stage"],
                            "entropy_coefficient": agent.log_entropy_coefficient.exp().item(),
                            "elapsed_s": time.monotonic() - started,
                            **summarize(recent),
                        }
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        print(json.dumps(row), flush=True)
                    if completed_step % block == 0:
                        current = cfg["support_strength"]
                        with torch.no_grad():
                            assessment = evaluate(
                                env,
                                agent,
                                args.output / f"stage_eval_{completed_step}",
                                current,
                                cfg["seed"] + 2000,
                            )
                        passed = assessment["groups"][1]["promotion_passed"]
                        advance = (
                            passed
                            and cfg["support_stage"] + 1 < len(cfg["support_levels"])
                            and completed_step < final_step
                        )
                        history.append(
                            {
                                "vector_steps": completed_step,
                                "support": current,
                                "evaluation_passed": passed,
                                "advanced": advance,
                                "evaluation_directory": str(
                                    args.output / f"stage_eval_{completed_step}"
                                ),
                            }
                        )
                        if advance:
                            cfg["support_stage"] += 1
                            env.set_support(cfg["support_levels"][cfg["support_stage"]])
                        obs = env.reset(torch.arange(env.num_envs, device=env.device))
                        save_training_checkpoint(
                            args.output / f"checkpoint_{completed_step}",
                            agent,
                            cfg,
                            completed_step,
                            smoke_only=args.smoke,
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
                "vector_steps": completed_step,
            }
            if isinstance(exc, RiderPhysicsError):
                failure["physics_report"] = exc.report
                torch.save(exc.states, args.output / "physics_failure.pt")
            write_json(args.output / "interruption.json", failure)
        save_training_checkpoint(
            args.output / "final", agent, cfg, completed_step, smoke_only=args.smoke
        )
        change = max(
            (v - initial_policy[k]).abs().max().item()
            for k, v in agent.models["policy"].state_dict().items()
        )
        result = {
            "completed": failure is None,
            "smoke_only": args.smoke,
            "vector_steps": completed_step,
            "new_transitions": (completed_step - previous_steps) * env.num_envs,
            "policy_updated": change > 0,
            "policy_max_parameter_change": change,
            "curriculum_history": history,
            "final_support_strength": cfg["support_strength"],
            "elapsed_training_s": time.monotonic() - started,
            "training_episodes": summarize(rows),
            "episodes_detail": rows,
        }
        write_json(args.output / "results.json", result)
        if failure is None:
            levels = [cfg["support_levels"][0], 0.0] if args.smoke else cfg["support_levels"]
            for level in levels:
                with torch.no_grad():
                    evaluate(
                        env,
                        agent,
                        args.output / "final_eval" / f"support_{level:g}".replace(".", "p"),
                        level,
                        cfg["seed"] + 1000,
                    )
        leg_reference = torch.load(
            Path(cfg["leg_checkpoint"]) / "agent.pt", map_location="cpu", weights_only=False
        )["policy"]
        bc_reference = torch.load(
            Path(leg_meta["bc_model_dir"]) / "model.pt", map_location="cpu", weights_only=True
        )["model_state_dict"]
        leg_memory_unchanged = all(
            torch.equal(v.detach().cpu(), leg_reference[k])
            for k, v in env.leg_policy.state_dict().items()
        )
        bc_memory_unchanged = all(
            torch.equal(v.detach().cpu(), bc_reference[k])
            for k, v in env.leg_env.bc.state_dict().items()
        )
        disk_unchanged = all(
            hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items()
        )
        write_json(
            args.output / "frozen_weights_check.json",
            {
                "passed": disk_unchanged and leg_memory_unchanged and bc_memory_unchanged,
                "source_and_disk_weights_unchanged": disk_unchanged,
                "leg_policy_in_memory_unchanged": leg_memory_unchanged,
                "bc_in_memory_unchanged": bc_memory_unchanged,
            },
        )
        print(json.dumps({k: v for k, v in result.items() if k != "episodes_detail"}), flush=True)
        if failure:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
