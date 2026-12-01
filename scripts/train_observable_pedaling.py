"""Warm-start observable leg SAC, save full continuation, and compare paired closed-loop rollouts."""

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

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.leg_student import load_student, save_student, snapshot_sources, write_json
from bicycle_sim.rl.observable_pedaling import DEFAULTS, ObservableLegEnv, make_student_agent
from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.sensor_robustness import SensorStream
from bicycle_sim.rl.training_checkpoint import load_training_checkpoint, save_training_checkpoint
from bicycle_sim.rl.upper_imu_filter import UpperImuFilter

ROOT = Path(__file__).resolve().parents[1]


def save_full(path, env, agent, cfg, steps, metadata, smoke):
    staging = path.with_name(path.name + ".staging")
    save_training_checkpoint(staging, agent, cfg, steps, smoke_only=smoke)
    torch.save({"sensor_rng": env.stream.rng.get_state()}, staging / "environment_rng.pt")
    meta = {
        k: metadata[k]
        for k in (
            "feature_order",
            "teacher_kept_indices",
            "joint_names",
            "action_order",
            "sensor_scope",
        )
        if k in metadata
    }
    meta.update(
        training_stage="observable_leg_sac_head_pilot_v1",
        initial_student=cfg["initial_student"],
        vector_steps=steps,
        transitions=steps * env.num_envs,
        frozen_feature_layers=True,
        smoke_only=smoke,
    )
    save_student(staging / "model.pt", agent.models["policy"].net, meta)
    shutil.copyfile(
        Path(cfg["initial_student"]).parent / "preprocessing.json", staging / "preprocessing.json"
    )
    data = json.loads((staging / "checkpoint.json").read_text())
    data.update(
        sensor_rng_saved=True,
        deployment_model="model.pt",
        physics_resume="new episodes; algorithm/replay/global and sensor RNG states retained",
    )
    write_json(staging / "checkpoint.json", data)
    staging.rename(path)


def provenance(output, env, cfg):
    hashes = snapshot_sources(output, Path(cfg["upper_checkpoint"]), env.env, __file__)
    files = [
        Path(cfg["initial_student"]),
        Path(cfg["observer"]),
        ROOT / "src/bicycle_sim/rl/observable_pedaling.py",
        ROOT / "src/bicycle_sim/rl/sensor_robustness.py",
        ROOT / "src/bicycle_sim/rl/upper_imu_filter.py",
        ROOT / "src/bicycle_sim/rl/training_checkpoint.py",
    ]
    for p in files:
        hashes[str(p.resolve())] = hashlib.sha256(p.read_bytes()).hexdigest()
        if p.suffix in (".py", ".json"):
            shutil.copyfile(p, output / "sources" / p.name)
    return hashes


def train(args, cfg):
    output = args.output
    env = ObservableLegEnv(cfg)
    hashes = provenance(output, env, cfg)
    mujoco.mj_saveLastXML(str(output / "model.xml"), env.model)
    agent = make_student_agent(env, cfg, output, smoke=args.smoke)
    count = math.ceil(args.transitions / env.num_envs)
    previous = 0
    agent.init(trainer_cfg={"timesteps": count})
    original, metadata = load_student(Path(cfg["initial_student"]), env.device)
    probe = env.observe()
    with torch.no_grad():
        initial_error = float(
            (agent.models["policy"].net.actions(probe) - original.actions(probe)).abs().max()
        )
    assert initial_error == 0
    loaded = None
    if args.resume:
        loaded = load_training_checkpoint(args.resume, agent, restore_replay=True, restore_rng=True)
        env.stream.rng.set_state(
            torch.load(args.resume / "environment_rng.pt", weights_only=True)["sensor_rng"]
        )
        replay = torch.load(args.resume / "replay.pt", map_location="cpu", weights_only=True)
        assert all(
            torch.equal(agent.memory.tensors[k][: len(v)], v.to(env.device))
            for k, v in replay["tensors"].items()
        )
        env.reset(torch.arange(env.num_envs, device=env.device))
        previous = loaded["vector_steps"]
    initial = {k: v.detach().clone() for k, v in agent.models["policy"].net.state_dict().items()}
    write_json(
        output / "run.json",
        {
            "command": sys.argv,
            "task": cfg,
            "smoke_only": args.smoke,
            "source_sha256": hashes,
            "initial_mean_action_error": initial_error,
            "source_resume": str(args.resume) if args.resume else None,
            "restored_transitions": loaded["transitions"] if loaded else 0,
            "actor_scope": "last output layer and Gaussian log std; first two layers and normalizer frozen",
            "observation_contract": "190 sensor/internal features; contact truth used only in reward/evaluation",
            "load_protocol": "half slots: dissipative crank torque at 5-7s; half: zero external forces; never lateral support or crank motor",
            "random_uniform_warmup": False,
            "timeout_bootstrap": "physical failures are terminal; arbitrary horizon truncations bootstrap next-state value",
        },
    )
    agent.set_running_mode("train")
    obs = env.observe()
    episodes = []
    failure = None
    completed = previous
    start = time.monotonic()
    final = previous + count
    try:
        with (output / "training.jsonl").open("w") as log:
            for step in range(previous, final):
                agent.pre_interaction(timestep=step, timesteps=final)
                with torch.no_grad():
                    actions = agent.act(obs, timestep=step, timesteps=final)[0]
                    next_obs, reward, terminated, truncated, info = env.step(actions)
                    agent.record_transition(
                        states=obs,
                        actions=actions,
                        rewards=reward,
                        next_states=next_obs,
                        terminated=terminated,
                        truncated=torch.zeros_like(truncated),
                        infos={},
                        timestep=step,
                        timesteps=final,
                    )
                agent.post_interaction(timestep=step, timesteps=final)
                completed = step + 1
                done = (terminated | truncated).flatten().nonzero().flatten()
                for i in done.tolist():
                    seconds = float(env.steps[i] * env.dt)
                    episodes.append(
                        {
                            "world": i,
                            "seconds": seconds,
                            "return": float(env.returns[i]),
                            "loaded": bool(env.load_mask[i]),
                            "terminated": bool(terminated[i]),
                            "foot_work_J": float(info["foot_net_work_J"][i]),
                            "rear_work_J": float(info["rear_drive_work_J"][i]),
                            "load_work_J": float(env.load_work[i]),
                            "load_positive_work_J": float(env.load_positive_work[i]),
                            "speed_mps": float(info["forward_speed"][i]),
                        }
                    )
                obs = env.reset(done) if len(done) else next_obs
                if completed % 100 == 0 or completed == final:
                    row = {
                        "vector_steps": completed,
                        "transitions": completed * env.num_envs,
                        "elapsed_seconds": time.monotonic() - start,
                        "episodes": len(episodes),
                        "recent_mean_reward": float(reward.mean()),
                        "entropy_coefficient": float(agent.log_entropy_coefficient.exp().detach()),
                        "mean_log_std": float(agent.models["policy"].log_std.mean().detach()),
                    }
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    write_json(output / "progress.json", row)
                    print(json.dumps(row), flush=True)
                if completed % 1024 == 0 and completed < final:
                    save_full(
                        output / f"checkpoint_{completed}",
                        env,
                        agent,
                        cfg,
                        completed,
                        metadata,
                        args.smoke,
                    )
    except (RiderPhysicsError, RuntimeError, ValueError, AssertionError, KeyboardInterrupt) as exc:
        failure = {"type": type(exc).__name__, "reason": str(exc), "vector_steps": completed}
        write_json(output / "interruption.json", failure)
        if isinstance(exc, RiderPhysicsError):
            torch.save(exc.states, output / "physics_failure.pt")
    save_full(output / "final", env, agent, cfg, completed, metadata, args.smoke)
    after = agent.models["policy"].net.state_dict()
    differences = {k: float((v - initial[k]).abs().max()) for k, v in after.items()}
    head = [k for k in differences if k.startswith("net.4.")]
    assert head
    assert all(v == 0 for k, v in differences.items() if k not in head)
    write_json(output / "episodes.json", episodes)
    write_json(
        output / "results.json",
        {
            "completed": failure is None,
            "smoke_only": args.smoke,
            "initial_mean_action_error": initial_error,
            "vector_steps": completed,
            "new_transitions": (completed - previous) * env.num_envs,
            "head_max_parameter_change": max(differences[k] for k in head),
            "frozen_hidden_layers_and_normalizer_unchanged": True,
            "completed_training_episodes": len(episodes),
            "elapsed_seconds": time.monotonic() - start,
            "source_files_unchanged": all(
                hashlib.sha256(Path(p).read_bytes()).hexdigest() == s for p, s in hashes.items()
            ),
            "candidate": "final/model.pt",
            "resume_checkpoint": "final",
            "source_replay_restored": bool(args.resume),
        },
    )
    print(
        json.dumps({"finished": failure is None, "candidate": str(output / "final/model.pt")}),
        flush=True,
    )
    if failure:
        raise SystemExit(2)


def evaluate(args, cfg):
    pairs = args.pairs
    cfg.update(num_envs=4 * pairs, episode_seconds=args.seconds)
    load_mask = [False] * (2 * pairs) + [True] * (2 * pairs)
    env = ObservableLegEnv(cfg, load_mask=load_mask)
    idx = torch.arange(env.num_envs, device=env.device) % pairs
    for value in (env.inner.q, env.inner.v, env.inner.sim.data.ctrl[:]):
        value.copy_(value[idx].clone())
    env.inner.sim.data.qacc_warmstart[:].zero_()
    env.inner.sim.forward()
    env.inner.update_finger_contacts()
    env.leg.initial_position.copy_(env.inner.q[:, :3])
    env.leg.initial_crank.copy_(env.inner.q[:, env.inner.crank_q])
    env.leg.initial_forward.copy_(
        env.inner.sim.data.xmat[:, env.inner.frame].reshape(-1, 3, 3)[:, :, 0]
    )
    env.stream = SensorStream(
        ["noise_ema20"] * 4, pairs, seed=cfg["noise_seed"], device=env.device, shared_noise=True
    )
    env.control.stream = env.stream
    env.control.advance_sensors()
    env.imu_filter = UpperImuFilter(["noise_ema20"] * 4, pairs, device=env.device)
    initial, saved = load_student(Path(cfg["initial_student"]), env.device)
    candidate, other = load_student(args.model, env.device)
    assert (
        saved["feature_order"] == other["feature_order"]
        and saved["joint_names"] == other["joint_names"]
    )
    hashes = provenance(args.output, env, cfg)
    hashes[str(args.model)] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    write_json(
        args.output / "run.json",
        {
            "command": sys.argv,
            "task": cfg,
            "pairs": pairs,
            "candidate": str(args.model),
            "initial": cfg["initial_student"],
            "source_sha256": hashes,
            "groups": ["initial_normal", "sac_normal", "initial_load", "sac_load"],
            "conditions": "same initial states and shared noise; 1Nm dissipative pulse only in load groups",
            "robot_q0": env.inner.q0[env.inner.maps["robot_q"]].cpu().tolist(),
            "origin_crank": float(env.leg.origin_crank),
            "leg_limits_rad": env.inner.leg_limits.cpu().tolist(),
            "residual_scale_rad": env.leg.cfg["residual_scale_rad"],
            "upper_actuator_ids": env.upper_ids,
        },
    )
    np.savez_compressed(
        args.output / "initial_states.npz",
        qpos=env.inner.q.cpu().numpy(),
        qvel=env.inner.v.cpu().numpy(),
        ctrl=env.inner.sim.data.ctrl[:].cpu().numpy(),
    )
    mujoco.mj_saveLastXML(str(args.output / "model.xml"), env.model)
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    frames = []
    endings = {}
    with torch.no_grad():
        for step in range(round(args.seconds / env.dt)):
            obs = env.observe()
            actions = torch.cat(
                (
                    initial.actions(obs[:pairs]),
                    candidate.actions(obs[pairs : 2 * pairs]),
                    initial.actions(obs[2 * pairs : 3 * pairs]),
                    candidate.actions(obs[3 * pairs :]),
                )
            )
            alive = active.clone()
            env.monitor.active.copy_(alive)
            raw = env.stream.packet_for("leg").cpu().numpy().copy()
            _next_obs, _reward, terminated, _truncated, info = env.step(actions)
            frames.append(
                {
                    "time_s": (step + 1) * env.dt,
                    "active": alive.cpu().numpy().copy(),
                    "observation": obs.cpu().numpy().copy(),
                    "sensor_packet": raw,
                    "action": actions.cpu().numpy().copy(),
                    "qpos": env.inner.q.cpu().numpy().copy(),
                    "qvel": env.inner.v.cpu().numpy().copy(),
                    "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    "base_targets": env.leg.last_nominal.cpu().numpy().copy(),
                    "leg_targets": env.leg.last_target.cpu().numpy().copy(),
                    "upper_input": env.last_upper_input.cpu().numpy().copy(),
                    "upper_action": env.last_upper_action.cpu().numpy().copy(),
                    "roll_rad": torch.atan2(
                        env.inner.state()[0][:, 2, 1], env.inner.state()[0][:, 2, 2]
                    )
                    .cpu()
                    .numpy()
                    .copy(),
                    "speed_mps": info["forward_speed"].cpu().numpy().copy(),
                    "crank_turns": info["crank_net_turns"].cpu().numpy().copy(),
                    "foot_work_J": info["foot_net_work_J"].cpu().numpy().copy(),
                    "rear_work_J": info["rear_drive_work_J"].cpu().numpy().copy(),
                    "foot_contact_fraction": info["foot_contact_fraction"].cpu().numpy().copy(),
                    "both_hands": info["both_hands_contact"].cpu().numpy().copy(),
                    "actuator_work": env.monitor.work.cpu().numpy().copy(),
                    "actuator_positive_work": env.monitor.positive.cpu().numpy().copy(),
                    "load_work_J": env.load_work.cpu().numpy().copy(),
                    "load_positive_work_J": env.load_positive_work.cpu().numpy().copy(),
                }
            )
            done = terminated.flatten()
            for i in (active & done).nonzero().flatten().tolist():
                endings[str(i)] = {
                    "time_s": (step + 1) * env.dt,
                    **{
                        k: bool(info[k][i])
                        for k in (
                            "tilt_failure",
                            "ground_failure",
                            "rider_failure",
                            "penetration_failure",
                        )
                    },
                }
            active &= ~done
            if (step + 1) % 250 == 0:
                print(
                    f"evaluation t={(step + 1) * env.dt:.2f}s active={int(active.sum())}/{env.num_envs}",
                    flush=True,
                )
    arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    np.savez_compressed(args.output / "states.npz", **arrays)
    rows = []
    for i in range(env.num_envs):
        last = int(np.flatnonzero(arrays["active"][:, i])[-1])
        duration = (last + 1) * env.dt
        foot = float(arrays["foot_work_J"][last, i] / duration)
        rear = float(arrays["rear_work_J"][last, i] / duration)
        speed = arrays["speed_mps"][: last + 1, i]
        roll = float(abs(arrays["roll_rad"][: last + 1, i]).max())
        r = {
            "world": i,
            "sample": i % pairs,
            "group": ["initial_normal", "sac_normal", "initial_load", "sac_load"][i // pairs],
            "completed": str(i) not in endings,
            "seconds": duration,
            "ending": endings.get(str(i)),
            "foot_power_W": foot,
            "rear_power_W": rear,
            "end_speed_mps": float(speed[-1]),
            "max_roll_deg": float(np.degrees(roll)),
            "upper_positive_power_W": float(
                arrays["actuator_positive_work"][last, i, env.upper_ids].sum() / duration
            ),
            "upper_net_power_W": float(
                arrays["actuator_work"][last, i, env.upper_ids].sum() / duration
            ),
            "foot_contact_fraction": arrays["foot_contact_fraction"][last, i].tolist(),
            "load_work_J": float(arrays["load_work_J"][last, i]),
            "load_positive_work_J": float(arrays["load_positive_work_J"][last, i]),
        }
        r["drive_gate"] = bool(
            r["completed"]
            and min(foot, rear) >= 2
            and roll <= 0.15
            and ((speed >= 1.5) & (speed <= 2.5)).mean() >= 0.9
            and arrays["both_hands"][: last + 1, i].mean() >= 0.8
        )
        r["strict_contact"] = bool(r["completed"] and min(r["foot_contact_fraction"]) >= 0.8)
        turns = arrays["crank_turns"][: last + 1, i]
        r["stall_detected"] = (
            bool(np.any(turns[100:] - turns[:-100] < 0.1)) if last >= 100 else False
        )
        release = cfg["load_start_s"] + cfg["load_seconds"]
        streak = 0
        recover = None
        for j in range(50, last + 1):
            ok = (j + 1) * env.dt >= release and turns[j] - turns[j - 50] >= 0.3
            streak = streak + 1 if ok else 0
            if streak >= 100:
                recover = (j + 1) * env.dt - release
                break
        r["post_load_sustained_rotation_s"] = recover if i >= 2 * pairs else None
        rows.append(r)
    summary = []
    for group in ["initial_normal", "sac_normal", "initial_load", "sac_load"]:
        rs = [r for r in rows if r["group"] == group]
        summary.append(
            {
                "group": group,
                "episodes": len(rs),
                **{
                    k: sum(r[k] for r in rs)
                    for k in ["completed", "drive_gate", "strict_contact", "stall_detected"]
                },
                **{
                    "mean_" + k: float(np.mean([r[k] for r in rs]))
                    for k in [
                        "seconds",
                        "foot_power_W",
                        "rear_power_W",
                        "upper_positive_power_W",
                        "end_speed_mps",
                        "load_work_J",
                    ]
                },
                "post_load_sustained_rotation": sum(
                    r["post_load_sustained_rotation_s"] is not None for r in rs
                )
                if "load" in group
                else None,
            }
        )
    write_json(
        args.output / "evaluation.json",
        {
            "groups": summary,
            "episodes": rows,
            "scope": "paired deterministic own-state evaluation; stress groups have only dissipative crank load",
        },
    )
    write_json(
        args.output / "validation.json",
        {
            "data_checks_passed": all(np.isfinite(x).all() for x in arrays.values()),
            "source_weights_unchanged": all(
                hashlib.sha256(Path(p).read_bytes()).hexdigest() == s for p, s in hashes.items()
            ),
            "delivered_joint_force_max_error": float(env.monitor.delivered_force_max_error),
            "max_positive_load_work_J": max(r["load_positive_work_J"] for r in rows),
            "zero_support_and_crank_motor": True,
            "training_performed_in_evaluation": False,
        },
    )
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "evaluate"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--initial-student", type=Path, default=ROOT / "tmp/leg_student_bc/model.pt")
    p.add_argument(
        "--observer",
        type=Path,
        default=ROOT / "tmp/imu_filter_review_20261124/observer_candidate.json",
    )
    p.add_argument("--transitions", type=int, default=32768)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=22042)
    p.add_argument("--noise-seed", type=int, default=23042)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--seconds", type=float, default=30)
    args = p.parse_args()
    for key in ["output", "initial_student", "observer", "resume", "model"]:
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    if args.output.exists() or args.transitions <= 0 or not torch.cuda.is_available():
        p.error("New output and visible CUDA required")
    if args.mode == "evaluate" and args.model is None:
        p.error("Evaluation requires --model")
    observer = json.loads(args.observer.read_text())
    assert (
        observer["status"] == "validated_simulation_candidate"
        and observer["filter"]["time_constant_s"] == 0.02
    )
    cfg = dict(
        DEFAULTS,
        num_envs=4 if args.smoke else args.num_envs,
        seed=args.seed,
        noise_seed=args.noise_seed,
        initial_student=str(args.initial_student),
        observer=str(args.observer),
        upper_checkpoint=observer["upper_checkpoint"],
    )
    if args.resume:
        meta = json.loads((args.resume / "checkpoint.json").read_text())
        cfg = meta["task"]
        args.smoke = meta["smoke_only"]
    elif args.smoke:
        cfg.update(episode_seconds=3.0, load_start_s=0.4, load_seconds=0.4)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    args.output.mkdir(parents=True)
    with shared_cuda_stream("cuda:0"):
        if args.mode == "train":
            train(args, cfg)
        else:
            evaluate(args, cfg)


if __name__ == "__main__":
    main()
