"""Paired first-episode comparisons: hold, analytic teacher, cloned NN, SAC NN."""

import gc
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.physics_diagnostics import RiderPhysicsError
from bicycle_sim.rl.skrl_agents import deterministic_actions
from bicycle_sim.rl.steering_env import SteeringGpuEnv
from bicycle_sim.rl.steering_policy import balance_teacher


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def evaluate_steering(
    cfg,
    policy,
    output,
    *,
    seconds=30.0,
    pairs=16,
    seed=10042,
    controls=("hold", "teacher_pd", "bc_nn", "sac_nn"),
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    task = dict(cfg, num_envs=len(controls) * pairs, episode_seconds=max(5.0, seconds + 0.04))
    env = SteeringGpuEnv(task)
    torch.manual_seed(seed)
    env.reset(torch.arange(env.num_envs, device=env.device))
    source = torch.arange(env.num_envs, device=env.device) % pairs
    for value in (env.inner.q, env.inner.v, env.inner.sim.data.ctrl[:]):
        value.copy_(value[source].clone())
    env.inner.sim.data.qacc_warmstart[:].zero_()
    env.inner.sim.forward()
    env.inner.update_finger_contacts()
    env.upper.leg_env.initial_position.copy_(env.inner.q[:, :3])
    env.upper.leg_env.initial_crank.copy_(env.inner.q[:, env.inner.crank_q])
    env.upper.leg_env.initial_forward.copy_(
        env.inner.sim.data.xmat[:, env.inner.frame].reshape(-1, 3, 3)[:, :, 0]
    )
    initial = {
        "qpos": env.inner.q.cpu().numpy().copy(),
        "qvel": env.inner.v.cpu().numpy().copy(),
        "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
    }
    for value in initial.values():
        shaped = value.reshape(len(controls), pairs, -1)
        np.testing.assert_array_equal(shaped, np.broadcast_to(shaped[0], shaped.shape))
    np.savez_compressed(output / "initial_states.npz", **initial)
    mujoco.mj_saveLastXML(str(output / "model.xml"), env.model)
    write_json(
        output / "run.json",
        {
            "task": task,
            "pairs": pairs,
            "seed": seed,
            "seconds": seconds,
            "controls": list(controls),
            "dt": env.dt,
            "joint_names": env.upper.joint_names,
            "steering_vector_normalized": env.vector.cpu().tolist(),
        },
    )
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    frames, endings = [], {}
    failure = None
    try:
        with torch.no_grad():
            for step in range(round(seconds / env.dt)):
                obs = env.observe()
                before = obs.cpu().numpy().copy()
                learned = deterministic_actions(policy, obs, "sac")
                cloned = torch.tanh(policy.net.base(obs[:, :2]))
                action = torch.zeros_like(learned)
                for j, control in enumerate(controls):
                    ids = slice(j * pairs, (j + 1) * pairs)
                    if control == "teacher_pd":
                        action[ids, 0] = balance_teacher(obs[ids, 0] * 0.1, obs[ids, 1])
                    elif control == "bc_nn":
                        action[ids] = cloned[ids]
                    elif control == "sac_nn":
                        action[ids] = learned[ids]
                    elif control != "hold":
                        raise ValueError(control)
                alive = active.clone()
                _, reward, terminated, truncated, info = env.step(action)
                frame = {
                    "observation": before,
                    "action": action.cpu().numpy().copy(),
                    "base_action": cloned.cpu().numpy().copy(),
                    "qpos": env.inner.q.cpu().numpy().copy(),
                    "qvel": env.inner.v.cpu().numpy().copy(),
                    "ctrl": env.inner.sim.data.ctrl[:].cpu().numpy().copy(),
                    "upper_action": env.upper.requested_upper.cpu().numpy().copy(),
                    "leg_action": env.upper.last_leg_actions.cpu().numpy().copy(),
                    "full_action": env.upper.last_full_actions.cpu().numpy().copy(),
                    "active": alive.cpu().numpy().copy(),
                    "reward": reward[:, 0].cpu().numpy().copy(),
                }
                for key, source_key in {
                    "roll_rad": "roll_rad",
                    "roll_rate": "roll_rate",
                    "steer_rad": "steer_angle",
                    "heading_error_rad": "heading_error_rad",
                    "lateral_m": "lateral_m",
                    "speed_mps": "forward_speed",
                    "foot_work_J": "foot_net_work_J",
                    "rear_work_J": "rear_drive_work_J",
                    "both_hands": "both_hands_contact",
                    "foot_force_N": "foot_normal_force_N",
                    "foot_contact_fraction": "foot_contact_fraction",
                    "support_torque_Nm": "support_torque_Nm",
                    "crank_turns": "crank_net_turns",
                }.items():
                    frame[key] = info[source_key].cpu().numpy().copy()
                frames.append(frame)
                done = (terminated | truncated).flatten()
                for i in (done & active).nonzero().flatten().tolist():
                    endings[i] = {
                        k: bool(info[k][i])
                        for k in (
                            "tilt_failure",
                            "ground_failure",
                            "rider_failure",
                            "penetration_failure",
                        )
                    }
                active &= ~done
                if not active.any():
                    break
                if done.any():
                    env.reset(done.nonzero().flatten())
                if (step + 1) % 250 == 0:
                    print(
                        f"eval {output.name}: {env.dt * (step + 1):.1f}s active={int(active.sum())}/{env.num_envs}",
                        flush=True,
                    )
    except (RuntimeError, ValueError, AssertionError, FloatingPointError) as exc:
        failure = {
            "type": type(exc).__name__,
            "message": str(exc),
            "last_valid_time_s": len(frames) * env.dt,
        }
        if isinstance(exc, RiderPhysicsError):
            failure["physics_report"] = exc.report
            torch.save(exc.states, output / "physics_failure.pt")
        write_json(output / "interruption.json", failure)
    arrays = {k: np.stack([f[k] for f in frames]) for k in frames[0]} if frames else {}
    np.savez_compressed(
        output / "states.npz", **arrays, time_s=np.arange(1, len(frames) + 1) * env.dt
    )
    groups = []
    if arrays:
        for j, control in enumerate(controls):
            rows = []
            for i in range(j * pairs, (j + 1) * pairs):
                live = np.flatnonzero(arrays["active"][:, i])
                last = live[-1]
                duration = len(live) * env.dt
                xyz = np.vstack([initial["qpos"][i, :2], arrays["qpos"][live, i, :2]])
                foot = arrays["foot_contact_fraction"][last, i]
                row = {
                    "world": i,
                    "sample": i % pairs,
                    "seconds": duration,
                    "completed": bool(active[i] and failure is None),
                    "failures": endings.get(i, {}),
                    "max_abs_roll_rad": float(np.abs(arrays["roll_rad"][live, i]).max()),
                    "mean_abs_heading_error_rad": float(
                        np.abs(arrays["heading_error_rad"][live, i]).mean()
                    ),
                    "end_abs_heading_error_rad": float(abs(arrays["heading_error_rad"][last, i])),
                    "mean_abs_lateral_m": float(np.abs(arrays["lateral_m"][live, i]).mean()),
                    "max_abs_lateral_m": float(np.abs(arrays["lateral_m"][live, i]).max()),
                    "end_abs_lateral_m": float(abs(arrays["lateral_m"][last, i])),
                    "horizontal_path_m": float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()),
                    "both_hands_fraction": float(arrays["both_hands"][live, i].mean()),
                    "speed_in_band_fraction": float(
                        (
                            (arrays["speed_mps"][live, i] >= 1.5)
                            & (arrays["speed_mps"][live, i] <= 2.5)
                        ).mean()
                    ),
                    "foot_contact_fraction": foot.tolist(),
                    "analytic_feedback_used": control == "teacher_pd",
                }
                for key in ("foot_work_J", "rear_work_J", "speed_mps", "crank_turns"):
                    row[key] = float(arrays[key][last, i])
                tail = min(10.0, duration)
                first = round((duration - tail) / env.dt) - 1
                for key, label in (
                    ("foot_work_J", "tail_foot_power_W"),
                    ("rear_work_J", "tail_rear_power_W"),
                ):
                    base = 0 if first < 0 else arrays[key][first, i]
                    row[label] = float((row[key] - base) / tail)
                row["balance_power_passed"] = bool(
                    row["completed"]
                    and row["max_abs_roll_rad"] <= 0.15
                    and row["both_hands_fraction"] >= 0.8
                    and row["speed_in_band_fraction"] >= 0.9
                    and min(row["foot_work_J"], row["rear_work_J"]) >= 2 * duration
                )
                row["strict_foot_contact_passed"] = bool(row["completed"] and np.min(foot) >= 0.8)
                rows.append(row)
            numeric = (
                "seconds",
                "max_abs_roll_rad",
                "mean_abs_heading_error_rad",
                "end_abs_heading_error_rad",
                "mean_abs_lateral_m",
                "max_abs_lateral_m",
                "end_abs_lateral_m",
                "horizontal_path_m",
                "both_hands_fraction",
                "foot_work_J",
                "rear_work_J",
                "speed_mps",
                "crank_turns",
                "tail_foot_power_W",
                "tail_rear_power_W",
            )
            groups.append(
                {
                    "control": control,
                    "episodes": pairs,
                    "completed": sum(r["completed"] for r in rows),
                    "balance_power_passed": sum(r["balance_power_passed"] for r in rows),
                    "strict_foot_contact_passed": sum(
                        r["strict_foot_contact_passed"] for r in rows
                    ),
                    **{"mean_" + k: float(np.mean([r[k] for r in rows])) for k in numeric},
                    "episodes_detail": rows,
                }
            )
    report = {
        "completed": failure is None,
        "expected_steps": round(seconds / env.dt),
        "steps": len(frames),
        "seed": seed,
        "zero_support": True,
        "groups": groups,
    }
    write_json(output / "evaluation.json", report)
    for g in groups:
        print(json.dumps({k: v for k, v in g.items() if k != "episodes_detail"}), flush=True)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state_all(cuda_rng)
    del env
    gc.collect()
    if failure:
        raise RuntimeError(failure)
    return report
