"""Fresh SAC in two synergy and ten residual coordinates over a frozen road BC."""

import argparse
import contextlib
import copy
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_observation_bc import pedal_features
from train_road_phase_bc import PhaseActor, actor_input, sha, write
from train_road_residual_sac import ActorPrefix, checkpoint_tools, motion_reward, short_time_limit
from train_road_synergy_bc import bounded_orthogonal_residual, load_synergy

FORMAT = "road_synergy_coordinate_sac_v1"


def residual_basis(basis):
    q, _ = torch.linalg.qr(torch.as_tensor(basis).detach().cpu().double(), mode="complete")
    residual = q[:, 2:].clone()
    for i in range(10):
        if residual[residual[:, i].abs().argmax(), i] < 0:
            residual[:, i] *= -1
    return residual.float()


def sensor_extras(rotation, omega, steer, steer_velocity, wheel_velocity):
    """Gravity direction, gyro, steering encoder and two wheel encoders: ten values."""
    return torch.cat(
        (
            -rotation[:, 2, :],
            omega / 10,
            steer[:, None],
            steer_velocity[:, None] / 10,
            wheel_velocity / 15,
        ),
        -1,
    )


class SynergyAdjustment(nn.Module):
    def __init__(self, base, scale=0.2):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.scale = scale
        self.register_buffer("residual_basis", residual_basis(base.basis).to(base.basis.device))

    def components(self, raw, action):
        if action.shape[-1] != 12 or not torch.isfinite(action).all():
            raise ValueError("Twelve finite synergy/residual adjustment coordinates required")
        action = action.clamp(-1, 1)
        head = self.base.net((raw - self.base.input_mean) / self.base.input_scale)
        adjustment = self.scale * torch.cat(
            (action[..., :2], action[..., 2:] @ self.residual_basis.T), -1
        )
        corrected = head + adjustment
        coordination = corrected[..., :2].tanh() * self.base.synergy_correction_cap_rad
        residual = bounded_orthogonal_residual(
            corrected[..., 2:], self.base.basis, self.base.residual_step_cap_rad
        )
        return self.base.decode(raw, coordination, residual) | {"logit_adjustment": adjustment}


def raw_features(env, phase):
    pq = [int(env.m.joint(side + "_pedal_spin").qposadr[0]) for side in ("left", "right")]
    pv = [int(env.m.joint(side + "_pedal_spin").dofadr[0]) for side in ("left", "right")]
    return torch.cat((actor_input(env, phase.metadata), pedal_features(env.q, env.v, pq, pv)), -1)


def observations(env, phase, decoder):
    raw = raw_features(env, phase)
    rotation, _, omega = env.state()
    extras = sensor_extras(
        rotation, omega, env.q[:, env.steer_q], env.v[:, env.steer_v], env.v[:, env.wheel_v]
    )
    actor = torch.cat(
        ((raw - decoder.base.input_mean) / decoder.base.input_scale, extras), -1
    ).clamp(-10, 10)
    return torch.cat((actor, env.observe().clamp(-20, 20)), -1), raw


def make_agent(env, task, output):
    from gymnasium.spaces import Box
    from skrl.agents.torch.sac import SAC, SAC_DEFAULT_CONFIG
    from skrl.memories.torch import RandomMemory

    from bicycle_sim.rl.skrl_agents import Critic, SquashedPolicy

    obs = Box(-np.inf, np.inf, shape=(env.num_observations,), dtype=np.float32)
    act = Box(-1, 1, shape=(12,), dtype=np.float32)
    policy = SquashedPolicy(obs, act, env.device, [128, 128])
    policy.net = ActorPrefix(inputs=55, outputs=12)
    policy.log_std.data.fill_(-3)
    models = {"policy": policy}
    for name in ("critic_1", "critic_2", "target_critic_1", "target_critic_2"):
        models[name] = Critic(obs, act, env.device, [128, 128], q_value=True)
    for model in models.values():
        model.to(env.device)
    settings = copy.deepcopy(SAC_DEFAULT_CONFIG)
    settings.update(
        batch_size=256,
        actor_learning_rate=1e-5,
        critic_learning_rate=1e-4,
        entropy_learning_rate=1e-5,
        gradient_steps=1,
        random_timesteps=0,
        learning_starts=max(1, task["warmup_transitions"] // env.num_envs),
        initial_entropy_value=1e-4,
        discount_factor=0.995,
        grad_norm_clip=1,
        experiment={
            "directory": str(output),
            "experiment_name": "logs",
            "write_interval": 0,
            "checkpoint_interval": 0,
            "wandb": False,
        },
    )
    memory = RandomMemory(
        memory_size=task["replay_transitions"] // env.num_envs,
        num_envs=env.num_envs,
        device=env.device,
    )
    agent = SAC(
        models=models,
        memory=memory,
        cfg=settings,
        observation_space=obs,
        action_space=act,
        device=env.device,
    )
    agent.init(trainer_cfg={"timesteps": task["transitions"] // env.num_envs})
    return agent


class SynergyRoad:
    def __init__(self, cfg, task, device):
        from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
        from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
        from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand

        from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
        from bicycle_sim.rl.rider_model import model_fingerprint

        self.inner = RiderGpuEnv(cfg, device=device)
        self.stand = PedalingDppoStand(self.inner, seed=task["seed"])
        settings = PedalingMpcSettings(**task["contact_settings"])
        self.stand.monitor = PedalingContactMonitor(self.inner.num_envs, device, settings)
        base, meta = load_synergy(Path(task["base_dir"]), device)
        if model_fingerprint(self.inner.m) != meta["physics_fingerprint"]:
            raise ValueError("SAC and BC physical models differ")
        self.decoder = SynergyAdjustment(base, task["logit_adjustment_scale"])
        self.phase = PhaseActor(Path(task["phase_dir"]), device)
        if (
            meta["feature_order"][:39] != self.phase.metadata["feature_order"]
            or meta["joint_names"] != self.phase.metadata["joint_names"]
        ):
            raise ValueError("SAC and BC feature/joint order differ")
        self.num_envs, self.device, self.dt = self.inner.num_envs, device, self.inner.dt
        self.num_observations = 55 + self.inner.num_observations
        if self.num_observations != 262:
            raise ValueError("Expected 55 actor + 207 privileged critic observation contract")
        self.task = task
        self.returns = torch.zeros(self.num_envs, device=device)

    def observe(self):
        return observations(self.inner, self.phase, self.decoder)[0]

    def reset(self, ids):
        self.stand.reset(ids)
        self.returns[ids] = 0
        return self.observe()

    def step(self, action):
        from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

        env = self.inner
        before = env.q[:, env.crank_q].clone()
        raw = raw_features(env, self.phase)
        target = self.decoder.components(raw, action)["desired"]
        command = torch.zeros((self.num_envs, 35), device=self.device)
        command[:, LEG] = normalized_joint_targets(target, env.leg_limits)
        _, _, terminated, truncated, info = self.stand.step(command)
        truncated = short_time_limit(terminated, truncated, env.length, 300)
        contacts = self.stand.contact_metrics()
        reward = motion_reward(
            env.q[:, env.crank_q] - before,
            contacts["correct_foot_loaded_fraction"],
            contacts["hand_opposed_substep_fraction"],
            contacts["max_foot_position_error_m"],
            action,
            terminated,
            self.dt,
            self.task["failure_penalty"],
        )
        reward += self.dt * info["forward_speed_mps"]
        self.returns += reward
        info["pilot_return"] = self.returns.clone()
        if not torch.isfinite(reward).all():
            raise FloatingPointError("Nonfinite synergy SAC reward")
        return self.observe(), reward[:, None], terminated[:, None], truncated[:, None], info


def train(args):
    from bicycle_sim.rl.cuda_context import shared_cuda_stream

    _base, meta = load_synergy(args.base_dir, "cpu")
    basis = json.loads((args.base_dir.parent.parent / "synergy.json").read_text())
    cfg = basis["environment"] | {"num_envs": args.num_envs, "d_start_phases_deg": [0.0]}
    task = {
        "format": FORMAT,
        "base_dir": str(args.base_dir),
        "phase_dir": str(ROOT / "tmp/new_model/new_model_phase_bc_20261202/no_phase_h1"),
        "base_model_sha256": sha(args.base_dir / "last_model.pt"),
        "base_preprocessing_sha256": sha(args.base_dir / "preprocessing.json"),
        "num_envs": args.num_envs,
        "seed": args.seed,
        "transitions": args.transitions,
        "warmup_transitions": 128 if args.smoke else 2048,
        "replay_transitions": 32768,
        "logit_adjustment_scale": 0.2,
        "failure_penalty": 12,
        "actor_dim": 55,
        "critic_dim": 262,
        "action_dim": 12,
        "contact_settings": json.loads(
            (DEFAULT_OUTPUT / "planner_h32_e12_legs_only.json").read_text()
        ),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "run.json",
        {
            "task": task,
            "environment": cfg,
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
            "training_horizon_s": 6,
            "evaluation_horizon_s": 20,
            "reward": "8*net_turns - 8*reverse_turns + forward_distance - dt*contact_pose_action_cost - 12*failure",
            "old_replay_or_critics_loaded": False
            if not args.resume
            else "same new-format SAC continuation only",
            "scope": "55D sensor-proxy actor, privileged critic, new 2+10 action coordinates; temporary roll support",
        },
    )
    save = checkpoint_tools()
    completed, failure, rows = 0, None, []
    start = time.monotonic()
    with (
        shared_cuda_stream(args.device),
        (args.output / "console.log").open("x") as log,
        contextlib.redirect_stdout(log),
    ):
        env = SynergyRoad(cfg, task, args.device)
        agent = make_agent(env, task, args.output)
        if args.resume:
            previous = json.loads((args.resume / "checkpoint.json").read_text())
            for key in (
                "format",
                "base_model_sha256",
                "base_preprocessing_sha256",
                "num_envs",
                "replay_transitions",
                "logit_adjustment_scale",
            ):
                if previous["task"][key] != task[key]:
                    raise ValueError("Continuation action/base/replay contract differs")
            completed = save.load_training_checkpoint(args.resume, agent)["vector_steps"]
        initial = {
            key: value.detach().cpu().clone() for key, value in agent.policy.state_dict().items()
        }
        torch.save(initial, args.output / "initial_policy.pt")
        critic_start = {
            key: value.detach().cpu().clone() for key, value in agent.critic_1.state_dict().items()
        }
        first, end = completed, completed + args.transitions // env.num_envs
        agent.set_running_mode("train")
        obs = env.reset(torch.arange(env.num_envs, device=args.device))
        raw = raw_features(env.inner, env.phase)
        with torch.no_grad():
            zero_error = float(
                (
                    env.decoder.components(
                        raw, torch.zeros((env.num_envs, 12), device=args.device)
                    )["desired"]
                    - env.decoder.base(raw)
                )
                .abs()
                .max()
            )
        if zero_error != 0:
            raise ValueError("Zero SAC correction changed the frozen BC")
        try:
            with (args.output / "training.jsonl").open("x") as history:
                for step in range(first, end):
                    if time.monotonic() - start > args.wall_seconds:
                        raise TimeoutError("Synergy SAC wall-time budget reached")
                    agent.pre_interaction(timestep=step, timesteps=end)
                    with torch.no_grad():
                        action = agent.act(obs, timestep=step, timesteps=end)[0]
                        next_obs, reward, term, trunc, info = env.step(action)
                        agent.record_transition(
                            states=obs,
                            actions=action,
                            rewards=reward,
                            next_states=next_obs,
                            terminated=term,
                            truncated=trunc,
                            infos={},
                            timestep=step,
                            timesteps=end,
                        )
                    agent.post_interaction(timestep=step, timesteps=end)
                    completed = step + 1
                    ids = (term | trunc).flatten().nonzero().flatten()
                    for i in ids.tolist():
                        rows.append(
                            {
                                "seconds": float(info["episode_seconds"][i]),
                                "turns": float(info["net_crank_turns"][i]),
                                "return": float(info["pilot_return"][i]),
                                "contact_failed": bool(info["contact_constraint_failure"][i]),
                                "terminated": bool(term[i]),
                                "time_limit": bool(trunc[i]),
                            }
                        )
                    obs = env.reset(ids) if len(ids) else next_obs
                    if completed % 128 == 0 or completed == end:
                        record = {
                            "vector_steps": completed,
                            "new_transitions": (completed - first) * env.num_envs,
                            "episodes": len(rows),
                            "wall_seconds": time.monotonic() - start,
                            "last_64_mean_seconds": float(
                                np.mean([row["seconds"] for row in rows[-64:]])
                            )
                            if rows
                            else None,
                            "last_64_mean_turns": float(
                                np.mean([row["turns"] for row in rows[-64:]])
                            )
                            if rows
                            else None,
                        }
                        history.write(json.dumps(record) + "\n")
                        history.flush()
                        print(json.dumps(record), flush=True)
                    if completed == first + args.transitions // env.num_envs // 2:
                        torch.save(agent.policy.state_dict(), args.output / "mid_policy.pt")
        except (
            KeyboardInterrupt,
            RuntimeError,
            ValueError,
            FloatingPointError,
            TimeoutError,
        ) as exc:
            failure = {"type": type(exc).__name__, "reason": str(exc), "vector_steps": completed}
            write(args.output / "interruption.json", failure)
        save.save_training_checkpoint(
            args.output / "final", agent, task, completed, smoke_only=args.smoke
        )
        torch.save(agent.policy.state_dict(), args.output / "policy.pt")
        preprocessing = {
            "format": FORMAT,
            "actor_dim": 55,
            "critic_dim": 262,
            "action_dim": 12,
            "bc_preprocessing": meta,
            "logit_adjustment_scale": task["logit_adjustment_scale"],
            "orthogonal_residual_basis": env.decoder.residual_basis.cpu().tolist(),
            "feature_order": meta["feature_order"]
            + [
                "gravity_x",
                "gravity_y",
                "gravity_z",
                "gyro_x/10",
                "gyro_y/10",
                "gyro_z/10",
                "steer_rad",
                "steer_velocity/10",
                "rear_wheel_velocity/15",
                "front_wheel_velocity/15",
            ],
            "actor_input": "first 45 normalized by frozen BC; ten sensor proxies scaled as names; all clipped [-10,10]",
            "action_order": ["synergy_logit0", "synergy_logit1"]
            + [f"orthogonal_residual_logit{i}" for i in range(10)],
            "scope": "simulation sensor proxies; no real-world observer validation; critic extra 207 values unavailable to actor",
        }
        write(args.output / "preprocessing.json", preprocessing)
        policy_changed = any(
            not torch.equal(value, agent.policy.state_dict()[key].cpu())
            for key, value in initial.items()
        )
        critic_changed = any(
            not torch.equal(value, agent.critic_1.state_dict()[key].cpu())
            for key, value in critic_start.items()
        )
        assert all(
            torch.isfinite(value).all()
            for model in agent.models.values()
            for value in model.state_dict().values()
        )
        write(
            args.output / "results.json",
            {
                "complete": failure is None,
                "smoke_only": args.smoke,
                "new_transitions": (completed - first) * env.num_envs,
                "new_sac_updates": max(0, completed - max(first, agent._learning_starts)),
                "zero_correction_bc_error_rad": zero_error,
                "policy_changed": policy_changed,
                "critic_changed": critic_changed,
                "episodes": rows,
                "failure": failure,
                "wall_seconds": time.monotonic() - start,
                "base_file_unchanged": sha(args.base_dir / "last_model.pt")
                == task["base_model_sha256"],
            },
        )
        if getattr(agent, "writer", None):
            agent.writer.close()
    if failure:
        raise SystemExit(2)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "transitions": args.transitions,
                "policy_changed": policy_changed,
                "critic_changed": critic_changed,
            }
        ),
        flush=True,
    )


def evaluate(args):
    import mujoco
    from bicycle_sim.cli.collect_supported_road_mpc import collect_attempt
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_dataset import build_start
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.rl.pedaling_dppo_rollout import require_roll_support_only
    from gymnasium.spaces import Box

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
    from bicycle_sim.rl.skrl_agents import SquashedPolicy
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    run = json.loads((args.run / "run.json").read_text())
    task = run["task"]
    if (
        task["format"] != FORMAT
        or sha(Path(task["base_dir"]) / "last_model.pt") != task["base_model_sha256"]
    ):
        raise ValueError("Frozen synergy base changed")
    cfg = run["environment"] | {"num_envs": 1, "episode_seconds": 20.0}
    built = build_rider_model(cfg)
    args.output.mkdir(parents=True, exist_ok=False)
    base, meta = load_synergy(Path(task["base_dir"]), args.device)
    if model_fingerprint(built[0]) != meta["physics_fingerprint"]:
        raise ValueError("Evaluation physical model differs")
    decoder = SynergyAdjustment(base, task["logit_adjustment_scale"])
    phase = PhaseActor(Path(task["phase_dir"]), args.device)
    settings = PedalingMpcSettings(**task["contact_settings"])
    policy = SquashedPolicy(
        Box(-np.inf, np.inf, shape=(262,), dtype=np.float32),
        Box(-1, 1, shape=(12,), dtype=np.float32),
        args.device,
        [128, 128],
    )
    policy.net = ActorPrefix(inputs=55, outputs=12)
    policy.to(args.device)
    policy.load_state_dict(
        torch.load(args.run / args.policy_name, map_location=args.device, weights_only=True)
    )
    write(
        args.output / "run.json",
        {
            "environment": cfg,
            "task": task,
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
            "policy": str(args.run / args.policy_name),
            "policy_sha256": sha(args.run / args.policy_name),
            "repeats": args.repeats,
            "conditions": ["zero_correction", "sac"],
            "initial_state": "nominal zero-speed",
            "reference_actions_used": False,
            "action_gain": args.action_gain,
        },
    )

    class Controller:
        def __init__(self, env, zero):
            self.env, self.zero = env, zero
            self.settings = settings
            self.execution_contacts = PedalingContactMonitor(1, args.device, settings)
            self.reset_feedback()

        def reset_feedback(self):
            self.decision = {
                "sac_actor_input": torch.zeros((1, 55), device=args.device),
                "sac_action": torch.zeros((1, 12), device=args.device),
                "raw_input45": torch.zeros((1, 45), device=args.device),
                "requested_leg_target": torch.zeros((1, 12), device=args.device),
            }

        def extra_execution_fields(self):
            return self.decision

        def check_clone_consistency(self):
            return {"applicable": False, "reason": "live frozen policies; no planning"}

        def plan(self, **kwargs):
            obs, raw = observations(self.env, phase, decoder)
            action = (
                torch.zeros((1, 12), device=args.device)
                if self.zero
                else policy.net(obs).tanh() * args.action_gain
            )
            target = decoder.components(raw, action)["desired"]
            self.decision = {
                "sac_actor_input": obs[:, :55].clone(),
                "sac_action": action.clone(),
                "raw_input45": raw.clone(),
                "requested_leg_target": target.clone(),
            }
            command = torch.zeros((1, 35), device=args.device)
            command[:, LEG] = normalized_joint_targets(target, self.env.leg_limits)
            return command, {"zero_correction": self.zero, "reference_actions_used": False}

        def execute(self, action):
            self.execution_contacts.begin_step()
            result = self.env.step(action, substep_callback=self.execution_contacts.sample_gpu)
            require_roll_support_only(self.env)
            return result

    rows = []
    with (
        shared_cuda_stream(args.device),
        torch.no_grad(),
        (args.output / "console.log").open("x") as log,
        contextlib.redirect_stdout(log),
    ):
        env = RiderGpuEnv(cfg, device=args.device)
        env._planning_pedal_halfsize = torch.tensor(
            env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=args.device
        )
        mujoco.mj_saveModel(env.m, str(args.output / "scene.mjb"))
        for repeat in range(args.repeats):
            for zero in (True, False):
                kind = "zero_correction" if zero else "sac"
                q, ctrl, initialization = build_start(built, 0)
                report = collect_attempt(
                    args.output / f"{kind}_{repeat:02d}",
                    env,
                    Controller(env, zero),
                    q,
                    ctrl,
                    {
                        "environment": cfg,
                        "phase_deg": 0,
                        "seed": args.seed,
                        "initialization": initialization,
                        "controller": kind,
                    },
                    deadline=time.monotonic() + 600,
                    requested_steps=1000,
                    scene_path=args.output / "scene.mjb",
                )
                rows.append({"controller": kind, "repeat": repeat, **report})
                write(
                    args.output / "results.json",
                    {"episodes": rows, "free_riding_success": False, "support_enabled": True},
                )
    print(
        json.dumps(
            [
                {
                    key: row[key]
                    for key in (
                        "controller",
                        "repeat",
                        "duration_s",
                        "net_crank_turns",
                        "qualified_demonstration",
                    )
                }
                for row in rows
            ]
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=ROOT / "tmp/new_model/current/rate_variant/fits/synergy_residual",
    )
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--transitions", type=int, default=16384)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--wall-seconds", type=float, default=900)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--policy-name", default="policy.pt")
    parser.add_argument("--action-gain", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (
        args.num_envs < 1
        or args.transitions < 1
        or args.transitions % args.num_envs
        or not 1 <= args.repeats <= 5
        or not 0 <= args.action_gain <= 1
    ):
        parser.error("Use positive aligned budgets and 1..5 evaluation repeats")
    for key in ("output", "base_dir", "run", "resume"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    if args.stage == "evaluate" and not args.run:
        parser.error("Evaluation requires --run")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    {"train": train, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
