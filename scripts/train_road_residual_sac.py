"""Bounded SAC corrections over frozen road BC, using pinned physics and contact gates."""

import argparse
import contextlib
import copy
import importlib.util
import json
import math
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
from train_road_phase_bc import PhaseActor, actor_input, sha, write


class ActorPrefix(nn.Module):
    """The actor cannot read the critic's extra simulator observations."""

    def __init__(self, inputs=39, outputs=12):
        super().__init__()
        self.inputs = inputs
        self.net = nn.Sequential(
            nn.Linear(inputs, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, outputs)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, states):
        return self.net(states[..., : self.inputs])


def residual_targets(base, action, scale):
    if not torch.isfinite(action).all():
        raise FloatingPointError("Nonfinite residual action")
    return base + scale * action.clamp(-1, 1)


def motion_reward(delta, loaded, opposed, foot_error, actions, failed, dt, failure_penalty=2.0):
    """Signed progress; standing gains no contact bonus. Work is not a reward."""
    turns = delta / (2 * math.pi)
    progress = 8 * turns - 8 * (-turns).clamp_min(0)
    cost = (
        2 * (1 - loaded).mean(-1)
        + (1 - opposed).mean(-1)
        + 2 * (foot_error / 0.03).square().mean(-1).clamp_max(4)
        + 0.01 * actions.square().mean(-1)
    )
    return progress - dt * cost - failure_penalty * failed.float()


def short_time_limit(terminated, truncated, length, steps):
    return (truncated | (length >= steps)) & ~terminated


def checkpoint_tools():
    path = ROOT / "src/bicycle_sim/rl/training_checkpoint.py"
    spec = importlib.util.spec_from_file_location("road_checkpoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def policy_observation(env, bc):
    raw = actor_input(env, bc.metadata)
    mean, scale, _, _ = bc.norm
    return torch.cat((((raw - mean) / scale).clamp(-10, 10), env.observe().clamp(-20, 20)), -1)


def base_target(env, bc):
    raw = actor_input(env, bc.metadata)
    mean, scale, ym, ys = bc.norm
    return env.leg_target + bc.net((raw - mean) / scale).reshape(-1, 12) * ys[0] + ym[0]


def make_agent(env, task, output):
    from gymnasium.spaces import Box
    from skrl.agents.torch.sac import SAC, SAC_DEFAULT_CONFIG
    from skrl.memories.torch import RandomMemory

    from bicycle_sim.rl.skrl_agents import Critic, SquashedPolicy

    obs = Box(-np.inf, np.inf, shape=(env.num_observations,), dtype=np.float32)
    act = Box(-1, 1, shape=(12,), dtype=np.float32)
    policy = SquashedPolicy(obs, act, env.device, [128, 128])
    policy.net = ActorPrefix()
    policy.log_std.data.fill_(task.get("initial_log_std", -2.0))
    models = {"policy": policy}
    for name in ("critic_1", "critic_2", "target_critic_1", "target_critic_2"):
        models[name] = Critic(obs, act, env.device, [128, 128], q_value=True)
    for model in models.values():
        model.to(env.device)
    cfg = copy.deepcopy(SAC_DEFAULT_CONFIG)
    cfg.update(
        batch_size=256,
        actor_learning_rate=1e-5,
        critic_learning_rate=3e-4,
        entropy_learning_rate=1e-5,
        gradient_steps=1,
        random_timesteps=0,
        learning_starts=max(1, task["warmup_transitions"] // env.num_envs),
        initial_entropy_value=1e-4,
        discount_factor=0.99,
        grad_norm_clip=1.0,
        experiment={
            "directory": str(output),
            "experiment_name": "logs",
            "write_interval": 0,
            "checkpoint_interval": 0,
            "wandb": False,
        },
    )
    memory_args = {
        "memory_size": task["replay_transitions"] // env.num_envs,
        "num_envs": env.num_envs,
        "device": env.device,
    }
    if task.get("demo_archive"):
        from road_sac_demo import DemoMemory, load_expert

        expert = load_expert(Path(task["demo_archive"]), task, env.device)
        memory = DemoMemory(**memory_args, expert=expert, fraction=0.25)
    else:
        memory = RandomMemory(**memory_args)
    agent = SAC(
        models=models,
        memory=memory,
        cfg=cfg,
        observation_space=obs,
        action_space=act,
        device=env.device,
    )
    agent.init(trainer_cfg={"timesteps": max(1, task["transitions"] // env.num_envs)})
    return agent


class ResidualRoad:
    def __init__(self, cfg, task, device):
        from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand

        from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
        from bicycle_sim.rl.rider_model import model_fingerprint

        self.inner = RiderGpuEnv(cfg, device=device)
        self.stand = PedalingDppoStand(self.inner, seed=task["seed"])
        self.bc = PhaseActor(Path(task["base_dir"]), device)
        self.bc.net.requires_grad_(False)
        if self.bc.metadata["horizon"] != 1 or self.bc.metadata["phase_context"]:
            raise ValueError("This pilot requires the 39D single-step BC contract")
        if model_fingerprint(self.inner.m) != self.bc.metadata["physics_fingerprint"]:
            raise ValueError("RL physics differs from the BC physical model")
        self.num_envs, self.device, self.dt = self.inner.num_envs, device, self.inner.dt
        self.num_observations = 39 + self.inner.num_observations
        if self.num_observations != 246:
            raise ValueError("Pinned critic observation contract changed")
        self.task = task
        self.returns = torch.zeros(self.num_envs, device=device)

    def observe(self):
        return policy_observation(self.inner, self.bc)

    def reset(self, ids):
        self.stand.reset(ids)
        self.returns[ids] = 0
        return self.observe()

    def step(self, residual):
        from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

        env = self.inner
        before = env.q[:, env.crank_q].clone()
        target = residual_targets(
            base_target(env, self.bc), residual, self.task["residual_scale_rad"]
        )
        action = torch.zeros((self.num_envs, 35), device=self.device)
        action[:, LEG] = normalized_joint_targets(target, env.leg_limits)
        _, _, terminated, truncated, info = self.stand.step(action)
        truncated = short_time_limit(terminated, truncated, env.length, round(6 / self.dt))
        contact = self.stand.contact_metrics()
        reward = motion_reward(
            env.q[:, env.crank_q] - before,
            contact["correct_foot_loaded_fraction"],
            contact["hand_opposed_substep_fraction"],
            contact["max_foot_position_error_m"],
            residual,
            terminated,
            self.dt,
            self.task.get("failure_penalty", 2.0),
        )
        self.returns += reward
        info["pilot_return"] = self.returns.clone()
        if not torch.isfinite(reward).all():
            raise FloatingPointError("Nonfinite SAC reward")
        return self.observe(), reward[:, None], terminated[:, None], truncated[:, None], info


def train(args, output, task):
    from bicycle_sim.rl.cuda_context import shared_cuda_stream

    cfg = dict(
        json.loads((Path(task["base_dir"]) / "preprocessing.json").read_text())["environment"]
    )
    cfg.update(num_envs=task["num_envs"], d_start_phases_deg=[0.0])
    write(
        output / "run.json",
        {
            "task": task,
            "environment": cfg,
            "command": sys.argv,
            "actor_features": 39,
            "critic_features": 246,
            "critic_contains_simulator_privileged_information": True,
            "training_horizon_s": 6.0,
            "evaluation_horizon_s": 20.0,
            "reward": f"8*net_turns - 8*reverse_turns - dt*contact_pose_action_cost - {task.get('failure_penalty', 2.0)}*failure",
            "maximum_contact_pose_action_cost_rate": 11.01,
            "failure_penalty_exceeds_6s_contact_cost": task.get("failure_penalty", 2.0) > 6 * 11.01,
            "source_sha256": {
                str(p): sha(p)
                for p in [
                    Path(__file__),
                    ROOT / "scripts/road_sac_demo.py",
                    ROOT / "scripts/train_road_phase_bc.py",
                    ROOT / "src/bicycle_sim/rl/training_checkpoint.py",
                ]
            },
        },
    )
    save = checkpoint_tools()
    start = time.monotonic()
    rows = []
    completed = 0
    failure = None
    with shared_cuda_stream(args.device):
        env = ResidualRoad(cfg, task, args.device)
        agent = make_agent(env, task, output)
        if args.resume:
            previous = save.load_training_checkpoint(args.resume, agent)
            completed = previous["vector_steps"]
        first = completed
        end = first + math.ceil(task["transitions"] / env.num_envs)
        agent.set_running_mode("train")
        obs = env.reset(torch.arange(env.num_envs, device=args.device))
        torch.save(agent.models["policy"].state_dict(), output / "initial_policy.pt")
        if task.get("actor_pretrain_updates", 0) and not args.resume:
            from road_sac_demo import pretrain_actor

            fit = pretrain_actor(
                agent, task["actor_pretrain_updates"], task["actor_pretrain_learning_rate"]
            )
            fit["residual_scale_rad"] = task["residual_scale_rad"]
            for stage in ("before", "after"):
                fit[stage]["target_mae_rad"] = fit[stage]["action_mae"] * task["residual_scale_rad"]
            write(output / "actor_pretrain.json", fit)
            torch.save(agent.policy.state_dict(), output / "warmstart_policy.pt")
            print(
                json.dumps(
                    {
                        "event": "actor_pretrain_finished",
                        "before": fit["before"],
                        "after": fit["after"],
                    }
                ),
                flush=True,
            )
        actor_start = {k: v.clone() for k, v in agent.policy.state_dict().items()}
        if task.get("demo_archive") and not args.resume:
            from road_sac_demo import NAMES, critic_update

            losses = []
            for update in range(task.get("critic_pretrain_updates", 0)):
                ids = torch.randint(len(agent.memory.expert["actions"]), (256,), device=args.device)
                batch = [agent.memory.expert[k][ids] for k in NAMES]
                losses.append(
                    critic_update(agent, batch, baseline=not task.get("actor_pretrain_updates", 0))
                )
            unchanged = all(
                torch.equal(v, actor_start[k]) for k, v in agent.policy.state_dict().items()
            )
            if not unchanged:
                raise RuntimeError("Value-only pretraining changed actor parameters")
            write(
                output / "critic_pretrain.json",
                {
                    "updates": len(losses),
                    "td_mse_history": losses,
                    "actor_exactly_unchanged": unchanged,
                    "expert_rows": len(agent.memory.expert["actions"]),
                    "target_policy": "fixed pretrained stochastic policy"
                    if task.get("actor_pretrain_updates", 0)
                    else "zero residual",
                    "scope": "training Bellman consistency only, not independent policy validation",
                },
            )
            print(
                json.dumps(
                    {
                        "event": "critic_pretrain_finished",
                        "updates": len(losses),
                        "actor_unchanged": unchanged,
                        "expert_rows": len(agent.memory.expert["actions"]),
                    }
                ),
                flush=True,
            )
        try:
            with (output / "training.jsonl").open("x") as log:
                for step in range(first, end):
                    if time.monotonic() - start > args.wall_seconds:
                        raise TimeoutError("Training wall-time budget reached")
                    agent.pre_interaction(timestep=step, timesteps=end)
                    with torch.no_grad():
                        action = agent.act(obs, timestep=step, timesteps=end)[0]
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
                            timesteps=end,
                        )
                    critic_warmup = step * env.num_envs < task.get("critic_warmup_transitions", 0)
                    delayed = step % task.get("actor_update_every", 1) != 0
                    if task.get("demo_archive") and (critic_warmup or delayed):
                        from road_sac_demo import critic_update

                        critic_update(
                            agent,
                            baseline=critic_warmup and not task.get("actor_pretrain_updates", 0),
                        )
                    elif task.get("demo_archive") and task.get("demo_actor_weight", 0):
                        from road_sac_demo import guided_actor_update

                        actor_stats = guided_actor_update(agent, task["demo_actor_weight"])
                        with (output / "actor_updates.jsonl").open("a") as stats:
                            stats.write(json.dumps({"vector_step": step + 1, **actor_stats}) + "\n")
                    else:
                        agent.post_interaction(timestep=step, timesteps=end)
                    completed = step + 1
                    if (
                        task.get("critic_warmup_transitions")
                        and completed * env.num_envs == task["critic_warmup_transitions"]
                    ):
                        unchanged = all(
                            torch.equal(v, actor_start[k])
                            for k, v in agent.policy.state_dict().items()
                        )
                        if not unchanged:
                            raise RuntimeError("Online critic warmup changed actor")
                        write(
                            output / "online_warmup.json",
                            {
                                "transitions": completed * env.num_envs,
                                "actor_exactly_unchanged": unchanged,
                            },
                        )
                    ids = (terminated | truncated).flatten().nonzero().flatten()
                    for i in ids.tolist():
                        rows.append(
                            {
                                "seconds": float(info["episode_seconds"][i]),
                                "turns": float(info["net_crank_turns"][i]),
                                "return": float(info["pilot_return"][i]),
                                "contact_failed": bool(info["contact_constraint_failure"][i]),
                                "terminated": bool(terminated[i]),
                                "time_limit": bool(truncated[i]),
                            }
                        )
                    obs = env.reset(ids) if len(ids) else next_obs
                    if completed % 128 == 0 or completed == end:
                        row = {
                            "vector_steps": completed,
                            "new_transitions": (completed - first) * env.num_envs,
                            "wall_seconds": time.monotonic() - start,
                            "episodes": len(rows),
                            "last_64_mean_seconds": float(
                                np.mean([r["seconds"] for r in rows[-64:]])
                            )
                            if rows
                            else None,
                            "last_64_mean_turns": float(np.mean([r["turns"] for r in rows[-64:]]))
                            if rows
                            else None,
                        }
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        print(json.dumps(row), flush=True)
        except (
            KeyboardInterrupt,
            RuntimeError,
            ValueError,
            FloatingPointError,
            TimeoutError,
        ) as exc:
            failure = {"type": type(exc).__name__, "reason": str(exc), "vector_steps": completed}
            write(output / "interruption.json", failure)
        save.save_training_checkpoint(
            output / "final", agent, task, completed, smoke_only=args.smoke
        )
        torch.save(agent.models["policy"].state_dict(), output / "policy.pt")
        write(
            output / "preprocessing.json",
            {
                "actor_dim": 39,
                "critic_dim": env.num_observations,
                "actor_contract": "BC feature order and normalizers; normalized values clipped to [-10,10]",
                "base_dir": task["base_dir"],
                "base_model_sha256": sha(Path(task["base_dir"]) / "model.pt"),
                "residual_scale_rad": task["residual_scale_rad"],
                "scope": "supported road, not autonomous balance",
            },
        )
        write(
            output / "results.json",
            {
                "complete": failure is None,
                "smoke_only": args.smoke,
                "new_transitions": (completed - first) * env.num_envs,
                "episodes": rows,
                "wall_seconds": time.monotonic() - start,
                "failure": failure,
                "free_riding_success": False,
            },
        )
        if getattr(agent, "writer", None):
            agent.writer.close()
    if failure:
        raise SystemExit(2)


def evaluate(args, output):
    import mujoco
    from bicycle_sim.cli.collect_supported_road_mpc import collect_attempt
    from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
    from bicycle_sim.control.pedaling_dataset import build_start
    from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings
    from bicycle_sim.rl.pedaling_dppo_rollout import require_roll_support_only
    from gymnasium.spaces import Box

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
    from bicycle_sim.rl.rider_model import build_rider_model
    from bicycle_sim.rl.skrl_agents import SquashedPolicy
    from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets

    run = json.loads((output / "run.json").read_text())
    task = run["task"]
    cfg = run["environment"] | {"num_envs": 1, "episode_seconds": 20.0}
    built = build_rider_model(cfg)
    from bicycle_sim.rl.rider_model import model_fingerprint

    if (
        model_fingerprint(built[0])
        != json.loads((Path(task["base_dir"]) / "preprocessing.json").read_text())[
            "physics_fingerprint"
        ]
    ):
        raise ValueError("Evaluation physical model changed")
    if sha(Path(task["base_dir"]) / "model.pt") != task["base_model_sha256"]:
        raise ValueError("Frozen BC weights changed")
    target = output / args.evaluation_name
    target.mkdir(exist_ok=False)
    settings = PedalingMpcSettings(
        **json.loads((args.data_root / "planner_h32_e12_legs_only.json").read_text())
    )
    bc = PhaseActor(Path(task["base_dir"]), args.device)
    space = Box(-np.inf, np.inf, shape=(246,), dtype=np.float32)
    policy = SquashedPolicy(
        space, Box(-1, 1, shape=(12,), dtype=np.float32), args.device, [128, 128]
    )
    policy.net = ActorPrefix()
    policy.to(args.device)
    policy.load_state_dict(
        torch.load(
            output / getattr(args, "policy_name", "policy.pt"),
            map_location=args.device,
            weights_only=True,
        )
    )

    class Controller:
        def __init__(self, env, zero):
            self.env = env
            self.zero = zero
            self.settings = settings
            self.execution_contacts = PedalingContactMonitor(1, args.device, settings)
            self.last_clone_check = {"applicable": False, "reason": "live SAC residual, no MPC"}
            self.decision = {
                "rl_actor_input_before": torch.zeros((1, 39), device=args.device),
                "rl_action": torch.zeros((1, 12), device=args.device),
                "bc_target_before_slew": torch.zeros((1, 12), device=args.device),
                "requested_leg_target": torch.zeros((1, 12), device=args.device),
                "residual_decision_valid": torch.zeros(1, dtype=torch.bool, device=args.device),
            }

        def reset_feedback(self):
            pass

        def check_clone_consistency(self):
            return self.last_clone_check

        def extra_execution_fields(self):
            return self.decision

        def plan(self, **kwargs):
            env = self.env
            observation = policy_observation(env, bc)
            residual = (
                torch.zeros((1, 12), device=args.device)
                if self.zero
                else torch.tanh(policy.net(observation))
            )
            base = base_target(env, bc)
            desired = residual_targets(base, residual, task["residual_scale_rad"])
            self.decision = {
                "rl_actor_input_before": observation[:, :39].clone(),
                "rl_action": residual.clone(),
                "bc_target_before_slew": base.clone(),
                "requested_leg_target": desired.clone(),
                "residual_decision_valid": torch.ones(1, dtype=torch.bool, device=args.device),
            }
            action = torch.zeros((1, 35), device=args.device)
            action[:, LEG] = normalized_joint_targets(desired, env.leg_limits)
            return action, {
                "controller": "BC_only"
                if self.zero
                else task.get("controller_name", "BC_plus_SAC"),
                "training_kind": task.get("training_kind", "residual_sac"),
                "teacher_labels_used": False,
            }

        def execute(self, action):
            self.execution_contacts.begin_step()
            result = self.env.step(action, substep_callback=self.execution_contacts.sample_gpu)
            require_roll_support_only(self.env)
            return result

    results = []
    with (
        (target / "console.log").open("x") as log,
        contextlib.redirect_stdout(log),
        shared_cuda_stream(args.device),
        torch.no_grad(),
    ):
        env = RiderGpuEnv(cfg, device=args.device)
        env._planning_pedal_halfsize = torch.tensor(
            env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=args.device
        )
        scene = target / "scene.mjb"
        mujoco.mj_saveModel(env.m, str(scene))
        for repeat in range(args.repeats):
            for zero in [True, False]:
                kind = "bc_only" if zero else "sac"
                q, ctrl, init = build_start(built, 0)
                row = collect_attempt(
                    target / f"{kind}_{repeat:02d}",
                    env,
                    Controller(env, zero),
                    q,
                    ctrl,
                    {
                        "environment": cfg,
                        "phase_deg": 0.0,
                        "seed": task["seed"],
                        "initialization": init,
                        "controller": kind,
                        "teacher_labels_used_in_control": False,
                    },
                    deadline=time.monotonic() + 600,
                    requested_steps=1000,
                    scene_path=scene,
                )
                results.append({"controller": kind, "repeat": repeat, **row})
                write(
                    target / "results.json",
                    {
                        "episodes": results,
                        "support_enabled": True,
                        "free_riding_success": False,
                        "repeat_scope": "same training reset, not independent generalization",
                        "policy_file": getattr(args, "policy_name", "policy.pt"),
                        "training_kind": task.get("training_kind", "residual_sac"),
                    },
                )
    print(
        json.dumps(
            {
                "evaluation": str(target),
                "episodes": [
                    {
                        k: e[k]
                        for k in [
                            "controller",
                            "duration_s",
                            "net_crank_turns",
                            "qualified_demonstration",
                        ]
                    }
                    for e in results
                ],
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "evaluate"])
    p.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--data-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--base-dir", type=Path, default=ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--transitions", type=int, default=32768)
    p.add_argument("--residual-scale", type=float, default=0.02)
    p.add_argument("--failure-penalty", type=float, default=70.0)
    p.add_argument("--demo-replay", type=Path)
    p.add_argument("--critic-pretrain-updates", type=int, default=1000)
    p.add_argument("--critic-warmup-transitions", type=int, default=8192)
    p.add_argument("--actor-update-every", type=int, default=4)
    p.add_argument("--demo-actor-weight", type=float, default=0.0)
    p.add_argument("--actor-pretrain-updates", type=int, default=0)
    p.add_argument("--actor-pretrain-learning-rate", type=float, default=3e-4)
    p.add_argument("--initial-log-std", type=float, default=-2.0)
    p.add_argument("--wall-seconds", type=float, default=900.0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--evaluation-name", default="evaluation")
    args = p.parse_args()
    if (
        args.num_envs < 1
        or args.transitions < 1
        or not 0 < args.residual_scale <= 0.05
        or not 0 < args.failure_penalty < float("inf")
        or args.critic_pretrain_updates < 0
        or args.critic_warmup_transitions < 0
        or args.actor_update_every < 1
        or not 0 <= args.demo_actor_weight < float("inf")
        or args.actor_pretrain_updates < 0
        or not 0 < args.actor_pretrain_learning_rate < float("inf")
        or not -5 <= args.initial_log_std <= 1
        or not 0 < args.wall_seconds < float("inf")
        or not 1 <= args.repeats <= 5
        or Path(args.evaluation_name).name != args.evaluation_name
        or args.evaluation_name in (".", "..")
    ):
        p.error("Use positive bounded budgets and a single evaluation directory name")
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    args.base_dir = args.base_dir.resolve()
    args.resume = args.resume.resolve() if args.resume else None
    args.demo_replay = args.demo_replay.resolve() if args.demo_replay else None
    if args.actor_pretrain_updates and not (args.demo_replay or args.resume):
        p.error("Actor pretraining requires action-consistent demonstration replay")
    if args.stage == "train" and args.output.exists():
        p.error("Use a new training output")
    if args.resume:
        saved = json.loads((args.resume / "checkpoint.json").read_text())
        task = saved["task"] | {"transitions": args.transitions}
        if saved["smoke_only"] != args.smoke:
            p.error("Do not resume smoke weights as a training result")
    else:
        task = {
            "seed": args.seed,
            "base_dir": str(args.base_dir),
            "num_envs": args.num_envs,
            "transitions": args.transitions,
            "residual_scale_rad": args.residual_scale,
            "failure_penalty": args.failure_penalty,
            "initial_log_std": args.initial_log_std,
            "warmup_transitions": 128 if args.smoke else 1024,
            "replay_transitions": 1024 if args.smoke else 16384,
        }
        task["base_model_sha256"] = sha(args.base_dir / "model.pt")
        task["base_preprocessing_sha256"] = sha(args.base_dir / "preprocessing.json")
        if args.demo_replay:
            task.update(
                demo_archive=str(args.demo_replay),
                demo_archive_sha256=sha(args.demo_replay),
                critic_pretrain_updates=args.critic_pretrain_updates,
                critic_warmup_transitions=args.critic_warmup_transitions,
                actor_update_every=args.actor_update_every,
                demo_actor_weight=args.demo_actor_weight,
                actor_pretrain_updates=args.actor_pretrain_updates,
                actor_pretrain_learning_rate=args.actor_pretrain_learning_rate,
            )
    if task.get("demo_archive") and sha(Path(task["demo_archive"])) != task["demo_archive_sha256"]:
        p.error("Demonstration replay changed")
    if any(
        sha(Path(task["base_dir"]) / name) != task[key]
        for name, key in [
            ("model.pt", "base_model_sha256"),
            ("preprocessing.json", "base_preprocessing_sha256"),
        ]
    ):
        p.error("Frozen base files changed since checkpoint creation")
    random.seed(task["seed"])
    np.random.seed(task["seed"])
    torch.manual_seed(task["seed"])
    torch.set_num_threads(1)
    prepare(SimpleNamespace(source_root=args.source_root, output_root=args.data_root, seed=2026))
    if args.stage == "train":
        args.output.mkdir(parents=True, exist_ok=False)
        try:
            train(args, args.output, task)
        except BaseException as exc:
            if not (args.output / "interruption.json").exists():
                write(
                    args.output / "initialization_failure.json",
                    {"type": type(exc).__name__, "reason": str(exc)},
                )
            raise
    else:
        evaluate(args, args.output)


if __name__ == "__main__":
    main()
