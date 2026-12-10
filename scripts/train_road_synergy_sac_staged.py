"""Twenty-second synergy SAC with critic-first learning and slower policy updates."""

import argparse
import contextlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_phase_bc import sha, write
from train_road_synergy_bc import load_synergy
from train_road_synergy_sac import SynergyRoad, checkpoint_tools, evaluate, make_agent, raw_features


def validate_resume_task(previous, current):
    for key in (
        "format",
        "base_model_sha256",
        "base_preprocessing_sha256",
        "num_envs",
        "replay_transitions",
        "training_horizon_s",
        "actor_warmup_transitions",
        "actor_update_every",
        "actor_learning_rate",
        "logit_adjustment_scale",
        "seed",
    ):
        if previous.get(key) != current.get(key):
            raise ValueError(f"Staged continuation contract differs: {key}")


def original_time_limit(length, max_steps, terminated):
    return (length >= max_steps)[:, None] & ~terminated


class Road20(SynergyRoad):
    def step(self, action):
        obs, reward, terminated, _short_window, info = super().step(action)
        return (
            obs,
            reward,
            terminated,
            original_time_limit(self.inner.length, self.inner.max_steps, terminated),
            info,
        )


def critic_only_update(agent):
    names = ["states", "actions", "rewards", "next_states", "terminated", "truncated"]
    states, action, reward, following, term, trunc = agent.memory.sample(names, 256)[0]
    with torch.no_grad():
        next_action, log_prob, _ = agent.policy.act({"states": following}, "policy")
        q1 = agent.target_critic_1.act(
            {"states": following, "taken_actions": next_action}, "target_critic_1"
        )[0]
        q2 = agent.target_critic_2.act(
            {"states": following, "taken_actions": next_action}, "target_critic_2"
        )[0]
        target = reward + agent._discount_factor * (~(term | trunc)).float() * (
            torch.minimum(q1, q2) - agent._entropy_coefficient * log_prob
        )
    q1 = agent.critic_1.act({"states": states, "taken_actions": action}, "critic_1")[0]
    q2 = agent.critic_2.act({"states": states, "taken_actions": action}, "critic_2")[0]
    loss = ((q1 - target).square().mean() + (q2 - target).square().mean()) / 2
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite critic warmup loss")
    agent.critic_optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(agent.critic_1.parameters()) + list(agent.critic_2.parameters()), 1
    )
    agent.critic_optimizer.step()
    agent.target_critic_1.update_parameters(agent.critic_1, polyak=agent._polyak)
    agent.target_critic_2.update_parameters(agent.critic_2, polyak=agent._polyak)
    return float(loss.detach())


def train(args):
    from bicycle_sim.rl.cuda_context import shared_cuda_stream

    previous = json.loads((args.reference / "run.json").read_text())
    task = previous["task"] | {
        "transitions": args.transitions,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "replay_transitions": 65536,
        "training_horizon_s": 20,
        "actor_warmup_transitions": 8192,
        "actor_update_every": 4,
        "actor_learning_rate": 2e-6,
        "fresh_agent": args.resume is None,
    }
    cfg = previous["environment"] | {"num_envs": args.num_envs, "episode_seconds": 20.0}
    if sha(Path(task["base_dir"]) / "last_model.pt") != task["base_model_sha256"]:
        raise ValueError("Frozen BC changed")
    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "run.json",
        {
            "task": task,
            "environment": cfg,
            "command": sys.argv,
            "script_sha256": sha(Path(__file__)),
            "parent_control_script_sha256": sha(ROOT / "scripts/train_road_synergy_sac.py"),
            "training_horizon_s": 20,
            "evaluation_horizon_s": 20,
            "old_sac_weights_replay_or_critics_loaded": False
            if not args.resume
            else "same staged20 contract only",
            "resume_from": str(args.resume) if args.resume else None,
            "changed": "20s window, critic-only warmup until8192 transitions, actor every4 updates with lr2e-6",
            "unchanged": "physics, support, frozen BC,55D actor,262D critic,12 action coordinates,decoder,reward",
            "scope": "combined conservative repair; individual causal contributions not separated",
        },
    )
    complete, failure, rows = 0, None, []
    critic_updates = actor_updates = 0
    start = time.monotonic()
    save = checkpoint_tools()
    # Match the parent's pre-environment model construction and RNG consumption.
    _base, _meta = load_synergy(Path(task["base_dir"]), "cpu")
    with (
        shared_cuda_stream(args.device),
        (args.output / "console.log").open("x") as console,
        contextlib.redirect_stdout(console),
    ):
        env = Road20(cfg, task, args.device)
        agent = make_agent(env, task, args.output)
        for group in agent.policy_optimizer.param_groups:
            group["lr"] = task["actor_learning_rate"]
        if args.resume:
            checkpoint = json.loads((args.resume / "checkpoint.json").read_text())
            validate_resume_task(checkpoint["task"], task)
            complete = save.load_training_checkpoint(args.resume, agent)["vector_steps"]
            critic_updates = max(0, complete - agent._learning_starts)
            actor_updates = max(
                0, (complete - task["actor_warmup_transitions"] // env.num_envs + 3) // 4
            )
        initial = {
            key: value.detach().cpu().clone() for key, value in agent.policy.state_dict().items()
        }
        torch.save(initial, args.output / "initial_policy.pt")
        torch.save(agent.critic_1.state_dict(), args.output / "initial_critic.pt")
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
        if zero_error:
            raise ValueError("Initial SAC changed frozen BC")
        first = complete
        end = first + args.transitions // env.num_envs
        actor_start = task["actor_warmup_transitions"] // env.num_envs
        try:
            with (args.output / "training.jsonl").open("x") as log:
                for step in range(first, end):
                    if time.monotonic() - start > args.wall_seconds:
                        raise TimeoutError("Training wall-time budget reached")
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
                    loss = None
                    if step >= agent._learning_starts:
                        if (
                            step >= actor_start
                            and (step - actor_start) % task["actor_update_every"] == 0
                        ):
                            agent.post_interaction(timestep=step, timesteps=end)
                            actor_updates += 1
                        else:
                            loss = critic_only_update(agent)
                        critic_updates += 1
                    complete = step + 1
                    if complete == actor_start:
                        unchanged = all(
                            torch.equal(value, agent.policy.state_dict()[key].cpu())
                            for key, value in initial.items()
                        )
                        if not unchanged:
                            raise ValueError("Critic warmup changed actor or entropy distribution")
                        write(
                            args.output / "warmup_validation.json",
                            {
                                "passed": True,
                                "transitions": complete * env.num_envs,
                                "actor_exactly_unchanged": True,
                                "critic_updates": critic_updates,
                            },
                        )
                        torch.save(agent.policy.state_dict(), args.output / "warmup_policy.pt")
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
                    if complete % 128 == 0 or complete == end:
                        row = {
                            "vector_steps": complete,
                            "transitions": complete * env.num_envs,
                            "critic_updates": critic_updates,
                            "actor_updates": actor_updates,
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
                            "critic_only_td_loss": loss,
                        }
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        print(json.dumps(row), flush=True)
                    if complete == first + (end - first) // 2:
                        torch.save(agent.policy.state_dict(), args.output / "mid_policy.pt")
        except (
            KeyboardInterrupt,
            RuntimeError,
            ValueError,
            FloatingPointError,
            TimeoutError,
        ) as exc:
            failure = {"type": type(exc).__name__, "reason": str(exc), "vector_steps": complete}
            write(args.output / "interruption.json", failure)
        save.save_training_checkpoint(args.output / "final", agent, task, complete)
        torch.save(agent.policy.state_dict(), args.output / "policy.pt")
        preprocessing = json.loads((args.reference / "preprocessing.json").read_text()) | {
            "training_horizon_s": 20,
            "training_kind": "critic-first conservative SAC",
        }
        write(args.output / "preprocessing.json", preprocessing)
        write(
            args.output / "results.json",
            {
                "complete": failure is None,
                "transitions": complete * env.num_envs,
                "new_transitions": (complete - first) * env.num_envs,
                "critic_updates": critic_updates,
                "actor_updates": actor_updates,
                "episodes": rows,
                "zero_correction_bc_error_rad": zero_error,
                "failure": failure,
                "wall_seconds": time.monotonic() - start,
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
                "transitions": complete * env.num_envs,
                "critic_updates": critic_updates,
                "actor_updates": actor_updates,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        default=ROOT / "tmp/new_model/new_model_synergy_sac_20261204/pilot",
    )
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--transitions", type=int, default=65536)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--wall-seconds", type=float, default=900)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--policy-name", default="policy.pt")
    parser.add_argument("--action-gain", type=float, default=1)
    args = parser.parse_args()
    if args.num_envs < 1 or args.transitions % args.num_envs or args.transitions < 16384:
        parser.error("Use aligned budgets >=16384 transitions")
    for key in ("output", "reference", "run", "resume"):
        if getattr(args, key):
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
