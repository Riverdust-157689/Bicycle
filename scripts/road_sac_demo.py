"""Admit action-consistent MPC transitions and retain them during SAC critic training."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from skrl.memories.torch import RandomMemory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_road_leg_bc import features
from train_road_phase_bc import PhaseActor, datasets, sha, write

NAMES = ("states", "actions", "rewards", "next_states", "terminated", "truncated")


def consistent_rows(base, executed, previous, teacher_action, limits, scale):
    """Reject unrepresentable actions rather than relabel a different state transition."""
    delta = (executed - base) / scale
    requested = base + delta * scale
    bounded = np.clip(requested, limits[:, 0], limits[:, 1])
    decoded = previous + np.clip(bounded - previous, -0.05, 0.05)
    normalized = np.clip(2 * (bounded - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1, -1, 1)
    represented = np.max(np.abs(delta), axis=-1) <= 1
    executed_error = np.max(np.abs(decoded - executed), axis=-1)
    command_error = np.max(np.abs(normalized - teacher_action[:, 20:32]), axis=-1)
    return (
        represented & (executed_error < 1e-5) & (command_error < 1e-5),
        delta,
        executed_error,
        command_error,
    )


def build(
    output, data_root, base_dir, corrections, scale=0.005, failure_penalty=70.0, horizon_seconds=6.0
):
    from train_road_residual_sac import motion_reward

    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    cfg, sources = datasets(data_root, corrections)
    model, _, _, maps = build_rider_model(cfg)
    actor = PhaseActor(base_dir, "cpu")
    if actor.metadata["phase_context"] or actor.metadata["horizon"] != 1:
        raise ValueError("Expected the original 39D single-step BC")
    if model_fingerprint(model) != actor.metadata["physics_fingerprint"]:
        raise ValueError("MPC/BC physics differ")
    qids, vids = maps["leg_q"], maps["leg_v"]
    cq = int(model.joint("crank_spin").qposadr[0])
    cv = int(model.joint("crank_spin").dofadr[0])
    limits = model.actuator_ctrlrange[maps["leg_act"]].astype(np.float32)
    mean, norm, ym, ys = actor.norm
    accepted = []
    lineage = []
    total = 0
    for index, (d, start, provenance) in enumerate(sources):
        if not all(np.isfinite(v).all() for v in d.values()):
            raise ValueError("Nonfinite MPC transition")
        if not (np.abs(d["actions"][:, np.r_[0:20, 32:35]]) < 1e-8).all():
            raise ValueError("Non-leg MPC action changed")
        if np.abs(d["motor_torque_Nm"]).max() > 1e-6:
            raise ValueError("Propulsive crank assistance in replay source")
        if not np.allclose(d["next_observations"][:, 102:137], d["actions"], atol=1e-6):
            raise ValueError(
                "Next observation's previous-command field differs from recorded action"
            )
        raw = features(
            d["qpos_before"], d["qvel_before"], qids, vids, cq, cv, d["leg_target_before"]
        ).astype(np.float32)
        raw_next = features(
            d["qpos_after"], d["qvel_after"], qids, vids, cq, cv, d["leg_target_after"]
        ).astype(np.float32)
        with torch.no_grad():
            normalized = (torch.tensor(raw) - mean) / norm
            next_normalized = (torch.tensor(raw_next) - mean) / norm
            base = (
                actor.net(normalized).numpy() * ys.numpy()[0]
                + ym.numpy()[0]
                + d["leg_target_before"]
            )
        consistent, action, err, command_err = consistent_rows(
            base, d["leg_target_after"], d["leg_target_before"], d["actions"], limits, scale
        )
        steps = np.arange(len(raw)) + start
        horizon_steps = round(horizon_seconds / 0.02)
        eligible = steps < horizon_steps
        selected = consistent & eligible
        total += int(eligible.sum())
        if not selected.any():
            continue
        term = np.asarray(d["terminated"] | d["contact_constraint_failure"], dtype=bool)
        trunc = (steps + 1 >= horizon_steps) & ~term
        reward = motion_reward(
            torch.tensor(d["crank_after_rad"] - d["crank_before_rad"]),
            torch.tensor(d["correct_foot_loaded_fraction"]),
            torch.tensor(d["hand_opposed_substep_fraction"]),
            torch.tensor(d["max_foot_position_error_m"]),
            torch.tensor(action),
            torch.tensor(term),
            0.02,
            failure_penalty,
        )
        item = {
            "states": np.concatenate(
                (normalized.clamp(-10, 10).numpy(), np.clip(d["observations"], -20, 20)), -1
            ),
            "next_states": np.concatenate(
                (next_normalized.clamp(-10, 10).numpy(), np.clip(d["next_observations"], -20, 20)),
                -1,
            ),
            "actions": action.astype(np.float32),
            "rewards": reward.numpy()[:, None].astype(np.float32),
            "terminated": term[:, None],
            "truncated": trunc[:, None],
            "source_index": np.full(len(raw), index),
            "global_step": steps,
            "decode_error_rad": err,
            "command_error": command_err,
        }
        accepted.append({k: v[selected] for k, v in item.items()})
        lineage.append(
            {
                **provenance,
                "source_index": index,
                "start_step": start,
                "eligible_rows": int(eligible.sum()),
                "accepted_rows": int(selected.sum()),
                "max_decode_error_rad": float(err[selected].max()),
                "max_command_error": float(command_err[selected].max()),
            }
        )
    if not accepted:
        raise ValueError("No action-consistent MPC rows")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    arrays = {k: np.concatenate([a[k] for a in accepted]) for k in accepted[0]}
    np.savez_compressed(output, **arrays)
    write(
        output.with_suffix(".json"),
        {
            "format": "action_consistent_road_replay_v1",
            "rows": len(arrays["actions"]),
            "eligible_rows": total,
            "rejected_rows": total - len(arrays["actions"]),
            "residual_scale_rad": scale,
            "failure_penalty": failure_penalty,
            "training_horizon_s": horizon_seconds,
            "physics_fingerprint": model_fingerprint(model),
            "base_model_sha256": sha(base_dir / "model.pt"),
            "base_preprocessing_sha256": sha(base_dir / "preprocessing.json"),
            "archive_sha256": sha(output),
            "lineage": lineage,
            "scope": "related MPC trajectories; no independent generalization; branch ends are not terminal",
        },
    )
    return {"rows": len(arrays["actions"]), "eligible": total}


class DemoMemory(RandomMemory):
    """Online replay plus a persistent, immutable source of actual expert transitions."""

    def __init__(self, *args, expert, fraction=0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.expert = expert
        self.expert_fraction = fraction

    def sample(self, names, batch_size, mini_batches=1, sequence_length=1):
        if mini_batches != 1 or sequence_length != 1:
            raise ValueError("Demo memory currently supports the one-batch SAC interface")
        count = max(1, min(batch_size - 1, round(batch_size * self.expert_fraction)))
        live = super().sample(names, batch_size - count)[0]
        ids = torch.randint(len(self.expert["actions"]), (count,), device=self.device)
        return [
            [torch.cat((v, self.expert[name][ids]), 0) for name, v in zip(names, live, strict=True)]
        ]


def load_expert(path, task, device):
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta.get("training_horizon_s") != 6.0:
        raise ValueError("SAC replay requires the 6-second training horizon")
    base_meta = json.loads((Path(task["base_dir"]) / "preprocessing.json").read_text())
    if (
        sha(path) != meta["archive_sha256"]
        or meta["base_model_sha256"] != task["base_model_sha256"]
        or meta["base_preprocessing_sha256"] != task["base_preprocessing_sha256"]
        or meta["residual_scale_rad"] != task["residual_scale_rad"]
        or meta["failure_penalty"] != task["failure_penalty"]
        or meta["physics_fingerprint"] != base_meta["physics_fingerprint"]
    ):
        raise ValueError("Expert replay hashes, base policy or reward/action contract differ")
    with np.load(path, allow_pickle=False) as data:
        return {k: torch.tensor(data[k], device=device) for k in NAMES}


def critic_update(agent, batch=None, *, baseline=False):
    """Leave actor/entropy optimizers untouched; warm the value estimate of zero correction."""
    s, a, r, n, term, trunc = batch if batch is not None else agent.memory.sample(NAMES, 256)[0]
    with torch.no_grad():
        if baseline:
            next_action = torch.zeros_like(a)
            entropy = 0
        else:
            next_action, log_prob, _ = agent.policy.act({"states": n}, "policy")
            entropy = agent._entropy_coefficient * log_prob
        q1 = agent.target_critic_1.act(
            {"states": n, "taken_actions": next_action}, "target_critic_1"
        )[0]
        q2 = agent.target_critic_2.act(
            {"states": n, "taken_actions": next_action}, "target_critic_2"
        )[0]
        target = r + 0.99 * (~(term | trunc)).float() * (torch.minimum(q1, q2) - entropy)
    pred1 = agent.critic_1.act({"states": s, "taken_actions": a}, "critic_1")[0]
    pred2 = agent.critic_2.act({"states": s, "taken_actions": a}, "critic_2")[0]
    loss = ((pred1 - target).square().mean() + (pred2 - target).square().mean()) / 2
    agent.critic_optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(agent.critic_1.parameters()) + list(agent.critic_2.parameters()), 1.0
    )
    agent.critic_optimizer.step()
    agent.target_critic_1.update_parameters(agent.critic_1, polyak=agent._polyak)
    agent.target_critic_2.update_parameters(agent.critic_2, polyak=agent._polyak)
    return float(loss.detach())


def guided_actor_update(agent, weight):
    """SAC actor objective with supervised residual actions from consistent MPC rows."""
    critic_loss = critic_update(agent)
    states = agent.memory.sample(NAMES, 256)[0][0]
    action, log_prob, _ = agent.policy.act({"states": states}, "policy")
    q1 = agent.critic_1.act({"states": states, "taken_actions": action}, "critic_1")[0]
    q2 = agent.critic_2.act({"states": states, "taken_actions": action}, "critic_2")[0]
    sac_loss = (agent._entropy_coefficient * log_prob - torch.minimum(q1, q2)).mean()
    expert = agent.memory.expert
    ids = torch.randint(len(expert["actions"]), (256,), device=agent.device)
    mean = torch.tanh(agent.policy.net(expert["states"][ids]))
    demo_loss = (mean - expert["actions"][ids]).square().mean()
    loss = sac_loss + weight * demo_loss
    agent.policy_optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 1.0)
    agent.policy_optimizer.step()
    entropy_loss = -(
        agent.log_entropy_coefficient * (log_prob + agent._target_entropy).detach()
    ).mean()
    agent.entropy_optimizer.zero_grad()
    entropy_loss.backward()
    agent.entropy_optimizer.step()
    agent._entropy_coefficient = agent.log_entropy_coefficient.detach().exp()
    return {
        "critic_td_mse": critic_loss,
        "sac_actor_loss": float(sac_loss.detach()),
        "demo_action_mse": float(demo_loss.detach()),
        "combined_actor_loss": float(loss.detach()),
    }


def pretrain_actor(agent, updates, learning_rate):
    """Fit residual means with a separate optimizer; preserve critics and exploration."""
    expert = agent.memory.expert
    optimizer = torch.optim.Adam(agent.policy.net.parameters(), lr=learning_rate)

    @torch.no_grad()
    def metrics():
        error = torch.tanh(agent.policy.net(expert["states"])) - expert["actions"]
        return {"action_mse": float(error.square().mean()), "action_mae": float(error.abs().mean())}

    before = metrics()
    losses = []
    for _ in range(updates):
        ids = torch.randint(len(expert["actions"]), (256,), device=agent.device)
        predicted = torch.tanh(agent.policy.net(expert["states"][ids]))
        loss = (predicted - expert["actions"][ids]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite residual behavior-cloning loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.policy.net.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return {
        "updates": updates,
        "learning_rate": learning_rate,
        "rows": len(expert["actions"]),
        "before": before,
        "after": metrics(),
        "sampled_mse_history": losses,
        "optimizer": "separate Adam; SAC optimizer starts fresh after supervised initialization",
        "scope": "all accepted demonstration rows; training error only",
    }


def main():
    from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--base-dir", type=Path, default=ROOT / "tmp/new_model_phase_bc_20261202/no_phase_h1"
    )
    p.add_argument("--residual-scale", type=float, default=0.005)
    p.add_argument("--failure-penalty", type=float, default=70.0)
    p.add_argument("--horizon-seconds", type=float, choices=[6.0, 20.0], default=6.0)
    p.add_argument("--extra-corrections", type=Path, nargs="*", default=[])
    args = p.parse_args()
    args.output = args.output.resolve()
    args.base_dir = args.base_dir.resolve()
    args.extra_corrections = [p.resolve() for p in args.extra_corrections]
    torch.set_num_threads(1)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    corrections = [
        ROOT / "tmp/new_model_road_20261201/correction_round01_direct_decode",
        ROOT / "tmp/new_model_road_20261201/correction_round02_slow_proposal",
        ROOT / "tmp/new_model_phase_bc_20261202/no_phase_early_corrections",
    ]
    corrections.extend(args.extra_corrections)
    print(
        json.dumps(
            build(
                args.output,
                DEFAULT_OUTPUT,
                args.base_dir,
                corrections,
                args.residual_scale,
                args.failure_penalty,
                args.horizon_seconds,
            )
        )
    )


if __name__ == "__main__":
    main()
