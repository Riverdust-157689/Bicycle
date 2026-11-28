"""Minibatch DPPO updates with a frozen IL reference and fresh value function."""

import math
from dataclasses import asdict, dataclass

import torch

from bicycle_sim.rl.dppo_precision import check_probability_consistency
from bicycle_sim.rl.pedaling_dppo import denoising_ppo_loss, generalized_advantage, prefix_mean

UPDATE_PROTOCOL = "actor_kl_stop_critic_continue_v2"


@torch.no_grad()
def first_actor_step_report(
    policy,
    observations,
    previous,
    following,
    indices,
    durations,
    old,
    old_mean,
    old_std,
    advantages,
):
    """Re-score the SAME saved transitions after one optimizer step; never resample."""
    mean, std = policy.transition(observations, previous, indices)
    new = prefix_mean(torch.distributions.Normal(mean, std).log_prob(following), durations)
    _, diagnostics = denoising_ppo_loss(new, old, advantages, indices, policy.dppo_settings)
    gaussian_kl = (
        (std / old_std).log()
        + (old_std.square() + (old_mean - mean).square()) / (2 * std.square())
        - 0.5
    )
    shift_square = ((mean - old_mean) / old_std).square()
    report = {
        **{key: float(value) for key, value in diagnostics.items()},
        "max_abs_log_ratio": float((new - old).abs().max()),
        "gaussian_kl_per_coordinate": float(prefix_mean(gaussian_kl, durations).mean()),
    }
    for name, group in (
        ("arm", slice(0, 14)),
        ("hand", slice(14, 20)),
        ("leg", slice(20, 32)),
        ("waist", slice(32, 35)),
    ):
        report[f"{name}_mean_shift_std_rms"] = float(
            prefix_mean(shift_square[..., group], durations).mean().sqrt()
        )
    if not all(math.isfinite(value) for value in report.values()):
        raise FloatingPointError("Nonfinite first actor step diagnostics")
    return report


@dataclass(frozen=True)
class DppoTrainSettings:
    execution_horizon: int | None = None
    num_envs: int = 24
    iterations: int = 200
    rollout_chunks: int = 64
    critic_warmup_iterations: int = 2
    epochs: int = 4
    batch_size: int = 128
    actor_lr: float = 1e-5
    critic_lr: float = 1e-3
    gamma: float = 0.999
    gae_lambda: float = 0.95
    value_clip: float = 0.0
    value_coefficient: float = 0.5
    max_grad_norm: float = 1.0
    target_kl: float = 0.01
    save_interval: int = 10
    evaluation_interval: int = 10
    evaluation_steps: int = 1000

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key == "execution_horizon" and value is None:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid training parameter: {key}")
        if self.execution_horizon is not None and (
            type(self.execution_horizon) is not int or not 1 <= self.execution_horizon <= 64
        ):
            raise ValueError("Execution horizon must be an integer in 1..64")
        for key in (
            "num_envs",
            "iterations",
            "rollout_chunks",
            "epochs",
            "batch_size",
            "save_interval",
            "evaluation_interval",
            "evaluation_steps",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.critic_warmup_iterations) is not int:
            raise ValueError("Critic warmup must be an integer")
        if any(
            getattr(self, k) <= 0 for k in ("actor_lr", "critic_lr", "max_grad_norm", "target_kl")
        ):
            raise ValueError("Learning rates, gradient norm and KL limit must be positive")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid return discounts")


def make_optimizers(policy, settings):
    actor = torch.optim.AdamW(policy.actor_ft.parameters(), lr=settings.actor_lr, weight_decay=0)
    critic = torch.optim.AdamW(policy.critic.parameters(), lr=settings.critic_lr, weight_decay=0)
    return actor, critic


def update_policy(
    policy, batch, actor_optimizer, critic_optimizer, settings, *, iteration, generator
):
    valid = batch.get("valid", torch.ones_like(batch["durations"], dtype=torch.bool))
    advantages, returns = generalized_advantage(
        batch["rewards"],
        batch["values"],
        batch["next_values"],
        batch["terminated"],
        batch["done"],
        batch["durations"],
        settings.gamma,
        settings.gae_lambda,
        valid=valid,
    )
    k = policy.dppo_settings.ft_denoising_steps
    mask = valid.flatten()
    flat = {key: value.flatten(0, 1)[mask] for key, value in batch.items()}
    advantages, returns = advantages.flatten()[mask], returns.flatten()[mask]
    count = len(advantages) * k
    actor_enabled = iteration > settings.critic_warmup_iterations
    probability_logs, actor_losses, anchor_losses, value_losses = [], [], [], []
    stopped, stop_info, first_step = False, None, None
    pre_update_check = None
    actor_steps = critic_steps = 0
    for epoch in range(settings.epochs):
        permutation = torch.randperm(count, device=advantages.device, generator=generator)
        for start in range(0, count, settings.batch_size):
            selected = permutation[start : start + settings.batch_size]
            rows, indices = selected // k, selected % k
            observations = flat["observations"][rows]
            previous = flat["chains"][rows, indices]
            following = flat["chains"][rows, indices + 1]
            durations = flat["durations"][rows]
            active = actor_enabled and not stopped
            # Always check density consistency BEFORE either optimizer moves.
            # After an actor KL stop, skip its expensive denoiser forwards and
            # continue the complete original critic minibatch/epoch budget.
            if active or pre_update_check is None:
                old = prefix_mean(flat["old_log_probs"][rows, indices], durations)
                with torch.set_grad_enabled(active):
                    new = prefix_mean(
                        policy.log_probability(observations, previous, following, indices),
                        durations,
                    )
                if pre_update_check is None:
                    pre_update_check = check_probability_consistency(
                        old,
                        new,
                        min(policy.dppo_settings.clip_ratio, policy.dppo_settings.clip_ratio_base),
                    )
                actor_loss, diagnostics = denoising_ppo_loss(
                    new, old, advantages[rows], indices, policy.dppo_settings
                )
                values = {key: float(value) for key, value in diagnostics.items()}
                if not all(math.isfinite(value) for value in values.values()):
                    raise FloatingPointError("Nonfinite DPPO probability diagnostics")
                probability_logs.append(values)
                if active and values["approx_kl"] > settings.target_kl:
                    stopped, active = True, False
                    stop_info = {
                        **values,
                        "epoch": epoch + 1,
                        "minibatch": start // settings.batch_size + 1,
                        "source": "before_actor_step",
                    }
                    actor_optimizer.zero_grad(set_to_none=True)
            if active:
                anchor = policy.anchor_kl(observations, previous, indices, durations)
                actor_objective = actor_loss + policy.dppo_settings.anchor_coefficient * anchor
                if not bool(torch.isfinite(actor_objective)):
                    raise FloatingPointError("Nonfinite DPPO actor loss")
                if first_step is None:
                    with torch.no_grad():
                        old_mean, old_std = policy.transition(observations, previous, indices)
                actor_optimizer.zero_grad(set_to_none=True)
                actor_objective.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    policy.actor_ft.parameters(), settings.max_grad_norm
                )
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError("Nonfinite DPPO actor gradient")
                actor_optimizer.step()
                actor_steps += 1
                actor_losses.append(float(actor_loss.detach()))
                anchor_losses.append(float(anchor.detach()))
                if first_step is None:
                    first_step = first_actor_step_report(
                        policy,
                        observations,
                        previous,
                        following,
                        indices,
                        durations,
                        old,
                        old_mean,
                        old_std,
                        advantages[rows],
                    )
                    # Include this real post-update check in probability logs.
                    probability_logs.append({key: first_step[key] for key in diagnostics})
                    if first_step["approx_kl"] > settings.target_kl:
                        stopped = True
                        stop_info = {key: first_step[key] for key in diagnostics}
                        stop_info.update(
                            epoch=epoch + 1,
                            minibatch=start // settings.batch_size + 1,
                            source="after_first_actor_step",
                        )
                        actor_optimizer.zero_grad(set_to_none=True)
            value = policy.value(observations)
            error = (value - returns[rows]).square()
            if settings.value_clip:
                clipped = flat["values"][rows] + (value - flat["values"][rows]).clamp(
                    -settings.value_clip, settings.value_clip
                )
                error = torch.maximum(error, (clipped - returns[rows]).square())
            value_loss = 0.5 * error.mean()
            critic_loss = settings.value_coefficient * value_loss
            if not bool(torch.isfinite(critic_loss)):
                raise FloatingPointError("Nonfinite DPPO critic loss")
            critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                policy.critic.parameters(), settings.max_grad_norm
            )
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError("Nonfinite DPPO critic gradient")
            critic_optimizer.step()
            critic_steps += 1
            value_losses.append(float(value_loss.detach()))
    if not value_losses:
        raise RuntimeError("DPPO update made no finite minibatch progress")
    return {
        **{
            key: sum(x[key] for x in probability_logs) / len(probability_logs)
            for key in probability_logs[0]
        },
        "policy_loss": sum(actor_losses) / len(actor_losses) if actor_losses else 0.0,
        "value_loss": sum(value_losses) / len(value_losses),
        "anchor_kl": sum(anchor_losses) / len(anchor_losses) if anchor_losses else 0.0,
        "actor_updated": actor_steps > 0,
        "pre_update_clip_fraction": pre_update_check["clip_fraction"],
        "pre_update_max_abs_log_ratio": pre_update_check["max_abs_log_ratio"],
        "pre_update_ratio_mean": pre_update_check["ratio_mean"],
        "pre_update_probe_samples": pre_update_check["samples"],
        "actor_optimizer_steps": actor_steps,
        "critic_optimizer_steps": critic_steps,
        "kl_early_stop": stopped,
        "kl_stop": stop_info,
        "first_actor_step": first_step,
        "actor_probability_checks": len(probability_logs),
        "max_checked_approx_kl": max(x["approx_kl"] for x in probability_logs),
        "max_checked_clip_fraction": max(x["clip_fraction"] for x in probability_logs),
        "planned_critic_optimizer_steps": settings.epochs * math.ceil(count / settings.batch_size),
        "actual_control_transitions": int(batch["durations"].sum()),
        "mean_execution_prefix": float(batch["durations"][valid].float().mean()),
        "full_execution_chunks": int(
            ((batch["durations"] == policy.settings.execution_horizon) & valid).sum()
        ),
        "episode_end_short_prefixes": int(
            (batch["done"] & (batch["durations"] < policy.settings.execution_horizon) & valid).sum()
        ),
        "rollout_boundary_short_prefixes": int(
            batch.get("boundary_cut", torch.zeros_like(valid)).sum()
        ),
        "mean_return_target": float(returns.mean()),
    }
