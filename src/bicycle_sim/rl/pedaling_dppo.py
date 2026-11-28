"""DPPO adaptation for the existing pedaling U-Net and action normalization.

PPO/denoising equations adapted from irom-princeton/dppo, commit cc7234a:
model/diffusion/{diffusion_vpg,diffusion_ppo}.py (MIT).
Copyright (c) 2024 Intelligent Robot Motion Lab. See licenses/DPPO-MIT.txt.

Frozen high-noise steps retain the existing deterministic 20-step schedule.
Only the last K steps use the trainable denoiser and exploration. Unlike the
reference, latent Gaussian draws are not clipped and likelihood/sampling use
the same variance. Physical clipping occurs AFTER the latent chain is saved.
The reference's mean-prefix log-probability PPO surrogate is retained.
"""

import copy
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, PedalingDiffusion

FAMILY = "pedaling_dppo_v1"
UPSTREAM_COMMIT = "cc7234ad7ff39a8f32de3af903606723a16f0648"


@dataclass(frozen=True)
class DppoSettings:
    ft_denoising_steps: int = 5
    min_denoising_std: float = 0.04
    eta: float = 0.1
    gamma_denoising: float = 0.9
    clip_ratio: float = 0.001
    clip_ratio_base: float = 0.001
    clip_ratio_rate: float = 3.0
    anchor_coefficient: float = 0.01
    critic_hidden: int = 256
    arm_noise_scale: float = 1.0
    hand_noise_scale: float = 1.0
    leg_noise_scale: float = 1.0
    waist_noise_scale: float = 1.0

    def __post_init__(self):
        if type(self.ft_denoising_steps) is not int or self.ft_denoising_steps < 1:
            raise ValueError("Need at least one fine-tuned denoising transition")
        if type(self.critic_hidden) is not int or self.critic_hidden < 1:
            raise ValueError("Invalid critic width")
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid DPPO parameter: {key}")
            if key.endswith("_noise_scale") and (type(value) is bool or value <= 0):
                raise ValueError(f"Noise scale must be positive (no degenerate Gaussian): {key}")
        if not 0 < self.min_denoising_std <= 1 or not 0 <= self.eta <= 1:
            raise ValueError("Require positive denoising std and eta in [0,1]")
        if not 0 < self.gamma_denoising <= 1:
            raise ValueError("Invalid denoising discount")
        if not 0 < self.clip_ratio_base <= self.clip_ratio < 1 or self.clip_ratio_rate <= 0:
            raise ValueError("Invalid denoising PPO clipping schedule")


@dataclass
class DppoSample:
    actions: torch.Tensor
    chains: torch.Tensor


def prefix_mean(values, durations):
    """Reference mean over action dimensions, restricted to actually executed steps."""
    if durations.ndim != 1 or len(durations) != len(values):
        raise ValueError("One executed-prefix length is required per sample")
    if bool(((durations < 1) | (durations > values.shape[-2])).any()):
        raise ValueError("Invalid executed prefix")
    mask = torch.arange(values.shape[-2], device=values.device)[None] < durations[:, None]
    return (values * mask[..., None]).sum((-1, -2)) / (durations * values.shape[-1])


def denoising_ppo_loss(new_log_probs, old_log_probs, advantages, indices, settings):
    """Official clipped PPO surrogate and denoising discount, on mean logprobs.

    Inputs are already reduced over the executed prefix. Analytic Gaussian
    likelihoods are not elementwise clamped, unlike the upstream [-5,2] clamp.
    A large finite log-ratio guard prevents overflow; KL still detects drift.
    """
    advantage = (advantages - advantages.mean()) / (
        advantages.std(unbiased=advantages.numel() > 1) + 1e-8
    )
    discount = settings.gamma_denoising ** (settings.ft_denoising_steps - indices - 1)
    advantage = advantage * discount
    if settings.ft_denoising_steps == 1:
        fraction = torch.ones_like(indices, dtype=new_log_probs.dtype)
    else:
        fraction = torch.expm1(
            settings.clip_ratio_rate * indices / (settings.ft_denoising_steps - 1)
        )
        fraction = fraction / math.expm1(settings.clip_ratio_rate)
    clip = settings.clip_ratio_base + (settings.clip_ratio - settings.clip_ratio_base) * fraction
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.clamp(-20, 20).exp()
    objective = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - clip, 1 + clip))
    return objective.mean(), {
        "approx_kl": ((ratio - 1) - log_ratio).mean().detach(),
        "clip_fraction": ((ratio - 1).abs() > clip).float().mean().detach(),
        "ratio_mean": ratio.mean().detach(),
    }


class PedalingDppo(nn.Module):
    def __init__(self, pretrained, dppo_settings):
        super().__init__()
        self.settings = pretrained.settings
        self.dppo_settings = dppo_settings
        if dppo_settings.ft_denoising_steps > self.settings.inference_steps:
            raise ValueError("Fine-tuned transitions exceed the existing DDIM schedule")
        self.base_policy = copy.deepcopy(pretrained).requires_grad_(False)
        self.actor_ft = copy.deepcopy(pretrained.denoiser).requires_grad_(True)
        # Scale the COMPLETE sampling std, after its floor, without altering the
        # DDIM mean, initial latent or pretrained normalization. Not checkpoint
        # state: old checkpoints reconstruct unit scales from default settings.
        ds = dppo_settings
        self.register_buffer(
            "action_noise_scale",
            pretrained.action_scale.new_tensor(
                [ds.arm_noise_scale] * 14
                + [ds.hand_noise_scale] * 6
                + [ds.leg_noise_scale] * 12
                + [ds.waist_noise_scale] * 3
            ).reshape(1, 1, 35),
            persistent=False,
        )
        width = dppo_settings.critic_hidden
        self.critic = nn.Sequential(
            nn.Linear(self.settings.observation_horizon * 207, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1),
        ).to(pretrained.action_mean.device)
        nn.init.zeros_(self.critic[-1].weight)
        nn.init.zeros_(self.critic[-1].bias)
        self.times = (
            torch.linspace(self.settings.diffusion_steps - 1, 0, self.settings.inference_steps)
            .round()
            .long()
            .tolist()
        )
        self.evaluation_exploration = False

    @property
    def action_mean(self):
        return self.base_policy.action_mean

    @property
    def action_scale(self):
        return self.base_policy.action_scale

    def value(self, observations):
        return self.critic(self.base_policy.condition(observations).flatten(1)).squeeze(-1)

    def transition(self, observations, sample, indices, *, use_base=False, deterministic=False):
        """Gaussian transition in normalized latent space; indices count FT steps."""
        s, b = self.dppo_settings, self.base_policy
        schedule = len(self.times) - s.ft_denoising_steps + indices
        times = torch.as_tensor(self.times, device=sample.device)[schedule]
        previous_times = torch.as_tensor(self.times[1:] + [-1], device=sample.device)[schedule]
        alpha = b.alpha_bar[times][:, None, None]
        previous = torch.where(previous_times >= 0, b.alpha_bar[previous_times.clamp_min(0)], 1.0)
        previous = previous[:, None, None]
        model = b.denoiser if use_base else self.actor_ft
        epsilon = model(sample, times, b.condition(observations))
        clean = (sample - (1 - alpha).sqrt() * epsilon) / alpha.sqrt()
        low = ((-1 - b.action_mean) / b.action_scale).clamp_min(-1)
        high = ((1 - b.action_mean) / b.action_scale).clamp_max(1)
        clean = torch.maximum(torch.minimum(clean, high), low)
        corrected = (sample - alpha.sqrt() * clean) / (1 - alpha).sqrt()
        sigma = (
            s.eta * (((1 - previous) / (1 - alpha)) * (1 - alpha / previous)).clamp_min(0).sqrt()
        )
        if deterministic:
            sigma = torch.zeros_like(sigma)
        mean = (
            previous.sqrt() * clean
            + (1 - previous - sigma.square()).clamp_min(0).sqrt() * corrected
        )
        std = sigma.clamp_min(s.min_denoising_std) * self.action_noise_scale
        return mean, std

    @torch.no_grad()
    def sample_chain(self, observations, *, generator=None, initial_noise=None, explore=True):
        s = self.settings
        shape = (len(observations), s.prediction_horizon, s.action_dim)
        x = (
            torch.randn(shape, device=observations.device, generator=generator)
            if initial_noise is None
            else initial_noise.clone()
        )
        if x.shape != shape or observations.shape[1:] != (s.observation_horizon, 207):
            raise ValueError("DPPO observation/latent shape mismatch")
        frozen = len(self.times) - self.dppo_settings.ft_denoising_steps
        condition = self.base_policy.condition(observations)
        chain = []
        for step, time in enumerate(self.times):
            if step < frozen:
                epsilon = self.base_policy.denoiser(
                    x, torch.full((len(x),), time, device=x.device, dtype=torch.long), condition
                )
                x = self.base_policy.reverse_step(x, epsilon, time, self.times[step + 1])
            else:
                if step == frozen:
                    chain.append(x.clone())
                indices = torch.full((len(x),), step - frozen, device=x.device, dtype=torch.long)
                mean, std = self.transition(observations, x, indices, deterministic=not explore)
                x = (
                    mean + std * torch.randn(shape, device=x.device, generator=generator)
                    if explore
                    else mean
                )
                chain.append(x.clone())
        actions = (x * self.action_scale + self.action_mean).clamp(-1, 1)
        if not bool(torch.isfinite(actions).all()) or not bool(torch.isfinite(x).all()):
            raise FloatingPointError("Nonfinite DPPO sample")
        return DppoSample(actions, torch.stack(chain, dim=1))

    @torch.no_grad()
    def sample(self, observations, *, generator=None, initial_noise=None, inference_steps=None):
        if inference_steps is not None and inference_steps != self.settings.inference_steps:
            raise ValueError("DPPO evaluation must keep the trained denoising schedule")
        return self.sample_chain(
            observations,
            generator=generator,
            initial_noise=initial_noise,
            explore=self.evaluation_exploration,
        ).actions

    def log_probability(self, observations, previous, following, indices):
        mean, std = self.transition(observations, previous, indices)
        return torch.distributions.Normal(mean, std).log_prob(following)

    @torch.no_grad()
    def chain_log_probabilities(self, observations, chains):
        return torch.stack(
            [
                self.log_probability(
                    observations,
                    chains[:, i],
                    chains[:, i + 1],
                    torch.full((len(chains),), i, device=chains.device, dtype=torch.long),
                )
                for i in range(self.dppo_settings.ft_denoising_steps)
            ],
            dim=1,
        )

    def anchor_kl(self, observations, previous, indices, durations):
        mean, std = self.transition(observations, previous, indices)
        with torch.no_grad():
            target, _ = self.transition(observations, previous, indices, use_base=True)
        return prefix_mean(0.5 * ((mean - target) / std).square(), durations).mean()


def generalized_advantage(
    rewards, values, next_values, terminated, done, durations, gamma, lam, valid=None
):
    """Time-limit bootstrapping uses the terminal observation, never a reset state.

    Gamma is per physical control step; lambda is per chunk decision. A chunk
    ends at that world's own episode/queue boundary. Tail padding is excluded.
    """
    advantage = torch.zeros_like(rewards)
    following = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        discount = gamma ** durations[t]
        delta = rewards[t] + discount * (~terminated[t]) * next_values[t] - values[t]
        following = delta + discount * lam * (~done[t]) * following
        if valid is not None:
            following = torch.where(valid[t], following, 0)
        advantage[t] = following
    return advantage, advantage + values


def checkpoint_payload(policy, *, iteration, transitions):
    return {
        "policy_family": FAMILY,
        "settings": asdict(policy.settings),
        "dppo": asdict(policy.dppo_settings),
        "policy": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
        "iteration": iteration,
        "transitions": transitions,
        "upstream_commit": UPSTREAM_COMMIT,
    }


def load_dppo(path, device):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("policy_family") != FAMILY:
        raise ValueError("Not a pedaling DPPO checkpoint")
    base = PedalingDiffusion(DiffusionSettings(**payload["settings"])).to(device)
    policy = PedalingDppo(base, DppoSettings(**payload["dppo"])).to(device)
    policy.load_state_dict(payload["policy"], strict=True)
    policy.eval()
    return policy
