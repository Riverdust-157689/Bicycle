"""State-conditioned action-chunk diffusion for fixed-stand pedaling IL.

Independent PyTorch implementation of epsilon prediction and DDIM sampling.
Temporal FiLM conditioning / receding horizon follow the Diffusion Policy paper:
https://diffusion-policy.cs.columbia.edu/ . This module does not implement DPPO.
"""

import math
import time as wall_time
from collections import deque
from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bicycle_sim.rl.pedaling_il import GROUPS

FAMILY = "pedaling_diffusion_action_chunk_v1"


@dataclass(frozen=True)
class DiffusionSettings:
    observation_horizon: int = 2
    prediction_horizon: int = 64
    execution_horizon: int = 4
    diffusion_steps: int = 100
    inference_steps: int = 20
    channels: int = 64
    embedding_dim: int = 128
    observation_dim: int = 207
    action_dim: int = 35

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise ValueError("Diffusion dimensions and horizons must be positive integers")
        if (
            self.prediction_horizon < 4
            or self.prediction_horizon % 4
            or self.execution_horizon > self.prediction_horizon
        ):
            raise ValueError("Prediction horizon must be divisible by 4 and cover execution")
        if not 2 <= self.inference_steps <= self.diffusion_steps:
            raise ValueError("Need 2 <= inference steps <= diffusion steps")
        if self.channels % 8 or self.embedding_dim < 8 or self.embedding_dim % 2:
            raise ValueError("Channels must be divisible by 8; embedding size must be even >= 8")
        if self.observation_dim != 207 or self.action_dim != 35:
            raise ValueError("Pedaling uses 207 observations and 35 absolute actions")


def build_windows(arrays, settings):
    """Every anchor has all future labels; only missing past is edge-padded.

    Cut on episode identity OR a source-step gap introduced by deduplication.
    Observation index -1 is repeated only within its own contiguous segment.
    There are no synthetic future actions, boundary crossings or row shuffles.
    """
    ids, steps = arrays["episode_id"], arrays["source_step"]
    if ids.ndim != 1 or steps.shape != ids.shape or not len(ids):
        raise ValueError("Need nonempty episode identities and source steps")
    if not np.issubdtype(steps.dtype, np.integer) or np.any(steps < 0):
        raise ValueError("Source steps must be nonnegative integers")
    cuts = np.r_[0, np.flatnonzero((np.diff(ids) != 0) | (np.diff(steps) != 1)) + 1, len(ids)]
    observations, actions, anchors = [], [], []
    for start, stop in pairwise(cuts):
        for anchor in range(start, stop - settings.prediction_horizon + 1):
            if "valid_anchor" in arrays and not arrays["valid_anchor"][anchor]:
                continue
            observations.append(
                np.maximum(np.arange(anchor - settings.observation_horizon + 1, anchor + 1), start)
            )
            actions.append(np.arange(anchor, anchor + settings.prediction_horizon))
            anchors.append(anchor)
    if not anchors:
        raise ValueError("No complete continuous action chunks for requested prediction horizon")
    anchors = np.asarray(anchors, dtype=np.int64)
    return {
        "observation_indices": np.asarray(observations, dtype=np.int64),
        "action_indices": np.asarray(actions, dtype=np.int64),
        "anchor_indices": anchors,
        "episode_id": ids[anchors].copy(),
        "source_step": steps[anchors].copy(),
    }


def sequence_group_loss(predicted, target):
    """Same leg/arm/hand/waist weights as MLP, also averaged over time."""
    return (
        sum(
            (4 if name == "leg" else 1) * (predicted[..., part] - target[..., part]).square().mean()
            for name, part in GROUPS.items()
        )
        / 7
    )


class TimeEmbedding(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("frequency", torch.exp(torch.linspace(0, -math.log(10000), size // 2)))

    def forward(self, time):
        phase = time.float()[:, None] * self.frequency[None]
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


class ConditionedBlock(nn.Module):
    def __init__(self, incoming, outgoing, condition_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(incoming, outgoing, 5, padding=2)
        self.norm1 = nn.GroupNorm(8, outgoing)
        self.condition = nn.Linear(condition_dim, outgoing * 2)
        self.conv2 = nn.Conv1d(outgoing, outgoing, 5, padding=2)
        self.norm2 = nn.GroupNorm(8, outgoing)
        self.skip = nn.Conv1d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x, condition):
        scale, bias = self.condition(F.silu(condition)).chunk(2, dim=-1)
        h = self.norm1(self.conv1(x)) * (1 + scale[..., None]) + bias[..., None]
        h = F.silu(self.norm2(self.conv2(F.silu(h))))
        return self.skip(x) + h


class TemporalDenoiser(nn.Module):
    def __init__(self, settings):
        super().__init__()
        c, e = settings.channels, settings.embedding_dim
        self.condition = nn.Sequential(
            nn.Linear(settings.observation_horizon * settings.observation_dim, e),
            nn.SiLU(),
            nn.Linear(e, e),
        )
        self.time = nn.Sequential(TimeEmbedding(e), nn.Linear(e, e), nn.SiLU(), nn.Linear(e, e))
        self.input = nn.Conv1d(settings.action_dim, c, 1)
        self.encoder = ConditionedBlock(c, c, e)
        self.down1 = nn.Conv1d(c, c * 2, 4, stride=2, padding=1)
        self.middle = ConditionedBlock(c * 2, c * 2, e)
        self.down2 = nn.Conv1d(c * 2, c * 4, 4, stride=2, padding=1)
        self.bottleneck = ConditionedBlock(c * 4, c * 4, e)
        self.up2 = nn.ConvTranspose1d(c * 4, c * 2, 4, stride=2, padding=1)
        self.decode2 = ConditionedBlock(c * 4, c * 2, e)
        self.up1 = nn.ConvTranspose1d(c * 2, c, 4, stride=2, padding=1)
        self.decode1 = ConditionedBlock(c * 2, c, e)
        self.output = nn.Conv1d(c, settings.action_dim, 1)

    def forward(self, noisy_action, time, observations):
        condition = self.condition(observations.flatten(1)) + self.time(time)
        a = self.encoder(self.input(noisy_action.transpose(1, 2)), condition)
        b = self.middle(self.down1(a), condition)
        c = self.bottleneck(self.down2(b), condition)
        b = self.decode2(torch.cat((self.up2(c), b), dim=1), condition)
        a = self.decode1(torch.cat((self.up1(b), a), dim=1), condition)
        return self.output(a).transpose(1, 2)


class PedalingDiffusion(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.denoiser = TemporalDenoiser(settings)
        t = torch.linspace(
            0, settings.diffusion_steps, settings.diffusion_steps + 1, dtype=torch.float64
        )
        cumulative = torch.cos(
            ((t / settings.diffusion_steps + 0.008) / 1.008) * math.pi / 2
        ).square()
        cumulative = cumulative / cumulative[0]
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, 0).float())
        self.register_buffer("observation_mean", torch.zeros(settings.observation_dim))
        self.register_buffer("observation_scale", torch.ones(settings.observation_dim))
        self.register_buffer("action_mean", torch.zeros(settings.action_dim))
        self.register_buffer("action_scale", torch.ones(settings.action_dim))

    @torch.no_grad()
    def fit_normalization(self, observations, actions):
        self.observation_mean.copy_(observations.mean(0))
        self.observation_scale.copy_(observations.std(0, unbiased=False).clamp_min(0.05))
        # Put all training targets inside [-1,1], where x0 clipping keeps the
        # low-SNR DDIM steps stable. Expand nearly constant channels to width .1.
        lower, upper = actions.amin(0), actions.amax(0)
        self.action_mean.copy_((upper + lower) / 2)
        self.action_scale.copy_(((upper - lower) / 2).clamp_min(0.05))

    def condition(self, observations):
        return (observations - self.observation_mean) / self.observation_scale

    def noise_loss(self, observations, actions, time, noise):
        clean = (actions - self.action_mean) / self.action_scale
        alpha = self.alpha_bar[time, None, None]
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
        predicted = self.denoiser(noisy, time, self.condition(observations))
        return sequence_group_loss(predicted, noise)

    def reverse_step(self, sample, epsilon, time, previous_time):
        """DDIM eta=0; clipped x0 respects physical action bounds after scaling.

        Epsilon is recomputed after clipping so the direction remains consistent.
        No physical reward, target trajectory, IK or motor enters this sampler.
        """
        alpha = self.alpha_bar[time]
        previous = self.alpha_bar[previous_time] if previous_time >= 0 else sample.new_tensor(1.0)
        clean = (sample - (1 - alpha).sqrt() * epsilon) / alpha.sqrt()
        low, high = (
            (-1 - self.action_mean) / self.action_scale,
            (1 - self.action_mean) / self.action_scale,
        )
        low, high = low.clamp_min(-1), high.clamp_max(1)
        clean = torch.maximum(torch.minimum(clean, high), low)
        corrected = (sample - alpha.sqrt() * clean) / (1 - alpha).sqrt()
        return previous.sqrt() * clean + (1 - previous).sqrt() * corrected

    @torch.no_grad()
    def sample(self, observations, *, generator=None, initial_noise=None, inference_steps=None):
        s = self.settings
        count = s.inference_steps if inference_steps is None else inference_steps
        if not 2 <= count <= s.diffusion_steps:
            raise ValueError("Invalid DDIM sampling step count")
        shape = (len(observations), s.prediction_horizon, s.action_dim)
        x = (
            torch.randn(shape, device=observations.device, generator=generator)
            if initial_noise is None
            else initial_noise.clone()
        )
        if x.shape != shape or observations.shape[1:] != (s.observation_horizon, s.observation_dim):
            raise ValueError("Diffusion sampling shape mismatch")
        condition = self.condition(observations)
        times = torch.linspace(s.diffusion_steps - 1, 0, count).round().long().tolist()
        for index, time in enumerate(times):
            batch_time = torch.full((len(x),), time, device=x.device, dtype=torch.long)
            epsilon = self.denoiser(x, batch_time, condition)
            x = self.reverse_step(x, epsilon, time, times[index + 1] if index + 1 < count else -1)
        return (x * self.action_scale + self.action_mean).clamp(-1, 1)


def preflight_cuda_diffusion(policy, observations, actions):
    """Exercise real forward/backward before run creation, preserving RNG and weights."""
    from bicycle_sim.cuda_libraries import probe_cudnn_libraries

    device = observations.device
    if device.type != "cuda":
        return {"device": str(device), "gpu_convolution_checked": False}
    try:
        report = probe_cudnn_libraries()
        index = device.index if device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[index]):
            noise = torch.randn_like(actions)
            time = torch.zeros(len(observations), dtype=torch.long, device=device)
            loss = policy.noise_loss(observations, actions, time, noise)
            gradients = torch.autograd.grad(loss, tuple(policy.parameters()))
            torch.cuda.synchronize(device)
            if not bool(torch.isfinite(loss)) or not all(
                bool(torch.isfinite(g).all()) for g in gradients
            ):
                raise FloatingPointError("Nonfinite preflight loss/gradient")
        return {**report, "device": str(device), "gpu_convolution_checked": True}
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        raise ValueError(
            f"CUDA diffusion forward/backward preflight failed before output creation: {exc}"
        ) from exc


def load_diffusion(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("policy_family") != FAMILY:
        raise ValueError("Not a pedaling diffusion checkpoint")
    policy = PedalingDiffusion(DiffusionSettings(**checkpoint["settings"])).to(device)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    return policy


class DiffusionController:
    """History advances at every environment step, even while consuming a chunk."""

    def __init__(self, policy, *, seed=42, execution_horizon=None, inference_steps=None):
        self.policy = policy
        self.seed = seed
        self.execution_horizon = (
            policy.settings.execution_horizon if execution_horizon is None else execution_horizon
        )
        self.inference_steps = (
            policy.settings.inference_steps if inference_steps is None else inference_steps
        )
        if not 1 <= self.execution_horizon <= policy.settings.prediction_horizon:
            raise ValueError("Invalid execution horizon")
        if not 2 <= self.inference_steps <= policy.settings.diffusion_steps:
            raise ValueError("Invalid diffusion inference steps")
        self.generator = torch.Generator(device=policy.action_mean.device).manual_seed(seed)
        self.reset()

    def reset(self):
        self.generator.manual_seed(self.seed)
        self.history = deque(maxlen=self.policy.settings.observation_horizon)
        self.pending = deque()
        self.sampled_chunks = 0
        self.sampling_seconds = 0.0
        self.last_chunk = self.last_noise = None

    @torch.no_grad()
    def action(self, observation):
        if observation.shape != (1, self.policy.settings.observation_dim):
            raise ValueError("Single-world 207-feature observations required")
        self.history.append(observation.clone())
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(observation.clone())
        if not self.pending:
            started = wall_time.monotonic()
            self.last_noise = torch.randn(
                (1, self.policy.settings.prediction_horizon, 35),
                device=observation.device,
                generator=self.generator,
            )
            chunk = self.policy.sample(
                torch.stack(tuple(self.history), dim=1),
                generator=self.generator,
                initial_noise=self.last_noise,
                inference_steps=self.inference_steps,
            )
            if not bool(torch.isfinite(chunk).all()):
                raise FloatingPointError("Nonfinite diffusion action chunk")
            self.last_chunk = chunk.clone()
            self.sampling_seconds += wall_time.monotonic() - started
            self.pending.extend(chunk[:, i] for i in range(self.execution_horizon))
            self.sampled_chunks += 1
        return self.pending.popleft().clone()
