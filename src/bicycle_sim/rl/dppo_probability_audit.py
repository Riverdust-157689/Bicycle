"""Frozen-policy likelihood audits; no optimization and no physical simulation."""

import hashlib
from contextlib import contextmanager
from unittest.mock import patch

import torch

from bicycle_sim.rl.pedaling_dppo import prefix_mean
from bicycle_sim.rl.whole_body import ARM, HAND, LEG, WAIST

GROUPS = {"arm": ARM, "hand": HAND, "leg": LEG, "waist": WAIST}


def state_digest(policy):
    h = hashlib.sha256()
    for name, value in policy.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def density(mean, std, following):
    return torch.distributions.Normal(mean, std).log_prob(following)


@torch.no_grad()
def capture(policy, observations, seed):
    """Trace Gaussians used by the REAL sampler, then run the REAL old-logp path."""
    original = policy.transition
    parameters = []

    def traced(*args, **kwargs):
        mean, std = original(*args, **kwargs)
        parameters.append((mean.clone(), std.expand_as(mean).clone()))
        return mean, std

    with patch.object(policy, "transition", side_effect=traced):
        sample = policy.sample_chain(
            observations,
            generator=torch.Generator(device=observations.device).manual_seed(seed),
            explore=True,
        )
    means, stds = (torch.stack([p[i] for p in parameters], dim=1) for i in range(2))
    old = policy.chain_log_probabilities(observations, sample.chains)
    n, k = old.shape[:2]
    rows = torch.arange(n, device=observations.device).repeat_interleave(k)
    indices = torch.arange(k, device=observations.device).repeat(n)
    return {
        "observations": observations[rows].clone(),
        "indices": indices,
        "previous": sample.chains[rows, indices].clone(),
        "following": sample.chains[rows, indices + 1].clone(),
        "old_log_probs": old[rows, indices].clone(),
        "reference_mean": means[rows, indices].clone(),
        "reference_std": stds[rows, indices].clone(),
        "durations": torch.full(
            (n * k,),
            policy.settings.execution_horizon,
            device=observations.device,
            dtype=torch.long,
        ),
    }


def compare(
    old,
    new,
    durations,
    mean=None,
    std=None,
    reference_mean=None,
    reference_std=None,
    following=None,
):
    """Use the training surrogate reduction, not a full-chunk joint likelihood."""
    log_ratio = prefix_mean(new, durations) - prefix_mean(old, durations)
    ratio = log_ratio.clamp(-20, 20).exp()
    result = {
        "samples": len(old),
        "finite": bool(torch.isfinite(new).all()),
        "max_abs_log_prob_error": float((new - old).abs().max()),
        "max_abs_log_ratio": float(log_ratio.abs().max()),
        "mean_ratio": float(ratio.mean()),
        "clip_fraction": {
            str(e): float(((ratio - 1).abs() > e).float().mean()) for e in (0.001, 0.003, 0.01, 0.1)
        },
        "groups": {},
    }
    for group, part in GROUPS.items():
        delta = prefix_mean(new[..., part], durations) - prefix_mean(old[..., part], durations)
        item = {
            "max_abs_log_ratio": float(delta.abs().max()),
            "clip_fraction_0_001": float(((delta.exp() - 1).abs() > 0.001).float().mean()),
        }
        if mean is not None:
            error = mean[..., part] - reference_mean[..., part]
            mask = torch.arange(error.shape[1], device=error.device)[None] < durations[:, None]
            selected = error[mask]
            standardized = (error / reference_std[..., part])[mask]
            item.update(
                mean_max_abs_error=float(selected.abs().max()),
                mean_rms_error=float(selected.square().mean().sqrt()),
                mean_rms_error_in_std_units=float(standardized.square().mean().sqrt()),
                std_max_abs_error=float((std[..., part] - reference_std[..., part]).abs().max()),
            )
        result["groups"][group] = item
    if mean is not None:
        # Recompute ONLY the Gaussian arithmetic/reduction in float64. This
        # does not turn the denoiser into a float64 network.
        a = density(reference_mean.double(), reference_std.double(), following.double())
        b = density(mean.double(), std.double(), following.double())
        delta = prefix_mean(b, durations) - prefix_mean(a, durations)
        result["float64_density_clip_fraction_0_001"] = float(
            ((delta.exp() - 1).abs() > 0.001).double().mean()
        )
    return result


def layouts(indices, capture_batch_size, minibatch_size, seed):
    """Separate effects of batch size and mixing denoising times."""
    device, total = indices.device, len(indices)
    order = torch.randperm(total, generator=torch.Generator().manual_seed(seed)).to(device)
    by_time = [(indices == i).nonzero().flatten() for i in indices.unique().tolist()]
    homogeneous = [
        ids.repeat((minibatch_size + len(ids) - 1) // len(ids))[:minibatch_size] for ids in by_time
    ]
    mixed = order.repeat((minibatch_size + total - 1) // total)[:minibatch_size]
    return {
        "same_batch_same_time": by_time,
        "same_size_mixed_time": list(order.split(capture_batch_size)),
        "large_batch_same_time": homogeneous,
        "large_batch_mixed_time": [mixed],
    }


@contextmanager
def forward_gradients(policy, enabled):
    """Match training's grad-enabled forward, without backward or updates."""
    parameters = list(policy.actor_ft.parameters())
    original = [p.requires_grad for p in parameters]
    try:
        if enabled:
            policy.actor_ft.requires_grad_(True)
        with torch.set_grad_enabled(enabled):
            yield
    finally:
        for parameter, value in zip(parameters, original):
            parameter.requires_grad_(value)


@torch.no_grad()
def recompute(policy, captured, batches, *, grad_enabled=False):
    means, stds, probabilities, ids = [], [], [], []
    cpu_rng = torch.random.get_rng_state().clone()
    device = captured["observations"].device
    gpu_rng = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    with forward_gradients(policy, grad_enabled):
        for chosen in batches:
            mean, std = policy.transition(
                captured["observations"][chosen],
                captured["previous"][chosen],
                captured["indices"][chosen],
            )
            means.append(mean.detach())
            stds.append(std.expand_as(mean).detach())
            probabilities.append(density(mean, std, captured["following"][chosen]).detach())
            ids.append(chosen)
    ids = torch.cat(ids)
    result = compare(
        captured["old_log_probs"][ids],
        torch.cat(probabilities),
        captured["durations"][ids],
        mean=torch.cat(means),
        std=torch.cat(stds),
        reference_mean=captured["reference_mean"][ids],
        reference_std=captured["reference_std"][ids],
        following=captured["following"][ids],
    )
    result["recompute_rng_unchanged"] = bool(torch.equal(cpu_rng, torch.random.get_rng_state()))
    result["autograd_forward_enabled"] = grad_enabled
    if gpu_rng is not None:
        result["recompute_rng_unchanged"] &= bool(
            torch.equal(gpu_rng, torch.cuda.get_rng_state(device))
        )
    return result


class ObservationReplay:
    """Synthetic boundaries over recorded observations; NO physics or task score."""

    def __init__(self, history):
        self.history = history
        self.num_envs, self.device, self.dt = len(history), history.device, 0.02
        self.clock = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.needs_reset = torch.zeros_like(self.clock, dtype=torch.bool)

    def reset(self, ids):
        self.clock[ids] = 0
        self.needs_reset[ids] = False
        return self.history[:, -1].clone()

    def step(self, action):
        if bool(self.needs_reset.any()):
            raise RuntimeError("Replay stepped a finished world")
        self.clock += 1
        done = torch.zeros_like(self.needs_reset)
        done[0] = self.clock[0] >= 3
        self.needs_reset |= done
        return (
            self.history[:, -1].clone(),
            torch.zeros(self.num_envs, device=self.device),
            done,
            torch.zeros_like(done),
            {
                "episode_seconds": self.clock * self.dt,
                "net_crank_turns": torch.zeros(self.num_envs, device=self.device),
                "contact_constraint_failure": done,
            },
        )


@torch.no_grad()
def storage_replay(policy, history, seed, minibatch_size):
    """Exercise the actual collector, padding mask and update indexing without an optimizer."""
    from bicycle_sim.rl.pedaling_dppo_rollout import ChunkCollector

    collector = ChunkCollector(ObservationReplay(history), policy, seed=seed, gamma=0.999)
    batch, _ = collector.collect(1)
    mask = batch["valid"].flatten()
    flat = {k: v.flatten(0, 1)[mask] for k, v in batch.items()}
    n, k = len(flat["durations"]), policy.dppo_settings.ft_denoising_steps
    order = torch.randperm(n * k, generator=torch.Generator().manual_seed(seed)).to(history.device)
    old, new, durations = [], [], []
    with forward_gradients(policy, True):
        for chosen in order.split(minibatch_size):
            rows, indices = chosen // k, chosen % k
            old.append(flat["old_log_probs"][rows, indices])
            new.append(
                policy.log_probability(
                    flat["observations"][rows],
                    flat["chains"][rows, indices],
                    flat["chains"][rows, indices + 1],
                    indices,
                ).detach()
            )
            durations.append(flat["durations"][rows])
    result = compare(torch.cat(old), torch.cat(new), torch.cat(durations))
    result.update(
        physical_simulation=False,
        synthetic_episode_boundaries=True,
        autograd_forward_enabled=True,
        padded_positions=int((~batch["valid"]).sum()),
        valid_decisions=n,
        control_steps_replayed=collector.transitions,
    )
    return result
