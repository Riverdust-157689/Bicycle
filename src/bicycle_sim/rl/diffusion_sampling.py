"""Window-start stratification; never edits expert observations or action labels."""

import hashlib
import math

import numpy as np
import torch


def deduplicate_windows(windows, arrays):
    """Exact learning examples only; preserve temporal indices and first provenance."""
    seen, keep = set(), []
    for i, (obs, actions) in enumerate(
        zip(windows["observation_indices"], windows["action_indices"], strict=True)
    ):
        fingerprint = hashlib.sha256()
        for values in (arrays["observations"][obs], arrays["actions"][actions]):
            fingerprint.update(np.ascontiguousarray(values).tobytes())
        key = fingerprint.digest()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    audit = {
        "input_windows": len(windows["anchor_indices"]),
        "unique_windows": len(keep),
        "removed_windows": len(windows["anchor_indices"]) - len(keep),
        "identity": "exact observation history and complete future action labels, SHA256",
        "provenance": "first occurrence retained; original teacher precedes corrections",
    }
    return {k: v[keep] for k, v in windows.items()}, audit


class WindowSampler:
    def __init__(
        self, windows, *, dt, device, seed, mode="uniform", acceleration_seconds=6.0, fraction=0.5
    ):
        if (
            mode
            not in ("uniform", "acceleration-balanced", "correction-balanced", "correction-floor")
            or not math.isfinite(dt)
            or dt <= 0
            or not math.isfinite(acceleration_seconds)
            or acceleration_seconds <= 0
            or not math.isfinite(fraction)
            or not 0 < fraction < 1
        ):
            raise ValueError("Invalid window sampling configuration")
        self.mode, self.fraction = mode, fraction
        self.device = device
        self.count = len(windows["anchor_indices"])
        times = torch.as_tensor(windows["source_step"], device=device) * dt
        if mode in ("correction-balanced", "correction-floor"):
            correction = torch.as_tensor(windows["episode_id"], device=device) != 0
            self.early = correction.nonzero().flatten()
            self.late = (~correction).nonzero().flatten()
        else:
            self.early = (times < acceleration_seconds).nonzero().flatten()
            self.late = (times >= acceleration_seconds).nonzero().flatten()
        if (
            not self.count
            or mode not in ("uniform", "correction-floor")
            and (not len(self.early) or not len(self.late))
        ):
            raise ValueError("Balanced sampling requires nonempty early and late windows")
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.audit = {
            "mode": mode,
            "acceleration_seconds": acceleration_seconds,
            "classification": "episode_id != 0 is correction, zero is original expert"
            if mode in ("correction-balanced", "correction-floor")
            else "window observation/action anchor time; future labels may cross boundary",
            "early_windows": len(self.early),
            "later_windows": len(self.late),
            "early_sampling_fraction": fraction
            if mode != "uniform"
            else len(self.early) / self.count,
            "seed": seed,
            "rng": "separate sampler generator; same diffusion-noise RNG across A/B",
        }

        if mode in ("correction-balanced", "correction-floor"):
            for key in (
                "acceleration_seconds",
                "early_windows",
                "later_windows",
                "early_sampling_fraction",
            ):
                self.audit.pop(key)
            self.audit.update(
                correction_windows=len(self.early),
                original_windows=len(self.late),
                correction_sampling_fraction=fraction,
            )

        self.resample_floor = (
            mode == "correction-floor" and 0 < len(self.early) / self.count < fraction
        )
        if mode == "correction-floor":
            self.audit.update(
                natural_correction_fraction=len(self.early) / self.count,
                minimum_correction_fraction=fraction,
                correction_sampling_fraction=max(fraction, len(self.early) / self.count)
                if len(self.early)
                else 0.0,
                resampling_applied=self.resample_floor,
            )

    def sample(self, batch_size):
        if self.mode == "uniform" or (self.mode == "correction-floor" and not self.resample_floor):
            return torch.randint(
                self.count, (batch_size,), device=self.device, generator=self.generator
            )
        n = (
            math.ceil(batch_size * self.fraction)
            if self.mode == "correction-floor"
            else round(batch_size * self.fraction)
        )
        if not 0 < n < batch_size:
            raise ValueError("Batch size must permit both sampling strata")
        early = self.early[
            torch.randint(len(self.early), (n,), device=self.device, generator=self.generator)
        ]
        late = self.late[
            torch.randint(
                len(self.late), (batch_size - n,), device=self.device, generator=self.generator
            )
        ]
        ids = torch.cat((early, late))
        return ids[torch.randperm(batch_size, device=self.device, generator=self.generator)]
