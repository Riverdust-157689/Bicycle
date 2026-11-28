"""Training continuation across fresh real episodes, with physical reference binding."""

from pathlib import Path

import torch

from bicycle_sim.tracking.reference import FAMILY, digest


def read_checkpoint(path):
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("family") != FAMILY:
        raise ValueError("Unknown tracker checkpoint family")
    return payload


def validate_resume(payload, cfg, manifest, reference_path):
    if payload["reference_sha256"] != manifest["reference_sha256"] or payload[
        "reference_manifest_sha256"
    ] != digest(Path(reference_path) / "reference.json"):
        raise ValueError("Resume reference/physics changed; start a new experiment")
    # These changes have explicit continuation semantics; everything else must match.
    mutable = {
        "budget_seconds",
        "max_vector_steps",
        "log_interval",
        "save_interval",
        "evaluation_interval",
        "imagination_horizon",
    }
    old = {k: v for k, v in payload["settings"].items() if k not in mutable}
    new = {k: v for k, v in cfg.items() if k not in mutable}
    if old != new:
        different = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        raise ValueError(
            f"Resume settings differ: {different}; keep network, physics and recipe unchanged"
        )


def rng_state(generator, device):
    return {
        "generator": generator.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_device": torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
    }


def restore_rng(state, generator, device):
    generator.set_state(state["generator"].cpu())
    torch.set_rng_state(state["torch_cpu"].cpu())
    if device.startswith("cuda") and state["torch_device"] is not None:
        torch.cuda.set_rng_state(state["torch_device"].cpu(), device)


def atomic_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
