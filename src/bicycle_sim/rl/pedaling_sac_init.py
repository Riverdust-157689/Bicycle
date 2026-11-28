"""Transfer an absolute-action IL actor into SAC, leaving fresh critics/replay."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def initialize_il_actor(agent, checkpoint, cfg):
    checkpoint = Path(checkpoint)
    meta = json.loads((checkpoint.parent / "run.json").read_text())
    if (
        meta.get("training_method") != "behavior_cloning"
        or meta.get("num_actions") != 35
        or meta.get("num_observations") != 207
    ):
        raise ValueError("Expected an absolute whole-body IL checkpoint")
    if not cfg.get("sac_position_mean") or cfg.get("leg_control_mode") != "direct_position":
        raise ValueError("IL transfer requires SAC action-space mean and absolute leg targets")
    source = meta["environment"]
    ignored = {
        "num_envs",
        "seed",
        "learning_rate",
        "ppo_rollouts",
        "ppo_raw_gaussian",
        "d_curriculum_start_transitions",
    }
    physical = lambda c: {
        k: v for k, v in c.items() if k not in ignored and not k.startswith("sac_")
    }
    if physical(source) != physical(cfg):
        raise ValueError("IL source and SAC environment/reward configuration differ")
    policy = agent.models["policy"]
    payload = torch.load(checkpoint, map_location=policy.device, weights_only=True)["policy"]
    policy.net.load_state_dict(
        {k.removeprefix("net."): v for k, v in payload.items() if k.startswith("net.")}, strict=True
    )
    # Exploration is a new SAC choice, not an inherited unused BC variance.
    policy.log_std.data.fill_(cfg["sac_initial_log_std"])
    with np.load(checkpoint.parent / "training_labels.npz") as a:
        observations = torch.as_tensor(a["observations"], device=policy.device, dtype=torch.float32)
    with torch.no_grad():
        wanted = policy.net(observations).clamp(-1, 1)
        actual = policy.action_mean(observations)
        error = float((actual - wanted).abs().max())
    if error > 2e-6:
        raise ValueError(f"Action mapping changed during transfer: {error}")
    return {
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "actor_only": True,
        "critics": "fresh random initialization; targets copied by SAC",
        "replay": "fresh online transitions; no imported demonstration replay",
        "deterministic_action_max_error": error,
        "initial_log_std": cfg["sac_initial_log_std"],
        "mean_mapping": "tanh(atanh(clamp(IL_action_mean, -1+1e-6, 1-1e-6)))",
        "limitation": "Mean gradients saturate if network outputs exceed the bounded action interval.",
    }
