"""SAC continuation: optimizers, entropy parameter, replay indices and all RNGs.

Physics episodes are reset on resume; this does not promise bitwise physical-trajectory replay.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch


def save_training_checkpoint(path, agent, task, vector_steps, *, smoke_only=False):
    path = Path(path)
    staging = path.with_name(path.name + ".writing")
    if path.exists():
        raise FileExistsError(path)
    staging.mkdir(parents=True, exist_ok=False)
    agent.save(str(staging / "agent.pt"))
    memory = agent.memory
    rows = memory.memory_size if memory.filled else memory.memory_index + bool(memory.env_index)
    replay = {
        "memory_size": memory.memory_size,
        "num_envs": memory.num_envs,
        "memory_index": memory.memory_index,
        "env_index": memory.env_index,
        "filled": memory.filled,
        "tensors": {name: value[:rows].detach().cpu() for name, value in memory.tensors.items()},
    }
    torch.save(replay, staging / "replay.pt")
    state = {
        "vector_steps": vector_steps,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        # skrl 1.4.2 saves the entropy optimizer, but not this parameter's value.
        "log_entropy_coefficient": agent.log_entropy_coefficient.detach().cpu(),
        "scaler": agent.scaler.state_dict() if hasattr(agent, "scaler") else None,
    }
    torch.save(state, staging / "trainer.pt")
    metadata = {
        "format_version": 1,
        "complete": True,
        "task": task,
        "vector_steps": vector_steps,
        "transitions": vector_steps * memory.num_envs,
        "smoke_only": smoke_only,
        "physics_resume": "start new episodes; algorithm state and random generators restored",
    }
    (staging / "checkpoint.json").write_text(json.dumps(metadata, indent=2) + "\n")
    staging.rename(path)


def load_training_checkpoint(path, agent, *, restore_replay=True, restore_rng=True):
    path = Path(path)
    metadata = json.loads((path / "checkpoint.json").read_text())
    if not metadata["complete"] or metadata["format_version"] != 1:
        raise ValueError("Incomplete or unsupported checkpoint")
    agent.load(str(path / "agent.pt"))
    state = torch.load(path / "trainer.pt", map_location="cpu", weights_only=False)
    with torch.no_grad():
        agent.log_entropy_coefficient.copy_(state["log_entropy_coefficient"].to(agent.device))
    agent._entropy_coefficient = agent.log_entropy_coefficient.detach().exp()
    if state["scaler"] is not None and hasattr(agent, "scaler"):
        agent.scaler.load_state_dict(state["scaler"])
    if restore_replay:
        replay = torch.load(path / "replay.pt", map_location="cpu", weights_only=True)
        memory = agent.memory
        if replay["memory_size"] != memory.memory_size or replay["num_envs"] != memory.num_envs:
            raise ValueError(
                "Resume requires the same replay capacity and parallel environment count"
            )
        for name, value in replay["tensors"].items():
            if value.shape[1:] != memory.tensors[name].shape[1:]:
                raise ValueError(f"Replay shape mismatch: {name}")
            memory.tensors[name][: len(value)].copy_(value.to(memory.device))
        memory.memory_index, memory.env_index = replay["memory_index"], replay["env_index"]
        memory.filled = replay["filled"]
    if restore_rng:
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    return metadata
