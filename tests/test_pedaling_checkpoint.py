"""Exercise real SAC updates and continuation without requiring GPU physics."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("skrl", reason="Requires the optional training extra")

from bicycle_sim.rl.skrl_agents import make_agent
from bicycle_sim.rl.training_checkpoint import load_training_checkpoint, save_training_checkpoint


def test_checkpoint_restores_replay_optimizer_entropy_and_rng(tmp_path):
    cfg = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/rl/pedaling_residual_sac.json").read_text()
    )
    cfg.update(
        hidden_dims=[8, 8],
        sac_batch_size=4,
        sac_learning_starts_transitions=2,
        sac_replay_transitions=16,
    )
    env = SimpleNamespace(num_envs=2, num_observations=5, num_actions=13, device="cpu")

    def make():
        agent = make_agent("sac", env, cfg, tmp_path)
        agent.write_interval = agent.checkpoint_interval = 0
        agent.init(trainer_cfg={"timesteps": 20})
        agent.set_running_mode("train")
        return agent

    def update(agent, step):
        obs = torch.randn(2, 5)
        with torch.no_grad():
            action = agent.act(obs, timestep=step, timesteps=20)[0]
            agent.record_transition(
                states=obs,
                actions=action,
                rewards=torch.ones(2, 1),
                next_states=obs + 0.1,
                terminated=torch.zeros(2, 1, dtype=torch.bool),
                truncated=torch.zeros(2, 1, dtype=torch.bool),
                infos={},
                timestep=step,
                timesteps=20,
            )
        agent.post_interaction(timestep=step, timesteps=20)

    first = make()
    for step in range(4):
        update(first, step)
    save_training_checkpoint(tmp_path / "checkpoint", first, cfg, 4)
    expected_rng = (random.random(), np.random.rand(), torch.rand(3))
    restored = make()
    metadata = load_training_checkpoint(tmp_path / "checkpoint", restored)
    assert metadata["vector_steps"] == 4
    assert random.random() == expected_rng[0]
    assert np.random.rand() == expected_rng[1]
    torch.testing.assert_close(torch.rand(3), expected_rng[2], atol=0, rtol=0)
    torch.testing.assert_close(first.log_entropy_coefficient, restored.log_entropy_coefficient)
    assert (
        restored.entropy_optimizer.param_groups[0]["params"][0] is restored.log_entropy_coefficient
    )
    assert restored.policy_optimizer.state_dict()["state"]
    assert restored.critic_optimizer.state_dict()["state"]
    assert restored.memory.memory_index == first.memory.memory_index
    for name in first.memory.tensors:
        torch.testing.assert_close(
            first.memory.tensors[name][:4], restored.memory.tensors[name][:4]
        )
    for name in first.models:
        for k, value in first.models[name].state_dict().items():
            torch.testing.assert_close(value, restored.models[name].state_dict()[k], atol=0, rtol=0)
    # Same restored RNG and algorithm state must produce the same next SAC update.
    load_training_checkpoint(tmp_path / "checkpoint", first)
    update(first, 4)
    load_training_checkpoint(tmp_path / "checkpoint", restored)
    update(restored, 4)
    for key, value in first.models["policy"].state_dict().items():
        torch.testing.assert_close(
            value, restored.models["policy"].state_dict()[key], atol=0, rtol=0
        )
