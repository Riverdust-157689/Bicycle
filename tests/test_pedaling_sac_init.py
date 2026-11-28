"""IL-to-SAC transfer preserves the bounded action mean and updates on CPU."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box

from bicycle_sim.rl.pedaling_sac_init import initialize_il_actor
from bicycle_sim.rl.skrl_agents import Policy, SquashedPolicy, deterministic_actions, make_agent


@pytest.fixture
def transfer(tmp_path):
    torch.set_num_threads(1)
    cfg = json.loads(Path("configs/rl/bicycle_d_stationary_trainer_il_sac.json").read_text())
    source_cfg = {k: v for k, v in cfg.items() if not k.startswith("sac_")}
    source = tmp_path / "il"
    source.mkdir()
    obs = Box(-np.inf, np.inf, (207,), np.float32)
    act = Box(-1, 1, (35,), np.float32)
    il = Policy(obs, act, "cpu", cfg["hidden_dims"], raw_gaussian=True)
    with torch.no_grad():
        il.net[-1].weight.zero_()
        il.net[-1].bias.copy_(torch.linspace(-1.2, 1.2, 35))
    torch.save({"policy": il.state_dict()}, source / "final.pt")
    (source / "run.json").write_text(
        json.dumps(
            {
                "training_method": "behavior_cloning",
                "num_actions": 35,
                "num_observations": 207,
                "environment": source_cfg,
            }
        )
    )
    states = torch.randn(20, 207) * 0.05
    np.savez_compressed(source / "training_labels.npz", observations=states.numpy())
    env = SimpleNamespace(num_envs=4, num_actions=35, num_observations=207, device="cpu")
    agent = make_agent("sac", env, cfg, tmp_path / "sac", smoke=True)
    agent.init(trainer_cfg={"timesteps": 40})
    return cfg, source, il, states, agent


def test_transfer_preserves_mean_and_leaves_critics_untouched(transfer):
    cfg, source, il, states, agent = transfer
    critics = copy.deepcopy(agent.models["critic_1"].state_dict())
    report = initialize_il_actor(agent, source / "final.pt", cfg)
    expected = il.net(states).clamp(-1, 1)
    actual = deterministic_actions(agent.policy, states, "sac")
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)
    assert report["deterministic_action_max_error"] < 2e-6
    assert agent._random_timesteps == 0
    assert agent._learn_entropy is False
    assert float(agent.policy.log_std.detach().max()) == pytest.approx(-6.0)
    for k, v in critics.items():
        torch.testing.assert_close(agent.critic_1.state_dict()[k], v, rtol=0, atol=0)
    actions, log_prob, outputs = agent.policy.act({"states": states})
    assert torch.isfinite(log_prob).all()
    assert actions.abs().max() <= 1
    torch.testing.assert_close(outputs["mean_actions"], actual, atol=2e-6, rtol=0)
    assert all(p.requires_grad for p in agent.policy.net.parameters())


def test_warm_actor_can_receive_real_sac_optimizer_updates(transfer):
    cfg, source, _il, states, agent = transfer
    initialize_il_actor(agent, source / "final.pt", cfg)
    before = [p.detach().clone() for p in agent.policy.net.parameters()]
    agent.set_running_mode("train")
    obs = states[:4]
    for i in range(32):
        agent.pre_interaction(timestep=i, timesteps=40)
        with torch.no_grad():
            actions, _, _ = agent.act(obs, timestep=i, timesteps=40)
            nxt = torch.randn_like(obs) * 0.05
            agent.record_transition(
                states=obs,
                actions=actions,
                rewards=torch.ones(4, 1) * 0.02,
                next_states=nxt,
                terminated=torch.zeros(4, 1, dtype=torch.bool),
                truncated=torch.zeros(4, 1, dtype=torch.bool),
                infos={},
                timestep=i,
                timesteps=40,
            )
        agent.post_interaction(timestep=i, timesteps=40)
        obs = nxt
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.policy.net.parameters()))
    assert all(torch.isfinite(p).all() for p in agent.policy.parameters())


def test_transfer_rejects_different_physics_or_mapping(transfer):
    cfg, source, _il, _states, agent = transfer
    bad = copy.deepcopy(cfg)
    bad["direct_leg_target_rate_rad_s"] = 3.0
    with pytest.raises(ValueError, match="configuration differ"):
        initialize_il_actor(agent, source / "final.pt", bad)
    bad = copy.deepcopy(cfg)
    bad["sac_position_mean"] = False
    with pytest.raises(ValueError, match="action-space mean"):
        initialize_il_actor(agent, source / "final.pt", bad)


def test_legacy_sac_deterministic_mean_remains_tanh():
    p = SquashedPolicy(207, 35, "cpu", [16])
    states = torch.randn(3, 207) * 0.05
    torch.testing.assert_close(deterministic_actions(p, states, "sac"), torch.tanh(p.net(states)))
