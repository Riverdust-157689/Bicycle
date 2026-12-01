"""Control isolation, balance objective and performance-gated support progression."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("skrl", reason="Requires the optional training extra")

from bicycle_sim.rl.balance_curriculum import prepare_balance_resume
from bicycle_sim.rl.upper_balance_env import (
    balance_reward,
    combine_upper_commands,
    curriculum_can_advance,
    make_balance_agent,
)

CFG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/rl/upper_balance_sac.json").read_text()
)


def test_resume_promotes_only_a_fresh_qualified_checkpoint(tmp_path):
    folder = tmp_path / "stage_eval_1024"
    folder.mkdir()
    (folder / "evaluation.json").write_text(
        json.dumps({"support_strength": 0.5, "groups": [{}, {"promotion_passed": True}]})
    )
    cfg = dict(
        CFG,
        support_stage=0,
        support_strength=0.5,
        curriculum_history=[
            {"vector_steps": 1024, "support": 0.5, "evaluation_passed": True, "advanced": False}
        ],
    )
    assert not prepare_balance_resume(cfg, {"vector_steps": 1100}, tmp_path)
    assert cfg["support_strength"] == 0.5
    assert prepare_balance_resume(cfg, {"vector_steps": 1024}, tmp_path)
    assert cfg["support_stage"] == 1 and cfg["support_strength"] == 0.35
    assert not prepare_balance_resume(cfg, {"vector_steps": 1024}, tmp_path)


def test_upper_commands_preserve_legs_and_fingers_and_follow_arm_waist_order():
    full = torch.arange(70, dtype=torch.float32).reshape(2, 35)
    action = torch.zeros(2, 17)
    action[:, 0], action[:, 14], action[:, 16] = 2, -2, 0.5
    routed = combine_upper_commands(full, action, 0.3, 0.4)
    torch.testing.assert_close(routed[:, 14:32], full[:, 14:32], atol=0, rtol=0)
    torch.testing.assert_close(routed[:, 0], torch.full((2,), 0.3))
    torch.testing.assert_close(routed[:, 32], torch.full((2,), -0.4))
    torch.testing.assert_close(routed[:, 34], torch.full((2,), 0.2))
    assert routed[:, 1:14].count_nonzero() == 0
    assert routed[:, 33].count_nonzero() == 0
    torch.testing.assert_close(full, torch.arange(70, dtype=torch.float32).reshape(2, 35))


def test_reward_prefers_upright_control_and_penalizes_fall():
    actions = torch.zeros(3, 17)
    reward, terms = balance_reward(
        torch.ones(3) * 0.04,
        torch.tensor([0.0, 0.4, 0.65]),
        torch.tensor([0.0, 1.0, 2.0]),
        torch.zeros(3),
        torch.ones(3, dtype=torch.bool),
        actions,
        actions,
        torch.tensor([False, False, True]),
        CFG,
        0.02,
    )
    assert reward[0] > reward[1] > reward[2]
    assert reward[2] < -9
    torch.testing.assert_close(reward, torch.stack(list(terms.values())).sum(0))


def test_support_gate_rejects_incomplete_cohort_and_grip_loss():
    good = {
        "completed": True,
        "speed_in_band_fraction": 1.0,
        "max_abs_roll_rad": 0.04,
        "both_hands_fraction": 1.0,
        "foot_work_J": 50.0,
        "rear_work_J": 30.0,
        "seconds": 10.0,
    }
    assert not curriculum_can_advance([good] * 7, CFG)
    assert curriculum_can_advance([good] * 8, CFG)
    bad = dict(good, both_hands_fraction=0.2)
    assert not curriculum_can_advance([good] * 6 + [bad] * 2, CFG)
    coasting = dict(good, foot_work_J=0.1)
    assert not curriculum_can_advance([coasting] * 8, CFG)


def test_gentle_sac_initialization_still_learns_all_17_actions(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    env = SimpleNamespace(num_envs=2, num_observations=249, num_actions=17, device="cpu")
    cfg = dict(CFG, hidden_dims=[8, 8])
    agent = make_balance_agent(env, cfg, tmp_path, smoke=True)
    agent.init(trainer_cfg={"timesteps": 8})
    agent.set_running_mode("train")
    assert agent._random_timesteps == 0
    states = torch.randn(2, 249) * 0.1
    torch.testing.assert_close(
        agent.models["policy"].net(states), torch.zeros(2, 17), atol=0, rtol=0
    )
    assert agent.log_entropy_coefficient.exp().item() == pytest.approx(0.01)
    initial = agent.models["policy"].net[-1].weight.detach().clone()
    for step in range(8):
        with torch.no_grad():
            action = agent.act(states, timestep=step, timesteps=8)[0]
            assert action.shape == (2, 17)
            agent.record_transition(
                states=states,
                actions=action,
                rewards=torch.ones(2, 1),
                next_states=states + 0.01,
                terminated=torch.zeros(2, 1, dtype=torch.bool),
                truncated=torch.zeros(2, 1, dtype=torch.bool),
                infos={},
                timestep=step,
                timesteps=8,
            )
        agent.post_interaction(timestep=step, timesteps=8)
    assert not torch.equal(initial, agent.models["policy"].net[-1].weight)
    assert len(agent.policy_optimizer.state) > 0
