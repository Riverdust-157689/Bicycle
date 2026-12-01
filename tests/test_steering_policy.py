"""Coordinate invariance, neural-only deployment and frozen BC/SAC parameter isolation."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from bicycle_sim.rl.steering_policy import (
    FEATURES,
    OddBalanceNet,
    SteeringPolicy,
    balance_teacher,
    heading_geometry,
    load_deployment,
    make_steering_agent,
    save_deployment,
)

CFG = json.loads(
    (
        Path(__file__).resolve().parents[1] / "configs/rl/upper_steering_residual_sac.json"
    ).read_text()
)


def test_heading_and_lateral_geometry_are_invariant_under_scene_rotation():
    angle = torch.tensor(0.7)
    Q = torch.tensor([[angle.cos(), -angle.sin(), 0], [angle.sin(), angle.cos(), 0], [0, 0, 1.0]])
    yaw = torch.tensor(0.2)
    R = torch.tensor([[[yaw.cos(), -yaw.sin(), 0], [yaw.sin(), yaw.cos(), 0], [0, 0, 1.0]]])
    p = torch.tensor([[2.0, 0.4, 0]])
    origin = torch.zeros_like(p)
    forward = torch.tensor([[1.0, 0, 0]])
    error, lateral = heading_geometry(R, p, origin, forward)
    torch.testing.assert_close(error, torch.tensor([-0.2]))
    torch.testing.assert_close(lateral, torch.tensor([0.4]))
    rotated = heading_geometry(Q[None] @ R, p @ Q.T, origin, forward @ Q.T)
    torch.testing.assert_close(rotated[0], error)
    torch.testing.assert_close(rotated[1], lateral)


def test_cloned_network_is_odd_and_zero_at_zero_inputs():
    model = OddBalanceNet([8, 8])
    x = torch.randn(20, 2)
    torch.testing.assert_close(model(x), -model(-x), atol=0, rtol=0)
    torch.testing.assert_close(model(torch.zeros(1, 2)), torch.zeros(1, 1), atol=0, rtol=0)


def test_teacher_bounds_and_units():
    u = balance_teacher(torch.tensor([0.01, -0.01, 1.0]), torch.zeros(3))
    torch.testing.assert_close(u, torch.tensor([-0.375, 0.375, -1.0]))


def test_deployment_is_neural_and_checkpoint_roundtrip_is_exact(tmp_path, monkeypatch):
    cfg = dict(CFG, hidden_dims=[8, 8], bc_hidden_dims=[8, 8])
    policy = SteeringPolicy("cpu", cfg)
    states = torch.randn(5, len(FEATURES))

    def forbidden(*args, **kwargs):
        raise AssertionError("Neural inference called analytic teacher")

    monkeypatch.setattr("bicycle_sim.rl.steering_policy.balance_teacher", forbidden)
    original = policy.net(states).tanh()
    save_deployment(
        tmp_path / "upper.pt", policy, cfg, [str(i) for i in range(17)], [1.0] * 14 + [0.0] * 3
    )
    restored, metadata = load_deployment(tmp_path / "upper.pt")
    torch.testing.assert_close(restored.net(states).tanh(), original, atol=0, rtol=0)
    assert not metadata["uses_analytic_balance_feedback"]


def test_sac_updates_residual_and_preserves_the_pretrained_base(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = dict(CFG, hidden_dims=[8, 8], bc_hidden_dims=[8, 8])
    base = OddBalanceNet([8, 8]).state_dict()
    env = SimpleNamespace(num_envs=2, num_observations=len(FEATURES), num_actions=1, device="cpu")
    agent = make_steering_agent(env, cfg, tmp_path, base, smoke=True)
    agent.init(trainer_cfg={"timesteps": 8})
    agent.set_running_mode("train")
    before = {k: v.clone() for k, v in agent.policy.net.residual.state_dict().items()}
    state = torch.randn(2, len(FEATURES)) * 0.1
    for step in range(8):
        with torch.no_grad():
            action = agent.act(state, timestep=step, timesteps=8)[0]
            agent.record_transition(
                states=state,
                actions=action,
                rewards=torch.ones(2, 1),
                next_states=state + 0.01,
                terminated=torch.zeros(2, 1, dtype=torch.bool),
                truncated=torch.zeros(2, 1, dtype=torch.bool),
                infos={},
                timestep=step,
                timesteps=8,
            )
        agent.post_interaction(timestep=step, timesteps=8)
    assert any(
        not torch.equal(v, before[k]) for k, v in agent.policy.net.residual.state_dict().items()
    )
    assert all(torch.equal(v, base[k]) for k, v in agent.policy.net.base.state_dict().items())
    assert all(not p.requires_grad for p in agent.policy.net.base.parameters())


def test_heading_residual_is_zero_without_course_errors_and_odd_after_learning():
    from bicycle_sim.rl.steering_policy import OddHeadingResidual

    model = OddHeadingResidual([8, 8], [6, 7, 9])
    with torch.no_grad():
        model.network[-1].weight.normal_()
        model.network[-1].bias.fill_(0.7)
    states = torch.randn(5, len(FEATURES))
    states[:, [6, 7, 9]] = 0
    torch.testing.assert_close(model(states), torch.zeros(5, 1), atol=0, rtol=0)
    states[:, [6, 7, 9]] = torch.randn(5, 3)
    mirrored = states.clone()
    mirrored[:, [6, 7, 9]] *= -1
    torch.testing.assert_close(model(states), -model(mirrored), atol=0, rtol=0)
