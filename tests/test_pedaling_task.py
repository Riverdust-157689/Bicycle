"""CPU checks of task contracts, especially stall handling and anti-rocking rewards."""

import json
from pathlib import Path

import torch

from bicycle_sim.rl.pedaling_env import advance_command_phase, pedaling_reward, residual_leg_targets

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/rl/pedaling_residual_sac.json").read_text())


def test_stalled_crank_bounds_phase_without_wrapping_at_two_pi():
    crank = torch.tensor([0.0, 2 * torch.pi + 0.1])
    phase = crank.clone()
    for _ in range(100):
        phase = advance_command_phase(phase, crank, torch.full_like(crank, 7), 0.02, 0.35, 0.15)
    torch.testing.assert_close(phase - crank, torch.full_like(crank, 0.35), atol=1e-6, rtol=0)
    moved_back = crank - 0.4
    phase = advance_command_phase(phase, moved_back, torch.full_like(crank, 7), 0.02, 0.35, 0.15)
    assert torch.all(phase <= moved_back + 0.350001)


def test_zero_residual_preserves_nominal_instead_of_joint_midpoint():
    nominal = torch.tensor([[-1.1, 1.5]])
    limits = torch.tensor([[-2.0, 2.0], [0.0, 3.0]])
    torch.testing.assert_close(
        residual_leg_targets(nominal, torch.zeros_like(nominal), limits, 0.05), nominal
    )
    changed = residual_leg_targets(nominal, torch.tensor([[10.0, -10.0]]), limits, 0.05)
    torch.testing.assert_close(changed, nominal + torch.tensor([[0.05, -0.05]]))


def test_batched_sweep_parameters_match_individual_worlds():
    crank = torch.tensor([0.0, 6.4, -0.2])
    reference = crank + 0.3
    leads = torch.tensor([0.15, 0.35, 0.9])
    actual = advance_command_phase(reference, crank, torch.ones(3) * 4, 0.02, leads, 0.15)
    for i in range(3):
        expected = advance_command_phase(reference[i], crank[i], 4, 0.02, leads[i].item(), 0.15)
        torch.testing.assert_close(actual[i], expected)
    nominal = torch.ones(3, 12) * 0.2
    actions = torch.linspace(-1, 1, 36).reshape(3, 12)
    scales = torch.tensor([0.025, 0.05, 0.1])
    limits = torch.tensor([[-2.0, 2.0]] * 12)
    targets = residual_leg_targets(nominal, actions, limits, scales[:, None])
    for i in range(3):
        torch.testing.assert_close(
            targets[i], residual_leg_targets(nominal[i], actions[i], limits, scales[i])
        )


def test_forward_progress_beats_rocking_with_same_speed_and_positive_work():
    n = 2
    actions = torch.zeros(n, 13)
    reward, terms = pedaling_reward(
        torch.ones(n) * 2,
        torch.tensor([0.06, 0.0]),
        torch.tensor([0.0, 0.1]),
        torch.ones(n, 2),
        torch.zeros(n, 2),
        torch.ones(n) * 0.05,
        torch.zeros(n),
        torch.zeros(n),
        actions,
        actions,
        CFG,
        0.02,
    )
    assert reward[0] > reward[1]
    assert terms["reverse"][1] < 0
    torch.testing.assert_close(reward, torch.stack(list(terms.values())).sum(0))


def test_foot_work_reward_is_bounded_and_stationary_speed_is_penalized():
    actions = torch.zeros(2, 13)
    reward, terms = pedaling_reward(
        torch.tensor([2.0, 0.0]),
        torch.zeros(2),
        torch.zeros(2),
        torch.ones(2, 2),
        torch.zeros(2, 2),
        torch.tensor([1e8, 1e8]),
        torch.zeros(2),
        torch.zeros(2),
        actions,
        actions,
        CFG,
        0.02,
    )
    assert reward[0] > reward[1]
    assert terms["low_speed"][1] < 0
    assert terms["foot_work"].max() <= CFG["reward_foot_work"] * 0.02 + 1e-8
