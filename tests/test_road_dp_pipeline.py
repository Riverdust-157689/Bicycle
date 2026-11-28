"""Road-only initialization must retain the revised physical load and DP actor."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from bicycle_sim.cli.run_road_dp_dppo import commands
from bicycle_sim.cli.train_pedaling_dppo import (
    environment_config,
    training_preflight,
    transfer_policy,
)
from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings, PedalingDiffusion, build_windows
from bicycle_sim.rl.pedaling_dppo import DppoSettings
from bicycle_sim.rl.rider_model import build_rider_model

CFG = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())


def test_road_bc_actor_transfers_exactly_and_retains_new_clutch_across_load_stages():
    torch.set_num_threads(1)
    s = DiffusionSettings(channels=8, embedding_dim=16)
    dp = PedalingDiffusion(s)
    obs = torch.randn(4, 207)
    actions = torch.rand(4, 35) * 2 - 1
    dp.fit_normalization(obs, actions)
    loss = dp.noise_loss(
        obs[:, None].repeat(1, 2, 1),
        actions[:, None].repeat(1, 64, 1),
        torch.zeros(4, dtype=torch.long),
        torch.randn(4, 64, 35),
    )
    loss.backward()
    assert torch.isfinite(loss)
    policy = transfer_policy(dp, DppoSettings(), "cpu")
    parity = training_preflight(dp, policy, obs[:, None].repeat(1, 2, 1))
    assert parity["optimizer_updates"] == 0
    for key in dp.state_dict():
        torch.testing.assert_close(dp.state_dict()[key], policy.base_policy.state_dict()[key])
    for scale in (0, 0.5, 1):
        cfg = environment_config(
            {"environment": CFG},
            1,
            load_kind="road",
            load_scale=scale,
            motion_reward=True,
            phases=[0],
        )
        model = build_rider_model(cfg)[0]
        assert model.neq == 0
        assert model.tendon_limited[model.tendon("chain_slip").id]
        assert cfg["transmission"] == CFG["transmission"]
        assert cfg["d_start_phases_deg"] == [0]
        assert cfg["crank_assistance_override"] == 0


def test_one_20s_episode_has_937_full_windows_without_future_padding():
    n = 1000
    data = {"episode_id": np.zeros(n), "source_step": np.arange(n)}
    windows = build_windows(data, DiffusionSettings())
    assert len(windows["anchor_indices"]) == 937
    assert windows["action_indices"][0].tolist() == list(range(64))
    assert windows["action_indices"][-1].tolist() == list(range(936, 1000))


def test_pipeline_uses_only_new_dataset_and_explicit_phase_zero_road_curriculum(tmp_path):
    jobs = commands(
        SimpleNamespace(
            output=tmp_path, seed=42, device="cuda:0", updates=20000, stage_iterations=200
        )
    )
    assert "--validation-mode" in jobs[0] and "training-fit" in jobs[0]
    assert jobs[1][jobs[1].index("--load-scale") + 1] == "1"
    assert jobs[2][jobs[2].index("--start-kind") + 1] == "road"
    assert jobs[2][jobs[2].index("--start-scale") + 1] == "1"
    for job in jobs[1:]:
        assert job[job.index("--phases") + 1] == "0"
        assert job[job.index("--checkpoint") + 1] == "best.pt"
