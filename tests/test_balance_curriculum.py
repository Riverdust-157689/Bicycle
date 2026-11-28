"""Withdrawing balance aid must never silently alter the teacher's road load."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim.cli.run_pedaling_load_curriculum import choose_stages, command, load_config
from bicycle_sim.cli.train_pedaling_dppo import environment_config
from bicycle_sim.rl.d_curriculum import curriculum_scales, roll_support, validate_d_config
from bicycle_sim.rl.pedaling_dppo import DppoSettings
from bicycle_sim.rl.pedaling_dppo_update import DppoTrainSettings
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

CFG = json.loads(Path("configs/rl/bicycle_d_supported_road_mpc.json").read_text())


def test_original_grouped_curriculum_uses_16_steps_and_unchanged_exploration():
    recipe = load_config(Path("configs/rl/d_pedaling_balance_grouped_curriculum.json"))
    settings = json.loads(Path(recipe["training_config"]).read_text())
    training = DppoTrainSettings(**settings["training"])
    policy = DppoSettings(**settings["policy"])
    assert training.execution_horizon == 16
    measured = json.loads(Path("configs/rl/d_pedaling_dppo_supported_road.json").read_text())[
        "policy"
    ]
    measured.update(
        arm_noise_scale=0.25, hand_noise_scale=0.025, leg_noise_scale=0.025, waist_noise_scale=0.125
    )
    assert policy == DppoSettings(**measured)
    assert [s["balance_support_scale"] for s in choose_stages([], recipe)] == [
        1,
        0.75,
        0.5,
        0.25,
        0.1,
        0,
    ]


def test_balance_ladder_keeps_full_load_and_preserves_physics_to_zero_support():
    recipe = load_config(Path("configs/rl/d_pedaling_balance_curriculum.json"))
    stages = choose_stages([], recipe)
    assert [s["balance_support_scale"] for s in stages] == [1, 0.75, 0.5, 0.25, 0.1, 0]
    reference = build_rider_model(CFG)[0]
    rotation = torch.tensor([[[1.0, 0, 0], [0, 0.98, -0.2], [0, 0.2, 0.98]]])
    torques = []
    for stage in stages:
        cfg = environment_config(
            {"environment": CFG},
            1,
            load_kind="road",
            load_scale=stage["scale"],
            phases=[0],
            balance_support_scale=stage["balance_support_scale"],
        )
        assert cfg["d_load"] == {"kind": "road", "scale": 1}
        assert cfg["wheel_ground_rolling_friction_m"] == CFG["wheel_ground_rolling_friction_m"]
        assert cfg["transmission"] == CFG["transmission"]
        assert not cfg.get("d_stationary_trainer")
        model = build_rider_model(cfg)[0]
        assert model_fingerprint(model) == model_fingerprint(reference)
        np.testing.assert_array_equal(model.dof_damping, reference.dof_damping)
        for transitions in (0, 10_000_000):
            scale, _ = curriculum_scales(transitions, cfg)
            assert scale == stage["balance_support_scale"]
        torque, _ = roll_support(rotation, torch.zeros(1, 3), scale, cfg["d_curriculum"])
        torques.append(torque)
    torch.testing.assert_close(torques[1], torques[0] * 0.75)
    assert not torques[-1].any()


def test_every_stage_command_requests_full_load_and_the_selected_support(tmp_path):
    recipe = load_config(Path("configs/rl/d_pedaling_balance_curriculum.json"))
    args = SimpleNamespace(
        device="cuda:0",
        seed=42,
        phases=[0],
        cpu_diagnostic=False,
        smoke=False,
        stage_iterations=200,
    )
    for stage in choose_stages([], recipe):
        cmd = command(args, recipe, tmp_path / "best.pt", tmp_path / "target", stage)
        assert cmd[cmd.index("--load-scale") + 1] == "1.0"
        assert (
            float(cmd[cmd.index("--balance-support-scale") + 1]) == stage["balance_support_scale"]
        )


@pytest.mark.parametrize("scale", [-0.1, 1.1, float("nan"), True])
def test_invalid_balance_override_is_rejected(scale):
    with pytest.raises(ValueError):
        validate_d_config(CFG | {"d_balance_support_scale": scale})
