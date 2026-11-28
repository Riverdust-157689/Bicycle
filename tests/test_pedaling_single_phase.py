"""One chosen startup phase is a scoped task, not an all-phase generalization claim."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim.cli import run_pedaling_load_curriculum as cli
from bicycle_sim.cli.train_pedaling_dppo import environment_config
from bicycle_sim.control.pedaling_startup import (
    configured_start_phases,
    evaluation_noise_seeds,
    evaluation_world_count,
)
from bicycle_sim.rl.pedaling_load_curriculum import probe_passes, stage_gate


def source_config():
    return json.loads(Path("configs/rl/bicycle_d_stationary_trainer_absolute_ppo.json").read_text())


@pytest.mark.parametrize("phases", [[], [0, 0], [360], [-1], [float("nan")], [True]])
def test_invalid_start_scopes_fail_before_training(phases):
    with pytest.raises(ValueError):
        environment_config({"environment": source_config()}, 24, phases=phases)


def test_defaults_preserve_six_phases_and_one_phase_uses_independent_repeat_streams():
    cfg = source_config()
    assert configured_start_phases(cfg) == (0, 60, 120, 180, 240, 300)
    assert evaluation_world_count(cfg) == 6
    assert evaluation_noise_seeds(42, 6, 6) == [42] * 6
    one = environment_config({"environment": cfg}, 24, phases=[0])
    assert configured_start_phases(one) == (0,) and evaluation_world_count(one) == 3
    assert len(set(evaluation_noise_seeds(42, 1, 3) + evaluation_noise_seeds(43, 1, 3))) == 6
    assert "d_start_phases_deg" not in cfg


@pytest.mark.parametrize("phase", [0, 45.5, 300])
def test_native_resets_never_cycle_outside_selected_single_start(phase):
    from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
    from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand
    from bicycle_sim.rl.rider_model import build_rider_model

    cfg = environment_config({"environment": source_config()}, 1, phases=[phase])
    env = NativePedalingIlEnv(cfg, build_rider_model(cfg))
    wrapper = PedalingDppoStand(env, backend="native")
    assert len(wrapper.initialization) == 1
    for _ in range(7):
        observation = wrapper.reset(torch.tensor([0]))
        assert observation.shape == (1, 207) and not env.v.any()
        assert wrapper.phase_index.item() == 0
        assert float(wrapper.phase_values[wrapper.phase_index][0]) == phase
        assert float(env.q[0, env.crank_q]) == pytest.approx(np.deg2rad(phase), abs=1e-6)


def result(passed):
    return {
        "task_stage": "stationary_pedaling",
        "episodes": [
            {
                "phase_deg": 0,
                "survived_horizon": True,
                "whole_horizon_passed": True,
                "backward_crank_turns": 0.05,
                "startup_protocol": {
                    "qualified_demonstration": i < passed,
                    "forward_rotation_fraction": 0.98,
                },
            }
            for i in range(3)
        ],
    }


def test_single_phase_promotion_and_probe_thresholds_scale_to_repeat_count():
    assert not stage_gate(result(2))["passed"]
    assert stage_gate(result(3))["passed"]
    assert stage_gate(result(3))["required_count"] == 3
    assert probe_passes(result(2))["passed"]
    assert probe_passes(result(2))["required_count"] == 2
    assert not stage_gate({"episodes": []})["passed"]


def test_explicit_known_load_branch_skips_earlier_levels_and_propagates_phase(tmp_path):
    cfg = cli.load_config(Path("configs/rl/d_pedaling_load_curriculum.json"))
    stages = cli.choose_stages([], cfg, {"kind": "trainer", "scale": 0.5})
    assert [(s["kind"], s["scale"]) for s in stages[:3]] == [
        ("trainer", 0.5),
        ("trainer", 0.75),
        ("trainer", 1),
    ]
    assert stages[3] == {"kind": "road", "scale": 0, "require_speed": False}
    args = SimpleNamespace(
        device="cuda:0",
        seed=42,
        phases=[0],
        cpu_diagnostic=False,
        smoke=False,
        stage_iterations=None,
    )
    cmd = cli.command(
        args, cfg, tmp_path / "source/checkpoint_0030.pt", tmp_path / "out", stages[0]
    )
    assert cmd[cmd.index("--phases") + 1] == "0"
    assert cmd[cmd.index("--load-scale") + 1] == "0.5"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_single_phase_partial_resets_keep_selected_phase_and_other_worlds():
    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.pedaling_dppo_rollout import PedalingDppoStand
    from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

    cfg = environment_config({"environment": source_config()}, 3, phases=[0])
    with shared_cuda_stream("cuda:0"):
        env = RiderGpuEnv(cfg, device="cuda:0")
        wrapper = PedalingDppoStand(env)
        wrapper.reset(torch.arange(3, device="cuda:0"))
        assert wrapper.phase_index.tolist() == [0, 0, 0] and not env.v.any()
        q = env.q[1:].clone()
        wrapper.reset(torch.tensor([0], device="cuda:0"))
        torch.testing.assert_close(env.q[1:], q, atol=0, rtol=0)
        assert float(env.q[0, env.crank_q]) == 0
