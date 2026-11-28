"""Foreign CUDA library precedence and preflight failure must not poison a run."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bicycle_sim import cuda_libraries


def test_current_environment_libraries_precede_foreign_paths_without_mutating_parent():
    original = {"LD_LIBRARY_PATH": "/old/python3.10/cudnn/lib:/ros/lib", "OTHER": "preserved"}
    directories = ["/venv/nvidia/cudnn/lib", "/venv/nvidia/cu13/lib"]
    updated = cuda_libraries.cuda_library_environment(original, directories)
    assert updated["LD_LIBRARY_PATH"].split(os.pathsep) == directories + [
        "/old/python3.10/cudnn/lib",
        "/ros/lib",
    ]
    assert original["LD_LIBRARY_PATH"].startswith("/old/") and updated["OTHER"] == "preserved"
    assert cuda_libraries.cuda_library_environment(updated, directories) == updated
    assert cuda_libraries.cuda_library_environment(original, []) == original


def test_discovery_uses_interpreter_package_paths_and_existing_shared_objects(
    tmp_path, monkeypatch
):
    for relative in (
        "nvidia/cudnn/lib",
        "nvidia/cu13/lib",
        "nvidia/not_a_library/lib",
        "torch/lib",
    ):
        (tmp_path / relative).mkdir(parents=True)
    for relative in ("nvidia/cudnn/lib/libcudnn.so.9", "nvidia/cu13/lib/libcublas.so.13"):
        (tmp_path / relative).touch()
    monkeypatch.setattr(cuda_libraries.sysconfig, "get_path", lambda name: str(tmp_path))
    dirs = cuda_libraries.pip_cuda_library_dirs()
    assert len(dirs) == 3
    assert str(tmp_path / "nvidia/not_a_library/lib") not in dirs
    assert str(tmp_path / "nvidia/cudnn/lib") in dirs


def test_reexec_preserves_python_module_and_each_argument(monkeypatch):
    monkeypatch.setattr(cuda_libraries.sys, "platform", "linux")
    monkeypatch.setattr(cuda_libraries, "pip_cuda_library_dirs", lambda: ["/venv/cudnn/lib"])
    monkeypatch.setenv("LD_LIBRARY_PATH", "/foreign/cudnn/lib")
    monkeypatch.setattr(
        cuda_libraries.sys, "argv", ["entry", "--output", "path with spaces", "--device", "cuda:0"]
    )
    captured = {}

    def execute(executable, args, env):
        captured.update(executable=executable, args=args, env=env)

    monkeypatch.setattr(cuda_libraries.os, "execve", execute)
    cuda_libraries.ensure_pip_cuda_libraries("bicycle_sim.cli.train_pedaling_diffusion")
    assert captured["args"] == [
        cuda_libraries.sys.executable,
        "-m",
        "bicycle_sim.cli.train_pedaling_diffusion",
        "--output",
        "path with spaces",
        "--device",
        "cuda:0",
    ]
    assert captured["env"]["LD_LIBRARY_PATH"] == "/venv/cudnn/lib:/foreign/cudnn/lib"
    assert os.environ["LD_LIBRARY_PATH"] == "/foreign/cudnn/lib"


def test_correct_path_never_enters_a_reexec_loop(monkeypatch):
    monkeypatch.setattr(cuda_libraries.sys, "platform", "linux")
    monkeypatch.setattr(cuda_libraries, "pip_cuda_library_dirs", lambda: ["/venv/cudnn/lib"])
    monkeypatch.setenv("LD_LIBRARY_PATH", "/venv/cudnn/lib:/foreign/cudnn/lib")
    monkeypatch.setattr(
        cuda_libraries.os, "execve", lambda *args: pytest.fail("re-executed correct environment")
    )
    cuda_libraries.ensure_pip_cuda_libraries("unused")


def test_cpu_preflight_does_not_claim_gpu_validation_or_change_rng():
    from bicycle_sim.rl.pedaling_diffusion import (
        DiffusionSettings,
        PedalingDiffusion,
        preflight_cuda_diffusion,
    )

    policy = PedalingDiffusion(DiffusionSettings(channels=8, embedding_dim=16))
    state = torch.get_rng_state().clone()
    result = preflight_cuda_diffusion(policy, torch.zeros(1, 2, 207), torch.zeros(1, 64, 35))
    assert not result["gpu_convolution_checked"]
    assert torch.equal(state, torch.get_rng_state())


def test_failed_forward_preflight_creates_no_training_output(tmp_path, monkeypatch):
    from bicycle_sim.cli import train_pedaling_diffusion as cli
    from bicycle_sim.rl.pedaling_diffusion import DiffusionSettings

    def fail(*args):
        raise ValueError("CUDA sublibrary preflight failed")

    monkeypatch.setattr(cli, "preflight_cuda_diffusion", fail)
    data = {
        "observations": np.zeros((8, 207), dtype=np.float32),
        "actions": np.zeros((8, 35), dtype=np.float32),
        "episode_id": np.zeros(8, dtype=int),
        "source_step": np.arange(8),
    }
    import json

    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "manifest.json").write_text(json.dumps({"dt": 0.02}))
    args = SimpleNamespace(
        dataset=dataset,
        output=tmp_path / "run",
        device="cpu",
        seed=42,
        threads=1,
        validation_samples=1,
    )
    settings = DiffusionSettings(channels=8, embedding_dim=16, prediction_horizon=8)
    with pytest.raises(ValueError, match="preflight failed"):
        cli.train(args, data, data, {}, {}, {}, settings)
    assert not args.output.exists()


def test_road_correction_entry_bootstraps_loader_before_main(tmp_path, monkeypatch):
    import runpy
    import sys

    class Bootstrapped(Exception):
        pass

    called = []

    def bootstrap(module):
        called.append(module)
        raise Bootstrapped

    monkeypatch.setattr(cuda_libraries, "ensure_pip_cuda_libraries", bootstrap)
    output = tmp_path / "never_created"
    monkeypatch.setattr(sys, "argv", ["entry", "--output", str(output)])
    with pytest.raises(Bootstrapped):
        runpy.run_module("bicycle_sim.cli.collect_road_a_corrections", run_name="__main__")
    assert called == ["bicycle_sim.cli.collect_road_a_corrections"]
    assert not output.exists()
