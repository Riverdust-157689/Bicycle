"""Independently check the initial pilot artifacts and full-state GPU continuation."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("tmp/pedaling_sac_pilot"))
    parser.add_argument("--baseline", type=Path, default=Path("tmp/pedaling_bc_baseline_v2"))
    parser.add_argument("--resume", type=Path, default=Path("tmp/pedaling_sac_resume_check"))
    args = parser.parse_args()
    run = read(args.pilot / "run.json")
    result = read(args.pilot / "results.json")
    resumed = read(args.resume / "results.json")
    trained_eval = read(args.pilot / "evaluation.json")
    baseline = read(args.baseline / "evaluation.json")
    for p in [args.pilot, args.resume]:
        for name in ["agent.pt", "replay.pt", "trainer.pt", "checkpoint.json"]:
            assert (p / "final" / name).is_file()
        assert read(p / "final/checkpoint.json")["complete"]
    assert result["completed"] and result["policy_updated"] and not result["smoke_only"]
    assert resumed["completed"] and resumed["policy_updated"]
    assert resumed["vector_steps"] > result["vector_steps"]
    assert result["new_transitions"] == 8192
    for path, digest in run["sha256"].items():
        if Path(path).parent == Path(run["task"]["bc_model_dir"]):
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    model = mujoco.MjModel.from_xml_path(str(args.pilot / "model.xml"))
    assert model.neq == 0
    assert model.joint("bike_root").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.geom("ground").id >= 0
    motor = model.actuator("crank_drive").id
    frames = read(args.pilot / "trajectory_env0.json")
    assert len(frames) == round(run["task"]["episode_seconds"] / 0.02)
    assert np.max(np.abs(np.asarray([f["ctrl"] for f in frames])[:, motor])) == 0
    assert np.isfinite(np.asarray([f["qpos"] + f["qvel"] for f in frames])).all()
    first = torch.load(args.pilot / "final/agent.pt", map_location="cpu", weights_only=False)
    later = torch.load(args.resume / "final/agent.pt", map_location="cpu", weights_only=False)
    steps = []
    for checkpoint in [first, later]:
        state = checkpoint["policy_optimizer"]["state"]
        steps.append(int(next(iter(state.values()))["step"]))
        assert all(torch.isfinite(value).all() for value in checkpoint["policy"].values())
    additional_steps = resumed["vector_steps"] - result["vector_steps"]
    assert steps[1] - steps[0] == additional_steps
    replay_before = torch.load(
        args.pilot / "final/replay.pt", map_location="cpu", weights_only=True
    )
    replay_after = torch.load(
        args.resume / "final/replay.pt", map_location="cpu", weights_only=True
    )
    assert replay_before["memory_index"] == result["vector_steps"]
    assert replay_after["memory_index"] == resumed["vector_steps"]
    for name, value in replay_before["tensors"].items():
        torch.testing.assert_close(
            value, replay_after["tensors"][name][: len(value)], atol=0, rtol=0
        )
    for report in [trained_eval, baseline]:
        assert report["episodes"] == run["task"]["num_envs"]
        assert report["time_limit_count"] == report["episodes"]
        assert not report["autonomous_balance"]
        assert all(n == 0 for n in report["failure_counts"].values())
    keys = [
        "mean_forward_speed",
        "mean_crank_net_turns",
        "mean_foot_net_work_J",
        "mean_rear_drive_work_J",
        "mean_foot_contact_fraction",
        "mean_speed_in_band_fraction",
    ]
    validation = {
        "interface_and_resume_passed": True,
        "loaded_pedaling_passed": trained_eval["qualified_successes"] == trained_eval["episodes"],
        "autonomous_balance_evaluated": False,
        "policy_optimizer_steps_before_after_resume": steps,
        "replay_prefix_preserved": True,
        "bc_files_unchanged": True,
        "free_root_ground_no_equality": True,
        "zero_crank_control": True,
        "baseline": {k: baseline[k] for k in keys},
        "trained": {k: trained_eval[k] for k in keys},
        "commands_and_configurations": "See run.json in each output directory",
    }
    (args.pilot / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
