"""Check the second training round against its BC baseline with identical full initial states."""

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
    parser.add_argument("--trained", type=Path, default=Path("tmp/pedaling_sac_phase09"))
    parser.add_argument("--baseline", type=Path, default=Path("tmp/pedaling_bc_phase09"))
    args = parser.parse_args()
    task = read(args.trained / "run.json")["task"]
    assert task == read(args.baseline / "run.json")["task"]
    assert task["max_phase_lead_rad"] == 0.9
    original = read(Path("configs/rl/pedaling_residual_sac.json"))
    assert {k for k in task if task[k] != original[k]} == {"max_phase_lead_rad"}
    with (
        np.load(args.trained / "evaluation_initial_states.npz") as first,
        np.load(args.baseline / "evaluation_initial_states.npz") as second,
    ):
        for key in ("qpos", "qvel", "ctrl"):
            np.testing.assert_array_equal(first[key], second[key])
    result = read(args.trained / "results.json")
    assert result["completed"] and result["policy_updated"] and not result["smoke_only"]
    assert result["new_transitions"] == 32768 and result["vector_steps"] == 2048
    agent = torch.load(args.trained / "final/agent.pt", map_location="cpu", weights_only=False)
    update_count = int(next(iter(agent["policy_optimizer"]["state"].values()))["step"])
    assert update_count == 1984
    assert read(args.trained / "final/checkpoint.json")["complete"]
    for name in ["policy", "critic_1", "critic_2", "target_critic_1", "target_critic_2"]:
        assert all(torch.isfinite(v).all() for v in agent[name].values())
    evaluations = []
    for directory in [args.baseline, args.trained]:
        run = read(directory / "run.json")
        for path, digest in run["sha256"].items():
            if Path(path).parent == Path(task["bc_model_dir"]):
                assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
        model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
        assert model.neq == 0 and model.geom("ground").id >= 0
        assert model.joint("bike_root").type[0] == mujoco.mjtJoint.mjJNT_FREE
        motor = model.actuator("crank_drive").id
        with np.load(directory / "evaluation_states.npz") as states:
            for key in ("qpos", "qvel", "ctrl", "foot_force_N"):
                assert np.isfinite(states[key]).all()
            assert 1 <= states["qpos"].shape[0] <= 500
            assert states["qpos"].shape[1] == task["num_envs"]
            assert np.max(np.abs(states["ctrl"][:, :, motor])) == 0
        evaluation = read(directory / "evaluation.json")
        assert evaluation["episodes"] == task["num_envs"]
        for key in [
            "forward_speed",
            "crank_net_turns",
            "foot_net_work_J",
            "rear_drive_work_J",
            "foot_contact_fraction",
        ]:
            np.testing.assert_allclose(
                evaluation["mean_" + key],
                np.mean([r[key] for r in evaluation["episodes_detail"]], axis=0),
            )
        evaluations.append(evaluation)
    keys = [
        "mean_forward_speed",
        "mean_crank_net_turns",
        "mean_foot_net_work_J",
        "mean_rear_drive_work_J",
        "mean_foot_contact_fraction",
        "mean_speed_in_band_fraction",
        "qualified_successes",
        "failure_counts",
    ]
    report = {
        "training_and_data_validation_passed": True,
        "only_task_change": "max_phase_lead_rad: 0.35 -> 0.9",
        "identical_full_evaluation_initial_states": True,
        "policy_updates": update_count,
        "bc_weights_unchanged": True,
        "zero_crank_control": True,
        "autonomous_balance_evaluated": False,
        "baseline": {k: evaluations[0][k] for k in keys},
        "trained": {k: evaluations[1][k] for k in keys},
    }
    (args.trained / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
