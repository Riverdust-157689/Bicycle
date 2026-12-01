"""Independent paired-initial-state, frozen-weight and rollout checks for the sweep."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def check(directory):
    run = json.loads((directory / "run.json").read_text())
    report = json.loads((directory / "summary.json").read_text())
    assert report["completed"] and report["source_files_unchanged"]
    assert run["weights_frozen"] and not report["training_performed"]
    for path, digest in run["sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    repeats, variants = run["repeats"], run["variants"]
    with np.load(directory / "initial_states.npz") as initial:
        for key in ("qpos", "qvel", "ctrl"):
            data = initial[key].reshape(len(variants), repeats, -1)
            np.testing.assert_array_equal(data, np.broadcast_to(data[0], data.shape))
        initial_ctrl = initial["ctrl"][::repeats].copy()
        initial_crank = initial["qpos"][::repeats].copy()
    model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
    assert model.neq == 0 and model.na == 0
    assert model.joint("bike_root").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.geom("ground").id >= 0
    motor = model.actuator("crank_drive").id
    leg_act = [
        model.actuator(f"{side}_{joint}_joint").id
        for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ]
    upper = [a for a in range(model.nu) if a not in leg_act and a != motor]
    cq = int(model.joint("crank_spin").qposadr[0])
    traces = json.loads((directory / "traces.json").read_text())
    with np.load(directory / "representative_states.npz") as rollout:
        for key in ("qpos", "qvel", "ctrl"):
            assert np.isfinite(rollout[key]).all()
        assert np.max(np.abs(rollout["ctrl"][:, :, motor])) == 0
        np.testing.assert_allclose(
            rollout["ctrl"][:, :, upper],
            np.broadcast_to(initial_ctrl[:, upper], rollout["ctrl"][:, :, upper].shape),
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(
            (rollout["qpos"][:, :, cq] - initial_crank[:, cq]) / (2 * np.pi),
            [t["crank_turns"] for t in traces],
            atol=2e-6,
        )
    for i, group in enumerate(report["groups"]):
        rows = group["episodes_detail"]
        assert len(rows) == repeats
        assert sorted(r["sample"] for r in rows) == list(range(repeats))
        assert all(r["variant"] == i for r in rows)
        for key in [
            "seconds",
            "end_speed_mps",
            "crank_turns",
            "reverse_rad",
            "foot_work_J",
            "rear_work_J",
            "contact_fraction",
            "in_band_fraction",
            "support_positive_work_J",
        ]:
            np.testing.assert_allclose(
                group["mean_" + key], np.mean([r[key] for r in rows], axis=0)
            )
        assert group["completed"] == sum(r["completed"] for r in rows)
        assert group["qualified"] == sum(r["qualified"] for r in rows)
    return {
        "directory": str(directory),
        "groups": len(variants),
        "repeats": repeats,
        "episodes": len(variants) * repeats,
        "paired_initial_states": True,
        "source_hashes_unchanged": True,
        "free_frame_ground_no_equality": True,
        "zero_crank_control": True,
        "upper_body_targets_unchanged": True,
        "finite_recorded_states": True,
        "crank_angle_matches_qpos": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=Path("tmp/pedaling_control_sweep"))
    parser.add_argument(
        "--confirmation", type=Path, default=Path("tmp/pedaling_control_confirmation")
    )
    args = parser.parse_args()
    result = {
        "data_validation_passed": True,
        "runs": [check(args.screen), check(args.confirmation)],
        "autonomous_balance_evaluated": False,
    }
    (args.confirmation / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
