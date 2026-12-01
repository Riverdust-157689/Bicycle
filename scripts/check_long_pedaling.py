"""Validate paired long rollouts, late-window power and instrumentation alignment."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def check(directory):
    run = json.loads((directory / "run.json").read_text())
    result = json.loads((directory / "summary.json").read_text())
    assert result["completed"] and result["source_files_unchanged"]
    assert all(
        result["alignment"][k]
        for k in ["cached_geometry_matches_pre_step_qpos", "cached_velocity_matches_pre_step_qvel"]
    )
    for path, digest in run["sha256"].items():
        p = Path(path)
        snapshot = directory / "sources" / p.name
        target = snapshot if snapshot.exists() else p
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest, str(target)
    n = run["pairs"]
    with np.load(directory / "initial_states.npz") as initial:
        for key in ("qpos", "qvel", "ctrl"):
            np.testing.assert_array_equal(initial[key][:n], initial[key][n:])
        q0, ctrl0 = initial["qpos"].copy(), initial["ctrl"].copy()
        np.testing.assert_allclose(np.linalg.norm(initial["qvel"][:, :2], axis=-1), 2, atol=1e-6)
    model = mujoco.MjModel.from_xml_path(str(directory / "model.xml"))
    assert model.neq == 0 and model.geom("ground").id >= 0
    assert model.joint("bike_root").type[0] == mujoco.mjtJoint.mjJNT_FREE
    motor, cq = model.actuator("crank_drive").id, int(model.joint("crank_spin").qposadr[0])
    leg = [
        model.actuator(f"{s}_{j}_joint").id
        for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ]
    held = [a for a in range(model.nu) if a not in leg and a != motor]
    rows = [r for g in result["groups"] for r in g["episodes_detail"]]
    assert len(rows) == n * 2
    with np.load(directory / "states.npz") as states:
        assert (
            result["physical_substeps_observed"]
            == result["expected_physical_substeps"]
            == len(states["time_s"]) * 10
        )
        for key in states.files:
            assert np.isfinite(states[key]).all(), key
        assert np.max(np.abs(states["ctrl"][:, :, motor])) == 0
        np.testing.assert_allclose(
            states["ctrl"][:, :, held],
            np.broadcast_to(ctrl0[:, held], states["ctrl"][:, :, held].shape),
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(
            (states["qpos"][:, :, cq] - q0[:, cq]) / (2 * np.pi), states["crank_turns"], atol=3e-5
        )
        for row in rows:
            world = row["world"]
            alive = np.flatnonzero(states["active"][:, world])
            assert len(alive) and np.array_equal(alive, np.arange(len(alive)))
            last, start = alive[-1], max(0, len(alive) - 500)
            seconds = (last - start + 1) * 0.02
            np.testing.assert_allclose(row["seconds"], len(alive) * 0.02, atol=1e-4)
            np.testing.assert_allclose(
                row["tail_mean_speed_mps"],
                states["speed_mps"][start : last + 1, world].mean(),
                atol=1e-6,
            )
            for state_key, row_key in [
                ("foot_work_J", "tail_foot_power_W"),
                ("rear_work_J", "tail_rear_power_W"),
            ]:
                prior = states[state_key][start - 1, world] if start else 0
                power = (float(states[state_key][last, world]) - float(prior)) / seconds
                np.testing.assert_allclose(row[row_key], power, atol=1e-6)
            np.testing.assert_allclose(
                row["max_plane_gap_mm_500Hz"],
                states["gap_max_m"][: last + 1, world].max(axis=0) * 1000,
                atol=1e-4,
            )
    report = {
        "data_validation_passed": True,
        "paired_initial_states": True,
        "frozen_weight_hashes_verified": True,
        "source_snapshots_verified": True,
        "free_frame_ground_no_equality": True,
        "zero_crank_control": True,
        "upper_body_targets_unchanged": True,
        "substep_call_count_correct": True,
        "geometry_and_velocity_time_alignment_verified": True,
        "late_window_power_recomputed": True,
        "seconds": result["seconds"],
        "support_strength": result["support_strength"],
        "episodes": n * 2,
        "autonomous_balance_evaluated": result["autonomous_balance_evaluated"],
    }
    (directory / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directories", type=Path, nargs="+", help="Completed long-review directories"
    )
    args = parser.parse_args()
    for directory in args.directories:
        print(json.dumps({"directory": str(directory), **check(directory)}, indent=2))
    if len(args.directories) > 1:
        with np.load(args.directories[0] / "initial_states.npz") as first:
            reference = {k: first[k].copy() for k in ("qpos", "qvel", "ctrl")}
        cross_groups = []
        for directory in args.directories:
            with np.load(directory / "initial_states.npz") as initial:
                for key, value in reference.items():
                    np.testing.assert_array_equal(initial[key], value)
            summary = json.loads((directory / "summary.json").read_text())
            cohort = next(g for g in summary["groups"] if g["control"] == "sac")["episodes_detail"]
            cross_groups.append(
                {
                    "directory": str(directory),
                    "sac_duration_range": [
                        min(r["seconds"] for r in cohort),
                        max(r["seconds"] for r in cohort),
                    ],
                    "sac_max_roll_deg": max(r["max_abs_roll_rad"] for r in cohort) * 180 / np.pi,
                    "sac_power_speed_checks": sum(
                        r["completed"]
                        and r["in_band_fraction"] >= 0.9
                        and r["end_speed_mps"] >= 1.5
                        and r["foot_work_J"] >= 2 * r["seconds"]
                        and r["rear_work_J"] >= 2 * r["seconds"]
                        and r["crank_turns"] * 2 * np.pi > r["seconds"]
                        for r in cohort
                    ),
                }
            )
        cross = {"all_run_initial_states_identical": True, "groups": cross_groups}
        (args.directories[0] / "cross_run_check.json").write_text(
            json.dumps(cross, indent=2) + "\n"
        )
        print(json.dumps(cross, indent=2))


if __name__ == "__main__":
    main()
