"""Inspect geometry, without advancing dynamics, in recorded representative rollouts."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("tmp/pedaling_control_confirmation"))
    args = parser.parse_args()
    run = json.loads((args.directory / "run.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(args.directory / "model.xml"))
    data = mujoco.MjData(model)
    geoms = [
        (model.geom(f"{s}_riding_sole").id, model.geom(f"{s}_pedal_platform").id)
        for s in ("left", "right")
    ]
    long_review = (args.directory / "states.npz").exists()
    all_worlds = (args.directory / "evaluation_states.npz").exists() or long_review
    recording_path = args.directory / (
        "states.npz"
        if long_review
        else "evaluation_states.npz"
        if all_worlds
        else "representative_states.npz"
    )
    if not all_worlds:
        traces = json.loads((args.directory / "traces.json").read_text())
    with np.load(recording_path) as recording:
        qpos = recording["qpos"]
        active = recording["active"] if all_worlds else np.array([t["active"] for t in traces])
        recorded_forces = (
            recording["foot_force_N"]
            if all_worlds
            else np.array([t["foot_force_N"] for t in traces])
        )
        variants = (
            [
                {
                    "name": f"world{i}",
                    "world": i,
                    "phase_lead_rad": run["task"]["max_phase_lead_rad"],
                }
                for i in range(qpos.shape[1])
            ]
            if all_worlds
            else run["variants"]
        )
        result = []
        for group, variant in enumerate(variants):
            gaps, forces = [], []
            for frame, q in enumerate(qpos[:, group]):
                if not active[frame, group]:
                    continue
                data.qpos[:] = q
                mujoco.mj_kinematics(model, data)
                gaps.append(
                    [mujoco.mj_geomDistance(model, data, a, b, 0.2, None) for a, b in geoms]
                )
                forces.append(recorded_forces[frame, group])
            gaps, forces = np.asarray(gaps), np.asarray(forces)
            sides = []
            for side, label in enumerate(["left", "right"]):
                unloaded = forces[:, side] <= 1
                sides.append(
                    {
                        "side": label,
                        "max_gap_mm": float(gaps[:, side].max() * 1000),
                        "gap_over_5mm_fraction": float((gaps[:, side] > 0.005).mean()),
                        "unloaded_fraction_at_50Hz": float(unloaded.mean()),
                        "unloaded_gap_over_5mm_fraction": float(
                            (gaps[unloaded, side] > 0.005).mean()
                        )
                        if unloaded.any()
                        else 0,
                        "median_unloaded_gap_mm": float(np.median(gaps[unloaded, side]) * 1000)
                        if unloaded.any()
                        else None,
                    }
                )
            result.append({**variant, "feet": sides})
    report = {
        "method": "mj_kinematics + mj_geomDistance; no integration; 50 Hz",
        "cohort": "all evaluation worlds" if all_worlds else "sample 0 of each group",
        "max_gap_mm_across_recorded_feet": max(f["max_gap_mm"] for r in result for f in r["feet"]),
        "mean_gap_over_5mm_fraction": float(
            np.mean([f["gap_over_5mm_fraction"] for r in result for f in r["feet"]])
        ),
        "groups": result,
    }
    extrema_path = args.directory / "substep_extrema.npz"
    if extrema_path.exists():
        extrema_result = []
        with np.load(extrema_path) as extrema:
            for key in extrema.files:
                poses = extrema[key]
                distances = np.zeros(poses.shape[:2])
                for world in range(poses.shape[0]):
                    for side in range(2):
                        data.qpos[:] = poses[world, side]
                        mujoco.mj_kinematics(model, data)
                        distances[world, side] = (
                            mujoco.mj_geomDistance(model, data, *geoms[side], 1, None) * 1000
                        )
                extrema_result.append(
                    {
                        "pose_selection": key,
                        "exact_gap_mm": distances.tolist(),
                        "max_exact_gap_mm_at_selected_poses": float(distances.max()),
                    }
                )
        report["substep_extrema_geometry"] = extrema_result
    (args.directory / "gap_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
