"""Collect a longer unassisted fixed-bench teacher trajectory at 50 Hz control."""

import argparse
import json
import os
import runpy
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=20)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not 0 < args.seconds < float("inf"):
        parser.error("Choose a new output directory and positive finite seconds")
    os.chdir(REPO)
    baseline = runpy.run_path(str(REPO / "scripts/fixed_frame_pedaling_baseline.py"))
    evaluation = runpy.run_path(str(REPO / "scripts/evaluate_leg_bc.py"))
    training = runpy.run_path(str(REPO / "scripts/train_leg_bc.py"))
    output.mkdir(parents=True)
    cfg = json.loads(baseline["CONFIG"].read_text())
    source, q0, ctrl0, original_maps = baseline["build_rider_model"](cfg)
    model, q, ctrl = baseline["make_bench"](source, q0, ctrl0, output / "fixed_bench.xml")
    names = [source.actuator(int(a)).name for a in original_maps["leg_act"]]
    if names != training["LEG_NAMES"] or model.neq != 0:
        raise ValueError("Unexpected bench model or leg joint order")
    result, track = evaluation["rollout"](
        model,
        q,
        ctrl,
        {"names": names, "table": original_maps["leg_table"]},
        baseline,
        "teacher",
        None,
        np.zeros(27),
        np.ones(27),
        args.seconds,
        cfg["crank_speed_rad_s"],
        control_decimation=10,
    )
    result["conditions"] = {
        "physics_timestep_s": float(model.opt.timestep),
        "control_interval_s": float(model.opt.timestep) * 10,
        "cadence_rad_s": cfg["crank_speed_rad_s"],
        "reference_phase": "cadence * (0.5*t*t if t<1 else t-0.5)",
    }
    (output / "teacher_results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(output / "teacher_trajectory.npz", **track)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
