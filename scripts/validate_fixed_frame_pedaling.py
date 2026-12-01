"""Check an archived fixed-frame trajectory, optionally with a named-joint replay."""

import argparse
import contextlib
import hashlib
import io
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = REPO / "output/phase2/fixed_frame_pedaling_cycle_3s_20261121"
LEG_NAMES = [
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_numbers(value):
    if isinstance(value, dict):
        return all(finite_numbers(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_numbers(v) for v in value)
    return not isinstance(value, (int, float)) or bool(np.isfinite(value))


def check_hashes(base, entries):
    for name, digest in entries.items():
        path = base / name
        require(path.is_file(), f"Missing archived input: {path}")
        require(sha256(path) == digest, f"SHA256 mismatch: {path}")


def replay(archive, recording, script):
    """Read state through joint names independently of the recorder's array indices."""
    namespace = runpy.run_path(str(script))
    original_measure = namespace["support_and_torque"]
    observed = []
    step = 0

    def capture(model, data):
        nonlocal step
        if step == 0:
            for name in LEG_NAMES:
                joint = model.joint(name)
                aid = model.actuator(name).id
                require(joint.type[0] == mujoco.mjtJoint.mjJNT_HINGE, name)
                require(model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT, name)
                require(model.actuator_trnid[aid, 0] == joint.id, name)
            motor = model.actuator("crank_drive").id
            require(model.actuator_gear[motor, 0] == 1, "Crank motor gear changed")
        stride = max(1, round(0.02 / model.opt.timestep))
        last = round(recording["conditions"]["seconds"] / model.opt.timestep)
        if step % stride == 0 or step == last:
            observed.append(
                {
                    "time_s": float(data.time),
                    "leg_actual_rad": [float(data.joint(n).qpos[0]) for n in LEG_NAMES],
                    "leg_velocity_rad_s": [float(data.joint(n).qvel[0]) for n in LEG_NAMES],
                    "leg_target_rad": [float(data.ctrl[model.actuator(n).id]) for n in LEG_NAMES],
                }
            )
        step += 1
        return original_measure(model, data)

    namespace["main"].__globals__["support_and_torque"] = capture
    previous_argv, previous_cwd = sys.argv[:], Path.cwd()
    try:
        os.chdir(REPO)
        # Only this newly created workspace is removed; archived files are read-only.
        with tempfile.TemporaryDirectory(
            prefix="pedaling-archive-check-", dir=REPO / "tmp"
        ) as work:
            output = Path(work) / "replay"
            sys.argv = [
                str(script),
                "--output",
                str(output),
                "--seconds",
                str(recording["conditions"]["seconds"]),
                "--mode",
                recording["conditions"]["leg_mode"],
                "--cadence",
                str(recording["conditions"]["target_cadence_rad_s"]),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                namespace["main"]()
            fresh = json.loads((output / "results.json").read_text())
    finally:
        sys.argv = previous_argv
        os.chdir(previous_cwd)
    require(len(observed) == len(recording["samples"]), "Replay sample count differs")
    maximum_difference = 0.0
    for saved, direct, generated in zip(
        recording["samples"], observed, fresh["samples"], strict=True
    ):
        for key, value in direct.items():
            maximum_difference = max(
                maximum_difference, float(np.max(np.abs(np.asarray(saved[key]) - value)))
            )
            np.testing.assert_allclose(saved[key], value, rtol=0, atol=1e-10, err_msg=key)
        for key, value in saved.items():
            np.testing.assert_allclose(generated[key], value, rtol=0, atol=1e-10, err_msg=key)
    for key, value in recording["summary"].items():
        np.testing.assert_allclose(fresh["summary"][key], value, rtol=0, atol=1e-10, err_msg=key)
    return {
        "passed": True,
        "sample_count": len(observed),
        "max_named_joint_difference": maximum_difference,
    }


def validate(archive, run_replay):
    manifest = json.loads((archive / "manifest.json").read_text())
    check_hashes(archive, manifest["artifact_sha256"])
    check_hashes(REPO, manifest["input_sha256"])
    recording = json.loads((archive / "results.json").read_text())
    historical = json.loads((archive / "validation.json").read_text())
    require(historical["passed"] and all(historical["checks"].values()), "Prior validation failed")
    require(finite_numbers(recording), "Nonfinite trajectory value")
    require(recording["leg_joint_names"] == LEG_NAMES, "Leg joint order differs")
    samples, conditions = recording["samples"], recording["conditions"]
    count = round(conditions["seconds"] / conditions["sample_interval_s"]) + 1
    require(count == len(samples) == historical["sample_count"] == 151, "Expected 151 samples")
    for field in ("leg_target_rad", "leg_actual_rad", "leg_velocity_rad_s"):
        require(np.asarray([s[field] for s in samples]).shape == (151, 12), field)
    np.testing.assert_allclose(
        [s["time_s"] for s in samples], np.arange(count) * 0.02, rtol=0, atol=2e-13
    )
    require(
        recording["initial"] == samples[0] and recording["final"] == samples[-1],
        "Initial/final sample differs",
    )
    require(recording["summary"] == historical["run_summary"], "Historical summary differs")
    require(conditions["frame_fixed"] and conditions["ground_removed"], "Bench setup differs")
    require(
        conditions["equality_constraints"] == 0 and conditions["crank_motor_control"] == 0,
        "Unexpected constraints or motor assistance",
    )
    require(recording["summary"]["max_motor_torque_Nm"] == 0, "Nonzero motor torque")
    require(not any(recording["summary"]["mujoco_warning_counts"]), "MuJoCo warnings")
    model = mujoco.MjModel.from_xml_path(str(archive / "fixed_bench.xml"))
    require(model.neq == 0, "Archived model has equality constraints")
    require("bike_root" not in [model.joint(j).name for j in range(model.njnt)], "Free bike root")
    require("ground" not in [model.geom(g).name for g in range(model.ngeom)], "Ground retained")
    error = np.asarray([s["leg_target_rad"] for s in samples]) - np.asarray(
        [s["leg_actual_rad"] for s in samples]
    )
    rmse = float(np.sqrt(np.mean(error**2)))
    np.testing.assert_allclose(rmse, historical["tracking_rmse_rad"], rtol=0, atol=1e-14)
    report = {
        "passed": True,
        "archive": str(archive.relative_to(REPO)) if archive.is_relative_to(REPO) else str(archive),
        "checks": {
            "artifact_and_input_hashes": True,
            "prior_validation_retained": True,
            "sample_shapes_times_and_finiteness": True,
            "joint_order": True,
            "model_compiles_with_fixed_frame_no_ground_no_equalities": True,
            "summary_and_tracking_error_match_prior_validation": True,
            "motor_torque_zero_and_no_warnings": True,
        },
        "sample_count": count,
        "tracking_rmse_rad": rmse,
        "results_sha256": sha256(archive / "results.json"),
        "validation_sha256": sha256(archive / "validation.json"),
    }
    if run_replay:
        report["named_joint_replay"] = replay(
            archive, recording, REPO / manifest["experiment_script"]
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--replay", action="store_true", help="Run a fresh 3 s named-joint check")
    parser.add_argument(
        "--report", type=Path, help="Save a new report; existing files are preserved"
    )
    args = parser.parse_args()
    if args.report is not None and args.report.exists():
        parser.error("Report exists; choose a new path or omit --report")
    result = validate(args.archive.resolve(), args.replay)
    payload = json.dumps(result, indent=2) + "\n"
    if args.report is not None:
        with args.report.open("x") as stream:
            stream.write(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
