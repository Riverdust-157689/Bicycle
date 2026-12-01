"""Run teacher and frozen BC controls from the same fixed-bench initial state."""

import argparse
import json
import math
import os
import runpy
import shlex
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]


def rollout(
    m,
    q0,
    ctrl0,
    maps,
    baseline,
    controller,
    model,
    mean,
    scale,
    seconds,
    cadence,
    control_decimation=1,
    show_viewer=False,
):
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    d.qvel[:] = 0
    d.ctrl[:] = ctrl0
    names = maps["names"]
    aids = np.array([m.actuator(n).id for n in names])
    qids = np.array([m.joint(n).qposadr[0] for n in names])
    vids = np.array([m.joint(n).dofadr[0] for n in names])
    motor = m.actuator("crank_drive").id
    crank = m.joint("crank_spin")
    cq, cv = int(crank.qposadr[0]), int(crank.dofadr[0])
    initial_crank = float(d.qpos[cq])
    pelvis = m.body("pelvis").id
    soles = [m.site(f"{s}_sole_reference").id for s in ("left", "right")]
    pedals = [m.site(f"{s}_pedal_contact").id for s in ("left", "right")]
    initial_pelvis = None
    dt = float(m.opt.timestep)
    stride, last = max(1, round(0.02 / dt)), round(seconds / dt)
    records, poses, velocities, controls = [], [], [], []
    net_work = positive_work = max_motor = max_penetration = 0.0
    interruption = None
    viewer_handle = mujoco.viewer.launch_passive(m, d) if show_viewer else None
    wall_start = time.perf_counter()
    try:
        for step in range(last + 1):
            t = float(d.time)
            angle = float(d.qpos[cq] - initial_crank)
            phase = cadence * (0.5 * t * t if t < 1 else t - 0.5)
            raw = np.r_[d.qpos[qids], d.qvel[vids], np.sin(angle), np.cos(angle), d.qvel[cv]]
            if maps.get("phase_command", False):
                raw = np.r_[raw, np.sin(phase), np.cos(phase)]
            normalized = (raw - mean) / scale
            if not np.isfinite(normalized).all():
                raise RuntimeError("Nonfinite BC input")
            teacher = baseline["leg_target"](phase, maps["table"])
            control_updated = step % control_decimation == 0
            if control_updated:
                control_source_time = t
                if controller == "teacher":
                    target = teacher
                else:
                    # Desired phase is an explicit command only in phase-conditioned policies.
                    # Teacher joint targets never enter BC control.
                    with torch.inference_mode():
                        target = model(torch.tensor(normalized, dtype=torch.float32)).numpy()
                if not np.isfinite(target).all():
                    raise RuntimeError("Nonfinite control prediction")
            # Hold the last target between control boundaries; physics still advances every dt.
            d.ctrl[aids] = target
            d.ctrl[motor] = 0
            mujoco.mj_forward(m, d)
            if initial_pelvis is None:
                initial_pelvis = d.xpos[pelvis].copy()
            loads, torque, penetration = baseline["support_and_torque"](m, d)
            power = torque * float(d.qvel[cv])
            # Preserve the baseline's integration and endpoint convention for comparison.
            net_work += power * dt
            positive_work += max(power, 0.0) * dt
            max_motor = max(max_motor, abs(float(d.actuator_force[motor])))
            max_penetration = max(max_penetration, penetration)
            records.append(
                {
                    "time_s": t,
                    "control_updated": control_updated,
                    "control_source_time_s": control_source_time,
                    "reference_phase_rad": phase,
                    "leg_actual_rad": d.qpos[qids].tolist(),
                    "leg_velocity_rad_s": d.qvel[vids].tolist(),
                    "controller_input_raw": raw.tolist(),
                    "controller_input_normalized": normalized.tolist(),
                    "leg_target_rad": d.ctrl[aids].tolist(),
                    "teacher_target_rad_for_comparison": teacher.tolist(),
                    "crank_rad": angle,
                    "crank_speed_rad_s": float(d.qvel[cv]),
                    "support_N": loads.tolist(),
                    "foot_to_crank_torque_Nm": torque,
                    "foot_pedal_distance_m": np.linalg.norm(
                        d.site_xpos[soles] - d.site_xpos[pedals], axis=1
                    ).tolist(),
                    "pelvis_displacement_m": float(np.linalg.norm(d.xpos[pelvis] - initial_pelvis)),
                }
            )
            poses.append(d.qpos.copy())
            velocities.append(d.qvel.copy())
            controls.append(d.ctrl.copy())
            if viewer_handle is not None and viewer_handle.is_running() and step % stride == 0:
                viewer_handle.sync()
                remaining = t - (time.perf_counter() - wall_start)
                if remaining > 0:
                    time.sleep(remaining)
            if step == last:
                break
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise RuntimeError("Nonfinite simulation state")
            if not np.isclose(d.time, t + dt, rtol=0, atol=1e-10):
                raise RuntimeError("MuJoCo time reset or unexpected timestep")
            if any(
                d.warning[k].number
                for k in (
                    mujoco.mjtWarning.mjWARN_BADQPOS,
                    mujoco.mjtWarning.mjWARN_BADQVEL,
                    mujoco.mjtWarning.mjWARN_BADQACC,
                    mujoco.mjtWarning.mjWARN_BADCTRL,
                )
            ):
                raise RuntimeError("MuJoCo invalid-state/control warning")
    except (RuntimeError, ValueError) as exc:
        interruption = {"time_s": float(d.time), "reason": f"{type(exc).__name__}: {exc}"}
    if viewer_handle is not None:
        print("回放结束；关闭 MuJoCo 窗口后输出统计。")
        while viewer_handle.is_running():
            time.sleep(0.1)
        viewer_handle.close()
    sampled = records[::stride]
    if records and sampled[-1] is not records[-1]:
        sampled.append(records[-1])
    tail = [r for r in sampled if r["time_s"] >= 1.0]
    summary = {
        "completed": interruption is None and len(records) == last + 1,
        "interruption": interruption,
        "last_recorded_time_s": records[-1]["time_s"] if records else None,
        "physics_records": len(records),
        "control_updates_including_final_endpoint": sum(r["control_updated"] for r in records),
        "crank_net_turns": records[-1]["crank_rad"] / (2 * math.pi) if records else None,
        "foot_to_crank_net_work_J": net_work,
        "foot_to_crank_positive_work_J": positive_work,
        "max_motor_torque_Nm": max_motor,
        "max_support_penetration_m": max_penetration,
        "foot_contact_fraction_after_1s": [
            float(np.mean([r["support_N"][i] > 1.0 for r in tail])) for i in (1, 2)
        ]
        if tail
        else None,
        "max_pelvis_displacement_m": max((r["pelvis_displacement_m"] for r in sampled), default=0),
        "final_pelvis_displacement_m": records[-1]["pelvis_displacement_m"] if records else None,
        "mujoco_warning_counts": [int(w.number) for w in d.warning],
    }
    result = {
        "controller": controller,
        "leg_joint_names": names,
        "summary": summary,
        "samples": sampled,
        "physics_samples": records,
    }
    track = {
        "time_s": np.array([r["time_s"] for r in records]),
        "qpos": np.array(poses),
        "qvel": np.array(velocities),
        "ctrl": np.array(controls),
    }
    return result, track


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=REPO / "tmp/leg_bc_smoke/model.pt")
    parser.add_argument(
        "--preprocessing", type=Path, default=REPO / "tmp/leg_bc_smoke/preprocessing.json"
    )
    parser.add_argument("--output", type=Path, default=REPO / "tmp/leg_bc_rollout")
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument(
        "--control-decimation",
        type=int,
        default=1,
        help="Hold leg targets for this many unchanged physics steps",
    )
    parser.add_argument("--viewer", action="store_true", help="Show BC live in MuJoCo")
    args = parser.parse_args()
    if args.output.exists() or not 0 < args.seconds < float("inf") or args.control_decimation < 1:
        parser.error("Use a new output directory, positive finite seconds and positive decimation")
    output = args.output.resolve()
    checkpoint_path, prep_path = args.checkpoint.resolve(), args.preprocessing.resolve()
    os.chdir(REPO)
    baseline = runpy.run_path(str(REPO / "scripts/fixed_frame_pedaling_baseline.py"))
    training = runpy.run_path(str(REPO / "scripts/train_leg_bc.py"))
    before_model = training["file_hashes"](checkpoint_path.parent)
    archive = REPO / "output/phase2/fixed_frame_pedaling_cycle_3s_20261121"
    before_archive = training["file_hashes"](archive)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    prep = json.loads(prep_path.read_text())
    names = prep["leg_joint_names"]
    if names != checkpoint["leg_joint_names"] or names != training["LEG_NAMES"]:
        raise ValueError("Joint order mismatch")
    archived = json.loads((archive / "results.json").read_text())
    _, _, _, feature_names = training["load_demonstration"](archive / "results.json")
    phase_command = prep.get("phase_command", {}).get("enabled", False)
    if phase_command:
        feature_names += ["sin(reference_phase_rad)", "cos(reference_phase_rad)"]
    if names != archived["leg_joint_names"] or prep["input_feature_names"] != feature_names:
        raise ValueError("Archived joint or input feature order mismatch")
    mean, scale = np.asarray(prep["input_mean"]), np.asarray(prep["input_scale"])
    input_dim = len(feature_names)
    if mean.shape != (input_dim,) or scale.shape != (input_dim,) or not np.all(scale > 0):
        raise ValueError("Invalid normalization")
    model = training["make_model"](checkpoint["hidden_dim"], input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    output.mkdir(parents=True)
    cfg = json.loads(baseline["CONFIG"].read_text())
    source, q0, ctrl0, original_maps = baseline["build_rider_model"](cfg)
    m, q, ctrl = baseline["make_bench"](source, q0, ctrl0, output / "fixed_bench.xml")
    if m.neq != 0:
        raise ValueError("Expected zero equality constraints")
    mapped_names = [source.actuator(int(a)).name for a in original_maps["leg_act"]]
    if mapped_names != names:
        raise ValueError("Bench leg actuator order mismatch")
    maps = {"names": names, "table": original_maps["leg_table"], "phase_command": phase_command}
    results, tracks = {}, {}
    for controller in ("teacher", "bc"):
        result, track = rollout(
            m,
            q,
            ctrl,
            maps,
            baseline,
            controller,
            model,
            mean,
            scale,
            args.seconds,
            archived["conditions"]["target_cadence_rad_s"],
            args.control_decimation,
            show_viewer=args.viewer and controller == "bc",
        )
        (output / f"{controller}_results.json").write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(output / f"{controller}_trajectory.npz", **track)
        results[controller], tracks[controller] = result, track
    initial_equal = all(
        np.array_equal(tracks["teacher"][k][0], tracks["bc"][k][0]) for k in ("qpos", "qvel")
    )
    original_matches = all(
        results["teacher"]["summary"][k] == v for k, v in archived["summary"].items()
    )
    unchanged = before_model == training["file_hashes"](
        checkpoint_path.parent
    ) and before_archive == training["file_hashes"](archive)
    report = {
        "command": shlex.join([sys.executable, "-B", "-I", *sys.argv]),
        "conditions": {
            "seconds": args.seconds,
            "physics_timestep_s": float(m.opt.timestep),
            "control_interval_s": float(m.opt.timestep) * args.control_decimation,
            "control_decimation": args.control_decimation,
            "control_between_updates": "hold previous absolute leg position target",
            "sample_interval_s": 0.02,
            "frame_fixed": True,
            "ground_removed": True,
            "crank_motor_control": 0,
            "upper_body": "original settled control targets held",
            "crank_input": "qpos[crank] - initial_qpos[crank], matching training",
            "bc_uses_teacher_actions": False,
            "bc_action_postprocessing": "none",
            "policy_input_dim": input_dim,
            "desired_phase_command_enabled": phase_command,
        },
        "checks": {
            "identical_initial_qpos_qvel": initial_equal,
            "teacher_matches_archive_if_original_control_period": (
                original_matches if args.control_decimation == 1 and args.seconds == 3 else True
            ),
            "training_model_and_archive_unchanged": unchanged,
        },
        "source_model_sha256": before_model,
        "source_archive_sha256": before_archive,
        "reference_comparison": {
            "teacher_summary_matches_500hz_archive_exactly": original_matches,
            "archive_control_interval_s": 0.002,
            "archive_match_required": args.control_decimation == 1 and args.seconds == 3,
        },
        "teacher": results["teacher"]["summary"],
        "bc": results["bc"]["summary"],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            report
            | {
                "source_model_sha256": "see summary.json",
                "source_archive_sha256": "see summary.json",
            },
            indent=2,
        )
    )
    if not all(report["checks"].values()):
        raise RuntimeError("Rollout comparison or preservation check failed; inspect summary.json")


if __name__ == "__main__":
    main()
