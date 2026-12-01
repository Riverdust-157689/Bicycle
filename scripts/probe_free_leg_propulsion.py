"""Compare BC pedaling with held initial leg targets on a free bicycle with roll support."""

import argparse
import json
import math
import os
import runpy
import shlex
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.rider_model import build_rider_model

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/rl/bicycle_b_whole_body_direct_noassist_rolling_speed_sac.json"


def simulate(m, q0, ctrl0, maps, policy, prep, baseline, mode, args):
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    d.qvel[:] = 0
    d.ctrl[:] = ctrl0
    frame = m.body("bike_frame").id
    pelvis = m.body("pelvis").id
    root = m.joint("bike_root")
    base_q, base_v = int(root.qposadr[0]), int(root.dofadr[0])
    pelvis_v = m.joint("floating_base_joint").dofadr[0]
    d.qvel[base_v] = args.initial_speed
    d.qvel[pelvis_v] = args.initial_speed
    for side in ("rear", "front"):
        d.qvel[m.joint(f"{side}_wheel_spin").dofadr[0]] = args.initial_speed / 0.27
    motor, freewheel = m.actuator("crank_drive").id, m.actuator("freewheel").id
    leg_act, leg_q, leg_v = maps["leg_act"], maps["leg_q"], maps["leg_v"]
    crank = m.joint("crank_spin")
    cq, cv = int(crank.qposadr[0]), int(crank.dofadr[0])
    initial_crank = float(q0[cq])
    initial_position = q0[base_q : base_q + 3].copy()
    mean, scale = np.array(prep["input_mean"]), np.array(prep["input_scale"])
    cadence = prep["phase_command"]["cadence_rad_s"]
    wheel_geoms = {m.geom(f"{s}_wheel_tire").id for s in ("rear", "front")}
    ground = m.geom("ground").id
    dt, last = float(m.opt.timestep), round(args.seconds / m.opt.timestep)
    records, poses, velocities, controls, supports = [], [], [], [], []
    net_work = positive_work = support_work = support_positive_work = 0.0
    path = 0.0
    held_target = None
    interruption = None
    omega = np.zeros(6)
    initial_relative_pelvis = None
    try:
        for step in range(last + 1):
            time = float(d.time)
            phase = cadence * (0.5 * time * time if time < 1 else time - 0.5)
            angle = float(d.qpos[cq] - initial_crank)
            raw = np.r_[
                d.qpos[leg_q],
                d.qvel[leg_v],
                np.sin(angle),
                np.cos(angle),
                d.qvel[cv],
                np.sin(phase),
                np.cos(phase),
            ]
            normalized = (raw - mean) / scale
            updated = step % 10 == 0
            if updated:
                with torch.inference_mode():
                    predicted = policy(torch.tensor(normalized, dtype=torch.float32)).numpy()
                if held_target is None:
                    held_target = predicted.copy()
                target = predicted if mode == "bc" else held_target
                if not np.isfinite(target).all():
                    raise RuntimeError("Nonfinite leg target")
                d.ctrl[leg_act] = target
            d.ctrl[motor] = 0
            mujoco.mj_forward(m, d)
            rotation = d.xmat[frame].reshape(3, 3)
            roll = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, frame, omega, 0)
            roll_rate = float(omega[:3] @ rotation[:, 0])
            roll_torque = float(
                np.clip(
                    -args.support_kp * roll - args.support_kd * roll_rate,
                    -args.support_limit,
                    args.support_limit,
                )
            )
            d.xfrc_applied[:] = 0
            d.xfrc_applied[frame, 3:] = roll_torque * rotation[:, 0]
            mujoco.mj_forward(m, d)
            loads, torque, penetration = baseline["support_and_torque"](m, d)
            power = torque * float(d.qvel[cv])
            support_power = float(d.xfrc_applied[frame, 3:] @ omega[:3])
            # Match the existing diagnostic's integration convention including the final endpoint.
            net_work += power * dt
            positive_work += max(power, 0) * dt
            support_work += support_power * dt
            support_positive_work += max(support_power, 0) * dt
            relative_pelvis = rotation.T @ (d.xpos[pelvis] - d.xpos[frame])
            if initial_relative_pelvis is None:
                initial_relative_pelvis = relative_pelvis.copy()
            position = d.qpos[base_q : base_q + 3].copy()
            if poses:
                path += float(np.linalg.norm(position[:2] - poses[-1][base_q : base_q + 2]))
            speed = float((rotation.T @ d.qvel[base_v : base_v + 3])[0])
            nonwheel_ground = False
            force = np.zeros(6)
            for i, contact in enumerate(d.contact):
                if ground not in (contact.geom1, contact.geom2):
                    continue
                other = contact.geom2 if contact.geom1 == ground else contact.geom1
                if other not in wheel_geoms:
                    mujoco.mj_contactForce(m, d, i, force)
                    nonwheel_ground |= force[0] > 1
            records.append(
                {
                    "time_s": time,
                    "control_updated": updated,
                    "leg_actual_rad": d.qpos[leg_q].tolist(),
                    "leg_velocity_rad_s": d.qvel[leg_v].tolist(),
                    "controller_input_raw": raw.tolist(),
                    "controller_input_normalized": normalized.tolist(),
                    "leg_target_rad": d.ctrl[leg_act].tolist(),
                    "crank_rad": angle,
                    "crank_speed_rad_s": float(d.qvel[cv]),
                    "support_N": loads.tolist(),
                    "foot_to_crank_torque_Nm": torque,
                    "motor_torque_Nm": float(d.actuator_force[motor]),
                    "freewheel_rear_torque_Nm": -float(d.actuator_force[freewheel]),
                    "forward_speed_mps": speed,
                    "position_m": position.tolist(),
                    "forward_displacement_m": float(position[0] - initial_position[0]),
                    "horizontal_path_m": path,
                    "roll_rad": roll,
                    "steer_rad": float(d.qpos[m.joint("steer").qposadr[0]]),
                    "roll_support_torque_Nm": roll_torque,
                    "roll_support_power_W": support_power,
                    "roll_support_world_force_N": d.xfrc_applied[frame, :3].tolist(),
                    "relative_pelvis_displacement_m": float(
                        np.linalg.norm(relative_pelvis - initial_relative_pelvis)
                    ),
                    "max_support_penetration_m": penetration,
                    "nonwheel_ground_contact": bool(nonwheel_ground),
                }
            )
            poses.append(d.qpos.copy())
            velocities.append(d.qvel.copy())
            controls.append(d.ctrl.copy())
            supports.append(d.xfrc_applied[frame].copy())
            if abs(roll) > 0.65:
                raise RuntimeError("Roll exceeded 0.65 rad despite temporary support")
            if records[-1]["relative_pelvis_displacement_m"] > 0.4:
                raise RuntimeError("Rider separation exceeded 0.4 m")
            if nonwheel_ground:
                raise RuntimeError("Non-wheel ground contact over 1 N")
            if step == last:
                break
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise RuntimeError("Nonfinite simulation state")
            if not np.isclose(d.time, time + dt, rtol=0, atol=1e-10):
                raise RuntimeError("Simulation time reset")
    except (RuntimeError, ValueError) as exc:
        interruption = {"time_s": float(d.time), "reason": str(exc)}
    sampled = records[::10]
    if records and sampled[-1] is not records[-1]:
        sampled.append(records[-1])
    tail = [r for r in sampled if r["time_s"] >= 1]
    summary = {
        "completed": interruption is None and len(records) == last + 1,
        "interruption": interruption,
        "last_time_s": float(d.time),
        "forward_displacement_m": records[-1]["forward_displacement_m"],
        "horizontal_path_m": path,
        "final_forward_speed_mps": records[-1]["forward_speed_mps"],
        "mean_forward_speed_after_1s_mps": float(np.mean([r["forward_speed_mps"] for r in tail]))
        if tail
        else None,
        "crank_net_turns": records[-1]["crank_rad"] / (2 * math.pi),
        "foot_to_crank_net_work_J": net_work,
        "foot_to_crank_positive_work_J": positive_work,
        "foot_contact_fraction_after_1s": [
            float(np.mean([r["support_N"][i] > 1 for r in tail])) for i in (1, 2)
        ]
        if tail
        else None,
        "max_abs_roll_deg": float(np.rad2deg(max(abs(r["roll_rad"]) for r in records))),
        "max_relative_pelvis_displacement_m": max(
            r["relative_pelvis_displacement_m"] for r in records
        ),
        "max_motor_torque_Nm": max(abs(r["motor_torque_Nm"]) for r in records),
        "roll_support_net_work_J": support_work,
        "roll_support_positive_work_J": support_positive_work,
        "max_abs_roll_support_torque_Nm": max(abs(r["roll_support_torque_Nm"]) for r in records),
        "max_abs_roll_support_forward_force_N": max(
            abs(r["roll_support_world_force_N"][0]) for r in records
        ),
        "mujoco_warning_counts": [int(w.number) for w in d.warning],
    }
    return {
        "controller": mode,
        "leg_joint_names": prep["leg_joint_names"],
        "summary": summary,
        "samples": sampled,
        "physics_samples": records,
    }, {
        "time_s": np.array([r["time_s"] for r in records]),
        "qpos": np.array(poses),
        "qvel": np.array(velocities),
        "ctrl": np.array(controls),
        "roll_support_xfrc": np.array(supports),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "tmp/free_leg_propulsion")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--initial-speed", type=float, default=0)
    parser.add_argument("--support-kp", type=float, default=1000)
    parser.add_argument("--support-kd", type=float, default=200)
    parser.add_argument("--support-limit", type=float, default=300)
    args = parser.parse_args()
    if args.output.exists() or args.seconds <= 0:
        parser.error("Use a new output directory and positive seconds")
    out = args.output.resolve()
    os.chdir(REPO)
    training = runpy.run_path(str(REPO / "scripts/train_leg_bc.py"))
    baseline = runpy.run_path(str(REPO / "scripts/fixed_frame_pedaling_baseline.py"))
    model_dir = REPO / "tmp/leg_bc_sustained/phase_noise_bc"
    original_hashes = training["file_hashes"](model_dir)
    prep = json.loads((model_dir / "preprocessing.json").read_text())
    checkpoint = torch.load(model_dir / "model.pt", weights_only=True, map_location="cpu")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policy = training["make_model"](checkpoint["hidden_dim"], input_dim=checkpoint["input_dim"])
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    cfg = json.loads(CONFIG.read_text())
    m, q0, ctrl0, maps = build_rider_model(cfg)
    if m.joint("bike_root").type[0] != mujoco.mjtJoint.mjJNT_FREE or m.neq:
        raise ValueError("Expected a free bike root and no equality constraints")
    if [m.joint(int(j)).name for j in m.actuator_trnid[maps["leg_act"], 0]] != prep[
        "leg_joint_names"
    ]:
        raise ValueError("Leg order mismatch")
    out.mkdir(parents=True)
    mujoco.mj_saveLastXML(str(out / "scene.xml"), m)
    results = {}
    tracks = {}
    for mode in ["bc", "hold"]:
        result, track = simulate(m, q0, ctrl0, maps, policy, prep, baseline, mode, args)
        (out / f"{mode}_results.json").write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(out / f"{mode}_trajectory.npz", **track)
        results[mode] = result["summary"]
        tracks[mode] = track
    same_initial = all(
        np.array_equal(tracks["bc"][k][0], tracks["hold"][k][0]) for k in ["qpos", "qvel", "ctrl"]
    )
    report = {
        "command": shlex.join([sys.executable, "-B", "-I", *sys.argv]),
        "backend": "native MuJoCo CPU; propulsion diagnostic, not GPU acceptance",
        "conditions": {
            "seconds": args.seconds,
            "initial_speed_mps": args.initial_speed,
            "physics_timestep_s": float(m.opt.timestep),
            "control_interval_s": float(m.opt.timestep) * 10,
            "bike_root": "free, original six degrees of freedom retained",
            "ground_retained": True,
            "equalities": m.neq,
            "upper_body": "original targets held",
            "crank_motor_control": 0,
            "support": "roll-only virtual spring/damper torque on bike_frame; no applied forces",
            "support_kp_Nm_per_rad": args.support_kp,
            "support_kd_Nm_s_per_rad": args.support_kd,
            "support_limit_Nm": args.support_limit,
            "hold_legs": "initial BC output held constant; same first target in both groups",
        },
        "checks": {
            "same_initial_positions_velocities_controls": same_initial,
            "frozen_model_unchanged": original_hashes == training["file_hashes"](model_dir),
        },
        "model_sha256": original_hashes,
        "results": results,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report | {"model_sha256": "see summary.json"}, indent=2))


if __name__ == "__main__":
    main()
