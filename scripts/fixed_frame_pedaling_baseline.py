"""Measure whether the existing seated leg cycle drives an unpowered fixed bike."""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.rl.rider_model import build_rider_model


CONFIG = Path("configs/rl/bicycle_b_whole_body_direct_noassist_rolling_speed_sac.json")
SIDES = ("left", "right")


def make_bench(source, source_q, source_ctrl, xml_path):
    mujoco.mj_saveLastXML(str(xml_path), source)
    root = ET.parse(xml_path).getroot()
    frame = root.find("./worldbody/body[@name='bike_frame']")
    frame.remove(root.find(".//joint[@name='bike_root']"))
    world = root.find("worldbody")
    world.remove(world.find("./geom[@name='ground']"))
    contact = root.find("contact")
    if contact is not None:
        for pair in list(contact.findall("pair")):
            if "ground" in (pair.get("geom1"), pair.get("geom2")):
                contact.remove(pair)
    bench_xml = ET.tostring(root, encoding="unicode")
    xml_path.write_text(bench_xml)
    bench = mujoco.MjModel.from_xml_string(bench_xml)
    q = bench.qpos0.copy()
    for j in range(bench.njnt):
        old = source.joint(bench.joint(j).name)
        n = 7 if bench.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        q[bench.jnt_qposadr[j] : bench.jnt_qposadr[j] + n] = source_q[
            old.qposadr[0] : old.qposadr[0] + n
        ]
    ctrl = np.array(
        [source_ctrl[source.actuator(bench.actuator(a).name).id] for a in range(bench.nu)]
    )
    return bench, q, ctrl


def leg_target(phase, table):
    coordinate = (phase % (2 * math.pi)) * 24 / (2 * math.pi)
    i = min(23, int(coordinate))
    alpha = coordinate - i
    return table[i] * (1 - alpha) + table[i + 1] * alpha


def support_and_torque(m, d):
    loads = np.zeros(3)
    torque = 0.0
    max_penetration = 0.0
    seat = m.geom("saddle").id
    pelvis = m.body("pelvis").id
    pedals = [m.geom(f"{side}_pedal_platform").id for side in SIDES]
    feet = [m.body(f"{side}_ankle_roll_link").id for side in SIDES]
    crank = m.body("crank").id
    crank_position = d.xpos[crank]
    crank_axis = d.xmat[crank].reshape(3, 3)[:, 1]
    force = np.zeros(6)
    for i, contact in enumerate(d.contact):
        g1, g2 = int(contact.geom1), int(contact.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        group = None
        if (g1 == seat and b2 == pelvis) or (g2 == seat and b1 == pelvis):
            group = 0
        for side in range(2):
            if (g1 == pedals[side] and b2 == feet[side]) or (
                g2 == pedals[side] and b1 == feet[side]
            ):
                group = side + 1
        if group is None:
            continue
        force[:] = 0
        mujoco.mj_contactForce(m, d, i, force)
        loads[group] += max(0.0, force[0])
        max_penetration = max(max_penetration, -float(contact.dist))
        if group:
            world_force = contact.frame.reshape(3, 3).T @ force[:3]
            force_on_pedal = world_force if g2 == pedals[group - 1] else -world_force
            torque += float(
                np.dot(np.cross(contact.pos - crank_position, force_on_pedal), crank_axis)
            )
    return loads, torque, max_penetration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--cadence", type=float, default=3.7037037037)
    parser.add_argument("--mode", choices=("cycle", "hold"), default="cycle")
    args = parser.parse_args()
    if args.seconds <= 0 or args.cadence <= 0 or args.output.exists():
        parser.error("Use positive seconds/cadence and a new output directory")
    args.output.mkdir(parents=True)

    cfg = json.loads(CONFIG.read_text())
    source, q0, ctrl0, maps = build_rider_model(cfg)
    m, q, ctrl = make_bench(source, q0, ctrl0, args.output / "fixed_bench.xml")
    if m.neq != 0:
        raise ValueError(f"Expected unconstrained rider, found {m.neq} equality constraints")
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = 0
    d.ctrl[:] = ctrl
    motor = m.actuator("crank_drive").id
    d.ctrl[motor] = 0
    leg_act = [m.actuator(source.actuator(int(a)).name).id for a in maps["leg_act"]]
    # The fixed bench has different state offsets from the source model.
    # Derive both state indices from its actuators to preserve target order.
    leg_joints = m.actuator_trnid[leg_act, 0]
    leg_q = m.jnt_qposadr[leg_joints]
    leg_v = m.jnt_dofadr[leg_joints]
    table = maps["leg_table"]
    crank = m.joint("crank_spin")
    cq, cv = int(crank.qposadr[0]), int(crank.dofadr[0])
    pelvis = m.body("pelvis").id
    soles = [m.site(f"{side}_sole_reference").id for side in SIDES]
    pedal_sites = [m.site(f"{side}_pedal_contact").id for side in SIDES]
    initial_crank = float(d.qpos[cq])
    initial_pelvis = None
    dt = float(m.opt.timestep)
    sample_stride = max(1, round(0.02 / dt))
    records = []
    foot_net_work = 0.0
    foot_positive_work = 0.0
    max_motor_torque = 0.0
    max_penetration = 0.0
    for step in range(round(args.seconds / dt) + 1):
        t = float(d.time)
        # Start the reference smoothly; a sudden 3.7 rad/s phase jump would
        # test impact response more than the existing leg cycle.
        phase = args.cadence * (0.5 * t * t if t < 1 else t - 0.5)
        d.ctrl[leg_act] = leg_target(phase, table) if args.mode == "cycle" else table[0]
        d.ctrl[motor] = 0
        mujoco.mj_forward(m, d)
        if initial_pelvis is None:
            initial_pelvis = d.xpos[pelvis].copy()
        loads, torque, penetration = support_and_torque(m, d)
        power = torque * float(d.qvel[cv])
        foot_net_work += power * dt
        foot_positive_work += max(power, 0.0) * dt
        max_motor_torque = max(max_motor_torque, abs(float(d.actuator_force[motor])))
        max_penetration = max(max_penetration, penetration)
        if step % sample_stride == 0 or step == round(args.seconds / dt):
            records.append(
                {
                    "time_s": t,
                    "phase_target_rad": phase,
                    "leg_target_rad": d.ctrl[leg_act].tolist(),
                    "leg_actual_rad": d.qpos[leg_q].tolist(),
                    "leg_velocity_rad_s": d.qvel[leg_v].tolist(),
                    "crank_rad": float(d.qpos[cq] - initial_crank),
                    "crank_speed_rad_s": float(d.qvel[cv]),
                    "support_N": loads.tolist(),
                    "foot_to_crank_torque_Nm": torque,
                    "foot_pedal_distance_m": np.linalg.norm(
                        d.site_xpos[soles] - d.site_xpos[pedal_sites], axis=1
                    ).tolist(),
                    "pelvis_displacement_m": float(np.linalg.norm(d.xpos[pelvis] - initial_pelvis)),
                }
            )
        if step == round(args.seconds / dt):
            break
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError(f"Nonfinite state at t={d.time:.3f} s")

    after_one_second = [r for r in records if r["time_s"] >= 1.0]
    result = {
        "model_config": str(CONFIG),
        "reference": cfg["whole_body_reference_path"],
        "leg_joint_names": [m.joint(int(j)).name for j in leg_joints],
        "conditions": {
            "frame_fixed": True,
            "ground_removed": True,
            "equality_constraints": int(m.neq),
            "crank_motor_control": 0,
            "initial_crank_speed_rad_s": 0,
            "legs": (
                "25-frame seated reference, time phase, 1 s cadence ramp"
                if args.mode == "cycle" else "phase-0 seated leg pose held"
            ),
            "leg_mode": args.mode,
            "upper_body": "settled control targets held",
            "seconds": args.seconds,
            "target_cadence_rad_s": args.cadence,
            "timestep_s": dt,
            "sample_interval_s": sample_stride * dt,
            "sample_timing": "current target set and mj_forward completed, before mj_step",
        },
        "initial": records[0],
        "final": records[-1],
        "summary": {
            "crank_net_turns": records[-1]["crank_rad"] / (2 * math.pi),
            "foot_to_crank_net_work_J": foot_net_work,
            "foot_to_crank_positive_work_J": foot_positive_work,
            "max_motor_torque_Nm": max_motor_torque,
            "max_support_penetration_m": max_penetration,
            "foot_contact_fraction_after_1s": [
                float(np.mean([r["support_N"][i] > 1.0 for r in after_one_second]))
                for i in (1, 2)
            ] if after_one_second else None,
            "max_pelvis_displacement_m": max(r["pelvis_displacement_m"] for r in records),
            "mujoco_warning_counts": [int(w.number) for w in d.warning],
        },
        "samples": records,
    }
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"conditions": result["conditions"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
