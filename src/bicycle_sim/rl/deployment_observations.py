"""Document exact current actor input order and proposed hardware sources; no policy changes."""

import csv
import json
from pathlib import Path

from bicycle_sim.rl.steering_policy import FEATURE_SCALES, FEATURES


def write_observation_contract(env, output):
    inner, model = env.inner, env.model
    rows, groups = [], []

    def add(group, names, source, transform, gap=False):
        first = len(rows)
        for name in names:
            rows.append(
                {
                    "index": len(rows),
                    "group": group,
                    "feature": name,
                    "proposed_real_source": source,
                    "transform": transform,
                    "hardware_or_estimator_decision_required": gap,
                }
            )
        groups.append(
            {
                "name": group,
                "start": first,
                "stop_exclusive": len(rows),
                "dimensions": len(rows) - first,
                "hardware_or_estimator_decision_required": gap,
            }
        )

    xyz = ("x", "y", "z")
    robot_names = [
        model.actuator(int(i)).name
        for i in range(model.nu)
        if model.actuator(i).name not in ("freewheel", "crank_drive")
    ]
    assert len(robot_names) == len(inner.maps["robot_q"])
    add("bike_projected_gravity", xyz, "车架 IMU 姿态估计", "-R[2,:]")
    add("bike_linear_velocity", xyz, "轮速/IMU/视觉等状态估计", "bike-frame velocity / 4", True)
    add("bike_angular_velocity", xyz, "车架 IMU，坐标变换后", "gyro / 10")
    add("robot_joint_position", robot_names, "关节编码器，需核对实机顺序与零点", "q - q0")
    add("robot_joint_velocity", robot_names, "关节速度反馈/滤波估计", "dq / 10")
    add("steer_position", ["steer"], "转向轴编码器", "angle rad")
    add("steer_velocity", ["steer"], "转向轴编码器差分滤波", "rad/s / 10")
    add("crank_angle_cos", ["crank"], "曲柄编码器", "cos(angle)")
    add("crank_angle_sin", ["crank"], "曲柄编码器", "sin(angle)")
    add("spin_velocity", ["crank", "rear_wheel", "front_wheel"], "曲柄和车轮编码器", "rad/s / 15")
    add(
        "previous_full_action",
        [str(i) for i in range(35)],
        "程序内部",
        "previous normalized 35D action",
    )
    add("arm_offset", [str(i) for i in range(14)], "程序内部", "offset / arm_offset_limit_rad")
    add("finger_closure", [str(i) for i in range(6)], "程序内部", "software closure")
    add(
        "finger_contact_force",
        [str(i) for i in range(6)],
        "触觉/接触力传感器或估计",
        "clamp(force / finger_force_scale_N,0,4)",
        True,
    )
    add(
        "leg_targets",
        [str(i) for i in range(12)],
        "程序内部",
        "normalized current leg joint targets",
    )
    add("waist_offset", [str(i) for i in range(3)], "程序内部", "offset / waist_scale")
    add(
        "pelvis_relative_position",
        xyz,
        "人车相对位姿估计，必要时视觉/动捕",
        "bike-frame meters",
        True,
    )
    add(
        "pelvis_relative_quaternion",
        ["w", "x", "y", "z"],
        "人车相对姿态估计",
        "sign-canonical relative quaternion",
        True,
    )
    add("pelvis_relative_velocity", xyz, "人车相对速度估计", "bike-frame m/s / 4", True)
    add(
        "pelvis_relative_angular_velocity", xyz, "人车相对角速度估计", "bike-frame rad/s / 10", True
    )
    add(
        "support_normal_force",
        ["seat", "left_foot", "right_foot"],
        "座面/踏板力传感器或接触估计",
        "clamp(force / contact_force_scale_N,0,4)",
        True,
    )
    add(
        "foot_to_pedal_position",
        [f"{s}_{a}" for s in ("left", "right") for a in xyz],
        "关节运动学+人车相对位姿估计",
        "sole geom minus pedal geom, bike-frame meters",
        True,
    )
    add("crank_assistance", ["assistance"], "程序内部（当前恒零）", "normalized assistance")
    add(
        "pedal_spin_cos",
        ["left", "right"],
        "踏板自转轴编码器或估计，亦可重训时移出输入",
        "cos(angle)",
        True,
    )
    add(
        "pedal_spin_sin",
        ["left", "right"],
        "踏板自转轴编码器或估计，亦可重训时移出输入",
        "sin(angle)",
        True,
    )
    add("pedal_spin_velocity", ["left", "right"], "踏板自转轴编码器差分或估计", "rad/s / 15", True)
    assert len(rows) == inner.observe().shape[-1]
    add("command_phase", ["sin", "cos"], "程序内部", "sin/cos(command phase)")
    add(
        "phase_error",
        ["error"],
        "程序内部+曲柄编码器",
        "(phase - relative crank) / max_phase_lead_rad",
    )
    add("previous_leg_action", [str(i) for i in range(13)], "程序内部", "previous 13D action")
    add("support_strength", ["strength"], "程序内部（当前恒零）", "support strength")
    add("support_torque", ["torque"], "程序内部（当前恒零）", "support torque / support_limit_Nm")
    add("target_speed", ["target"], "程序内部", "target m/s / 4")
    add("commanded_cadence", ["cadence"], "程序内部", "rad/s / 8")
    assert len(rows) == env.upper.leg_env.num_observations == 227
    prep = json.loads(
        (Path(env.upper.leg_env.cfg["bc_model_dir"]) / "preprocessing.json").read_text()
    )
    leg_names = [model.actuator(int(i)).name for i in inner.maps["leg_act"]]
    bc_names = (
        ["q:" + n for n in leg_names]
        + ["dq:" + n for n in leg_names]
        + [
            "sin(relative_crank)",
            "cos(relative_crank)",
            "crank_speed",
            "sin(command_phase)",
            "cos(command_phase)",
        ]
    )
    contract = {
        "scope": "Current simulation actor inputs with proposed real sources; no real sensor calibration or student training performed",
        "leg_sac": {
            "input_dim": len(rows),
            "groups": groups,
            "features": rows,
            "hardware_or_estimator_decision_dimensions": sum(
                r["hardware_or_estimator_decision_required"] for r in rows
            ),
        },
        "leg_bc": {
            "input_dim": 29,
            "feature_order": bc_names,
            "normalization_mean": prep["input_mean"],
            "normalization_scale": prep["input_scale"],
        },
        "upper_bc": {
            "interface_dim": 14,
            "active_indices": [0, 1],
            "feature_order": FEATURES,
            "scales": FEATURE_SCALES,
        },
        "upper_heading_sac": {
            "interface_dim": 14,
            "active_indices": [0, 1, 6, 7, 9],
            "feature_order": FEATURES,
            "scales": FEATURE_SCALES,
        },
        "deployment_note": "For missing measurements choose calibrated sensors/estimators or train a new observation-limited actor; do not substitute arbitrary zeros into an existing trained policy.",
    }
    Path(output / "observation_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2) + "\n"
    )
    with (output / "leg_sac_observations.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return contract
