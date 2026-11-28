"""Passive load stages and advancement gates; policy dimensions never change."""

import copy
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.rl.pedaling_evaluation_report import ROAD_MIN_NET_TURNS

MOTION_REWARD = {"crank_turn_reward": 4.0, "reverse_turn_cost": 4.0, "contact_deficit_scale": 0.05}


def validate_load(cfg):
    load = cfg.get("d_load")
    if load is None:
        return
    if set(load) != {"kind", "scale"} or load["kind"] not in ("road", "trainer"):
        raise ValueError("Expected road/trainer load kind and scale")
    scale = load["scale"]
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or not 0 <= scale <= 1
    ):
        raise ValueError("Load scale must be finite in [0,1]")
    if (
        cfg.get("experiment") != "D"
        or cfg.get("leg_control_mode") != "direct_position"
        or cfg.get("d_curriculum_fixed_transitions") != 0
    ):
        raise ValueError("Load stages require absolute D control and fixed balance support")
    if bool(cfg.get("d_stationary_trainer")) != (load["kind"] == "trainer"):
        raise ValueError("Load kind and frame constraints disagree")
    if cfg.get("wheel_ground_rolling_friction_m", 0) <= 0:
        raise ValueError("Load stages need a positive final road rolling coefficient")
    if load["kind"] == "road" and 0 < scale * cfg["wheel_ground_rolling_friction_m"] < 1e-5:
        raise ValueError("Use zero or a rolling coefficient >= 1e-5 m")


def stage_config(source, kind, scale):
    cfg = copy.deepcopy(source)
    cfg.update(
        d_curriculum_fixed_transitions=0, d_curriculum_start_transitions=0, initial_roll_rad=0.0
    )
    cfg.pop("d_load", None)
    cfg.pop("d_stationary_trainer", None)
    if kind == "trainer":
        cfg["d_stationary_trainer"] = {"crank_damping_Nm_s_rad": 0.1 * (1 - scale)}
    cfg["d_load"] = {"kind": kind, "scale": scale}
    return cfg


def motion_config(source):
    cfg = copy.deepcopy(source)
    cfg["d_reward_version"] = 3
    cfg["d_contact_power_definition"] = "disabled"
    cfg["d_motion_reward"] = dict(MOTION_REWARD)
    cfg["failure_penalty"] = 24.0
    cfg["d_contact_reward"]["crank_speed_weight"] = 0.0
    return cfg


def apply_load(model, cfg):
    """Apply after accepted nominal reference checks; never change its stored pose.

    Road stages retain actual vehicle mass/inertia. The stand fallback adds
    only passive rear-joint inertia, dry friction and front-bearing drag.
    """
    load = cfg.get("d_load")
    if load is None:
        return model
    validate_load(cfg)
    kind, scale = load["kind"], load["scale"]
    if (kind == "road" and scale == 1) or (kind == "trainer" and scale == 0):
        return model
    with tempfile.TemporaryDirectory(prefix="bicycle-load-", dir="/tmp") as tmp:
        path = Path(tmp) / "scene.xml"
        mujoco.mj_saveLastXML(str(path), model)
        root = ET.parse(path).getroot()
    if kind == "road":
        contact = root.find("contact")
        count = 0
        for pair in list(contact.findall("pair")):
            if pair.get("name", "").endswith("_ground_rolling"):
                count += 1
                if scale == 0:
                    contact.remove(pair)
                else:
                    friction = list(map(float, pair.get("friction").split()))
                    friction[3] *= scale
                    friction[4] *= scale
                    pair.set("friction", " ".join(map(str, friction)))
        if count != 2:
            raise ValueError("Expected exactly two final road rolling pairs")
    else:
        radius = float(max(model.geom("rear_wheel_tire").size[[0, 2]]))
        mass = float(model.body_mass.sum())
        front = model.joint("front_wheel_spin")
        rear = model.joint("rear_wheel_spin")
        front_v, rear_v = int(front.dofadr[0]), int(rear.dofadr[0])
        # Inertial axes need not coincide with the wheel-body axes.
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.body_iquat[int(front.bodyid[0])])
        axis = rotation.reshape(3, 3).T @ front.axis
        front_inertia = float(np.sum(axis**2 * model.body_inertia[int(front.bodyid[0])])) + float(
            model.dof_armature[front_v]
        )
        joint = root.find(".//joint[@name='rear_wheel_spin']")
        joint.set(
            "armature",
            str(float(model.dof_armature[rear_v]) + scale * (mass * radius**2 + front_inertia)),
        )
        joint.set(
            "damping",
            str(float(model.dof_damping[rear_v]) + scale * float(model.dof_damping[front_v])),
        )
        rolling_torque = (
            cfg["wheel_ground_rolling_friction_m"] * mass * float(np.linalg.norm(model.opt.gravity))
        )
        joint.set(
            "frictionloss", str(float(model.dof_frictionloss[rear_v]) + scale * rolling_torque)
        )
    result = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (result.nq, result.nv, result.nu) != (model.nq, model.nv, model.nu):
        raise RuntimeError("Load transformation changed action/state dimensions")
    return result


def stage_gate(result, *, require_speed=False, min_passes=None, profile=None):
    """Full episodes; road riding additionally requires eight actual net crank turns."""
    if result.get("diagnostic_only"):
        raise ValueError("Contact recovery diagnostics cannot qualify a curriculum stage")
    if profile is not None:
        from bicycle_sim.rl.pedaling_promotion import validate_promotion_profile

        profile = validate_promotion_profile(profile)
        require_speed = profile["require_full_speed"]
    fraction = profile["min_pass_fraction"] if profile else 0.8
    turns = profile["min_net_crank_turns"] if profile else ROAD_MIN_NET_TURNS
    road = result.get("task_stage") == "supported_road_startup"
    if min_passes is None:
        min_passes = max(1, math.ceil(fraction * len(result["episodes"])))
    episodes = []
    for e in result["episodes"]:
        p = e["startup_protocol"]
        gates = {
            "full_episode_contact_protocol": e["survived_horizon"] and p["qualified_demonstration"],
            "forward_fraction": p["forward_rotation_fraction"] >= 0.8,
            "limited_reverse_turns": e.get("backward_crank_turns", float("inf")) <= 0.25,
            "road_distance": not road or e["supported_road"]["forward_distance_m"] >= 1.0,
            "target_road_speed": not require_speed or (road and e["whole_horizon_passed"]),
        }
        if road:
            gates["eight_net_crank_turns" if profile is None else "net_crank_turns"] = (
                p.get("net_crank_turns", 0) >= turns
            )
            if profile is not None:
                gates["tail_road_speed"] = (
                    e["supported_road"]["tail_speed_in_band_fraction"]
                    >= profile["min_tail_speed_fraction"]
                )
        episodes.append(
            {
                "phase_deg": e["phase_deg"],
                "initial_noise_seed": e.get("initial_noise_seed"),
                "passed": all(gates.values()),
                "gates": gates,
                "net_crank_turns": p.get("net_crank_turns"),
                "failed_gates": [k for k, v in gates.items() if not v],
            }
        )
    passed = sum(e["passed"] for e in episodes)
    return {
        "passed": passed >= min_passes,
        "passed_count": passed,
        "required_count": min_passes,
        "required_net_crank_turns": turns if road else 2.0,
        "promotion_profile": profile,
        "episodes": episodes,
    }


def curriculum_score(result, *, require_speed=False, profile=None):
    if profile is not None:
        return (
            stage_gate(result, profile=profile)["passed_count"],
            result["mean_full_budget_target_speed_score"],
            result["mean_net_crank_turns"],
        )
    if require_speed:
        from bicycle_sim.rl.pedaling_dppo_evaluation import evaluation_score

        return evaluation_score(result)
    return (
        stage_gate(result)["passed_count"],
        result["first_two_turns_passed_count"],
        result["mean_net_crank_turns"],
    )


def probe_passes(result, *, min_passes=None):
    """A 12 s probe selects a trainable stage; it never qualifies final riding."""
    if min_passes is None:
        min_passes = max(1, math.ceil(2 * len(result["episodes"]) / 3))
    count = sum(
        e["startup_protocol"]["qualified_demonstration"]
        and e["startup_protocol"]["forward_rotation_fraction"] >= 0.8
        and e.get("backward_crank_turns", float("inf")) <= 0.25
        for e in result["episodes"]
    )
    return {"passed": count >= min_passes, "passed_count": count, "required_count": min_passes}
