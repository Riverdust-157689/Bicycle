"""Live contact geometry, historical v2 rewards and opt-in signed-motion v3."""

import math

import mujoco
import numpy as np
import torch

DIAGNOSTIC_KEYS = (
    "d_speed_reward_rate",
    "d_crank_reward_rate",
    "d_foot_contact_reward_rate",
    "d_grasp_contact_reward_rate",
    "d_hand_region_reward_rate",
    "d_contact_pose_penalty_rate",
    "d_hand_region_penalty_rate",
    "d_target_penalty_rate",
    "d_action_penalty_rate",
    "d_foot_pose_quality",
    "d_grasp_pose_quality",
    "d_both_hands_in_region",
    "d_left_hand_region_score",
    "d_right_hand_region_score",
    "d_left_foot_loaded",
    "d_right_foot_loaded",
    "d_leg_target_limit_fraction",
    "d_contact_drive_gate",
)


def negative_rate_bound(settings):
    return sum(
        settings[k]
        for k in (
            "lateral_weight",
            "yaw_weight",
            "foot_pose_cost",
            "grasp_pose_cost",
            "hand_region_cost",
            "target_tracking_cost",
            "joint_limit_cost",
            "action_cost",
            "action_change_cost",
        )
    )


def validate_contact_reward(cfg):
    s = cfg["d_contact_reward"]
    required = {
        "speed_weight",
        "crank_speed_weight",
        "foot_contact_weight",
        "grasp_contact_weight",
        "hand_region_weight",
        "lateral_weight",
        "yaw_weight",
        "foot_pose_cost",
        "grasp_pose_cost",
        "hand_region_cost",
        "target_tracking_cost",
        "joint_limit_cost",
        "action_cost",
        "action_change_cost",
        "foot_position_scale_m",
        "grasp_position_scale_m",
        "hand_region_halfwidth_m",
        "hand_region_falloff_m",
        "hand_side_margin_m",
        "foot_load_threshold_N",
        "finger_load_threshold_N",
        "target_error_scale_rad",
        "joint_limit_margin_fraction",
        "launch_contact_fraction",
    }
    # Accept the retired field in historical checkpoint metadata, but never use it.
    if set(s) - {"foot_power_weight"} != required:
        raise ValueError("D v2 contact reward keys do not match the supported schema")
    for key, value in s.items():
        values = value if key == "hand_region_halfwidth_m" else [value]
        if not isinstance(values, list) or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values
        ):
            raise ValueError(f"Invalid D contact reward parameter: {key}")
    for key in (
        "foot_position_scale_m",
        "grasp_position_scale_m",
        "hand_region_falloff_m",
        "foot_load_threshold_N",
        "finger_load_threshold_N",
        "target_error_scale_rad",
    ):
        if s[key] <= 0:
            raise ValueError(f"D contact reward scale must be positive: {key}")
    if len(s["hand_region_halfwidth_m"]) != 3 or min(s["hand_region_halfwidth_m"]) <= 0:
        raise ValueError("Hand region needs three positive halfwidths")
    if not 0 < s["joint_limit_margin_fraction"] < 0.5:
        raise ValueError("Invalid joint limit margin")
    if not 0 <= s["launch_contact_fraction"] <= 1:
        raise ValueError("Launch contact fraction must be in [0, 1]")
    if cfg["speed_objective"]["low_speed_penalty_weight"] != 0:
        raise ValueError("D v2 removes the standing speed deficit; use zero low-speed penalty")
    contact = sum(
        s[k] for k in ("foot_contact_weight", "grasp_contact_weight", "hand_region_weight")
    )
    driving = sum(s[k] for k in ("speed_weight", "crank_speed_weight"))
    if cfg.get("d_reward_version", 2) == 2 and contact <= driving:
        raise ValueError("D v2 stage-one contact/grasp weights must exceed other positive weights")
    bound = negative_rate_bound(s)
    if cfg.get("d_reward_version") == 3:
        motion = cfg.get("d_motion_reward", {})
        if set(motion) != {"crank_turn_reward", "reverse_turn_cost", "contact_deficit_scale"}:
            raise ValueError("D v3 requires explicit motion reward settings")
        if any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
            for v in motion.values()
        ):
            raise ValueError("Invalid D motion reward")
        if motion["crank_turn_reward"] <= 0 or motion["reverse_turn_cost"] <= 0:
            raise ValueError("Net progress and reverse-turn weights must be positive")
        bound += motion["contact_deficit_scale"] * contact
    if cfg["failure_penalty"] <= cfg["episode_seconds"] * bound:
        raise ValueError("Failure penalty must exceed a full horizon of bounded negative rewards")


def surface_frames(pedal_rotation, up):
    """Choose the upward broad face even when a freely rotating pedal flips."""
    sign = torch.where((pedal_rotation[..., :, 2] * up[:, None]).sum(-1) >= 0, 1.0, -1.0)
    columns = torch.stack((torch.ones_like(sign), sign, sign), -1)
    return pedal_rotation * columns[..., None, :]


def local_vector(rotation, vector):
    return (rotation.transpose(-1, -2) @ vector[..., None]).squeeze(-1)


def pose_quality(position_error, relative_rotation, reference_rotation, scale):
    position = 1 / (1 + (position_error / scale).square().sum(-1))
    trace = (relative_rotation * reference_rotation).sum((-1, -2))
    orientation = ((trace + 1) / 4).clamp(0, 1)
    return position * orientation


class ContactGeometry:
    """Calibrate grasp/sole offsets once from the accepted pose, never on reset.

    Targets follow each actual grip and the pedal's upward face. They do not
    prescribe crank phase, joint motion, or an initial world-space location.
    """

    def __init__(self, model, q0, settings, device):
        self.settings = settings
        d = mujoco.MjData(model)
        d.qpos[:] = np.asarray(q0)
        mujoco.mj_kinematics(model, d)
        self.frame = model.body("bike_frame").id
        self.grips = [model.geom(f"{s}_grip_surface").id for s in ("left", "right")]
        self.feet = [model.geom(f"{s}_riding_sole").id for s in ("left", "right")]
        self.pedals = [model.geom(f"{s}_pedal_platform").id for s in ("left", "right")]
        self.wrists = [model.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")]
        tensor = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=device)
        self.geom_bodies = {}
        self.geom_local_rotation = {}
        for name, ids in (("grips", self.grips), ("feet", self.feet), ("pedals", self.pedals)):
            self.geom_bodies[name] = model.geom_bodyid[ids].tolist()
            rotations = np.empty((2, 9))
            for i, g in enumerate(ids):
                mujoco.mju_quat2Mat(rotations[i], model.geom_quat[g])
            self.geom_local_rotation[name] = tensor(rotations.reshape(2, 3, 3))
        grip_r = tensor(d.geom_xmat[self.grips].reshape(2, 3, 3))
        self.hand_offset = local_vector(
            grip_r, tensor(d.xpos[self.wrists] - d.geom_xpos[self.grips])
        )
        self.hand_rotation = grip_r.transpose(-1, -2) @ tensor(d.xmat[self.wrists].reshape(2, 3, 3))
        up = tensor(d.xmat[self.frame].reshape(3, 3)[:, 2])[None]
        pedal_r = surface_frames(tensor(d.geom_xmat[self.pedals].reshape(1, 2, 3, 3)), up)[0]
        self.foot_offset = local_vector(
            pedal_r, tensor(d.geom_xpos[self.feet] - d.geom_xpos[self.pedals])
        )
        self.foot_rotation = pedal_r.transpose(-1, -2) @ tensor(
            d.geom_xmat[self.feet].reshape(2, 3, 3)
        )
        self.halfwidth = tensor(settings["hand_region_halfwidth_m"])
        self.side_sign = tensor([1, -1])

    def rotation(self, data, name):
        return (
            data.xmat[:, self.geom_bodies[name]].reshape(-1, 2, 3, 3)
            @ self.geom_local_rotation[name]
        )

    def measure(self, data, leg_target, leg_actual, leg_limits):
        s = self.settings
        grip_r = self.rotation(data, "grips")
        hand_local = local_vector(grip_r, data.xpos[:, self.wrists] - data.geom_xpos[:, self.grips])
        hand_error = hand_local - self.hand_offset
        hand_rel = grip_r.transpose(-1, -2) @ data.xmat[:, self.wrists].reshape(-1, 2, 3, 3)
        hand_quality = pose_quality(
            hand_error, hand_rel, self.hand_rotation, s["grasp_position_scale_m"]
        )
        outside = (hand_error.abs() - self.halfwidth).clamp_min(0)
        outside = torch.linalg.vector_norm(outside, dim=-1) / s["hand_region_falloff_m"]
        grips = data.geom_xpos[:, self.grips]
        lateral = torch.nn.functional.normalize(grips[:, 0] - grips[:, 1], dim=-1)
        signed_side = ((data.xpos[:, self.wrists] - grips.mean(1)[:, None]) * lateral[:, None]).sum(
            -1
        )
        signed_side = signed_side * self.side_sign
        wrong_side = (s["hand_side_margin_m"] - signed_side).clamp_min(0) / s[
            "hand_region_falloff_m"
        ]
        region_violation = torch.maximum(outside, wrong_side).clamp(0, 1)
        up = data.xmat[:, self.frame].reshape(-1, 3, 3)[:, :, 2]
        pedal_r = surface_frames(self.rotation(data, "pedals"), up)
        foot_error = (
            local_vector(pedal_r, data.geom_xpos[:, self.feet] - data.geom_xpos[:, self.pedals])
            - self.foot_offset
        )
        foot_rel = pedal_r.transpose(-1, -2) @ self.rotation(data, "feet")
        foot_quality = pose_quality(
            foot_error, foot_rel, self.foot_rotation, s["foot_position_scale_m"]
        )
        tracking = (
            ((leg_target - leg_actual) / s["target_error_scale_rad"]).square().clamp(0, 1).mean(-1)
        )
        normalized = 2 * (leg_target - leg_limits[:, 0]) / (leg_limits[:, 1] - leg_limits[:, 0]) - 1
        edge = 1 - 2 * s["joint_limit_margin_fraction"]
        limit = ((normalized.abs() - edge) / (1 - edge)).clamp(0, 1)
        return {
            "foot_pose": foot_quality,
            "foot_position_error_m": torch.linalg.vector_norm(foot_error, dim=-1),
            "hand_pose": hand_quality,
            "hand_region": 1 - region_violation,
            "tracking_cost": tracking,
            "limit_cost": limit.square().mean(-1),
            "limit_fraction": (limit > 0).float().mean(-1),
        }


def group_mean_square(action):
    return torch.stack(
        [action[:, a:b].square().mean(-1) for a, b in ((0, 14), (14, 20), (20, 32), (32, 35))], -1
    ).mean(-1)


def contact_reward(
    rotation,
    velocity,
    omega,
    action,
    previous,
    feet,
    fingers,
    crank_speed,
    foot_power,
    auxiliary_scale,
    cfg,
    state,
    terms,
    *,
    motion_state=None,
):
    if state is None:
        raise ValueError("D v2 requires live contact geometry")
    s, objective = cfg["d_contact_reward"], cfg["speed_objective"]
    tilt = torch.acos(rotation[:, 2, 2].clamp(-1, 1))
    score = torch.exp(
        -((velocity[:, 0] - objective["target_mps"]) / objective["reward_sigma_mps"]).square()
    )
    resting_score = math.exp(-((objective["target_mps"] / objective["reward_sigma_mps"]) ** 2))
    speed = s["speed_weight"] * ((score - resting_score) / (1 - resting_score)).clamp(0, 1)
    speed *= torch.exp(-(tilt / 0.3).square())
    trainer = cfg.get("d_stationary_trainer") is not None
    if trainer:
        speed = torch.zeros_like(speed)
    main = speed - s["lateral_weight"] * velocity[:, 1].square().clamp(0, 1)
    main -= s["yaw_weight"] * omega[:, 2].square().clamp(0, 1)
    progress = (crank_speed / cfg["crank_speed_rad_s"]).clamp(0, 1)
    speed_progress = (velocity[:, 0] / objective["target_mps"]).clamp(0, 1)
    drive_gate = progress * (
        s["launch_contact_fraction"] + (1 - s["launch_contact_fraction"]) * speed_progress
    )
    if trainer:
        # Learn grasp and foot placement before successful pedaling exists.
        drive_gate = s["launch_contact_fraction"] + (1 - s["launch_contact_fraction"]) * progress
    loads = (feet / s["foot_load_threshold_N"]).clamp(0, 1)
    finger_loads = (fingers.reshape(-1, 2, 3) / s["finger_load_threshold_N"]).clamp(0, 1)
    opposition = torch.sqrt(finger_loads[..., 0] * finger_loads[..., 1:].amax(-1))
    foot_quality = (state["foot_pose"] * loads).mean(-1)
    hand_quality = (state["hand_pose"] * state["hand_region"] * opposition).amin(-1)
    region = state["hand_region"].amin(-1)
    weighted = {
        "d_crank_reward_rate": s["crank_speed_weight"] * progress,
        "d_foot_contact_reward_rate": s["foot_contact_weight"] * drive_gate * foot_quality,
        "d_grasp_contact_reward_rate": s["grasp_contact_weight"] * drive_gate * hand_quality,
        "d_hand_region_reward_rate": s["hand_region_weight"] * drive_gate * region,
        "d_contact_pose_penalty_rate": -s["foot_pose_cost"] * (1 - state["foot_pose"].mean(-1))
        - s["grasp_pose_cost"] * (1 - state["hand_pose"].mean(-1)),
        "d_hand_region_penalty_rate": -s["hand_region_cost"] * (1 - region),
        "d_target_penalty_rate": -s["target_tracking_cost"] * state["tracking_cost"]
        - s["joint_limit_cost"] * state["limit_cost"],
        "d_action_penalty_rate": -s["action_cost"] * group_mean_square(action)
        - s["action_change_cost"] * group_mean_square((action - previous) / 2),
    }
    if cfg.get("d_reward_version") == 3:
        if motion_state is None or motion_state["dt"] <= 0:
            raise ValueError("D v3 requires the actual control-step crank displacement")
        motion = cfg["d_motion_reward"]
        turns_rate = motion_state["crank_delta_rad"] / (2 * math.pi * motion_state["dt"])
        # No clipping: a complete forward/back cycle must cancel even when
        # its forward and reverse portions have different angular speeds.
        weighted["d_crank_reward_rate"] = motion["crank_turn_reward"] * turns_rate
        weighted["d_reverse_turn_penalty_rate"] = motion[
            "reverse_turn_cost"
        ] * turns_rate.clamp_max(0)
        scale = motion["contact_deficit_scale"]
        weighted["d_foot_contact_reward_rate"] = (
            -scale * s["foot_contact_weight"] * (1 - foot_quality)
        )
        weighted["d_grasp_contact_reward_rate"] = (
            -scale * s["grasp_contact_weight"] * (1 - hand_quality)
        )
        weighted["d_hand_region_reward_rate"] = -scale * s["hand_region_weight"] * (1 - region)
        # Dense from rest, maximum at target, and no bonus for overspeed.
        dense = (
            1 - (velocity[:, 0] - objective["target_mps"]).abs() / objective["target_mps"]
        ).clamp(-1, 1)
        speed = (
            s["speed_weight"] * dense * torch.where(dense > 0, torch.exp(-(tilt / 0.3).square()), 1)
        )
        if trainer:
            speed = torch.zeros_like(speed)
        main = speed - s["lateral_weight"] * velocity[:, 1].square().clamp(0, 1)
        main -= s["yaw_weight"] * omega[:, 2].square().clamp(0, 1)
        drive_gate = torch.zeros_like(progress)
    auxiliary = sum(weighted.values()) * auxiliary_scale
    terms.update({key: value * auxiliary_scale for key, value in weighted.items()})
    terms.update(
        d_speed_reward_rate=speed,
        d_foot_pose_quality=state["foot_pose"].mean(-1),
        d_grasp_pose_quality=state["hand_pose"].mean(-1),
        d_both_hands_in_region=(state["hand_region"] >= 1 - 1e-6).all(-1).float(),
        d_left_hand_region_score=state["hand_region"][:, 0],
        d_right_hand_region_score=state["hand_region"][:, 1],
        d_left_foot_loaded=(feet[:, 0] > s["foot_load_threshold_N"]).float(),
        d_right_foot_loaded=(feet[:, 1] > s["foot_load_threshold_N"]).float(),
        d_leg_target_limit_fraction=state["limit_fraction"],
        d_contact_drive_gate=drive_gate,
    )
    return main + auxiliary, tilt, main, auxiliary
