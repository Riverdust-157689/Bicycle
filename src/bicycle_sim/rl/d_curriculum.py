"""Zero-speed, full-body riding curriculum; no clock or stage in observations."""

import math

import torch

from bicycle_sim.rl.riding_speed import speed_reward_terms


def validate_d_config(cfg):
    from bicycle_sim.rl.d_trainer import validate_trainer

    validate_trainer(cfg)
    if cfg.get("experiment") != "D":
        if "d_curriculum" in cfg:
            raise ValueError("d_curriculum requires experiment D")
        return
    from bicycle_sim.control.pedaling_startup import configured_start_phases

    configured_start_phases(cfg)
    if not all(
        cfg.get(k) for k in ("whole_body_control", "hand_control_enabled", "observe_pedal_joints")
    ):
        raise ValueError("D requires full-body control, contact hands and pedal observations")
    if cfg.get("leg_control_mode") not in ("rate_position", "direct_position") or cfg.get(
        "leg_velocity_feedforward", False
    ):
        raise ValueError("D requires position-target legs without phase feedforward")
    rate = cfg.get("direct_leg_target_rate_rad_s")
    if rate is not None and (not math.isfinite(rate) or rate <= 0):
        raise ValueError("Absolute leg target rate must be finite and positive")
    if cfg.get("initial_speed_mps") != 0 or cfg.get("initial_crank_speed_rad_s") != 0:
        raise ValueError("D must reset vehicle, wheels and crank at zero speed")
    if cfg.get("crank_assistance_override") != 0:
        raise ValueError("D requires exactly zero crank assistance")
    version = cfg.get("d_reward_version", 1)
    if version not in (1, 2, 3):
        raise ValueError("Unsupported D reward version")
    if not math.isfinite(cfg["failure_penalty"]) or cfg["failure_penalty"] <= 0:
        raise ValueError("D failure penalty must be finite and positive")
    if version == 1 and cfg["failure_penalty"] <= cfg["episode_seconds"]:
        raise ValueError("D failure penalty must exceed the stationary episode speed deficit")
    if version in (2, 3):
        from bicycle_sim.rl.d_contact_reward import validate_contact_reward

        validate_contact_reward(cfg)
    from bicycle_sim.rl.pedaling_load_curriculum import validate_load

    validate_load(cfg)
    if cfg.get("tracker_unassisted_road") is True:
        # Stage-three direct training uses the same whole-body physical model,
        # with the support controller absent rather than a synthetic late stage.
        if any(cfg.get(k) is not None for k in ("d_curriculum", "d_stationary_trainer", "d_load")):
            raise ValueError("Unassisted tracker cannot contain a support/load curriculum or stand")
        return
    if "d_balance_support_scale" in cfg:
        scale = cfg["d_balance_support_scale"]
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or not 0 <= scale <= 1
            or cfg.get("d_curriculum_fixed_transitions") != 0
            or cfg.get("d_stationary_trainer")
        ):
            raise ValueError("Balance stages require a road model, fixed stage, scale in [0,1]")
    c = cfg["d_curriculum"]
    for key, value in c.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid nonnegative D curriculum parameter: {key}")
    a, b = c["support_full_until_transitions"], c["support_zero_after_transitions"]
    u, v = c["auxiliary_full_until_transitions"], c["auxiliary_zero_after_transitions"]
    if not 0 <= a < b <= u < v:
        raise ValueError("D must fade support before fading auxiliary rewards")
    for key in ("roll_kp_Nm_rad", "roll_kd_Nm_s_rad", "roll_max_torque_Nm"):
        if c[key] <= 0:
            raise ValueError(f"D parameter must be positive: {key}")
    if cfg["leg_target_rate_rad_s"] <= 0 or cfg["crank_speed_rad_s"] <= 0:
        raise ValueError("D requires positive leg target rate and crank reward reference")
    for key in ("d_curriculum_start_transitions", "d_curriculum_fixed_transitions"):
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    if cfg["speed_objective"].get("startup_grace_seconds", 0) <= 0:
        raise ValueError("D needs an explicit positive startup grace period")


def fade(transitions, full_until, zero_after):
    x = min(1.0, max(0.0, (transitions - full_until) / (zero_after - full_until)))
    return 1.0 - x * x * (3.0 - 2.0 * x)


def curriculum_scales(transitions, cfg):
    c = cfg["d_curriculum"]
    t = cfg.get("d_curriculum_fixed_transitions", transitions)
    return (
        cfg.get(
            "d_balance_support_scale",
            fade(t, c["support_full_until_transitions"], c["support_zero_after_transitions"]),
        ),
        fade(t, c["auxiliary_full_until_transitions"], c["auxiliary_zero_after_transitions"]),
    )


def final_curriculum_transition(cfg):
    return int(cfg["d_curriculum"]["auxiliary_zero_after_transitions"])


def rate_position_targets(target, action, limits, rate, dt):
    return (target + action.clamp(-1, 1) * (rate * dt)).clamp(limits[:, 0], limits[:, 1])


def roll_support(rotation, omega_body, scale, settings):
    """Pure world torque about horizontal forward axis; no Cartesian force.

    This is an external balance aid. It can do roll work and is never a free
    riding result. It does not command wheels, crank, forward speed or yaw.
    """
    roll = torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2])
    axis = rotation[:, :, 0].clone()
    axis[:, 2] = 0
    axis = axis / torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-8)
    omega_world = torch.bmm(rotation, omega_body.unsqueeze(-1)).squeeze(-1)
    rate = (omega_world * axis).sum(-1)
    magnitude = -settings["roll_kp_Nm_rad"] * roll - settings["roll_kd_Nm_s_rad"] * rate
    magnitude = magnitude.clamp(-settings["roll_max_torque_Nm"], settings["roll_max_torque_Nm"])
    return axis * (magnitude * scale)[:, None], omega_world


def riding_reward(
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
    *,
    contact_state=None,
    terms=None,
    motion_state=None,
):
    """Final objective has only balance, forward speed and directional stability."""
    if cfg.get("d_reward_version", 1) in (2, 3):
        from bicycle_sim.rl.d_contact_reward import contact_reward

        return contact_reward(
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
            contact_state,
            {} if terms is None else terms,
            motion_state=motion_state,
        )
    score, low_speed = speed_reward_terms(velocity[:, 0], cfg["speed_objective"])
    tilt = torch.acos(rotation[:, 2, 2].clamp(-1, 1))
    upright = torch.exp(-(tilt / 0.3).square())
    main = 1.5 * upright * score - low_speed
    main -= 0.1 * velocity[:, 1].square() + 0.05 * omega[:, 2].square()
    c = cfg["d_curriculum"]
    auxiliary = c["foot_contact_weight"] * (feet > 1).float().mean(-1)
    auxiliary += c["finger_contact_weight"] * (fingers > 0.5).float().mean(-1)
    auxiliary += c["crank_speed_weight"] * (crank_speed / cfg["crank_speed_rad_s"]).clamp(0, 1)
    auxiliary -= c["action_weight"] * action.square().sum(-1)
    auxiliary -= c["action_change_weight"] * (action - previous).square().sum(-1)
    return main + auxiliary_scale * auxiliary, tilt, main, auxiliary_scale * auxiliary
