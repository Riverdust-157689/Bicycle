"""Versioned mechanical power at correctly matched sole/platform contacts."""

import torch

LEGACY_POWER = "legacy_crank_proxy_v1"
CONTACT_POINT_POWER = "correct_surface_contact_point_v1"
CONTACT_WORK_KEY = "correct_contact_work_J"
POWER_DISABLED = "disabled"
CONTACT_ONLY_PROTOCOL = "startup_contact_only_v3"


def power_definition(cfg):
    value = cfg.get("d_contact_power_definition", POWER_DISABLED)
    if value not in (POWER_DISABLED, LEGACY_POWER, CONTACT_POINT_POWER):
        raise ValueError(f"Unknown D contact power definition: {value}")
    if value == CONTACT_POINT_POWER and (
        cfg.get("experiment") != "D" or cfg.get("d_reward_version") != 2
    ):
        raise ValueError("Correct contact-point power requires D v2 contact geometry")
    return value


def pedal_point_velocity(
    point,
    base_position,
    base_linear_velocity,
    base_angular_velocity,
    crank_position,
    axis,
    crank_speed,
    pedal_position,
    pedal_relative_speed,
):
    """World point velocity for this bike's free base, crank and passive pedal.

    Angular velocities of the base are world-oriented here. Pedal and crank
    hinge axes are parallel in the current bicycle model.
    """
    return (
        base_linear_velocity
        + torch.cross(base_angular_velocity, point - base_position, dim=-1)
        + torch.cross(axis, point - crank_position, dim=-1) * crank_speed[..., None]
        + torch.cross(axis, point - pedal_position, dim=-1) * pedal_relative_speed[..., None]
    )


def point_velocity_context(env, velocity):
    rotation = env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3)
    return {
        "base_position": env.sim.data.xpos[:, env.frame],
        "base_linear_velocity": velocity[:, :3],
        "base_angular_velocity": (rotation @ velocity[:, 3:6, None]).squeeze(-1),
        "crank_speed": velocity[:, env.spins[0]],
        "pedal_position": env.sim.data.xpos[
            :, [env.m.body(f"{s}_pedal").id for s in ("left", "right")]
        ],
        "pedal_relative_speed": velocity[:, env.maps["pedal_v"]],
    }


def initialize_power_monitor(env):
    # Retired from online training/evaluation, including historical configs.
    # PedalingPowerMonitor remains available solely for explicit offline audits.
    env.contact_power_monitor = None
    env._pedaling_forces_current = False


def sample_power_substep(env, speed_before, callback):
    """One raw force query when RL and external diagnostics share a substep."""
    monitor = getattr(env, "contact_power_monitor", None)
    try:
        if monitor is not None:
            env.update_finger_contacts(include_support_metrics=False)
            env._pedaling_forces_current = True
            monitor.sample_gpu(env, speed_before)
        if callback is not None and (monitor is None or callback != monitor.sample_gpu):
            callback(env, speed_before)
    finally:
        env._pedaling_forces_current = False
