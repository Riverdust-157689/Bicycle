"""Signed axle moments from actual contact wrenches; independent of reward."""

import torch

from bicycle_sim.models.transmission import freewheel_rear_torque


def axle_contact_moments(local_wrench, frame, position, axle_position, axis, wheel_is_geom2):
    rotation = frame.transpose(1, 2)
    sign = torch.where(wheel_is_geom2, 1.0, -1.0)[:, None]
    force = torch.bmm(rotation, local_wrench[:, :3, None]).squeeze(-1) * sign
    moment = torch.bmm(rotation, local_wrench[:, 3:, None]).squeeze(-1) * sign
    # Contact component 3 is torsion about the normal; components 4/5 roll.
    rolling_moment = moment - frame[:, 0, :] * local_wrench[:, 3:4] * sign
    rolling = (rolling_moment * axis).sum(-1)
    total = ((torch.cross(position - axle_position, force, dim=-1) + moment) * axis).sum(-1)
    return total, rolling


def wheel_load_record(env):
    slip = 2 * env.v[:, env.spins[0]] - env.v[:, env.spins[1]]
    return {
        "freewheel_passive_power_W": -freewheel_rear_torque(env.m, env.sim.data) * slip,
        "wheel_ground_normal_N": env.wheel_ground_normal,
        "wheel_ground_axle_torque_Nm": env.wheel_ground_torque,
        "wheel_ground_rolling_torque_Nm": env.wheel_ground_rolling_torque,
        "wheel_passive_spin_power_W": env.sim.data.qfrc_passive[:, env.wheel_v]
        * env.v[:, env.wheel_v],
    }
