"""Structured action proposals; all motion is still produced by physical robot actuators."""

import math

import torch
import torch.nn.functional as F

from bicycle_sim.rl.whole_body import LEG

PARAMETER_COUNT = 9  # start/end cadence, phase lead, and 3 pitch corrections per leg


def decode_parameters(parameters, settings):
    return {
        "speed_fractions": (1 + settings.phase_speed_noise_fraction * parameters[:, :2]).clamp(
            0.25, 1.25
        ),
        "phase_lead_rad": (
            settings.phase_lead_rad + settings.phase_lead_noise_rad * parameters[:, 2]
        ).clamp(-0.20, 0.30),
        "pitch_bias_rad": (settings.contact_joint_noise_rad * parameters[:, 3:]).clamp(
            -0.075, 0.075
        ),
    }


def structured_action_sequences(env, settings, horizon, parameters, hold):
    """Convert bounded phase/pose variations to the existing 35 rate/position actions.

    The phase clock starts from the actual crank phase and speed. A decaying
    target offset anchors the initial reference to the existing controller
    target, preventing a reference jump when replanning from a displaced pose.
    No qpos, qvel, pedal angle, or assistance is written.
    """
    from bicycle_sim.rl.rider_gpu_env import phase_reference

    decoded = decode_parameters(parameters, settings)
    count = len(parameters)
    times = torch.arange(1, horizon + 1, device=env.device) * env.dt
    blend = 1 - torch.exp(-times / settings.reference_blend_s)
    ramp = ((env.length[0].float() * env.dt + times) / settings.startup_ramp_s).clamp(0, 1)
    scale = F.interpolate(
        decoded["speed_fractions"][:, None], size=horizon, mode="linear", align_corners=True
    )[:, 0]
    desired_speed = settings.target_crank_speed_rad_s * ramp[None] * scale
    current_speed = env.v[0, env.spins[0]].clamp(0, 1.5 * settings.target_crank_speed_rad_s)
    speeds = current_speed + blend[None] * (desired_speed - current_speed)
    phase = env.q[0, env.crank_q]
    phases = (
        phase
        + decoded["phase_lead_rad"][:, None] * blend[None]
        + torch.cumsum(speeds * env.dt, dim=1)
    )
    desired = phase_reference(phases, env.maps["leg_table"])
    anchor = env.leg_target[0] - phase_reference(phase, env.maps["leg_table"])
    desired += anchor[None, None] * (1 - blend)[None, :, None]
    bias = torch.zeros(count, 12, device=env.device)
    bias[:, [0, 3, 4, 6, 9, 10]] = decoded["pitch_bias_rad"]
    desired += bias[:, None] * blend[None, :, None]
    desired = desired.clamp(env.leg_limits[:, 0], env.leg_limits[:, 1])
    actions = hold.expand(count, horizon, -1).clone()
    target = env.leg_target[0].expand(count, -1).clone()
    step_limit = env.cfg["leg_target_rate_rad_s"] * env.dt
    for t in range(horizon):
        actions[:, t, LEG] = ((desired[:, t] - target) / step_limit).clamp(-1, 1)
        target = (target + actions[:, t, LEG] * step_limit).clamp(
            env.leg_limits[:, 0], env.leg_limits[:, 1]
        )
    return actions


def sample_structured(env, settings, horizon, count, mean, std, full_body_noise, hold, generator):
    """Keep cadence anchors every round and search nine parameters with CEM."""
    parameters = (
        mean[None]
        + torch.randn(count, PARAMETER_COUNT, device=env.device, generator=generator) * std[None]
    )
    parameters[0] = mean
    if count > 1:
        parameters[1] = 0  # fresh anchored nominal, independent of the learned mean
    anchors = [(speed, lead) for speed in (0.35, 0.60, 0.85, 1.10) for lead in (0.0, 0.08, 0.16)]
    for i, (speed, lead) in enumerate(anchors, start=2):
        if i >= count:
            break
        parameters[i] = 0
        parameters[i, :2] = (speed - 1) / settings.phase_speed_noise_fraction
        parameters[i, 2] = (lead - settings.phase_lead_rad) / settings.phase_lead_noise_rad
    actions = structured_action_sequences(env, settings, horizon, parameters, hold)
    jitter = (
        torch.randn(count, settings.knots, 35, device=env.device, generator=generator)
        * full_body_noise[None]
    )
    # Mean, nominal, and fixed anchors are measured without residual noise;
    # remaining candidates perturb every full-body channel.
    jitter[: min(count, 2 + len(anchors))] = 0
    residual = F.interpolate(
        jitter.transpose(1, 2), size=horizon, mode="linear", align_corners=True
    ).transpose(1, 2)
    return parameters, (actions + settings.structured_residual_scale * residual).clamp(-1, 1)


def update_parameter_elites(parameters, costs, mean, std, settings):
    valid_count = int(torch.isfinite(costs).sum())
    if valid_count == 0:
        return mean, std
    count = min(valid_count, max(2, math.ceil(len(costs) * settings.elite_fraction)))
    elites = parameters[torch.topk(costs, count, largest=False).indices]
    keep = settings.smoothing
    return (
        keep * mean + (1 - keep) * elites.mean(0),
        (keep * std + (1 - keep) * elites.std(0, unbiased=False)).clamp_min(
            settings.minimum_std_fraction
        ),
    )
