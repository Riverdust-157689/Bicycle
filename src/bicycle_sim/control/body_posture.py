"""Heading-independent rider posture measurements, without physical assistance."""

import numpy as np
import torch


def body_posture(frame_rotation, body_rotation, body_position, frame_position):
    """Return lateral lean and position for pelvis/torso in the bike frame.

    Project each body's up axis onto the bike's lateral/vertical plane. This
    detects lateral lean from combined yaw and forward pitch, which the body's
    Euler roll alone misses. A common world rotation/translation cancels out.
    """
    inverse = frame_rotation.transpose(-1, -2)[:, None]
    up = (inverse @ body_rotation)[..., 2]
    lean = torch.atan2(-up[..., 1], up[..., 2])
    position = (inverse @ (body_position - frame_position[:, None])[..., None]).squeeze(-1)
    return lean, position[..., 1]


class RiderPostureReference:
    """One initial reference, shared by execution and all predicted worlds."""

    def __init__(self, env):
        self.body_ids = [env.pelvis_body, env.m.body("torso_link").id]
        lean, lateral = self.measure(env)
        self.initial_lean = lean[0].clone()
        self.initial_lateral = lateral[0].clone()
        self.initial_yaw = self.yaw(env)[0].clone()

    def yaw(self, env):
        inverse = env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3).transpose(-1, -2)
        relative = inverse[:, None] @ env.sim.data.xmat[:, self.body_ids].reshape(-1, 2, 3, 3)
        return torch.atan2(relative[..., 1, 0], relative[..., 0, 0])

    def angular_errors(self, env):
        lean, _ = self.errors(env)
        yaw = self.yaw(env) - self.initial_yaw
        return torch.stack((lean, torch.atan2(yaw.sin(), yaw.cos())), -1)

    def measure(self, env):
        return body_posture(
            env.sim.data.xmat[:, env.frame].reshape(-1, 3, 3),
            env.sim.data.xmat[:, self.body_ids].reshape(-1, 2, 3, 3),
            env.sim.data.xpos[:, self.body_ids],
            env.sim.data.xpos[:, env.frame],
        )

    def errors(self, env):
        lean, lateral = self.measure(env)
        delta = lean - self.initial_lean
        return torch.atan2(delta.sin(), delta.cos()), lateral - self.initial_lateral

    def metrics(self, env):
        lean, lateral = self.errors(env)
        return {
            "pelvis_torso_lateral_lean_error_rad": lean,
            "pelvis_torso_lateral_displacement_m": lateral,
            "pelvis_torso_relative_yaw_error_rad": self.angular_errors(env)[..., 1],
        }


class PostureRecoveryMonitor:
    """Per-world/body/axis excursion clocks, sampled once per control step.

    Axis order is lateral lean, relative yaw. Returning through zero for one
    sample or changing the sign of an excursion cannot reset its clock.
    """

    buffers = ("active", "age", "settled", "outside_age", "max_outside_age", "recovered_duration")

    def __init__(self, worlds, device):
        shape = (worlds, 2, 2)
        self.active = torch.zeros(shape, dtype=torch.bool, device=device)
        for name in self.buffers[1:]:
            setattr(self, name, torch.zeros(shape, device=device))

    def reset_from(self, source):
        for name in self.buffers:
            getattr(self, name).copy_(getattr(source, name).expand_as(getattr(self, name)))

    def update(self, errors, dt, settings):
        tolerance = errors.new_tensor(
            [settings.body_lean_tolerance_rad, settings.body_yaw_tolerance_rad]
        )
        magnitude = errors.abs()
        outside = magnitude > tolerance
        self.active |= outside
        self.age = torch.where(self.active, self.age + dt, 0)
        inside_reset = magnitude <= tolerance * settings.body_recovery_reset_fraction
        self.settled = torch.where(self.active & inside_reset, self.settled + dt, 0)
        recovered = self.active & (self.settled >= settings.body_recovery_settle_s - 1e-6)
        self.recovered_duration = torch.where(recovered, self.age, 0)
        self.active &= ~recovered
        self.age = torch.where(recovered, 0, self.age)
        self.settled = torch.where(recovered, 0, self.settled)
        self.outside_age = torch.where(outside, self.outside_age + dt, 0)
        self.max_outside_age = torch.maximum(self.max_outside_age, self.outside_age)
        excess = (magnitude - tolerance).clamp_min(0)
        scale = errors.new_tensor([settings.body_lean_scale_rad, settings.body_yaw_scale_rad])
        gain = (self.age - settings.body_recovery_grace_s) / settings.body_recovery_ramp_s
        gain = gain.clamp(0, settings.body_recovery_max_gain)
        return settings.body_recovery_weight * (gain * (excess / scale).square()).mean((-1, -2))

    def metrics(self):
        return {
            "body_recovery_active": self.active.clone(),
            "body_recovery_age_s": self.age.clone(),
            "body_recovery_settled_s": self.settled.clone(),
            "body_recovery_outside_s": self.outside_age.clone(),
            "body_recovery_max_outside_s": self.max_outside_age.clone(),
            "body_recovery_completed_duration_s": self.recovered_duration.clone(),
        }


def summarize_posture_recovery(rows):
    if not rows or "body_recovery_age_s" not in rows[0]:
        return None
    completed = np.array([r["body_recovery_completed_duration_s"] for r in rows])
    event_count, mean_duration, p95_duration = [], [], []
    for body in range(2):
        counts, means, p95s = [], [], []
        for axis in range(2):
            durations = completed[:, body, axis]
            durations = durations[durations > 0]
            counts.append(len(durations))
            means.append(float(durations.mean()) if len(durations) else None)
            p95s.append(float(np.percentile(durations, 95)) if len(durations) else None)
        event_count.append(counts)
        mean_duration.append(means)
        p95_duration.append(p95s)
    return {
        "body_order": ["pelvis", "torso"],
        "axis_order": ["lateral_lean", "relative_yaw"],
        "hard_gate": False,
        "measurement_dt": "control step, not physics substep",
        "completed_excursion_duration_includes_settling": True,
        "max_continuous_outside_s": np.max(
            [r["body_recovery_max_outside_s"] for r in rows], axis=0
        ).tolist(),
        "completed_recovery_count": event_count,
        "mean_completed_recovery_s": mean_duration,
        "p95_completed_recovery_s": p95_duration,
        "final_unrecovered": np.asarray(rows[-1]["body_recovery_active"]).tolist(),
        "final_unrecovered_duration_s": np.asarray(rows[-1]["body_recovery_age_s"]).tolist(),
    }


def summarize_body_posture(rows, dt):
    """Report soft posture targets; never terminate or reject a trajectory."""
    if not rows or "pelvis_torso_lateral_lean_error_rad" not in rows[0]:
        return None
    lean = np.degrees([r["pelvis_torso_lateral_lean_error_rad"] for r in rows])
    lateral = np.array([r["pelvis_torso_lateral_displacement_m"] for r in rows])
    tail = lean[-max(1, round(2 / dt)) :]
    # Diagnostic: is |lean| reducing while outside the 5 degree soft target?
    outside = abs(lean[:-1]) > 5
    reducing = abs(lean[1:]) < abs(lean[:-1]) - 1e-6
    recovery_fraction = [
        float(reducing[:, i][outside[:, i]].mean()) if outside[:, i].any() else None
        for i in range(2)
    ]
    report = {
        "body_order": ["pelvis", "torso"],
        "lean_definition": "body up-axis projection in bike lateral/vertical plane minus initial",
        "reference": "fixed initial posture in bike frame, not reset at each replan",
        "hard_gate": False,
        "soft_lean_scale_deg": 5.0,
        "soft_lateral_scale_m": 0.03,
        "max_abs_lateral_lean_error_deg": abs(lean).max(0).tolist(),
        "rms_lateral_lean_error_deg": np.sqrt((lean**2).mean(0)).tolist(),
        "tail_2s_rms_lateral_lean_error_deg": np.sqrt((tail**2).mean(0)).tolist(),
        "final_lateral_lean_error_deg": lean[-1].tolist(),
        "fraction_within_5deg": (abs(lean) <= 5).mean(0).tolist(),
        "returning_fraction_when_outside_5deg": recovery_fraction,
        "max_abs_lateral_displacement_m": abs(lateral).max(0).tolist(),
        "rms_lateral_displacement_m": np.sqrt((lateral**2).mean(0)).tolist(),
        "final_lateral_displacement_m": lateral[-1].tolist(),
    }
    if "pelvis_torso_relative_yaw_error_rad" in rows[0]:
        yaw = np.degrees([r["pelvis_torso_relative_yaw_error_rad"] for r in rows])
        report.update(
            max_abs_relative_yaw_error_deg=abs(yaw).max(0).tolist(),
            rms_relative_yaw_error_deg=np.sqrt((yaw**2).mean(0)).tolist(),
            final_relative_yaw_error_deg=yaw[-1].tolist(),
            fraction_yaw_within_10deg=(abs(yaw) <= 10).mean(0).tolist(),
        )
    return report
