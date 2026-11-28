"""Substep contact-point work and diagnostics preserving legacy crank-work fields."""

import torch

from bicycle_sim.control.pedaling_contact import PedalingContactMonitor


def contact_work_components(
    forces,
    crank_torques,
    crank_position,
    pedal_positions,
    axis,
    crank_speed,
    pedal_relative_speed,
    dt,
):
    """Parallel-axis crank and free pedals, force-only contacts, fixed bike frame."""
    orbital = (
        torch.cross(pedal_positions - crank_position[:, None], forces, dim=-1) * axis[:, None]
    ).sum(-1)
    pedal_torques = crank_torques - orbital
    crank_work = crank_torques * crank_speed[:, None] * dt
    spin_work = pedal_torques * pedal_relative_speed * dt
    return {
        "audit_orbital_crank_work_J": orbital * crank_speed[:, None] * dt,
        "audit_pedal_spin_work_J": spin_work,
        "audit_fixed_frame_contact_work_J": crank_work + spin_work,
    }


class PedalingPowerMonitor(PedalingContactMonitor):
    """Extra substep measurements, without changes to actions or physics."""

    def __init__(self, env, settings):
        self.env = env
        self.pedal_bodies = [env.m.body(f"{s}_pedal").id for s in ("left", "right")]
        self.crank_damping = float(env.m.dof_damping[int(env.spins[0])])
        if any(int(env.m.geom_condim[int(g)]) != 3 for g in (*env.foot_geoms, *env.pedal_geoms)):
            raise ValueError("Force-only power diagnostic requires condim=3 sole/platform contacts")
        super().__init__(env.num_envs, env.q.device, settings, measure_work=True)
        self.include_force_vectors = True
        self.include_point_power = True

    def point_velocity_context(self, env):
        from bicycle_sim.rl.contact_power import point_velocity_context

        return point_velocity_context(env, (self.previous_velocity + env.v) * 0.5)

    def reset_worlds(self, ids):
        """Partial RL resets clear only those worlds, preserving ongoing episodes."""
        for value in vars(self).values():
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == self.worlds:
                value[ids] = 0
        for value in self.power_work.values():
            value[ids] = 0
        self.previous_velocity[ids] = self.env.v[ids]

    def begin_step(self):
        super().begin_step()
        self.previous_velocity = self.env.v.clone()
        self.power_work = {
            name: self.zeros(2)
            for name in (
                "audit_orbital_crank_work_J",
                "audit_pedal_spin_work_J",
                "audit_fixed_frame_contact_work_J",
            )
        }
        self.crank_damping_work = self.zeros()
        self.max_base_translation_speed = self.zeros()
        self.max_base_angular_speed = self.zeros()
        self.contact_point_work = self.zeros(2)
        self.contact_point_positive_work = self.zeros(2)
        self.contact_point_negative_work = self.zeros(2)

    def record(
        self,
        *,
        loads,
        torques,
        speed,
        foot_error_m,
        hand_opposed,
        dt,
        forces=None,
        point_power=None,
    ):
        super().record(
            loads=loads,
            torques=torques,
            speed=speed,
            foot_error_m=foot_error_m,
            hand_opposed=hand_opposed,
            dt=dt,
            forces=forces,
        )
        if forces is None:
            raise ValueError("Power diagnostic requires filtered contact force vectors")
        if point_power is None:
            raise ValueError("Contact-point power must be measured at physics substeps")
        point_work = point_power * dt
        self.contact_point_work += point_work
        self.contact_point_positive_work += point_work.clamp_min(0)
        self.contact_point_negative_work += (-point_work).clamp_min(0)
        env = self.env
        velocity = (self.previous_velocity + env.v) * 0.5
        self.previous_velocity.copy_(env.v)
        data = env.sim.data
        parts = contact_work_components(
            forces,
            torques,
            data.xpos[:, env.crank_body],
            data.xpos[:, self.pedal_bodies],
            data.xmat[:, env.crank_body].reshape(-1, 3, 3)[:, :, 1],
            speed,
            velocity[:, env.maps["pedal_v"]],
            dt,
        )
        for key, value in parts.items():
            self.power_work[key] += value
        self.crank_damping_work -= self.crank_damping * speed.square() * dt
        self.max_base_translation_speed = torch.maximum(
            self.max_base_translation_speed, velocity[:, :3].norm(dim=-1)
        )
        self.max_base_angular_speed = torch.maximum(
            self.max_base_angular_speed, velocity[:, 3:6].norm(dim=-1)
        )

    def metrics(self):
        return {
            **super().metrics(),
            **self.power_work,
            "audit_crank_damping_work_J": self.crank_damping_work.clone(),
            "audit_max_base_translation_speed_m_s": self.max_base_translation_speed.clone(),
            "audit_max_base_angular_speed_rad_s": self.max_base_angular_speed.clone(),
            "correct_contact_work_J": self.contact_point_work.clone(),
            "correct_contact_positive_work_J": self.contact_point_positive_work.clone(),
            "correct_contact_negative_work_J": self.contact_point_negative_work.clone(),
            "audit_base_motion_work_J": self.contact_point_work
            - self.power_work["audit_fixed_frame_contact_work_J"],
        }
