"""Contact feasibility and substep crank-work proxies for the pedaling teacher."""

import torch

from bicycle_sim.rl.d_contact_reward import surface_frames
from bicycle_sim.rl.whole_body import contact_crank_torque


def surface_contact_loads(
    *,
    geom,
    frame,
    position,
    force,
    slots,
    valid,
    feet,
    pedals,
    pedal_rotation,
    pedal_position,
    pedal_halfsize,
    crank_position,
    crank_axis,
    worlds,
    face_tolerance_m,
    edge_tolerance_m,
    include_force_vectors=False,
    power_context=None,
):
    """Only matching sole contacts on the upper broad pedal face count as drive.

    Contact forces are on geom2. The upper face follows the actual passive
    pedal rotation. This excludes pedal undersides, edges and shin collisions.
    """
    loads = torch.zeros(worlds, 2, device=force.device)
    torques = torch.zeros_like(loads)
    forces = torch.zeros(worlds, 2, 3, device=force.device) if include_force_vectors else None
    powers = torch.zeros_like(loads) if power_context is not None else None
    for side in range(2):
        second = geom[:, 1] == pedals[side]
        match = ((geom[:, 0] == feet[side]) & second) | (
            (geom[:, 1] == feet[side]) & (geom[:, 0] == pedals[side])
        )
        rotation = pedal_rotation[slots, side]
        local = torch.bmm(
            rotation.transpose(-1, -2),
            (position - pedal_position[slots, side])[..., None],
        ).squeeze(-1)
        normal_on_pedal = frame[:, 0] * torch.where(second, 1.0, -1.0)[:, None]
        down = (normal_on_pedal * rotation[:, :, 2]).sum(-1) < -0.5
        size = pedal_halfsize[side]
        face = (local[:, :2].abs() <= size[:2] + edge_tolerance_m).all(-1) & (
            (local[:, 2] - size[2]).abs() <= face_tolerance_m
        )
        mask = valid & match & face & down
        torque = contact_crank_torque(
            force, frame, position, crank_position[slots], crank_axis[slots], second
        )
        loads[:, side].scatter_add_(0, slots, torch.where(mask, force[:, 0].clamp_min(0), 0))
        torques[:, side].scatter_add_(0, slots, torch.where(mask, torque, 0))
        if forces is not None or powers is not None:
            world_force = torch.bmm(frame.transpose(-1, -2), force[:, :3, None]).squeeze(-1)
            world_force *= torch.where(second, 1.0, -1.0)[:, None]
        if forces is not None:
            forces[:, side].index_add_(0, slots, torch.where(mask[:, None], world_force, 0))
        if powers is not None:
            from bicycle_sim.rl.contact_power import pedal_point_velocity

            c = power_context
            velocity = pedal_point_velocity(
                position,
                c["base_position"][slots],
                c["base_linear_velocity"][slots],
                c["base_angular_velocity"][slots],
                crank_position[slots],
                crank_axis[slots],
                c["crank_speed"][slots],
                c["pedal_position"][slots, side],
                c["pedal_relative_speed"][slots, side],
            )
            power = (world_force * velocity).sum(-1)
            powers[:, side].scatter_add_(0, slots, torch.where(mask, power, 0))
    if powers is not None:
        return loads, torques, forces, powers
    return (loads, torques, forces) if include_force_vectors else (loads, torques)


class PedalingContactMonitor:
    """Accumulate actual substeps; preserve loss timers across control/replan boundaries."""

    def __init__(self, worlds, device, settings, *, measure_work=False):
        self.worlds, self.device, self.settings = worlds, device, settings
        self.measure_work = measure_work
        self.include_force_vectors = False
        self.include_point_power = False
        self.include_support_metrics = False  # optional full-summary timing baseline
        self.reset()

    def zeros(self, *shape):
        return torch.zeros(self.worlds, *shape, device=self.device)

    def reset_worlds(self, ids):
        """Clear only completed worlds; preserve other worlds' contact-loss timers."""
        for value in vars(self).values():
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == self.worlds:
                value[ids] = 0

    def reset(self, source=None):
        for name, shape in (
            ("both_unloaded_s", ()),
            ("each_unloaded_s", (2,)),
            ("hand_ungrasped_s", (2,)),
        ):
            value = self.zeros(*shape)
            if source is not None:
                value.copy_(getattr(source, name).expand_as(value))
            setattr(self, name, value)
        self.failed = torch.zeros(self.worlds, device=self.device, dtype=torch.bool)
        if source is not None:
            self.failed.copy_(source.failed.expand_as(self.failed))
        self.begin_step()

    def begin_step(self):
        self.elapsed = 0.0
        for name in (
            "work_J",
            "positive_work_J",
            "negative_work_J",
            "load_time_s",
            "load_impulse_Ns",
            "crank_torque_impulse_Nms",
            "hand_time_s",
            "max_foot_error_m",
        ):
            setattr(self, name, self.zeros(2))
        self.force_impulse_Ns = self.zeros(2, 3)
        self.max_both_unloaded_s = self.both_unloaded_s.clone()
        self.max_each_unloaded_s = self.each_unloaded_s.clone()
        self.max_hand_ungrasped_s = self.hand_ungrasped_s.clone()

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
        s = self.settings
        loaded = loads > s.foot_load_threshold_N
        self.crank_torque_impulse_Nms += torques * dt
        if forces is not None:
            self.force_impulse_Ns += forces * dt
        if self.measure_work:
            work = torques * speed[:, None] * dt
            self.work_J += work
            self.positive_work_J += work.clamp_min(0)
            self.negative_work_J += (-work).clamp_min(0)
        self.load_time_s += loaded * dt
        self.load_impulse_Ns += loads * dt
        self.hand_time_s += hand_opposed * dt
        self.max_foot_error_m = torch.maximum(self.max_foot_error_m, foot_error_m)
        self.both_unloaded_s = torch.where(loaded.any(-1), 0, self.both_unloaded_s + dt)
        self.each_unloaded_s = torch.where(loaded, 0, self.each_unloaded_s + dt)
        self.hand_ungrasped_s = torch.where(hand_opposed, 0, self.hand_ungrasped_s + dt)
        self.max_both_unloaded_s = torch.maximum(self.max_both_unloaded_s, self.both_unloaded_s)
        self.max_each_unloaded_s = torch.maximum(self.max_each_unloaded_s, self.each_unloaded_s)
        self.max_hand_ungrasped_s = torch.maximum(self.max_hand_ungrasped_s, self.hand_ungrasped_s)
        self.failed |= (
            (foot_error_m.amax(-1) > s.max_foot_error_m)
            | (self.both_unloaded_s > s.max_both_unloaded_s + 1e-7)
            | (self.each_unloaded_s.amax(-1) > s.max_each_unloaded_s + 1e-7)
            | (self.hand_ungrasped_s.amax(-1) > s.max_hand_ungrasped_s + 1e-7)
        )
        self.elapsed += dt

    def sample_gpu(self, env, speed_before):
        """Read the completed physics solve, before the next solver/forward call."""
        # The monitor needs raw forces and finger opposition at each 2 ms
        # substep. Seat/all-foot/wheel summaries are unused here and are still
        # refreshed by RiderGpuEnv at the normal control boundary.
        if not getattr(env, "_pedaling_forces_current", False):
            env.update_finger_contacts(include_support_metrics=self.include_support_metrics)
        contact = env.sim.data.contact
        geom = contact.geom[:].long()
        world = contact.worldid[:].long()
        valid = (env._contact_slots < env.sim.data.nacon[0]) & (world >= 0) & (world < env.num_envs)
        slots = world.clamp(0, env.num_envs - 1)
        geometry = env.contact_geometry
        up = env.sim.data.xmat[:, geometry.frame].reshape(-1, 3, 3)[:, :, 2]
        rotation = surface_frames(geometry.rotation(env.sim.data, "pedals"), up)
        contacts = surface_contact_loads(
            geom=geom,
            frame=contact.frame[:].reshape(-1, 3, 3),
            position=contact.pos[:],
            force=env._forces,
            slots=slots,
            valid=valid,
            feet=env.foot_geoms,
            pedals=env.pedal_geoms,
            pedal_rotation=rotation,
            pedal_position=env.sim.data.geom_xpos[:, geometry.pedals],
            pedal_halfsize=env._planning_pedal_halfsize,
            crank_position=env.sim.data.xpos[:, env.crank_body],
            crank_axis=env.sim.data.xmat[:, env.crank_body].reshape(-1, 3, 3)[:, :, 1],
            worlds=env.num_envs,
            face_tolerance_m=self.settings.contact_face_tolerance_m,
            edge_tolerance_m=self.settings.contact_edge_tolerance_m,
            include_force_vectors=self.include_force_vectors,
            power_context=self.point_velocity_context(env) if self.include_point_power else None,
        )
        loads, torques = contacts[:2]
        foot_delta = (
            env.sim.data.geom_xpos[:, geometry.feet] - env.sim.data.geom_xpos[:, geometry.pedals]
        )
        foot_error = torch.linalg.vector_norm(
            (rotation.transpose(-1, -2) @ foot_delta[..., None]).squeeze(-1) - geometry.foot_offset,
            dim=-1,
        )
        fingers = env.finger_forces.reshape(-1, 2, 3) > 0.5
        self.record(
            loads=loads,
            torques=torques,
            speed=(speed_before + env.v[:, env.spins[0]]) * 0.5,
            foot_error_m=foot_error,
            hand_opposed=fingers[:, :, 0] & fingers[:, :, 1:].any(-1),
            dt=env.m.opt.timestep,
            forces=contacts[2] if self.include_force_vectors else None,
            point_power=contacts[3] if self.include_point_power else None,
        )

    def metrics(self):
        elapsed = max(self.elapsed, 1e-12)
        return {
            **(
                {"correct_foot_mean_force_world_N": self.force_impulse_Ns / elapsed}
                if self.include_force_vectors
                else {}
            ),
            "correct_foot_mean_crank_torque_Nm": self.crank_torque_impulse_Nms / elapsed,
            **(
                {
                    "correct_foot_work_J": self.work_J.clone(),
                    "correct_foot_positive_work_J": self.positive_work_J.clone(),
                    "correct_foot_negative_work_J": self.negative_work_J.clone(),
                }
                if self.measure_work
                else {}
            ),
            "correct_foot_loaded_fraction": (self.load_time_s / elapsed).clamp(0, 1),
            "correct_foot_mean_normal_N": self.load_impulse_Ns / elapsed,
            "hand_opposed_substep_fraction": (self.hand_time_s / elapsed).clamp(0, 1),
            "max_foot_position_error_m": self.max_foot_error_m.clone(),
            "max_both_unloaded_s": self.max_both_unloaded_s.clone(),
            "max_each_unloaded_s": self.max_each_unloaded_s.clone(),
            "max_hand_ungrasped_s": self.max_hand_ungrasped_s.clone(),
            "contact_constraint_failure": self.failed.clone(),
        }
