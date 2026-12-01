"""Read-only foot/pedal diagnostics; no changes to control or integration."""

import torch


def point_velocity(spatial_velocity, root_com, point):
    """MuJoCo spatial velocity is world-aligned and centered at the root subtree COM."""
    return spatial_velocity[..., 3:] + torch.linalg.cross(
        spatial_velocity[..., :3], point - root_com, dim=-1
    )


def tangent_speed(relative_velocity, normal):
    return torch.linalg.vector_norm(
        relative_velocity - (relative_velocity * normal).sum(-1, keepdim=True) * normal, dim=-1
    )


def box_plane_metrics(
    sole_position, sole_rotation, sole_size, pedal_position, pedal_rotation, pedal_size
):
    """Normal clearance to the pedal top plane and interval separation along pedal x/y.

    These projections are diagnostics, not the exact Euclidean distance between finite boxes.
    Positive x/y separation certifies loss of overlap along that axis.
    """
    relative_rotation = pedal_rotation.transpose(-1, -2) @ sole_rotation
    half_extent = (relative_rotation.abs() * sole_size[..., None, :]).sum(-1)
    center = (pedal_rotation.transpose(-1, -2) @ (sole_position - pedal_position)[..., None])[
        ..., 0
    ]
    gap = center[..., 2] - half_extent[..., 2] - pedal_size[..., 2]
    separation = (center[..., :2].abs() - half_extent[..., :2] - pedal_size[..., :2]).max(-1).values
    return gap, separation


class SubstepContactReview:
    """Observe each completed physics step, using its contact geometry and pre-impulse cvel.

    max_pose arrays retain qpos BEFORE integration, which matches the step's cached geometry.
    Contact tangential velocities describe that geometry's pre-impulse velocity; they are not
    a post-constraint slip estimate or a friction-work integral.
    """

    def __init__(self, env):
        self.env, self.inner, self.m = env, env.inner, env.model
        n, device = env.num_envs, env.device
        self.active = torch.ones(n, dtype=torch.bool, device=device)
        self.calls = 0
        self.soles = torch.tensor(
            [self.m.geom(f"{s}_riding_sole").id for s in ("left", "right")], device=device
        )
        self.pedals = self.inner.pedal_geoms
        self.geom_body = torch.tensor(self.m.geom_bodyid, device=device, dtype=torch.long)
        self.root = torch.tensor(self.m.body_rootid, device=device, dtype=torch.long)
        self.sole_size = torch.tensor(
            self.m.geom_size[self.soles.cpu()], dtype=torch.float32, device=device
        )
        self.pedal_size = torch.tensor(
            self.m.geom_size[self.pedals.cpu()], dtype=torch.float32, device=device
        )
        for name in [
            "steps",
            "loaded_steps",
            "gap5_steps",
            "separation_steps",
            "loaded_slip_sum",
            "slip5_steps",
        ]:
            setattr(self, name, torch.zeros(n, 2, device=device))
        self.max_gap = torch.full((n, 2), -torch.inf, device=device)
        self.max_separation = torch.full_like(self.max_gap, -torch.inf)
        self.max_slip = torch.zeros_like(self.max_gap)
        self.max_gap_pose = torch.zeros(n, 2, self.m.nq, device=device)
        self.max_separation_pose = torch.zeros_like(self.max_gap_pose)
        self.interval = None

    def begin_interval(self, active):
        self.active.copy_(active)
        self.interval = {
            "gap_max_m": torch.full_like(self.max_gap, -torch.inf),
            "separation_max_m": torch.full_like(self.max_gap, -torch.inf),
            "slip_max_mps": torch.zeros_like(self.max_gap),
        }

    def observe(self, q_before):
        inner, data = self.inner, self.inner.sim.data
        self.calls += 1
        gap, separation = box_plane_metrics(
            data.geom_xpos[:, self.soles],
            data.geom_xmat[:, self.soles].reshape(-1, 2, 3, 3),
            self.sole_size,
            data.geom_xpos[:, self.pedals],
            data.geom_xmat[:, self.pedals].reshape(-1, 2, 3, 3),
            self.pedal_size,
        )
        active = self.active[:, None]
        self.steps += active
        loaded = inner.support_forces[:, 1:] > 1
        self.loaded_steps += loaded & active
        self.gap5_steps += (gap > 0.005) & active
        self.separation_steps += (separation > 0) & active
        for values, maximum, poses in [
            (gap, self.max_gap, self.max_gap_pose),
            (separation, self.max_separation, self.max_separation_pose),
        ]:
            newer = (values > maximum) & active
            poses.copy_(torch.where(newer[..., None], q_before[:, None, :], poses))
            maximum.copy_(torch.where(newer, values, maximum))
        contact = data.contact
        geom, world = contact.geom[:].long(), contact.worldid[:].long()
        slots = world.clamp(0, self.env.num_envs - 1)
        valid = (inner._contact_slots < data.nacon[0]) & (world >= 0) & (world < self.env.num_envs)
        g1, g2 = geom[:, 0].clamp(0, self.m.ngeom - 1), geom[:, 1].clamp(0, self.m.ngeom - 1)
        pos, normal = contact.pos[:], contact.frame[:].reshape(-1, 3, 3)[:, 0]
        velocities = []
        for g in (g1, g2):
            bodies = self.geom_body[g]
            velocities.append(
                point_velocity(
                    data.cvel[slots, bodies], data.subtree_com[slots, self.root[bodies]], pos
                )
            )
        speed = tangent_speed(velocities[0] - velocities[1], normal)
        speed = torch.where(valid, speed, 0)
        forces = inner._forces[:, 0].clamp_min(0)
        slip = torch.zeros_like(gap)
        for side in range(2):
            mask = valid & self.active[slots] & (forces > 0)
            mask &= ((g1 == self.pedals[side]) & (inner.foot_body_lut[g2] == side)) | (
                (g2 == self.pedals[side]) & (inner.foot_body_lut[g1] == side)
            )
            weights = torch.where(mask, forces, 0)
            numerator, denominator = (
                torch.zeros_like(self.active, dtype=torch.float32),
                torch.zeros_like(self.active, dtype=torch.float32),
            )
            numerator.scatter_add_(0, slots, weights * speed)
            denominator.scatter_add_(0, slots, weights)
            slip[:, side] = numerator / denominator.clamp_min(1e-12)
        self.loaded_slip_sum += slip * loaded * active
        self.slip5_steps += (slip > 0.05) & loaded & active
        self.max_slip = torch.maximum(self.max_slip, slip)
        for key, values in [
            ("gap_max_m", gap),
            ("separation_max_m", separation),
            ("slip_max_mps", slip),
        ]:
            self.interval[key] = torch.maximum(self.interval[key], values)

    def summary(self, ids):
        return {
            "loaded_fraction_500Hz": (self.loaded_steps[ids] / self.steps[ids].clamp_min(1))
            .cpu()
            .tolist(),
            "plane_gap_over_5mm_fraction_500Hz": (
                self.gap5_steps[ids] / self.steps[ids].clamp_min(1)
            )
            .cpu()
            .tolist(),
            "projection_separated_fraction_500Hz": (
                self.separation_steps[ids] / self.steps[ids].clamp_min(1)
            )
            .cpu()
            .tolist(),
            "max_plane_gap_mm_500Hz": (self.max_gap[ids] * 1000).cpu().tolist(),
            "max_projection_separation_mm_500Hz": (self.max_separation[ids] * 1000).cpu().tolist(),
            "mean_loaded_preimpulse_tangent_speed_mps": (
                self.loaded_slip_sum[ids] / self.loaded_steps[ids].clamp_min(1)
            )
            .cpu()
            .tolist(),
            "max_preimpulse_tangent_speed_mps": self.max_slip[ids].cpu().tolist(),
            "loaded_preimpulse_tangent_speed_over_005_fraction": (
                self.slip5_steps[ids] / self.loaded_steps[ids].clamp_min(1)
            )
            .cpu()
            .tolist(),
        }
