"""Free-bike BC-residual pedaling task with observable, torque-only roll assistance."""

import json
from pathlib import Path

import torch
from torch import nn

from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv
from bicycle_sim.rl.whole_body import LEG, normalized_joint_targets


def advance_command_phase(reference, crank, cadence, dt, max_lead, max_lag):
    """Keep the requested pose close to the actual unwrapped crank progress."""
    return torch.maximum(torch.minimum(reference + cadence * dt, crank + max_lead), crank - max_lag)


def residual_leg_targets(nominal, action, limits, scale):
    return (nominal + action.clamp(-1, 1) * scale).clamp(limits[:, 0], limits[:, 1])


def pedaling_reward(
    speed,
    progress,
    reverse,
    contact_fraction,
    foot_distance,
    foot_work,
    roll,
    support_torque,
    actions,
    previous,
    cfg,
    dt,
    rear_work=None,
):
    """Rate terms are integrated once per control period; foot work is already in joules."""
    speed_score = torch.exp(-(((speed - cfg["target_speed_mps"]) / cfg["speed_sigma_mps"]) ** 2))
    low_speed = ((cfg["minimum_speed_mps"] - speed) / cfg["minimum_speed_mps"]).clamp(0, 1)
    progress_rate = (progress / (dt * cfg["nominal_cadence_rad_s"])).clamp(-2, 2)
    reverse_rate = (reverse / (dt * cfg["nominal_cadence_rad_s"])).clamp(0, 3)
    contact = contact_fraction.mean(-1)
    proximity = torch.exp(-((foot_distance / cfg["foot_distance_sigma_m"]) ** 2)).mean(-1)
    terms = {
        "speed": cfg["reward_speed"] * speed_score * dt,
        "low_speed": -cfg["penalty_low_speed"] * low_speed * dt,
        "progress": cfg["reward_progress"] * progress_rate * dt,
        "reverse": -cfg["penalty_reverse"] * reverse_rate * dt,
        "contact": cfg["reward_contact"] * contact * dt,
        "proximity": cfg["reward_proximity"] * proximity * dt,
        "foot_work": cfg["reward_foot_work"] * (foot_work / dt).clamp(-20, 20) / 20 * dt,
        "roll": -cfg["penalty_roll"] * roll.square() * dt,
        "support": -cfg["penalty_support"]
        * (support_torque / cfg["support_limit_Nm"]).square()
        * dt,
        "action": -cfg["penalty_action"] * actions.square().mean(-1) * dt,
        "smoothness": -cfg["penalty_smoothness"] * (actions - previous).square().mean(-1) * dt,
    }
    if rear_work is not None:
        terms["drive_work"] = cfg["reward_drive_work"] * (rear_work / dt).clamp(-20, 20) / 20 * dt
    return torch.stack(list(terms.values())).sum(0), terms


class SupportedRiderGpuEnv(RiderGpuEnv):
    """Same model and physics; add only a body-forward-axis roll torque."""

    def __init__(self, cfg, task, **kwargs):
        super().__init__(cfg, **kwargs)
        self.task = task
        self.freewheel_act = self.m.actuator("freewheel").id
        self.support_strength = torch.full(
            (self.num_envs,), task["support_strength"], device=self.device
        )
        self.last_support_torque = torch.zeros(self.num_envs, device=self.device)
        self.clear_substep_metrics()

    def clear_substep_metrics(self):
        for name in (
            "foot_work",
            "support_work",
            "support_positive_work",
            "positive_crank",
            "negative_crank",
            "substep_penetration",
            "rear_drive_work",
        ):
            setattr(self, name, torch.zeros(self.num_envs, device=self.device))
        self.loaded_steps = torch.zeros(self.num_envs, 2, device=self.device)

    def physics_substep(self):
        R = self.sim.data.xmat[:, self.frame].reshape(-1, 3, 3)
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        rate = self.v[:, 3]
        torque = (-self.task["support_kp"] * roll - self.task["support_kd"] * rate).clamp(
            -self.task["support_limit_Nm"], self.task["support_limit_Nm"]
        ) * self.support_strength
        force = self.sim.data.xfrc_applied[:]
        force.zero_()
        force[:, self.frame, 3:] = torque[:, None] * R[:, :, 0]
        self.last_support_torque = torque
        work = torque * rate * self.m.opt.timestep
        self.support_work += work
        self.support_positive_work += work.clamp_min(0)
        before = self.q[:, self.crank_q].clone()
        super().physics_substep()
        delta = self.q[:, self.crank_q] - before
        self.positive_crank += delta.clamp_min(0)
        self.negative_crank += (-delta).clamp_min(0)
        # Contact forces and geometry belong to the physical substep just computed.
        self.update_finger_contacts()
        self.foot_work += self.pedal_torque * self.v[:, self.spins[0]] * self.m.opt.timestep
        self.rear_drive_work += (
            -self.sim.data.actuator_force[:, self.freewheel_act]
            * self.v[:, self.spins[1]]
            * self.m.opt.timestep
        )
        self.loaded_steps += (self.support_forces[:, 1:] > 1).float()
        contact = self.sim.data.contact
        geom = contact.geom[:].long()
        world = contact.worldid[:].long()
        valid = (
            (self._contact_slots < self.sim.data.nacon[0]) & (world >= 0) & (world < self.num_envs)
        )
        g1, g2 = geom[:, 0].clamp(0, self.m.ngeom - 1), geom[:, 1].clamp(0, self.m.ngeom - 1)
        support = ((g1 == self.seat_geom) & self.pelvis_geom[g2]) | (
            (g2 == self.seat_geom) & self.pelvis_geom[g1]
        )
        for side in range(2):
            support |= ((g1 == self.pedal_geoms[side]) & (self.foot_body_lut[g2] == side)) | (
                (g2 == self.pedal_geoms[side]) & (self.foot_body_lut[g1] == side)
            )
        depth = torch.where(valid & support, (-contact.dist[:]).clamp_min(0), 0)
        self.substep_penetration.scatter_reduce_(
            0, world.clamp(0, self.num_envs - 1), depth, reduce="amax", include_self=True
        )


class PedalingGpuEnv:
    """13 actions: bounded 12-joint residual plus commanded cadence adjustment."""

    num_actions = 13

    def __init__(self, task, *, device="cuda:0"):
        self.cfg = task
        self.device = device
        model_cfg = json.loads(Path(task["model_config"]).read_text())
        model_cfg.update(
            seed=task["seed"],
            num_envs=task["num_envs"],
            episode_seconds=task["episode_seconds"],
            initial_speed_mps=task["initial_speed_mps"],
            initial_roll_rad=task["initial_roll_rad"],
            crank_assistance_override=0.0,
            leg_control_mode="direct_position",
        )
        self.inner = SupportedRiderGpuEnv(model_cfg, task, device=device)
        self.num_envs, self.dt = self.inner.num_envs, self.inner.dt
        self.model = self.inner.model
        checkpoint = torch.load(
            Path(task["bc_model_dir"]) / "model.pt", map_location=device, weights_only=True
        )
        prep = json.loads((Path(task["bc_model_dir"]) / "preprocessing.json").read_text())
        names = [
            self.model.joint(int(j)).name
            for j in self.model.actuator_trnid[self.inner.maps["leg_act"].cpu().numpy(), 0]
        ]
        if (
            names != checkpoint["leg_joint_names"]
            or names != prep["leg_joint_names"]
            or checkpoint["input_dim"] != 29
        ):
            raise ValueError("BC checkpoint input or joint order mismatch")
        h = checkpoint["hidden_dim"]
        self.bc = nn.Sequential(
            nn.Linear(29, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 12)
        ).to(device)
        self.bc.load_state_dict(checkpoint["model_state_dict"])
        self.bc.eval().requires_grad_(False)
        self.mean = torch.tensor(prep["input_mean"], device=device)
        self.scale = torch.tensor(prep["input_scale"], device=device)
        self.phase = torch.zeros(self.num_envs, device=device)
        self.previous = torch.zeros(self.num_envs, self.num_actions, device=device)
        self.cadence = torch.full((self.num_envs,), task["nominal_cadence_rad_s"], device=device)
        self.returns = torch.zeros(self.num_envs, device=device)
        self.net_work = torch.zeros_like(self.returns)
        self.rear_drive_work = torch.zeros_like(self.returns)
        self.support_positive_work = torch.zeros_like(self.returns)
        self.forward_good = torch.zeros_like(self.returns)
        self.foot_good = torch.zeros(self.num_envs, 2, device=device)
        self.reverse = torch.zeros_like(self.returns)
        self.origin_crank = self.inner.q0[self.inner.crank_q]
        self.initial_crank = torch.zeros(self.num_envs, device=device)
        self.initial_position = torch.zeros(self.num_envs, 3, device=device)
        self.initial_forward = torch.zeros(self.num_envs, 3, device=device)
        self.sole_sites = torch.tensor(
            [self.model.site(f"{s}_sole_reference").id for s in ("left", "right")], device=device
        )
        self.pedal_sites = torch.tensor(
            [self.model.site(f"{s}_pedal_contact").id for s in ("left", "right")], device=device
        )
        self.reset(torch.arange(self.num_envs, device=device))
        self.num_observations = self.observe().shape[-1]

    def reset(self, ids):
        if ids.numel() == 0:
            return self.observe()
        ids = ids.long()
        self.inner.reset(ids)
        # A rolling rear wheel can overrun a stationary crank through the freewheel.
        # Keep crank, pedals and leg velocities initially consistent with the static BC pose.
        self.inner.v[ids, self.inner.spins[0]] = 0
        self.inner.v[ids[:, None], self.inner.maps["pedal_v"]] = 0
        self.inner.v[ids[:, None], self.inner.maps["leg_v"]] = 0
        self.phase[ids] = 0
        self.previous[ids] = 0
        self.cadence[ids] = self.cfg["nominal_cadence_rad_s"]
        self.returns[ids] = 0
        self.net_work[ids] = 0
        self.rear_drive_work[ids] = 0
        self.support_positive_work[ids] = 0
        self.forward_good[ids] = 0
        self.foot_good[ids] = 0
        self.reverse[ids] = 0
        self.inner.last_support_torque[ids] = 0
        self.inner.sim.data.xfrc_applied[ids] = 0
        self.initial_crank[ids] = self.inner.q[ids, self.inner.crank_q]
        self.inner.sim.forward()
        self.inner.update_finger_contacts()
        self.initial_position[ids] = self.inner.q[ids, :3]
        self.initial_forward[ids] = self.inner.sim.data.xmat[ids, self.inner.frame].reshape(
            -1, 3, 3
        )[:, :, 0]
        return self.observe()

    def observe(self):
        crank = self.inner.q[:, self.inner.crank_q] - self.origin_crank
        error = (self.phase - crank) / self.cfg["max_phase_lead_rad"]
        return torch.cat(
            (
                self.inner.observe(),
                self.phase.sin()[:, None],
                self.phase.cos()[:, None],
                error[:, None],
                self.previous,
                self.inner.support_strength[:, None],
                (self.inner.last_support_torque / self.cfg["support_limit_Nm"])[:, None],
                torch.full_like(crank[:, None], self.cfg["target_speed_mps"] / 4),
                (self.cadence / 8)[:, None],
            ),
            -1,
        ).clone()

    def step(self, actions):
        if actions.shape != (self.num_envs, self.num_actions) or not torch.isfinite(actions).all():
            raise ValueError("Expected finite (num_envs,13) actions")
        actions = actions.clamp(-1, 1)
        crank_before = self.inner.q[:, self.inner.crank_q].clone()
        crank_relative = crank_before - self.origin_crank
        raw = torch.cat(
            (
                self.inner.q[:, self.inner.maps["leg_q"]],
                self.inner.v[:, self.inner.maps["leg_v"]],
                crank_relative.sin()[:, None],
                crank_relative.cos()[:, None],
                self.inner.v[:, self.inner.spins[0], None],
                self.phase.sin()[:, None],
                self.phase.cos()[:, None],
            ),
            -1,
        )
        with torch.no_grad():
            nominal = self.bc((raw - self.mean) / self.scale)
        target = residual_leg_targets(
            nominal, actions[:, :12], self.inner.leg_limits, self.cfg["residual_scale_rad"]
        )
        self.last_nominal = nominal.detach().clone()
        self.last_target = target.detach().clone()
        full = torch.zeros(self.num_envs, 35, device=self.device)
        full[:, LEG] = normalized_joint_targets(target, self.inner.leg_limits)
        self.inner.clear_substep_metrics()
        _, _, terminated, truncated, info = self.inner.step(full)
        crank = self.inner.q[:, self.inner.crank_q] - self.origin_crank
        self.cadence = (
            self.cfg["nominal_cadence_rad_s"]
            + self.cfg["cadence_action_scale_rad_s"] * actions[:, 12]
        ).clamp(self.cfg["minimum_cadence_rad_s"], self.cfg["maximum_cadence_rad_s"])
        self.phase = advance_command_phase(
            self.phase,
            crank,
            self.cadence,
            self.dt,
            self.cfg["max_phase_lead_rad"],
            self.cfg["max_phase_lag_rad"],
        )
        R, velocity, _ = self.inner.state()
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        distance = torch.linalg.vector_norm(
            self.inner.sim.data.site_xpos[:, self.sole_sites]
            - self.inner.sim.data.site_xpos[:, self.pedal_sites],
            dim=-1,
        )
        contacts = self.inner.loaded_steps / self.inner.cfg["control_decimation"]
        reward, terms = pedaling_reward(
            velocity[:, 0],
            self.inner.q[:, self.inner.crank_q] - crank_before,
            self.inner.negative_crank,
            contacts,
            distance,
            self.inner.foot_work,
            roll,
            self.inner.last_support_torque,
            actions,
            self.previous,
            self.cfg,
            self.dt,
            rear_work=self.inner.rear_drive_work,
        )
        penetration_failure = self.inner.substep_penetration > self.cfg["maximum_penetration_m"]
        terminated |= penetration_failure[:, None]
        truncated &= ~terminated
        reward -= self.cfg["termination_penalty"] * terminated[:, 0].float()
        self.returns += reward
        self.net_work += self.inner.foot_work
        self.rear_drive_work += self.inner.rear_drive_work
        self.support_positive_work += self.inner.support_positive_work
        self.forward_good += (
            (velocity[:, 0] >= self.cfg["minimum_speed_mps"])
            & (velocity[:, 0] <= self.cfg["maximum_speed_mps"])
        ).float()
        self.foot_good += contacts
        self.reverse += self.inner.negative_crank
        fraction = self.forward_good / self.inner.length.clamp_min(1)
        foot_fraction = self.foot_good / self.inner.length[:, None].clamp_min(1)
        qualified = truncated[:, 0] & (fraction >= 0.9) & (foot_fraction.min(-1).values >= 0.8)
        qualified &= (self.inner.q[:, self.inner.crank_q] - self.initial_crank) > self.cfg[
            "episode_seconds"
        ]
        seconds = self.inner.length * self.dt
        qualified &= self.net_work >= self.cfg["minimum_drive_power_W"] * seconds
        qualified &= self.rear_drive_work >= self.cfg["minimum_drive_power_W"] * seconds
        qualified &= velocity[:, 0] >= self.cfg["minimum_speed_mps"]
        self.previous.copy_(actions)
        if self.inner.sim.data.actuator_force[:, self.inner.crank_act].abs().max() > 1e-6:
            raise RuntimeError("Crank motor must remain off")
        info.update(
            episode_return=self.returns.clone(),
            pedaling_success=qualified,
            foot_net_work_J=self.net_work.clone(),
            rear_drive_work_J=self.rear_drive_work.clone(),
            support_positive_work_J=self.support_positive_work.clone(),
            foot_contact_fraction=foot_fraction.clone(),
            speed_in_band_fraction=fraction.clone(),
            crank_net_turns=(self.inner.q[:, self.inner.crank_q] - self.initial_crank)
            / (2 * torch.pi),
            crank_reverse_rad=self.reverse.clone(),
            forward_displacement_m=(
                (self.inner.q[:, :3] - self.initial_position) * self.initial_forward
            ).sum(-1),
            support_torque_Nm=self.inner.last_support_torque.clone(),
            penetration_failure=penetration_failure,
            reward_terms={k: v.detach().clone() for k, v in terms.items()},
            phase_reference_rad=self.phase.clone(),
        )
        return self.observe(), reward[:, None], terminated, truncated, info
