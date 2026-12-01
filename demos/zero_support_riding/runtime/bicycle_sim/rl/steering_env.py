"""One-dimensional learned arm coordination; zero support and independently frozen legs."""

import json
from pathlib import Path

import torch

from bicycle_sim.rl.steering_policy import FEATURES, heading_geometry
from bicycle_sim.rl.upper_balance_env import UpperBalanceGpuEnv


class SteeringGpuEnv:
    num_actions = 1
    num_observations = len(FEATURES)

    def __init__(self, cfg, *, device="cuda:0"):
        if cfg["support_strength"] != 0:
            raise ValueError("This task is explicitly zero-support")
        self.cfg, self.device = cfg, device
        self.upper = UpperBalanceGpuEnv(cfg, device=device)
        self.inner, self.model = self.upper.inner, self.upper.model
        self.num_envs, self.dt = self.upper.num_envs, self.upper.dt
        basis = json.loads(Path(cfg["steering_basis"]).read_text())
        if basis["joint_names"] != self.upper.joint_names:
            raise ValueError("Steering basis joint order mismatch")
        self.vector = torch.tensor(
            basis["steering_vector_normalized"], device=device, dtype=torch.float32
        )
        if (
            self.vector.shape != (17,)
            or self.vector[14:].abs().max() != 0
            or self.vector.abs().max() > 1
        ):
            raise ValueError("This task changes only coordinated arm targets")
        self.previous = torch.zeros(self.num_envs, 1, device=device)
        self.returns = torch.zeros(self.num_envs, device=device)
        self.heading_integral = torch.zeros(self.num_envs, device=device)
        self.lateral_integral = torch.zeros(self.num_envs, device=device)
        self.max_lateral = torch.zeros(self.num_envs, device=device)

    def reset(self, ids):
        self.upper.reset(ids)
        self.previous[ids] = 0
        self.returns[ids] = 0
        self.heading_integral[ids] = 0
        self.lateral_integral[ids] = 0
        self.max_lateral[ids] = 0
        return self.observe()

    def geometry(self):
        R, velocity, omega = self.inner.state()
        error, lateral = heading_geometry(
            R, self.inner.q, self.upper.leg_env.initial_position, self.upper.leg_env.initial_forward
        )
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        return roll, velocity, omega, error, lateral

    def observe(self):
        roll, velocity, omega, error, lateral = self.geometry()
        crank = self.inner.q[:, self.inner.crank_q] - self.upper.leg_env.origin_crank
        return torch.stack(
            (
                roll / 0.1,
                omega[:, 0],
                self.inner.q[:, self.inner.steer_q] / 0.35,
                self.inner.v[:, self.inner.steer_v] / 3,
                velocity[:, 0] / 4,
                velocity[:, 1] / 2,
                omega[:, 2] / 2,
                error.sin(),
                error.cos(),
                lateral / 5,
                crank.sin(),
                crank.cos(),
                self.inner.v[:, self.inner.spins[0]] / 8,
                self.previous[:, 0],
            ),
            -1,
        ).clone()

    def step(self, action):
        if action.shape != (self.num_envs, 1) or not torch.isfinite(action).all():
            raise ValueError("Expected finite scalar commands")
        action = action.clamp(-1, 1)
        upper = action * self.cfg["steering_command_limit"] * self.vector
        _, balance, terminated, truncated, info = self.upper.step(upper)
        roll, _, omega, error, lateral = self.geometry()
        heading = (
            self.cfg["reward_heading"]
            * torch.exp(-(error / self.cfg["heading_sigma_rad"]).square())
            * self.dt
        )
        lane = (
            -self.cfg["penalty_lateral"]
            * (lateral / self.cfg["lateral_sigma_m"]).square().clamp(max=100)
            * self.dt
        )
        rate = -self.cfg["penalty_yaw_rate"] * omega[:, 2].square() * self.dt
        reward = balance[:, 0] + heading + lane + rate
        self.returns += reward
        self.heading_integral += error.abs() * self.dt
        self.lateral_integral += lateral.abs() * self.dt
        self.max_lateral = torch.maximum(self.max_lateral, lateral.abs())
        self.previous.copy_(action)
        assert self.inner.sim.data.xfrc_applied[:, :, :3].abs().max() == 0
        assert info["support_torque_Nm"].abs().max() == 0
        info.update(
            steering_return=self.returns.clone(),
            heading_error_rad=error.clone(),
            lateral_m=lateral.clone(),
            roll_rad=roll.clone(),
            roll_rate=omega[:, 0].clone(),
            heading_absolute_integral=self.heading_integral.clone(),
            lateral_absolute_integral=self.lateral_integral.clone(),
            max_abs_lateral_m=self.max_lateral.clone(),
        )
        return self.observe(), reward[:, None], terminated, truncated, info
