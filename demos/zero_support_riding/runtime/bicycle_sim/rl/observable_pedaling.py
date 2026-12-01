"""Observable-leg SAC pilot: frozen upper BC/EMA and optional dissipative crank load."""

import copy
import math
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from skrl.agents.torch.sac import SAC, SAC_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory

from bicycle_sim.rl.energy_audit import SubstepEnergyAudit, actuator_groups
from bicycle_sim.rl.leg_student import (
    load_student,
    observable_leg_state,
    reference_environment,
)
from bicycle_sim.rl.sensor_robustness import (
    SensorController,
    SensorStream,
    unpack_sensors,
    upper_bc_input,
)
from bicycle_sim.rl.skrl_agents import Critic, SquashedPolicy, deterministic_actions
from bicycle_sim.rl.upper_imu_filter import UpperImuFilter

DEFAULTS = {
    "format": "observable_leg_sac_v1",
    "episode_seconds": 20.0,
    "actor_learning_rate": 1e-5,
    "critic_learning_rate": 3e-4,
    "entropy_learning_rate": 3e-5,
    "initial_entropy_value": 1e-4,
    "initial_log_std": -4.0,
    "discount_factor": 0.999,
    "learning_starts_transitions": 2048,
    "replay_transitions": 65536,
    "batch_size": 256,
    "load_start_s": 5.0,
    "load_seconds": 2.0,
    "load_Nm": 1.0,
    "load_velocity_scale_rad_s": 0.5,
}


def dissipative_load(omega, enabled, magnitude, velocity_scale):
    return -magnitude * torch.tanh(omega / velocity_scale) * enabled


def extra_reward(foot_power, rear_power, contact, progress_rate, upper_power, dt):
    moving = (progress_rate > 0.5).float()
    terms = {
        "effective_foot_power": 0.8 * (foot_power / 4).clamp(-2, 3),
        "rear_transmission": 0.3 * (rear_power / 5).clamp(-2, 3),
        "moving_contact": 0.5 * contact.mean(-1) * moving,
        "stall": -0.8 * (progress_rate < 0.3).float(),
        "upper_supply": -0.02 * upper_power.clamp(0, 50),
    }
    return dt * sum(terms.values()), {k: dt * v for k, v in terms.items()}


class ObservableLegEnv:
    num_observations = 190
    num_actions = 13

    def __init__(self, cfg, *, load_mask=None):
        self.cfg = cfg
        self.env, self.upper_policy, _ = reference_environment(
            Path(cfg["upper_checkpoint"]), cfg["num_envs"], cfg["episode_seconds"], cfg["seed"]
        )
        self.inner, self.leg = self.env.inner, self.env.upper.leg_env
        self.device, self.num_envs, self.dt = self.env.device, self.env.num_envs, self.env.dt
        self.model = self.env.model
        for obj in (self.env, self.env.upper, self.leg, self.inner):
            obj.cfg["episode_seconds"] = cfg["episode_seconds"]
        self.inner.max_steps = round(cfg["episode_seconds"] / self.dt)
        self.stream = SensorStream(
            ["noise_ema20"], self.num_envs, seed=cfg["noise_seed"], device=self.device
        )
        # Only base-BC and phase adapters are used: external SAC actions control the legs.
        self.control = SensorController(self.leg, None, self.stream)
        self.imu_filter = UpperImuFilter(["noise_ema20"], self.num_envs, device=self.device)
        self.monitor = SubstepEnergyAudit(self.inner)
        self.groups = actuator_groups(self.model)
        self.upper_ids = self.groups["arms"] + self.groups["waist"] + self.groups["fingers"]
        self.steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.returns = torch.zeros(self.num_envs, device=self.device)
        self.load_work = torch.zeros(self.num_envs, dtype=torch.float64, device=self.device)
        self.load_positive_work = torch.zeros_like(self.load_work)
        self.load_mask = (
            torch.arange(self.num_envs, device=self.device) % 2 == 1
            if load_mask is None
            else torch.as_tensor(load_mask, device=self.device)
        )
        self.last_load = torch.zeros(self.num_envs, device=self.device)
        original = self.inner.physics_substep

        def physical_step():
            before = self.inner.v.clone()
            time = self.steps * self.dt
            enabled = (
                self.load_mask
                & (time >= cfg["load_start_s"])
                & (time < cfg["load_start_s"] + cfg["load_seconds"])
            )
            torque = dissipative_load(
                before[:, self.inner.spins[0]],
                enabled,
                cfg["load_Nm"],
                cfg["load_velocity_scale_rad_s"],
            )
            applied = self.inner.sim.data.qfrc_applied[:]
            applied.zero_()
            applied[:, self.inner.spins[0]] = torque
            assert (torque * before[:, self.inner.spins[0]]).max() <= 1e-6
            original()
            self.monitor.after_step(before)
            work = (
                torque
                * 0.5
                * (before[:, self.inner.spins[0]] + self.inner.v[:, self.inner.spins[0]])
                * self.model.opt.timestep
            )
            work = work.double() * self.monitor.active
            self.load_work += work
            self.load_positive_work += work.clamp_min(0)
            self.last_load = torque

        self.inner.physics_substep = physical_step
        self.reset(torch.arange(self.num_envs, device=self.device))

    def observe(self):
        return observable_leg_state(self.leg, unpack_sensors(self.stream.packet_for("leg")))

    @torch.no_grad()
    def reset(self, ids):
        if ids.numel() == 0:
            return self.observe()
        ids = ids.long()
        self.env.reset(ids)
        self.steps[ids] = 0
        self.returns[ids] = 0
        self.load_work[ids] = 0
        self.load_positive_work[ids] = 0
        self.inner.sim.data.qfrc_applied[:][ids] = 0
        # This task uses zero delivery delay. Preserve other worlds' cached samples.
        keep = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        keep[ids] = False
        old = {
            name: getattr(self.stream, name).clone()
            for name in ("truth", "acquired", "current", "source_step")
        }
        self.control.advance_sensors()
        for name, value in old.items():
            getattr(self.stream, name)[keep] = value[keep]
        self.stream.history[-1][keep] = old["acquired"][keep]
        received = upper_bc_input(self.stream.packet_for("upper"))[:, :2].clone()
        received[:, 0] *= 0.1
        if self.imu_filter.state is None:
            self.imu_filter.state = received
        else:
            self.imu_filter.state[ids] = received[ids]
        for key, value in vars(self.monitor).items():
            if torch.is_tensor(value) and value.ndim and value.shape[0] == self.num_envs:
                value[ids] = True if key == "active" else 0
        return self.observe()

    @torch.no_grad()
    def step(self, actions):
        if actions.shape != (self.num_envs, 13) or not torch.isfinite(actions).all():
            raise ValueError("Expected finite 13D leg actions")
        self.last_observation = self.observe()
        raw_upper = upper_bc_input(self.stream.packet_for("upper"))
        self.last_upper_input = self.imu_filter.apply(raw_upper)
        self.last_upper_action = deterministic_actions(
            self.upper_policy, self.last_upper_input, "sac"
        )
        self.env.upper.requested_upper = (
            self.last_upper_action * self.env.cfg["steering_command_limit"] * self.env.vector
        )
        before_upper = self.monitor.positive[:, self.upper_ids].sum(-1).clone()
        before_crank = self.inner.q[:, self.inner.crank_q].clone()
        _, leg_reward, terminated, truncated, info = self.leg.step(actions)
        self.steps += 1
        self.env.upper.previous.copy_(self.env.upper.requested_upper)
        self.env.previous.copy_(self.last_upper_action)
        self.env.upper.last_leg_actions = actions.clone()
        progress_rate = (self.inner.q[:, self.inner.crank_q] - before_crank) / self.dt
        upper_power = (self.monitor.positive[:, self.upper_ids].sum(-1) - before_upper) / self.dt
        bonus, terms = extra_reward(
            self.inner.foot_work / self.dt,
            self.inner.rear_drive_work / self.dt,
            self.inner.loaded_steps / self.inner.cfg["control_decimation"],
            progress_rate,
            upper_power.float(),
            self.dt,
        )
        reward = leg_reward[:, 0] + bonus
        self.returns += reward
        assert self.inner.sim.data.actuator_force[:, self.inner.crank_act].abs().max() == 0
        assert self.inner.sim.data.xfrc_applied[:].abs().max() == 0
        info.update(
            learner_return=self.returns.clone(),
            student_reward_terms=terms,
            upper_positive_power_W=upper_power.clone(),
            load_work_J=self.load_work.clone(),
            load_positive_work_J=self.load_positive_work.clone(),
            applied_load_Nm=self.last_load.clone(),
        )
        return self.observe(), reward[:, None], terminated, truncated, info


class StudentPolicy(SquashedPolicy):
    def __init__(self, obs, act, device, initial, cfg):
        super().__init__(obs, act, device, [128, 128])
        self.net, self.metadata = load_student(initial, device)
        self.net.requires_grad_(False)
        self.net.net[-1].requires_grad_(True)
        self.log_std.data.fill_(cfg["initial_log_std"])


class StudentCritic(Critic):
    def __init__(self, obs, act, device, mean, scale):
        super().__init__(obs, act, device, [128, 128], q_value=True)
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("scale", scale.detach().clone())

    def compute(self, inputs, role):
        x = (inputs["states"] - self.mean) / self.scale
        return self.net(torch.cat((x, inputs["taken_actions"]), -1)), {}


def make_student_agent(env, cfg, output, *, smoke=False):
    obs = Box(-np.inf, np.inf, shape=(190,), dtype=np.float32)
    act = Box(-1.0, 1.0, shape=(13,), dtype=np.float32)
    policy = StudentPolicy(obs, act, env.device, cfg["initial_student"], cfg)
    models = {"policy": policy}
    for key in ("critic_1", "critic_2", "target_critic_1", "target_critic_2"):
        models[key] = StudentCritic(obs, act, env.device, policy.net.mean, policy.net.scale)
    settings = copy.deepcopy(SAC_DEFAULT_CONFIG)
    settings.update(
        gradient_steps=1,
        batch_size=32 if smoke else cfg["batch_size"],
        discount_factor=cfg["discount_factor"],
        random_timesteps=0,
        learning_starts=2
        if smoke
        else math.ceil(cfg["learning_starts_transitions"] / env.num_envs),
        actor_learning_rate=cfg["actor_learning_rate"],
        critic_learning_rate=cfg["critic_learning_rate"],
        entropy_learning_rate=cfg["entropy_learning_rate"],
        initial_entropy_value=cfg["initial_entropy_value"],
        grad_norm_clip=0.5,
        experiment={
            "directory": str(output),
            "experiment_name": "logs",
            "write_interval": 0,
            "checkpoint_interval": 0,
            "wandb": False,
        },
    )
    memory = RandomMemory(
        memory_size=128 if smoke else math.ceil(cfg["replay_transitions"] / env.num_envs),
        num_envs=env.num_envs,
        device=env.device,
    )
    return SAC(
        models=models,
        memory=memory,
        cfg=settings,
        observation_space=obs,
        action_space=act,
        device=env.device,
    )
