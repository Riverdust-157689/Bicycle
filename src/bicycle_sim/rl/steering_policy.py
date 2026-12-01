"""Learned coordinated arm policy: cloned neural balance plus a learned SAC residual."""

import copy
import math

import numpy as np
import torch
from gymnasium.spaces import Box
from skrl.agents.torch.sac import SAC, SAC_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from torch import nn

from bicycle_sim.rl.skrl_agents import Critic, SquashedPolicy, mlp

FEATURES = [
    "roll_rad/.1",
    "roll_rate_rad_s",
    "steer_rad/.35",
    "steer_rate_rad_s/3",
    "forward_speed_mps/4",
    "lateral_speed_mps/2",
    "yaw_rate_rad_s/2",
    "sin(target_heading-current_heading)",
    "cos(target_heading-current_heading)",
    "lateral_displacement_m/5",
    "sin(relative_crank_angle)",
    "cos(relative_crank_angle)",
    "crank_speed_rad_s/8",
    "previous_normalized_command",
]
FEATURE_SCALES = [0.1, 1.0, 0.35, 3.0, 4.0, 2.0, 2.0, 1.0, 1.0, 5.0, 1.0, 1.0, 8.0, 1.0]


def balance_teacher(roll, rate, kp=30.0, kd=2.0, limit=0.8):
    """Analytic teacher used for data labels and explicit control comparisons only."""
    return (-(kp * roll + kd * rate) / limit).clamp(-1, 1)


def heading_geometry(rotation, position, origin, forward):
    current = rotation[:, :2, 0]
    target = forward[:, :2]
    error = torch.atan2(
        current[:, 0] * target[:, 1] - current[:, 1] * target[:, 0], (current * target).sum(-1)
    )
    left = torch.stack((-target[:, 1], target[:, 0]), -1)
    left = left / torch.linalg.vector_norm(left, dim=-1, keepdim=True).clamp_min(1e-8)
    lateral = ((position[:, :2] - origin[:, :2]) * left).sum(-1)
    return error, lateral


class OddBalanceNet(nn.Module):
    """Learn an odd feedback mapping, preserving exactly zero command at zero tilt/rate."""

    def __init__(self, hidden):
        super().__init__()
        self.network = mlp(2, 1, hidden)

    def forward(self, states):
        return 0.5 * (self.network(states) - self.network(-states))


class OddHeadingResidual(nn.Module):
    """Mirror-symmetric correction; exactly zero when course errors/rates are zero."""

    def __init__(self, hidden, indices):
        super().__init__()
        self.indices = indices
        self.network = mlp(len(indices), 1, hidden)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, states):
        x = states[:, self.indices]
        return 0.5 * (self.network(x) - self.network(-x))


class SteeringNet(nn.Module):
    def __init__(self, cfg, base_state=None):
        super().__init__()
        self.base = OddBalanceNet(cfg["bc_hidden_dims"])
        if base_state is not None:
            self.base.load_state_dict(base_state)
        self.base.requires_grad_(False)
        if cfg.get("odd_heading_residual", False):
            self.residual = OddHeadingResidual(
                cfg["hidden_dims"], cfg["residual_observation_indices"]
            )
        else:
            self.residual = mlp(len(FEATURES), 1, cfg["hidden_dims"])
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
        self.scale = cfg["residual_raw_scale"]

    def forward(self, states):
        return self.base(states[:, :2]) + self.scale * torch.tanh(self.residual(states))


class SteeringPolicy(SquashedPolicy):
    def __init__(self, device, cfg, base_state=None):
        super().__init__(
            Box(-np.inf, np.inf, shape=(len(FEATURES),), dtype=np.float32),
            Box(-1, 1, shape=(1,), dtype=np.float32),
            device,
            cfg["hidden_dims"],
        )
        self.net = SteeringNet(cfg, base_state)
        self.to(device)


def make_steering_agent(env, cfg, output, base_state, *, smoke=False):
    obs = Box(-np.inf, np.inf, shape=(len(FEATURES),), dtype=np.float32)
    act = Box(-1, 1, shape=(1,), dtype=np.float32)
    models = {"policy": SteeringPolicy(env.device, cfg, base_state)}
    for name in ("critic_1", "critic_2", "target_critic_1", "target_critic_2"):
        models[name] = Critic(obs, act, env.device, cfg["hidden_dims"], q_value=True).to(env.device)
    settings = copy.deepcopy(SAC_DEFAULT_CONFIG)
    settings.update(
        batch_size=32 if smoke else cfg["sac_batch_size"],
        actor_learning_rate=cfg["actor_learning_rate"],
        critic_learning_rate=cfg["critic_learning_rate"],
        entropy_learning_rate=cfg["entropy_learning_rate"],
        discount_factor=cfg["discount_factor"],
        gradient_steps=1,
        random_timesteps=0,
        learning_starts=1
        if smoke
        else math.ceil(cfg["sac_learning_starts_transitions"] / env.num_envs),
        initial_entropy_value=cfg["initial_entropy_coefficient"],
        experiment={
            "directory": str(output),
            "experiment_name": "logs",
            "write_interval": 0,
            "checkpoint_interval": 0,
            "wandb": False,
        },
    )
    memory = RandomMemory(
        memory_size=128 if smoke else math.ceil(cfg["sac_replay_transitions"] / env.num_envs),
        num_envs=env.num_envs,
        device=env.device,
    )
    agent = SAC(
        models=models,
        memory=memory,
        observation_space=obs,
        action_space=act,
        device=env.device,
        cfg=settings,
    )
    with torch.no_grad():
        agent.policy.log_std.fill_(cfg["initial_log_std"])
    return agent


def save_deployment(path, policy, cfg, joint_names, basis):
    torch.save(
        {
            "format": "bicycle_upper_steering_v1",
            "task": cfg,
            "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
            "feature_order": FEATURES,
            "feature_scales": FEATURE_SCALES,
            "action_dim": 1,
            "upper_joint_names": joint_names,
            "steering_vector_normalized": basis,
            "uses_analytic_balance_feedback": False,
            "description": "Learned BC balance network plus learned SAC residual; legs frozen; waist/fingers nominal",
        },
        path,
    )


def load_deployment(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["format"] != "bicycle_upper_steering_v1" or saved["feature_order"] != FEATURES:
        raise ValueError("Unknown steering policy interface")
    policy = SteeringPolicy(device, saved["task"])
    policy.load_state_dict(saved["policy_state_dict"])
    return policy.eval().requires_grad_(False), saved
