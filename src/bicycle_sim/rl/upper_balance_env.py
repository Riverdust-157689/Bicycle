"""17-action arms/waist balance task with independently frozen leg controllers."""

import json
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box

from bicycle_sim.rl.pedaling_env import PedalingGpuEnv
from bicycle_sim.rl.skrl_agents import SquashedPolicy, deterministic_actions, make_agent
from bicycle_sim.rl.whole_body import ARM, HAND, LEG, WAIST


def combine_upper_commands(full, upper, arm_scale, waist_scale):
    """Adapt this task instance's 17 actions to the existing 35-action layout."""
    if upper.shape != (full.shape[0], 17):
        raise ValueError("Expected (num_envs,17) upper commands")
    result = full.clone()
    upper = upper.clamp(-1, 1)
    result[:, ARM] = upper[:, :14] * arm_scale
    result[:, WAIST] = upper[:, 14:] * waist_scale
    return result


def balance_reward(
    leg_reward, roll, roll_rate, steer, hands, action, previous, terminated, cfg, dt
):
    terms = {
        "pedaling": cfg["leg_reward_scale"] * leg_reward,
        "upright": cfg["reward_upright"] * torch.exp(-(roll / cfg["roll_sigma_rad"]).square()) * dt,
        "roll_rate": -cfg["penalty_roll_rate"] * (roll_rate / 2).square() * dt,
        "steer": -cfg["penalty_steer"] * (steer / 0.4).square() * dt,
        "hands": cfg["reward_both_hands"] * hands.float() * dt,
        "action": -cfg["penalty_upper_action"] * action.square().mean(-1) * dt,
        "smoothness": -cfg["penalty_upper_smoothness"] * (action - previous).square().mean(-1) * dt,
        "termination": -cfg["balance_termination_penalty"] * terminated.float(),
    }
    return torch.stack(list(terms.values())).sum(0), terms


def curriculum_can_advance(episodes, cfg):
    """Use complete independent evaluation cohorts, never training return alone."""
    if len(episodes) != cfg["eval_pairs"]:
        return False
    good = sum(
        r["completed"]
        and r["speed_in_band_fraction"] >= 0.9
        and r["max_abs_roll_rad"] <= cfg["promotion_max_roll_rad"]
        and r["both_hands_fraction"] >= cfg["promotion_hands_fraction"]
        and r["foot_work_J"] >= cfg["promotion_min_power_W"] * r["seconds"]
        and r["rear_work_J"] >= cfg["promotion_min_power_W"] * r["seconds"]
        for r in episodes
    )
    return good / len(episodes) >= cfg["promotion_success_fraction"]


def make_balance_agent(env, cfg, output, *, smoke=False):
    """Pinned SAC factory; initialize gentle exploration and a zero mean command."""
    agent = make_agent("sac", env, cfg, output, smoke=smoke)
    agent.write_interval = agent.checkpoint_interval = 0
    agent._random_timesteps = 0
    with torch.no_grad():
        torch.nn.init.zeros_(agent.models["policy"].net[-1].weight)
        torch.nn.init.zeros_(agent.models["policy"].net[-1].bias)
        agent.models["policy"].log_std.fill_(cfg["initial_log_std"])
        agent.log_entropy_coefficient.fill_(np.log(cfg["initial_entropy_coefficient"]))
    agent._entropy_coefficient = agent.log_entropy_coefficient.detach().exp()
    return agent


class UpperBalanceGpuEnv:
    num_actions = 17

    def __init__(self, cfg, *, device="cuda:0"):
        self.cfg, self.device = cfg, device
        leg_meta = json.loads((Path(cfg["leg_checkpoint"]) / "checkpoint.json").read_text())
        task = leg_meta["task"].copy()
        task.update(
            {
                k: cfg[k]
                for k in [
                    "num_envs",
                    "episode_seconds",
                    "seed",
                    "initial_roll_rad",
                    "support_strength",
                ]
            }
        )
        self.leg_env = PedalingGpuEnv(task, device=device)
        self.inner, self.model = self.leg_env.inner, self.leg_env.model
        self.num_envs, self.dt = self.leg_env.num_envs, self.leg_env.dt
        self.leg_policy = SquashedPolicy(
            Box(-np.inf, np.inf, shape=(self.leg_env.num_observations,), dtype=np.float32),
            Box(-1, 1, shape=(13,), dtype=np.float32),
            device,
            task["hidden_dims"],
        ).to(device)
        self.leg_policy.load_state_dict(
            torch.load(
                Path(cfg["leg_checkpoint"]) / "agent.pt", map_location=device, weights_only=False
            )["policy"]
        )
        self.leg_policy.eval().requires_grad_(False)
        self.previous = torch.zeros(self.num_envs, 17, device=device)
        self.requested_upper = torch.zeros_like(self.previous)
        self.returns = torch.zeros(self.num_envs, device=device)
        self.max_roll = torch.zeros_like(self.returns)
        self.hands_good = torch.zeros_like(self.returns)
        self._physical_step = self.inner.step
        # Instance-local control adapter. Other PedalingGpuEnv instances keep their original step.
        self.inner.step = self._step_with_upper
        aids = torch.cat((self.inner.maps["arm_act"], self.inner.maps["waist_act"])).cpu().numpy()
        self.joint_names = [
            self.model.joint(int(j)).name for j in self.model.actuator_trnid[aids, 0]
        ]
        self.num_observations = self.observe().shape[-1]

    def _step_with_upper(self, full):
        combined = combine_upper_commands(
            full, self.requested_upper, self.cfg["arm_action_scale"], self.cfg["waist_action_scale"]
        )
        torch.testing.assert_close(combined[:, LEG], full[:, LEG], atol=0, rtol=0)
        torch.testing.assert_close(combined[:, HAND], full[:, HAND], atol=0, rtol=0)
        self.last_full_actions = combined.detach().clone()
        return self._physical_step(combined)

    def set_support(self, strength):
        if not 0 <= strength <= 1:
            raise ValueError("Support strength must lie in [0,1]")
        self.cfg["support_strength"] = float(strength)
        self.leg_env.cfg["support_strength"] = float(strength)
        self.inner.support_strength.fill_(strength)

    def reset(self, ids):
        self.leg_env.reset(ids)
        self.previous[ids] = 0
        self.requested_upper[ids] = 0
        self.returns[ids] = 0
        self.max_roll[ids] = 0
        self.hands_good[ids] = 0
        return self.observe()

    def observe(self):
        R, velocity, omega = self.inner.state()
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        direct = torch.stack(
            (
                roll / 0.3,
                omega[:, 0] / 3,
                self.inner.q[:, self.inner.steer_q] / 0.35,
                self.inner.v[:, self.inner.steer_v] / 3,
                velocity[:, 0] / 4,
            ),
            -1,
        )
        return torch.cat((self.leg_env.observe(), self.previous, direct), -1).clone()

    def step(self, action):
        if action.shape != (self.num_envs, 17) or not torch.isfinite(action).all():
            raise ValueError("Expected finite (num_envs,17) balance actions")
        self.requested_upper = action.clamp(-1, 1)
        with torch.no_grad():
            self.last_leg_actions = deterministic_actions(
                self.leg_policy, self.leg_env.observe(), "sac"
            )
        _, leg_reward, terminated, truncated, info = self.leg_env.step(self.last_leg_actions)
        R, _, omega = self.inner.state()
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        reward, terms = balance_reward(
            leg_reward[:, 0],
            roll,
            omega[:, 0],
            info["steer_angle"],
            info["both_hands_contact"],
            self.requested_upper,
            self.previous,
            terminated[:, 0],
            self.cfg,
            self.dt,
        )
        self.returns += reward
        self.max_roll = torch.maximum(self.max_roll, roll.abs())
        self.hands_good += info["both_hands_contact"].float()
        self.previous.copy_(self.requested_upper)
        info.update(
            balance_return=self.returns.clone(),
            max_abs_roll_rad=self.max_roll.clone(),
            both_hands_fraction=self.hands_good / self.inner.length.clamp_min(1),
            balance_reward_terms=terms,
            support_strength=self.inner.support_strength.clone(),
        )
        return self.observe(), reward[:, None], terminated, truncated, info
