"""Actual-prefix DPPO rollouts, configurable zero-speed starts and episode boundaries."""

import numpy as np
import torch

from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_dataset import build_start, install_start
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, require_unassisted
from bicycle_sim.control.pedaling_startup import configured_start_phases
from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint
from bicycle_sim.rl.riding_speed import EpisodeSpeedMetrics


def contact_termination(reward, terminated, truncated, contact_failed, penalty, *, enabled=True):
    """Diagnostics may continue through contact faults, never through physical failure."""
    if enabled:
        reward = reward - penalty * (contact_failed & ~terminated).float()
        terminated = terminated | contact_failed
    return reward, terminated, truncated & ~terminated


def require_roll_support_only(env):
    """Road balance aid may rotate the frame; it cannot propel wheels/crank."""
    wrench = env.sim.data.xfrc_applied[:].clone()
    torque = wrench[:, env.frame, 3:].clone()
    wrench[:, env.frame, 3:] = 0
    rotation, _, _ = env.state()
    axis = rotation[:, :, 0].clone()
    axis[:, 2] = 0
    axis /= axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    perpendicular = torque - (torque * axis).sum(-1, keepdim=True) * axis
    # Torque uses the PRE-substep axis; allow the small yaw change in that
    # final 2 ms physics substep, without allowing a pitch/yaw controller.
    magnitude = torque.norm(dim=-1)
    violation = torch.stack(
        (
            ~torch.isfinite(torque).all(),
            wrench.abs().max() > 1e-6,
            torque[:, 2].abs().max() > 1e-6,
            (perpendicular.norm(dim=-1) > 0.01 * magnitude + 1e-4).any(),
            (
                magnitude
                > env.cfg["d_curriculum"]["roll_max_torque_Nm"]
                * env.cfg.get("d_balance_support_scale", 1.0)
                + 1e-4
            ).any(),
            env.assistance.abs().max() > 1e-6,
            env.sim.data.actuator_force[:, env.crank_act].abs().max() > 1e-6,
            env.sim.data.qfrc_applied[:].abs().max() > 1e-6,
        )
    ).any()
    if bool(violation):
        raise RuntimeError(
            "Road startup detected propulsion assistance or an invalid support wrench"
        )


class PedalingDppoStand:
    """Fixed stand or released-frame road with full roll support, no power reward.

    The historical class name remains compatible with the stage-one entry.
    Terminate at the same contact constraints as IL evaluation.
    Native support exists solely for explicit single-world CPU regression tests.
    Production CLI constructs RiderGpuEnv and never falls back to this backend.
    """

    def __init__(self, env, *, backend="gpu", seed=42, terminate_on_contact_failure=True):
        self.env, self.backend = env, backend
        self.terminate_on_contact_failure = terminate_on_contact_failure
        self.num_envs, self.device, self.dt = env.num_envs, env.device, env.dt
        self.cfg = env.cfg
        if self.cfg.get("leg_control_mode") != "direct_position":
            raise ValueError("DPPO requires absolute actions")
        self.supported_road = not bool(self.cfg.get("d_stationary_trainer"))
        if self.cfg.get("d_curriculum_fixed_transitions") != 0:
            raise ValueError("This DPPO stage must hold support/auxiliary curriculum fixed")
        self.speed_metrics = EpisodeSpeedMetrics(
            self.num_envs, env.max_steps, self.dt, self.cfg["speed_objective"], self.device
        )
        self.distance = torch.zeros(self.num_envs, device=self.device)
        self.backward_turns = torch.zeros(self.num_envs, device=self.device)
        # Use the same original CPU precision as the six-phase IL initializer;
        # do not regenerate IK from already-rounded GPU tables/controller data.
        built = build_rider_model(env.cfg)
        if model_fingerprint(built[0]) != model_fingerprint(env.m):
            raise ValueError("DPPO reset initializer and simulation physics differ")
        self.phases = configured_start_phases(self.cfg)
        self.phase_values = torch.tensor(self.phases, dtype=torch.float32, device=self.device)
        starts = [build_start(built, phase) for phase in self.phases]
        self.starts = torch.as_tensor(
            np.stack([s[0] for s in starts]),
            dtype=torch.float32,
            device=env.device,
        )
        self.controls = torch.as_tensor(
            np.stack([s[1] for s in starts]),
            dtype=torch.float32,
            device=env.device,
        )
        self.initialization = [s[2] for s in starts]
        self.start_velocities = torch.zeros(
            len(starts), env.m.nv, dtype=torch.float32, device=env.device
        )
        self.moving_start = self.cfg.get("d_moving_start")
        if self.moving_start is not None:
            from bicycle_sim.control.lookup_balance import rolling_start_velocity

            initial = self.moving_start
            q, v = np.asarray(initial["qpos"]), np.asarray(initial["qvel"])
            if self.phases != (0.0,) or q.shape != (env.m.nq,) or v.shape != (env.m.nv,):
                raise ValueError("Moving start needs the one recorded phase-zero state")
            if not np.isfinite(q).all() or not np.isfinite(v).all():
                raise ValueError("Nonfinite moving start")
            expected, _ = rolling_start_velocity(env.m, q, initial["initial_forward_speed_mps"])
            if not np.allclose(q, starts[0][0], atol=3e-6, rtol=0) or not np.allclose(
                v, expected, atol=1e-6, rtol=0
            ):
                raise ValueError(
                    "Moving start differs from the recorded nominal cold-start protocol"
                )
            self.starts[0] = torch.as_tensor(q, dtype=torch.float32, device=env.device)
            self.start_velocities[0] = torch.as_tensor(v, dtype=torch.float32, device=env.device)
            self.initialization[0].update(
                initial_velocity="recorded_moving_start",
                initial_forward_speed_mps=initial["initial_forward_speed_mps"],
                initial_crank_speed_rad_s=initial["initial_crank_speed_rad_s"],
            )
        self.phase_index = torch.arange(env.num_envs, device=env.device) % len(starts)
        self.reset_count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.generator = torch.Generator(device=env.device).manual_seed(seed)
        env._planning_pedal_halfsize = torch.as_tensor(
            env.m.geom_size[env.contact_geometry.pedals], dtype=torch.float32, device=env.device
        )
        self.monitor = PedalingContactMonitor(
            env.num_envs,
            env.device,
            PedalingMpcSettings(**self.cfg.get("d_moving_start_contact_settings", {})),
        )

    def contact_metrics(self):
        metrics = self.monitor.metrics()
        if self.moving_start is not None:
            from bicycle_sim.control.balance_mpc import hard_contact_failure

            env = self.env
            geometry = env.contact_geometry.measure(
                env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
            )
            metrics["legacy_reference_contact_flag"] = metrics["contact_constraint_failure"]
            metrics["contact_constraint_failure"] = hard_contact_failure(
                self.monitor, metrics, geometry, self.monitor.settings
            )
        return metrics

    def observe(self):
        return self.env.observe()

    def reset(self, ids):
        ids = ids.long()
        if not len(ids):
            return self.observe()
        # Balanced first cohort; later resets cycle only through selected starts.
        self.phase_index[ids] = (ids + self.reset_count[ids]) % len(self.phases)
        phase = self.phase_index[ids]
        q, controls = self.starts[phase], self.controls[phase]
        if self.backend == "native":
            if self.num_envs != 1 or len(ids) != 1:
                raise ValueError("Native diagnostic is single-world only")
            install_start(
                self.env,
                q[0].cpu().numpy(),
                controls[0].cpu().numpy(),
                "native",
                initial_qvel=self.start_velocities[phase][0].cpu().numpy(),
            )
        else:
            env = self.env
            env.reset(ids)
            env.sim.data.qpos[ids] = q
            env.sim.data.qvel[ids] = self.start_velocities[phase]
            env.sim.data.ctrl[ids] = controls
            env.leg_target[ids] = controls[:, env.maps["leg_act"]]
            env.d_start_phase[ids] = q[:, env.crank_q]
            env.sim.data.qacc_warmstart[ids] = 0
            env.sim.forward()
            # Match install_start's cold integration state after derived-data
            # refresh, rather than inheriting the accepted pose's solver seed.
            env.sim.data.qacc_warmstart[ids] = 0
            env.update_finger_contacts()
            if bool(((env.v[ids] - self.start_velocities[phase]).abs() > 1e-6).any()):
                raise RuntimeError("DPPO reset velocity differs from its configured start")
        self.reset_count[ids] += 1
        self.monitor.reset_worlds(ids)
        self.speed_metrics.reset(ids)
        self.distance[ids] = 0
        self.backward_turns[ids] = 0
        return self.observe()

    def step(self, action):
        env = self.env
        previous = env.previous.clone()
        crank_before = env.q[:, env.crank_q].clone()
        self.monitor.begin_step()
        observation, reward, terminated, truncated, info = env.step(
            action, substep_callback=self.monitor.sample_gpu
        )
        if self.supported_road and self.moving_start is None:
            require_roll_support_only(env)
        elif not self.supported_road:
            require_unassisted(env)
        terminated, truncated = terminated.flatten(), truncated.flatten()
        if self.backend == "native":
            from bicycle_sim.rl.d_curriculum import riding_reward

            geometry = env.contact_geometry.measure(
                env.sim.data, env.leg_target, env.q[:, env.maps["leg_q"]], env.leg_limits
            )
            rotation, velocity, omega = env.state()
            terminated |= torch.acos(rotation[:, 2, 2].clamp(-1, 1)) > env.cfg["fall_angle_rad"]
            contact_terms = {}
            rate, _, main, auxiliary = riding_reward(
                rotation,
                velocity,
                omega,
                action,
                previous,
                env.support_forces[:, 1:],
                env.finger_forces,
                env.v[:, env.spins[0]],
                None,
                1.0,
                env.cfg,
                contact_state=geometry,
                motion_state={
                    "crank_delta_rad": env.q[:, env.crank_q] - crank_before,
                    "dt": env.dt,
                },
                terms=contact_terms,
            )
            reward = rate * env.dt - env.cfg["failure_penalty"] * terminated.float()
            info.update(contact_terms, d_main_reward_rate=main, d_auxiliary_reward_rate=auxiliary)
        reward = reward.flatten()
        contact_failed = self.contact_metrics()["contact_constraint_failure"].clone()
        physical_terminated = terminated.clone()
        reward, terminated, truncated = contact_termination(
            reward,
            terminated,
            truncated,
            contact_failed,
            env.cfg["failure_penalty"],
            enabled=self.terminate_on_contact_failure,
        )
        _, velocity, _ = env.state()
        self.distance += velocity[:, 0] * self.dt
        self.backward_turns += (crank_before - env.q[:, env.crank_q]).clamp_min(0) / (2 * torch.pi)
        info = {
            **info,
            **self.speed_metrics.update(velocity[:, 0], env.length, truncated),
            "forward_speed_mps": velocity[:, 0],
            "forward_distance_m": self.distance.clone(),
            "backward_crank_turns": self.backward_turns.clone(),
            "contact_constraint_failure": contact_failed,
            "physical_terminated": physical_terminated,
            "phase_deg": self.phase_values[self.phase_index],
            "episode_seconds": env.length * env.dt,
            "net_crank_turns": (env.q[:, env.crank_q] - self.starts[self.phase_index, env.crank_q])
            / (2 * torch.pi),
        }
        if not bool(torch.isfinite(observation).all()) or not bool(torch.isfinite(reward).all()):
            raise FloatingPointError("Nonfinite DPPO environment observation/reward")
        return observation, reward, terminated, truncated, info


class ChunkCollector:
    """Independent action queues; a failure never truncates other worlds.

    A batch spans chunks * execution_horizon physical steps per world. Each
    world emits chronologically ordered decisions, ending at its own queue or
    episode boundary. The last partial decision is bootstrapped at the batch
    boundary, so no old-policy actions survive an optimizer update. Unequal
    decision counts are tail-padded and explicitly masked out of GAE/PPO.
    """

    def __init__(self, env, policy, *, seed, gamma):
        self.env, self.policy, self.gamma = env, policy, gamma
        self.generator = torch.Generator(device=env.device).manual_seed(seed)
        observation = env.reset(torch.arange(env.num_envs, device=env.device))
        self.history = observation[:, None].repeat(1, policy.settings.observation_horizon, 1)
        self.episode_returns = torch.zeros(env.num_envs, device=env.device)
        self.transitions = 0

    @torch.no_grad()
    def collect(self, chunks):
        if type(chunks) is not int or chunks < 1:
            raise ValueError("Positive rollout chunk budget required")
        n, device = self.env.num_envs, self.env.device
        horizon = self.policy.settings.execution_horizon
        records, episodes = [[] for _ in range(n)], []
        position = torch.full((n,), horizon, device=device, dtype=torch.long)
        pending = torch.zeros(n, horizon, 35, device=device)
        reward = torch.zeros(n, device=device)
        start = {}

        def finish(ids, terminated, done, *, boundary=False):
            values = {
                **{key: value[ids] for key, value in start.items()},
                "rewards": reward[ids],
                "next_values": self.policy.value(self.history[ids]),
                "terminated": terminated[ids],
                "done": done[ids],
                "durations": position[ids],
                "boundary_cut": torch.full((len(ids),), boundary, device=device, dtype=torch.bool),
            }
            for j, i in enumerate(ids.tolist()):
                records[i].append({key: value[j].clone() for key, value in values.items()})

        for _ in range(chunks * horizon):
            ids = (position >= horizon).nonzero().flatten()
            if len(ids):
                observations = self.history[ids].clone()
                sample = self.policy.sample_chain(
                    observations, generator=self.generator, explore=True
                )
                initial = {
                    "observations": observations,
                    "chains": sample.chains,
                    "old_log_probs": self.policy.chain_log_probabilities(
                        observations, sample.chains
                    ),
                    "values": self.policy.value(observations),
                }
                for key, value in initial.items():
                    if key not in start:
                        start[key] = value.new_zeros((n, *value.shape[1:]))
                    start[key][ids] = value
                pending[ids] = sample.actions[:, :horizon]
                position[ids] = 0
                reward[ids] = 0
            action = pending[torch.arange(n, device=device), position]
            obs, r, terminated, truncated, info = self.env.step(action)
            terminated, truncated, r = terminated.flatten(), truncated.flatten(), r.flatten()
            self.history = torch.cat((self.history[:, 1:], obs[:, None]), dim=1)
            reward += self.gamma**position * r
            self.episode_returns += r
            self.transitions += n
            position += 1
            done = terminated | truncated
            completed = ((position >= horizon) | done).nonzero().flatten()
            if len(completed):
                finish(completed, terminated, done)
            if bool(done.any()):
                ids = done.nonzero().flatten()
                for i in ids.tolist():
                    episodes.append(
                        {
                            "return": float(self.episode_returns[i]),
                            "duration_s": float(info["episode_seconds"][i]),
                            "net_crank_turns": float(info["net_crank_turns"][i]),
                            "terminated": bool(terminated[i]),
                            "truncated": bool(truncated[i]),
                            "contact_failure": bool(info["contact_constraint_failure"][i]),
                            "phase_deg": float(info["phase_deg"][i])
                            if "phase_deg" in info
                            else None,
                            **{
                                k: float(info[k][i])
                                for k in (
                                    "forward_speed_mps",
                                    "forward_distance_m",
                                    "backward_crank_turns",
                                    "episode_mean_forward_speed_mps",
                                    "episode_speed_in_band_fraction",
                                    "episode_tail_speed_in_band_fraction",
                                )
                                if k in info
                            },
                            "supported_speed_qualified": bool(info["speed_qualified_success"][i])
                            if "speed_qualified_success" in info
                            else False,
                        }
                    )
                reset_observation = self.env.reset(ids)
                self.history[ids] = reset_observation[ids, None].expand(
                    -1, self.history.shape[1], -1
                )
                self.episode_returns[ids] = 0
                position[ids] = horizon
        partial = ((position > 0) & (position < horizon)).nonzero().flatten()
        if len(partial):
            zeros = torch.zeros(n, device=device, dtype=torch.bool)
            finish(partial, zeros, zeros, boundary=True)
        longest = max(map(len, records))
        template = records[0][0]
        batch = {
            key: value.new_zeros((longest, n, *value.shape)) for key, value in template.items()
        }
        batch["valid"] = torch.zeros(longest, n, device=device, dtype=torch.bool)
        for i, world in enumerate(records):
            batch["valid"][: len(world), i] = True
            for key in template:
                batch[key][: len(world), i] = torch.stack([row[key] for row in world])
        return batch, episodes
