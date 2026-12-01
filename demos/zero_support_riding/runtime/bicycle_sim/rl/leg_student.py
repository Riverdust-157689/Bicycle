"""Observation-limited leg distillation; sensor proxies and controller state only."""

import hashlib
import json
import os
from pathlib import Path

import torch
from torch import nn

from bicycle_sim.rl.skrl_agents import mlp

STUDENT_DIM = 190
ACTION_DIM = 13


def read_leg_sensors(leg):
    """Ideal simulation proxies before any policy observation fault is applied."""
    inner = leg.inner
    return {
        "gravity": -inner.sim.data.xmat[:, inner.frame].reshape(-1, 3, 3)[:, 2, :],
        "gyro": inner.sim.data.sensordata[:, inner.gyro_slice],
        "joint_position": inner.q[:, inner.maps["robot_q"]],
        "joint_velocity": inner.v[:, inner.maps["robot_v"]],
        "steer": inner.q[:, inner.steer_q, None],
        "steer_rate": inner.v[:, inner.steer_v, None],
        "crank": inner.q[:, inner.crank_q, None],
        "spins": inner.v[:, inner.spins],
    }


def observable_leg_state(leg, measurements=None):
    """Exactly the non-gap columns of the current 227D actor, built independently.

    Simulator R and gyro stand in for a calibrated bike IMU; joint and spin states
    stand in for encoders. No contact force, pelvis pose/velocity, foot geometry,
    free-pedal hinge, or vehicle linear velocity is read. Hardware is not calibrated here.
    """
    inner = leg.inner
    m = read_leg_sensors(leg) if measurements is None else measurements
    crank = m["crank"][:, 0]
    relative = crank - leg.origin_crank
    result = torch.cat(
        (
            m["gravity"],
            m["gyro"] / 10,
            m["joint_position"] - inner.q0[inner.maps["robot_q"]],
            m["joint_velocity"] / 10,
            m["steer"],
            m["steer_rate"] / 10,
            crank.cos()[:, None],
            crank.sin()[:, None],
            m["spins"] / 15,
            inner.previous,
            inner.offset / inner.cfg["arm_offset_limit_rad"],
            inner.closure,
            (
                2
                * (inner.leg_target - inner.leg_limits[:, 0])
                / (inner.leg_limits[:, 1] - inner.leg_limits[:, 0])
                - 1
            ).clamp(-1, 1),
            inner.waist_offset / inner.waist_scale,
            inner.assistance[:, None],
            leg.phase.sin()[:, None],
            leg.phase.cos()[:, None],
            ((leg.phase - relative) / leg.cfg["max_phase_lead_rad"])[:, None],
            leg.previous,
            torch.zeros_like(relative[:, None]),
            torch.zeros_like(relative[:, None]),
            torch.full_like(relative[:, None], leg.cfg["target_speed_mps"] / 4),
            (leg.cadence / 8)[:, None],
        ),
        -1,
    )
    if leg.cfg["support_strength"] != 0:
        raise ValueError("This student contract is for zero-support deployment")
    if result.shape[-1] != STUDENT_DIM or not torch.isfinite(result).all():
        raise ValueError("Invalid observable student state")
    return result.clone()


class LegStudent(nn.Module):
    """Returns action logits; tanh is applied once at the control interface."""

    def __init__(self, mean, scale, hidden=(128, 128)):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        if (
            self.mean.shape != (STUDENT_DIM,)
            or self.scale.shape != (STUDENT_DIM,)
            or (self.scale <= 0).any()
        ):
            raise ValueError("Invalid student normalization")
        self.hidden = list(hidden)
        self.net = mlp(STUDENT_DIM, ACTION_DIM, hidden)

    def forward(self, raw):
        if raw.shape[-1] != STUDENT_DIM:
            raise ValueError("Student requires 190 sensor/controller features")
        return self.net((raw - self.mean) / self.scale)

    def actions(self, raw):
        return self(raw).tanh()


def save_student(path, model, metadata):
    torch.save(
        {
            "format": "bicycle_observable_leg_student_v1",
            "input_dim": STUDENT_DIM,
            "output_dim": ACTION_DIM,
            "hidden_dims": model.hidden,
            "model_state_dict": model.state_dict(),
            **metadata,
        },
        path,
    )


def load_student(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["format"] != "bicycle_observable_leg_student_v1" or saved["input_dim"] != STUDENT_DIM:
        raise ValueError("Unknown student format")
    state = saved["model_state_dict"]
    model = LegStudent(state["mean"], state["scale"], saved["hidden_dims"])
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False), saved


class LegDispatch(nn.Module):
    """Instance-local adapter for existing deterministic_actions(...). Teacher cannot control student rows."""

    def __init__(self, leg, teacher_net=None, student=None, teacher_count=0):
        super().__init__()
        self.leg = leg
        self.teacher_net = teacher_net
        self.student = student
        self.teacher_count = teacher_count
        self.last_observation = None
        self.last_logits = None

    def forward(self, full_teacher_state):
        x = observable_leg_state(self.leg)
        n = x.shape[0]
        count = self.teacher_count
        result = torch.empty(n, ACTION_DIM, device=x.device, dtype=x.dtype)
        if count:
            result[:count] = self.teacher_net(full_teacher_state[:count])
        if count < n:
            result[count:] = self.student(x[count:])
        self.last_observation = x.detach().clone()
        self.last_logits = result.detach().clone()
        return result


def reference_environment(checkpoint, num_envs, seconds, seed):
    """Rebuild the approved free-frame model and frozen upper BC; no physics changes."""
    from bicycle_sim.rl.steering_env import SteeringGpuEnv
    from bicycle_sim.rl.steering_policy import load_deployment

    policy, saved = load_deployment(checkpoint, "cuda:0")
    if saved.get("training_stage") != "bc_balance_only":
        raise ValueError("Use the frozen upper BC deployment")
    if "runtime_root" in saved:
        os.chdir((Path(checkpoint).parent / saved["runtime_root"]).resolve())
    task = dict(
        saved["task"], num_envs=num_envs, episode_seconds=max(5.0, seconds + 0.04), seed=seed
    )
    env = SteeringGpuEnv(task)
    torch.manual_seed(seed)
    env.reset(torch.arange(num_envs, device=env.device))
    assert env.model.neq == 0 and env.dt == 0.02 and env.model.opt.timestep == 0.002
    assert env.inner.m.actuator_trnid[:, 0].tolist().count(env.inner.m.joint("steer").id) == 0
    return env, policy, saved


def snapshot_sources(output, checkpoint, env, script):
    """Snapshot source text and all policy dependencies; keep original files immutable."""
    import shutil

    root = Path(__file__).resolve().parents[3]
    leg = env.upper.leg_env
    paths = [
        Path(checkpoint),
        Path(env.cfg["leg_checkpoint"]) / "agent.pt",
        Path(env.cfg["leg_checkpoint"]) / "checkpoint.json",
        Path(leg.cfg["bc_model_dir"]) / "model.pt",
        Path(leg.cfg["bc_model_dir"]) / "preprocessing.json",
        Path(leg.cfg["model_config"]),
        Path(script),
    ]
    paths += [
        root / "src/bicycle_sim/rl" / name
        for name in (
            "leg_student.py",
            "energy_audit.py",
            "deployment_observations.py",
            "rider_gpu_env.py",
            "pedaling_env.py",
            "upper_balance_env.py",
            "steering_env.py",
            "steering_policy.py",
            "skrl_agents.py",
        )
    ]
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (output / "sources").mkdir()
    for p in paths:
        if p.suffix in (".py", ".json"):
            shutil.copyfile(p, output / "sources" / p.name)
    return hashes


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sources_unchanged(hashes):
    return all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in hashes.items()
    )
