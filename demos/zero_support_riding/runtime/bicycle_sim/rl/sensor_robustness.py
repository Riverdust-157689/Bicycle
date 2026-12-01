"""Sampled policy-sensor faults shared by leg student, base BC, phase controller and upper BC."""

from collections import deque

import torch
from torch import nn

from bicycle_sim.rl.leg_student import observable_leg_state, read_leg_sensors
from bicycle_sim.rl.pedaling_env import advance_command_phase

FIELDS = {
    "gravity": slice(0, 3),
    "gyro": slice(3, 6),
    "joint_position": slice(6, 49),
    "joint_velocity": slice(49, 92),
    "steer": slice(92, 93),
    "steer_rate": slice(93, 94),
    "crank": slice(94, 95),
    "spins": slice(95, 98),
}
PROFILES = {
    "legacy": (False, 0),
    "ideal": (False, 0),
    "noise": (True, 0),
    "delay20": (False, 1),
    "noise_delay20": (True, 1),
    "noise_delay40": (True, 2),
    "leg_noise": (True, 0),
    "upper_noise": (True, 0),
    "upper_noise_ema20": (True, 0),
    "upper_noise_ema40": (True, 0),
    "noise_ema20": (True, 0),
    "noise_ema40": (True, 0),
    "noise_delay20_ema20": (True, 1),
    "noise_delay20_ema40": (True, 1),
}
NOISE_STD = {
    "gravity": 0.002,  # radians of independent body-axis orientation error, not vector noise
    "gyro": 0.01,  # rad/s
    "joint_position": 0.002,  # rad
    "joint_velocity": 0.02,  # rad/s
    "steer": 0.002,
    "steer_rate": 0.02,
    "crank": 0.002,
    "spins": 0.02,
}


def pack_sensors(measurements):
    return torch.cat([measurements[k] for k in FIELDS], -1).clone()


def unpack_sensors(packet):
    if packet.shape[-1] != 98:
        raise ValueError("Expected 98 raw sensor values")
    return {k: packet[:, index] for k, index in FIELDS.items()}


def rotate_gravity(gravity, angles):
    """Three orthogonal rotations preserve unit gravity, including coupled sin/cos representation."""
    g = gravity.clone()
    for axis, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        ca, sa = angles[:, axis].cos(), angles[:, axis].sin()
        ga, gb = g[:, a].clone(), g[:, b].clone()
        g[:, a], g[:, b] = ca * ga - sa * gb, sa * ga + ca * gb
    return g


class SensorStream:
    """Noise at acquisition, then delayed delivery; startup holds the first acquired sample.

    All randomness originates on CPU for reproducible CPU/GPU reconstruction.
    Controller internal state is not included in this stream and is never delayed.
    """

    def __init__(self, profiles, pairs, *, seed=16042, device="cpu", shared_noise=False):
        self.profiles, self.pairs = profiles, pairs
        self.names = [p for p in profiles for _ in range(pairs)]
        self.device = device
        self.shared_noise = shared_noise
        self.delay = torch.tensor([PROFILES[p][1] for p in self.names], device=device)
        self.enabled = torch.tensor([PROFILES[p][0] for p in self.names], device=device)
        self.legacy = torch.tensor([p == "legacy" for p in self.names], device=device)
        self.routes = {
            "leg": torch.tensor(
                [
                    p not in ("legacy", "ideal") and not p.startswith("upper_noise")
                    for p in self.names
                ],
                device=device,
            ),
            "upper": torch.tensor(
                [p not in ("legacy", "ideal", "leg_noise") for p in self.names], device=device
            ),
        }
        self.std = torch.zeros(98, device=device)
        for k, index in FIELDS.items():
            self.std[index] = NOISE_STD[k]
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.history = deque(maxlen=int(self.delay.max()) + 1)
        self.index = -1
        self.current = self.acquired = self.source_step = self.truth = None

    def packet_for(self, consumer):
        """A bypassed consumer receives the current true sample, with no sensor faults."""
        return torch.where(self.routes[consumer][:, None], self.current, self.truth)

    def ideal_mask(self, consumer):
        return ~self.routes[consumer] | (~self.enabled & (self.delay == 0))

    def push(self, true_packet):
        if true_packet.shape != (len(self.names), 98) or not torch.isfinite(true_packet).all():
            raise ValueError("Invalid sensor acquisition")
        self.index += 1
        self.truth = true_packet.clone()
        shape = (self.pairs, 98) if self.shared_noise else true_packet.shape
        noise = torch.randn(shape, generator=self.rng).clamp(-3, 3).to(self.device)
        if self.shared_noise:
            noise = noise.repeat(len(self.profiles), 1)
        eps = noise * self.std * self.enabled[:, None]
        self.acquired = true_packet + eps
        rotated = rotate_gravity(true_packet[:, :3], eps[:, :3])
        self.acquired[:, :3] = torch.where(self.enabled[:, None], rotated, true_packet[:, :3])
        self.history.append(self.acquired.clone())
        stack = torch.stack(list(self.history))
        local = (len(self.history) - 1 - self.delay).clamp_min(0)
        worlds = torch.arange(len(self.names), device=self.device)
        self.current = stack[local, worlds].clone()
        self.source_step = (self.index - self.delay).clamp_min(0)
        return self.current


def base_bc_input(leg, packet, robot_leg_indices):
    m = unpack_sensors(packet)
    relative = m["crank"] - leg.origin_crank
    return torch.cat(
        (
            m["joint_position"][:, robot_leg_indices],
            m["joint_velocity"][:, robot_leg_indices],
            relative.sin(),
            relative.cos(),
            m["spins"][:, :1],
            leg.phase.sin()[:, None],
            leg.phase.cos()[:, None],
        ),
        -1,
    )


def upper_bc_input(packet):
    m = unpack_sensors(packet)
    result = torch.zeros(len(packet), 14, device=packet.device, dtype=packet.dtype)
    result[:, 0] = torch.atan2(-m["gravity"][:, 1], -m["gravity"][:, 2]) / 0.1
    result[:, 1] = m["gyro"][:, 0]
    return result


class SensorController(nn.Module):
    """Instance-local adapter; physics state is never overwritten by sensor faults.

    The original step still calculates truth for reward/logging. Its provisional
    truth-based phase is overwritten before any next control decision. A legacy
    profile bypasses the adapters for an integration identity check.
    """

    def __init__(self, leg, student, stream):
        super().__init__()
        self.leg, self.student, self.stream = leg, student, stream
        self.base = leg.bc
        self.original_step = leg.step
        robot_q = leg.inner.maps["robot_q"].tolist()
        self.robot_leg_indices = [robot_q.index(q) for q in leg.inner.maps["leg_q"].tolist()]
        self.last_features = self.last_base_raw = None
        self.identity_errors = {"student_input": 0.0, "base_normalized_input": 0.0, "phase": 0.0}
        self.advance_sensors()
        leg.bc = self.base_forward
        leg.step = self.step

    def advance_sensors(self):
        self.true_packet = pack_sensors(read_leg_sensors(self.leg))
        self.stream.push(self.true_packet)

    def forward(self, ignored_teacher_state):
        self.last_features = observable_leg_state(
            self.leg, unpack_sensors(self.stream.packet_for("leg"))
        )
        ideal = self.stream.ideal_mask("leg")
        if ideal.any():
            error = float(
                (self.last_features[ideal] - observable_leg_state(self.leg)[ideal]).abs().max()
            )
            self.identity_errors["student_input"] = max(
                self.identity_errors["student_input"], error
            )
            assert error < 1e-6
        if self.stream.legacy.any():
            self.last_features[self.stream.legacy] = observable_leg_state(self.leg)[
                self.stream.legacy
            ]
        return self.student(self.last_features)

    def base_forward(self, normalized_truth):
        self.last_base_raw = base_bc_input(
            self.leg, self.stream.packet_for("leg"), self.robot_leg_indices
        )
        normalized = (self.last_base_raw - self.leg.mean) / self.leg.scale
        ideal = self.stream.ideal_mask("leg")
        if ideal.any():
            error = float((normalized[ideal] - normalized_truth[ideal]).abs().max())
            self.identity_errors["base_normalized_input"] = max(
                self.identity_errors["base_normalized_input"], error
            )
            assert error < 1e-6
        result = self.base(normalized)
        if self.stream.legacy.any():
            original = self.base(normalized_truth)
            result[self.stream.legacy] = original[self.stream.legacy]
        return result

    def step(self, actions):
        phase_before = self.leg.phase.clone()
        result = self.original_step(actions)
        self.advance_sensors()
        measured_crank = (
            self.stream.packet_for("leg")[:, FIELDS["crank"]][:, 0] - self.leg.origin_crank
        )
        corrected = advance_command_phase(
            phase_before,
            measured_crank,
            self.leg.cadence,
            self.leg.dt,
            self.leg.cfg["max_phase_lead_rad"],
            self.leg.cfg["max_phase_lag_rad"],
        )
        ideal = self.stream.ideal_mask("leg")
        if ideal.any():
            error = float((corrected[ideal] - self.leg.phase[ideal]).abs().max())
            self.identity_errors["phase"] = max(self.identity_errors["phase"], error)
            assert error < 1e-6
        self.leg.phase = torch.where(self.stream.legacy, self.leg.phase, corrected)
        result[4]["phase_reference_rad"] = self.leg.phase.clone()
        return result
