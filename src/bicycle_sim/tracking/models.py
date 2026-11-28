"""Basic future-conditioned actor, differentiable joint WM and tracking reward.

The actor predicts one absolute action. Reference frames are exogenous inputs;
there is no goal-prediction head and no optimization of the reference trajectory.
"""

import torch
from torch import nn

from bicycle_sim.tracking.state import quat_inv, quat_log, quat_mul


def mlp(inputs, width, outputs, depth=2):
    layers = []
    for _ in range(depth):
        layers.extend((nn.Linear(inputs, width), nn.SiLU()))
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, reference, width=256):
        super().__init__()
        self.goal = mlp(reference.goal_dim, width, 64)
        self.action = mlp(reference.observation_dim + 64, width, 35)
        nn.init.uniform_(self.action[-1].weight, -0.001, 0.001)
        # Initialize near the recorded first controller targets, not joint midranges.
        # This is a constant initialization, not a residual or reference-action policy.
        initial = reference.spec.hold_action(reference.x[0]).clamp(-0.99, 0.99)
        with torch.no_grad():
            self.action[-1].bias.copy_(initial.atanh())

    def forward(self, features):
        obs, goals = features
        return self.action(torch.cat((obs, self.goal(goals).tanh()), -1)).tanh()


class Critic(nn.Module):
    def __init__(self, reference, width=256):
        super().__init__()
        self.goal = mlp(reference.goal_dim, 128, 64, depth=1)
        self.value = mlp(reference.observation_dim + 1 + 64, width, 1)
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def forward(self, features):
        obs, goals = features
        return self.value(torch.cat((obs, self.goal(goals).tanh()), -1)).squeeze(-1)


class WorldModel(nn.Module):
    def __init__(self, reference, width=512):
        super().__init__()
        self.net = mlp(reference.observation_dim + 35 + 35, width, 2 * reference.spec.nv, depth=3)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, action, ref):
        spec = ref.spec
        q, v, ctx = spec.split(x)
        next_ctx = spec.advance_context(ctx, action)
        obs = (spec.features(x) - ref.mean) / ref.scale
        executed = (next_ctx[..., :35] - ref.mean[-70:-35]) / ref.scale[-70:-35]
        raw = self.net(torch.cat((obs, action, executed), -1))
        dq, dv = raw.split(spec.nv, -1)
        next_q = spec.integrate(q, v * ref.dt + dq * spec.delta_q_scale)
        next_v = v + dv * spec.delta_v_scale
        return torch.cat((next_q, next_v, next_ctx), -1)


def dynamics_loss(pred, target, ref):
    spec = ref.spec
    pq, pv, _ = spec.split(pred)
    tq, tv, _ = spec.split(target)
    qerror = spec.difference(pq, tq) / spec.delta_q_scale
    verror = (pv - tv) / spec.delta_v_scale
    # Each subsystem gets equal weight regardless of the rider's larger DOF count.
    groups = {
        "bike_position": qerror[..., spec.bike_v].square().mean(),
        "rider_position": qerror[..., spec.rider_v].square().mean(),
        "bike_velocity": verror[..., spec.bike_v].square().mean(),
        "rider_velocity": verror[..., spec.rider_v].square().mean(),
    }
    return torch.stack(list(groups.values())).mean(), groups


DEFAULT_REWARD = {
    "robot_pose": 0.15,
    "robot_velocity": 0.05,
    "robot_keypoints": 0.25,
    "rider_orientation": 0.10,
    "bicycle_pose": 0.15,
    "bicycle_velocity": 0.10,
    "bicycle_joints": 0.15,
    "bicycle_joint_velocity": 0.05,
}


def tracking_reward(x, action, previous, tau, ref, weights=None, smooth_weight=0.01):
    spec = ref.spec
    target = ref.x[tau.clamp_max(ref.n)]
    q, v, _ = spec.split(x)
    tq, tv, _ = spec.split(target)

    def similarity(error):
        return torch.exp(-error.square().mean(-1))

    terms = {}
    terms["robot_pose"] = similarity((q[..., spec.robot_q] - tq[..., spec.robot_q]) / 0.25)
    terms["robot_velocity"] = similarity((v[..., spec.robot_v] - tv[..., spec.robot_v]) / 3.0)
    keypoints, _ = spec.kinematics(q)
    terms["robot_keypoints"] = similarity(
        ((keypoints[..., spec.key_bodies, :] - ref.keypoints[tau.clamp_max(ref.n)]) / 0.05).flatten(
            -2
        )
    )
    p = spec.pelvis_q
    terms["rider_orientation"] = similarity(
        quat_log(quat_mul(quat_inv(tq[..., p + 3 : p + 7]), q[..., p + 3 : p + 7])) / 0.20
    )
    b = spec.bike_q
    bike_rot = quat_log(quat_mul(quat_inv(tq[..., b + 3 : b + 7]), q[..., b + 3 : b + 7]))
    terms["bicycle_pose"] = similarity(
        torch.cat(((q[..., b : b + 3] - tq[..., b : b + 3]) / 0.05, bike_rot / 0.15), -1)
    )
    terms["bicycle_velocity"] = similarity(
        (v[..., :6] - tv[..., :6]) / v.new_tensor([1.0] * 3 + [2.0] * 3)
    )
    errors, speeds = [], []
    for j in spec.bike_scalar:
        diff = q[..., j["q"]] - tq[..., j["q"]]
        # Wheel/pedal rotations are periodic. Crank progress is deliberately unwrapped.
        if j["name"] not in ("steer", "crank_spin"):
            diff = torch.atan2(diff.sin(), diff.cos())
        sigma = 0.12 if j["name"] == "steer" else 0.35
        errors.append(diff / sigma)
        speeds.append((v[..., j["v"]] - tv[..., j["v"]]) / 3.0)
    terms["bicycle_joints"] = similarity(torch.stack(errors, -1))
    terms["bicycle_joint_velocity"] = similarity(torch.stack(speeds, -1))
    weights = DEFAULT_REWARD if weights is None else weights
    tracking = sum(terms[k] * weights[k] for k in terms)
    smooth = smooth_weight * (action - previous).square().mean(-1)
    return ref.dt * (tracking - smooth), tracking, terms


def lambda_returns(rewards, values_next, terminal, gamma=0.99, lam=0.95):
    tail = values_next[-1]
    out = []
    for t in reversed(range(len(rewards))):
        tail = rewards[t] + gamma * (~terminal[t]).to(rewards.dtype) * (
            (1 - lam) * values_next[t] + lam * tail
        )
        out.append(tail)
    return torch.stack(out[::-1])
