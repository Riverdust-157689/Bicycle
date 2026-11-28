"""Differentiable MuJoCo coordinates, controller memory and forward kinematics.

Physical state is qpos + qvel. The 70 controller variables are arm offset (14),
hand closure (6), leg target (12), waist offset (3), previous action (35).
They are part of the Markov input and updated analytically, never by the WM.
"""

import hashlib
import math

import numpy as np
import torch
from torch import nn

CONTEXT_DIM = 70


def quat_mul(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat(
        (
            aw * bw - (av * bv).sum(-1, keepdim=True),
            aw * bv + bw * av + torch.cross(av, bv, dim=-1),
        ),
        -1,
    )


def quat_inv(q):
    return q * q.new_tensor([1, -1, -1, -1])


def quat_exp(v):
    angle = v.norm(dim=-1, keepdim=True)
    # torch.sinc is finite with the correct derivative at zero.
    return torch.cat((torch.cos(angle / 2), 0.5 * torch.sinc(angle / (2 * math.pi)) * v), -1)


def quat_log(q):
    q = nn.functional.normalize(q, dim=-1)
    q = torch.where(q[..., :1] < 0, -q, q)
    norm = q[..., 1:].norm(dim=-1, keepdim=True)
    scale = 2 * torch.atan2(norm, q[..., :1].clamp_min(0)) / norm.clamp_min(1e-8)
    return q[..., 1:] * torch.where(norm > 1e-7, scale, 2 * torch.ones_like(scale))


def quat_matrix(q):
    w, x, y, z = nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def schema_from_model(model, maps, cfg, q0, ctrl0):
    """Serialize all geometry needed by learning; no run-time MuJoCo dependency."""
    import mujoco

    from bicycle_sim.rl.rider_model import model_fingerprint

    if model.na:
        raise ValueError("Tracker v1 requires stateless actuators (na == 0)")
    joints = []
    for j in range(model.njnt):
        kind = int(model.jnt_type[j])
        if kind not in (0, 2, 3):
            raise ValueError("Tracker v1 supports free, slide and hinge joints")
        joints.append(
            {
                "name": model.joint(j).name,
                "kind": kind,
                "q": int(model.jnt_qposadr[j]),
                "v": int(model.jnt_dofadr[j]),
                "axis": model.jnt_axis[j].tolist(),
                "anchor": model.jnt_pos[j].tolist(),
            }
        )
    bodies = []
    for b in range(model.nbody):
        if model.body_jntnum[b] > 1:
            raise ValueError("Tracker v1 expects at most one joint per body")
        bodies.append(
            {
                "name": model.body(b).name,
                "parent": int(model.body_parentid[b]),
                "joint": int(model.body_jntadr[b]) if model.body_jntnum[b] else -1,
                "pos": model.body_pos[b].tolist(),
                "quat": model.body_quat[b].tolist(),
            }
        )
    key_names = ["pelvis", "torso_link"]
    key_names += [
        f"{side}_{part}"
        for side in ("left", "right")
        for part in (
            "hip_pitch_link",
            "knee_link",
            "ankle_roll_link",
            "shoulder_pitch_link",
            "elbow_link",
            "wrist_yaw_link",
        )
    ]
    keys = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in key_names]
    if min(keys) < 0:
        raise ValueError("Missing G1 tracking keypoint body")
    fingerprint = hashlib.sha256(model_fingerprint(model).encode())
    # The historical pose-independent fingerprint omits equality constraints;
    # a tracker must also bind the fixed-frame weld and its anchor.
    for field in (
        "eq_type",
        "eq_obj1id",
        "eq_obj2id",
        "eq_data",
        "eq_solref",
        "eq_solimp",
        "eq_active0",
    ):
        fingerprint.update(np.asarray(getattr(model, field)).tobytes())
    return {
        "version": 1,
        "nq": model.nq,
        "nv": model.nv,
        "context_dim": CONTEXT_DIM,
        "joints": joints,
        "bodies": bodies,
        "key_bodies": keys,
        "q0": np.asarray(q0, dtype=np.float32).tolist(),
        "physics_fingerprint": fingerprint.hexdigest(),
        "model_qpos0": model.qpos0.tolist(),
        "ctrl0": np.asarray(ctrl0, dtype=np.float32).tolist(),
        "maps": {
            k: np.asarray(maps[k]).tolist()
            for k in ("robot_q", "robot_v", "arm_act", "leg_act", "waist_act")
        },
        "leg_limits": model.actuator_ctrlrange[maps["leg_act"]].tolist(),
        "dt": float(model.opt.timestep * cfg["control_decimation"]),
        "controller": {
            k: cfg[k]
            for k in (
                "arm_offset_limit_rad",
                "arm_target_rate_rad_s",
                "hand_nominal_closure",
                "hand_closure_action_scale",
                "hand_closure_rate_per_s",
                "waist_offset_limit_rad",
                "waist_target_rate_rad_s",
            )
        },
        "leg_rate": cfg.get("direct_leg_target_rate_rad_s"),
        "fall_angle": cfg["fall_angle_rad"],
        "rider_fall_angle": cfg["rider_fall_angle_rad"],
        "separation_limit": cfg["rider_separation_limit_m"],
    }


class StateSpec(nn.Module):
    def __init__(self, schema):
        super().__init__()
        self.schema = schema
        self.nq, self.nv = schema["nq"], schema["nv"]
        self.physical_dim = self.nq + self.nv
        self.state_dim = self.physical_dim + CONTEXT_DIM
        self.joints = schema["joints"]
        self.free = [j for j in self.joints if j["kind"] == 0]
        self.scalar = [j for j in self.joints if j["kind"] != 0]
        self.names = {j["name"]: j for j in self.joints}
        self.crank_q = self.names["crank_spin"]["q"]
        self.bike_q = self.names["bike_root"]["q"]
        self.pelvis_q = self.names["floating_base_joint"]["q"]
        self.bike_scalar = [
            j for j in self.scalar if j["v"] < self.names["floating_base_joint"]["v"]
        ]
        self.register_buffer("scalar_q", torch.tensor([j["q"] for j in self.scalar]))
        self.register_buffer("scalar_v", torch.tensor([j["v"] for j in self.scalar]))
        periodic = [j["q"] for j in self.bike_scalar if j["name"] != "steer"]
        self.register_buffer("periodic_q", torch.tensor(periodic))
        self.register_buffer(
            "linear_q", torch.tensor([j["q"] for j in self.scalar if j["q"] not in periodic])
        )
        self.register_buffer(
            "free_pos_q", torch.tensor([[j["q"] + k for k in range(3)] for j in self.free])
        )
        self.register_buffer(
            "free_rot_q", torch.tensor([[j["q"] + k for k in range(3, 7)] for j in self.free])
        )
        self.register_buffer("robot_q", torch.tensor(schema["maps"]["robot_q"]))
        self.register_buffer("robot_v", torch.tensor(schema["maps"]["robot_v"]))
        self.register_buffer("bike_v", torch.arange(self.names["floating_base_joint"]["v"]))
        self.register_buffer(
            "rider_v", torch.arange(self.names["floating_base_joint"]["v"], self.nv)
        )
        self.register_buffer("q0", torch.tensor(schema["q0"], dtype=torch.float32))
        self.register_buffer(
            "model_qpos0", torch.tensor(schema["model_qpos0"], dtype=torch.float32)
        )
        self.register_buffer("leg_limits", torch.tensor(schema["leg_limits"], dtype=torch.float32))
        self.register_buffer(
            "waist_scale", torch.tensor(schema["controller"]["waist_offset_limit_rad"])
        )
        self.register_buffer("key_bodies", torch.tensor(schema["key_bodies"]))
        qscale, vscale = torch.full((self.nv,), 0.05), torch.full((self.nv,), 0.5)
        for j in self.free:
            qscale[j["v"] : j["v"] + 3] = 0.01
            vscale[j["v"] : j["v"] + 3] = 0.2
        self.register_buffer("delta_q_scale", qscale)
        self.register_buffer("delta_v_scale", vscale)
        bodies = schema["bodies"]
        for name in ("pos", "quat"):
            self.register_buffer("body_" + name, torch.tensor([b[name] for b in bodies]))
        self.register_buffer("body_rotation", quat_matrix(self.body_quat))
        depth = [0] * len(bodies)
        for i in range(1, len(bodies)):
            depth[i] = depth[bodies[i]["parent"]] + 1
        self.levels = [
            [i for i in range(1, len(bodies)) if depth[i] == d] for d in range(1, max(depth) + 1)
        ]
        # Per level group vectorization avoids a Python loop for every body.
        self.level_groups = []
        for ids in self.levels:
            groups = []
            for kind in (-1, 0, 2, 3):
                subset = [
                    i
                    for i in ids
                    if (-1 if bodies[i]["joint"] < 0 else self.joints[bodies[i]["joint"]]["kind"])
                    == kind
                ]
                if subset:
                    groups.append((kind, subset))
            self.level_groups.append(groups)
        self.fk_groups = []
        for groups in self.level_groups:
            for kind, ids in groups:
                prefix = f"fk{len(self.fk_groups)}_"
                subset = [bodies[i] for i in ids]
                self.register_buffer(prefix + "ids", torch.tensor(ids))
                self.register_buffer(
                    prefix + "parents", torch.tensor([b["parent"] for b in subset])
                )
                if kind != -1:
                    joints = [self.joints[b["joint"]] for b in subset]
                    qi = torch.tensor([j["q"] for j in joints])
                    self.register_buffer(prefix + "qi", qi)
                    if kind == 0:
                        self.register_buffer(prefix + "position_q", qi[:, None] + torch.arange(3))
                        self.register_buffer(
                            prefix + "rotation_q", qi[:, None] + torch.arange(3, 7)
                        )
                    else:
                        self.register_buffer(
                            prefix + "axis", torch.tensor([j["axis"] for j in joints])
                        )
                        self.register_buffer(
                            prefix + "anchor", torch.tensor([j["anchor"] for j in joints])
                        )
                self.fk_groups.append((kind, prefix, len(ids)))

    def split(self, x):
        return x[..., : self.nq], x[..., self.nq : self.physical_dim], x[..., self.physical_dim :]

    def integrate(self, q, tangent):
        out = q.index_copy(-1, self.scalar_q, q[..., self.scalar_q] + tangent[..., self.scalar_v])
        for j in self.free:
            qi, vi = j["q"], j["v"]
            rotation = quat_mul(q[..., qi + 3 : qi + 7], quat_exp(tangent[..., vi + 3 : vi + 6]))
            block = torch.cat(
                (
                    q[..., qi : qi + 3] + tangent[..., vi : vi + 3],
                    nn.functional.normalize(rotation, dim=-1),
                ),
                -1,
            )
            out = torch.cat((out[..., :qi], block, out[..., qi + 7 :]), -1)
        return out

    def difference(self, pred, target):
        out = pred.new_zeros(*pred.shape[:-1], self.nv).index_copy(
            -1, self.scalar_v, pred[..., self.scalar_q] - target[..., self.scalar_q]
        )
        for j in self.free:
            i = j["q"]
            block = torch.cat(
                (
                    pred[..., i : i + 3] - target[..., i : i + 3],
                    quat_log(
                        quat_mul(quat_inv(target[..., i + 3 : i + 7]), pred[..., i + 3 : i + 7])
                    ),
                ),
                -1,
            )
            vi = j["v"]
            out = torch.cat((out[..., :vi], block, out[..., vi + 6 :]), -1)
        return out

    def physical_features(self, x):
        q, v, _ = self.split(x)
        return torch.cat(
            (
                q[..., self.free_pos_q].flatten(-2),
                quat_matrix(q[..., self.free_rot_q])[..., :2].flatten(-3),
                q[..., self.linear_q],
                q[..., self.periodic_q].sin(),
                q[..., self.periodic_q].cos(),
                q[..., self.crank_q : self.crank_q + 1],
                v,
            ),
            -1,
        )

    def features(self, x):
        return torch.cat((self.physical_features(x), x[..., self.physical_dim :]), -1)

    def advance_context(self, context, action):
        c, dt = self.schema["controller"], self.schema["dt"]
        arm, closure, leg, waist = (
            context[..., :14],
            context[..., 14:20],
            context[..., 20:32],
            context[..., 32:35],
        )

        def slew(current, target, rate):
            return (
                target
                if rate is None
                else current + (target - current).clamp(-rate * dt, rate * dt)
            )

        arm = slew(arm, action[..., :14] * c["arm_offset_limit_rad"], c["arm_target_rate_rad_s"])
        closure = slew(
            closure,
            (c["hand_nominal_closure"] + c["hand_closure_action_scale"] * action[..., 14:20]).clamp(
                0, 1
            ),
            c["hand_closure_rate_per_s"],
        )
        target = self.leg_limits[:, 0] + (action[..., 20:32] + 1) * 0.5 * (
            self.leg_limits[:, 1] - self.leg_limits[:, 0]
        )
        leg = slew(leg, target, self.schema["leg_rate"])
        waist = slew(waist, action[..., 32:35] * self.waist_scale, c["waist_target_rate_rad_s"])
        return torch.cat((arm, closure, leg, waist, action), -1)

    def hold_action(self, x):
        c = self.schema["controller"]
        ctx = x[..., self.physical_dim :]
        hand_scale = c["hand_closure_action_scale"]
        if hand_scale <= 0:
            raise ValueError("Tracker requires positive hand action scale")
        return torch.cat(
            (
                ctx[..., :14] / c["arm_offset_limit_rad"],
                (ctx[..., 14:20] - c["hand_nominal_closure"]) / hand_scale,
                2
                * (ctx[..., 20:32] - self.leg_limits[:, 0])
                / (self.leg_limits[:, 1] - self.leg_limits[:, 0])
                - 1,
                ctx[..., 32:35] / self.waist_scale,
            ),
            -1,
        ).clamp(-1, 1)

    def kinematics(self, q):
        shape, n = q.shape[:-1], len(self.schema["bodies"])
        pos = q.new_zeros(*shape, n, 3)
        rot = torch.eye(3, device=q.device, dtype=q.dtype).expand(*shape, n, 3, 3).clone()
        for kind, prefix, count in self.fk_groups:
            idx, parents = getattr(self, prefix + "ids"), getattr(self, prefix + "parents")
            local_p = self.body_pos[idx].expand(*shape, count, 3)
            local_r = self.body_rotation[idx].expand(*shape, count, 3, 3)
            if kind != -1:
                qi = getattr(self, prefix + "qi")
                if kind == 0:
                    pp = q[..., getattr(self, prefix + "position_q")]
                    rr = quat_matrix(q[..., getattr(self, prefix + "rotation_q")])
                    pos, rot = pos.index_copy(-2, idx, pp), rot.index_copy(-3, idx, rr)
                    continue
                axis = getattr(self, prefix + "axis")
                angle = q[..., qi] - self.model_qpos0[qi]
                if kind == 3:
                    anchor = getattr(self, prefix + "anchor")
                    new_r = local_r @ quat_matrix(quat_exp(axis * angle[..., None]))
                    local_p = (
                        local_p
                        + (local_r @ anchor[..., None]).squeeze(-1)
                        - (new_r @ anchor[..., None]).squeeze(-1)
                    )
                    local_r = new_r
                else:
                    local_p = local_p + (local_r @ (axis * angle[..., None])[..., None]).squeeze(-1)
            rr = rot[..., parents, :, :] @ local_r
            pp = pos[..., parents, :] + (rot[..., parents, :, :] @ local_p[..., None]).squeeze(-1)
            pos, rot = pos.index_copy(-2, idx, pp), rot.index_copy(-3, idx, rr)
        return pos, rot

    def physical_failure(self, x):
        q, _, _ = self.split(x)
        br = quat_matrix(q[..., self.bike_q + 3 : self.bike_q + 7])
        pr = quat_matrix(q[..., self.pelvis_q + 3 : self.pelvis_q + 7])
        gap = (
            q[..., self.pelvis_q : self.pelvis_q + 3] - q[..., self.bike_q : self.bike_q + 3]
        ).norm(dim=-1)
        nominal = (
            self.q0[self.pelvis_q : self.pelvis_q + 3] - self.q0[self.bike_q : self.bike_q + 3]
        ).norm()
        return (
            (br[..., 2, 2] < math.cos(self.schema["fall_angle"]))
            | (pr[..., 2, 2] < math.cos(self.schema["rider_fall_angle"]))
            | ((gap - nominal).abs() > self.schema["separation_limit"])
        )
