"""Native CPU adapter for explicit planner audits; never a GPU collection fallback."""

from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from bicycle_sim.control.hand_synergy import finger_targets_tensor
from bicycle_sim.rl.d_contact_reward import ContactGeometry
from bicycle_sim.rl.d_curriculum import rate_position_targets
from bicycle_sim.rl.whole_body import absolute_leg_targets, advance_offset


def tensor(value):
    return torch.tensor(np.array(value), dtype=torch.float32)


class NativeBatch:
    def __init__(self, cfg, built, worlds):
        self.cfg, (self.m, q, self.ctrl0, maps) = cfg, built
        self.leg_control_mode = cfg.get("leg_control_mode", "rate_position")
        self.num_envs, self.device = worlds, "cpu"
        self.data = [mujoco.MjData(self.m) for _ in range(worlds)]
        self.maps = {
            k: torch.as_tensor(
                v,
                dtype=torch.float32
                if k in ("leg_table", "hand_open", "hand_closed")
                else torch.long,
            )
            for k, v in maps.items()
        }
        self.dt = self.m.opt.timestep * cfg["control_decimation"]
        self.max_steps = round(cfg["episode_seconds"] / self.dt)
        self.length = torch.zeros(worlds, dtype=torch.long)
        self.offset = torch.zeros(worlds, 14)
        self.closure = torch.full((worlds, 6), cfg["hand_nominal_closure"])
        self.waist_offset = torch.zeros(worlds, 3)
        self.waist_scale = tensor(cfg["waist_offset_limit_rad"])
        self.leg_target = tensor(self.ctrl0[maps["leg_act"]]).expand(worlds, -1).clone()
        self.leg_limits = tensor(self.m.actuator_ctrlrange[maps["leg_act"]])
        self.arm_limits = tensor(self.m.jnt_range[self.m.actuator_trnid[maps["arm_act"], 0]])
        self.waist_limits = tensor(self.m.actuator_ctrlrange[maps["waist_act"]])
        self.hand_limits = tensor(self.m.actuator_ctrlrange[maps["hand_act"]])
        self.previous = torch.zeros(worlds, 35)
        self.assistance = torch.zeros(worlds)
        self.crank_q = int(self.m.joint("crank_spin").qposadr[0])
        self.spins = torch.tensor([self.m.joint("crank_spin").dofadr[0]], dtype=torch.long)
        self.crank_act = self.m.actuator("crank_drive").id
        self.pelvis_body = self.m.body("pelvis").id
        self.seat_geom = self.m.geom("saddle").id
        self.crank_body = self.m.body("crank").id
        self.foot_geoms = torch.tensor(
            [self.m.geom(f"{s}_riding_sole").id for s in ("left", "right")]
        )
        self.pedal_geoms = torch.tensor(
            [self.m.geom(f"{s}_pedal_platform").id for s in ("left", "right")]
        )
        self.contact_geometry = ContactGeometry(self.m, q, cfg["d_contact_reward"], "cpu")
        self._planning_pedal_halfsize = tensor(self.m.geom_size[self.contact_geometry.pedals])
        self.grips = [self.m.geom(f"{s}_grip_surface").id for s in ("left", "right")]
        self.finger_lut = [-1] * self.m.ngeom
        for g in range(self.m.ngeom):
            name = self.m.body(self.m.geom_bodyid[g]).name
            for side, side_name in enumerate(("left", "right")):
                for finger, finger_name in enumerate(("thumb", "index", "middle")):
                    if name.startswith(f"{side_name}_hand_{finger_name}_"):
                        self.finger_lut[g] = side * 3 + finger
        self.finger_forces = torch.zeros(worlds, 6)
        for d in self.data:
            d.qpos[:], d.ctrl[:] = q, self.ctrl0
            mujoco.mj_forward(self.m, d)
        self.refresh()

    def refresh(self):
        self.q = tensor([d.qpos for d in self.data])
        self.v = tensor([d.qvel for d in self.data])
        values = {
            key: tensor([getattr(d, key) for d in self.data])
            for key in (
                "xpos",
                "xmat",
                "geom_xpos",
                "geom_xmat",
                "sensordata",
                "actuator_force",
                "ctrl",
                "qfrc_applied",
                "xfrc_applied",
            )
        }
        self.sim = SimpleNamespace(data=SimpleNamespace(**values))

    def update_finger_contacts(self, *, include_support_metrics=True):
        geoms, frames, points, forces, worlds = [], [], [], [], []
        self.finger_forces.zero_()
        for world, d in enumerate(self.data):
            for ci, c in enumerate(d.contact):
                force = np.zeros(6)
                mujoco.mj_contactForce(self.m, d, ci, force)
                g1, g2 = int(c.geom1), int(c.geom2)
                geoms.append((g1, g2))
                frames.append(c.frame)
                points.append(c.pos)
                forces.append(force)
                worlds.append(world)
                for side, grip in enumerate(self.grips):
                    other = g2 if g1 == grip else g1 if g2 == grip else -1
                    f = self.finger_lut[other] if other >= 0 else -1
                    if side * 3 <= f < side * 3 + 3:
                        self.finger_forces[world, f] += max(float(force[0]), 0)
        count = len(worlds)
        self._forces = tensor(forces).reshape(count, 6)
        self._contact_slots = torch.arange(count)
        self.sim.data.nacon = torch.tensor([count])
        self.sim.data.contact = SimpleNamespace(
            geom=torch.tensor(geoms).reshape(count, 2),
            worldid=torch.tensor(worlds),
            frame=tensor(frames).reshape(count, 3, 3),
            pos=tensor(points).reshape(count, 3),
        )

    def step(self, actions, *, substep_callback=None):
        cfg = self.cfg
        if self.leg_control_mode == "direct_position":
            self.leg_target = absolute_leg_targets(
                actions[:, 20:32],
                self.leg_target,
                self.leg_limits,
                cfg.get("direct_leg_target_rate_rad_s"),
                self.dt,
            )
        else:
            self.leg_target = rate_position_targets(
                self.leg_target,
                actions[:, 20:32],
                self.leg_limits,
                cfg["leg_target_rate_rad_s"],
                self.dt,
            )
        self.offset = advance_offset(
            self.offset,
            actions[:, :14],
            cfg["arm_offset_limit_rad"],
            cfg["arm_target_rate_rad_s"],
            self.dt,
        )
        self.waist_offset = advance_offset(
            self.waist_offset,
            actions[:, 32:],
            self.waist_scale,
            cfg["waist_target_rate_rad_s"],
            self.dt,
        )
        desired = (
            cfg["hand_nominal_closure"] + cfg["hand_closure_action_scale"] * actions[:, 14:20]
        ).clamp(0, 1)
        self.closure += (desired - self.closure).clamp(
            -cfg["hand_closure_rate_per_s"] * self.dt, cfg["hand_closure_rate_per_s"] * self.dt
        )
        hands = finger_targets_tensor(
            self.closure,
            self.maps["hand_open"],
            self.maps["hand_closed"],
            self.maps["hand_columns"],
            self.hand_limits,
        )
        for i, d in enumerate(self.data):
            d.ctrl[self.maps["leg_act"]] = self.leg_target[i].numpy()
            d.ctrl[self.maps["arm_act"]] = (
                (tensor(self.ctrl0[self.maps["arm_act"]]) + self.offset[i])
                .clamp(self.arm_limits[:, 0], self.arm_limits[:, 1])
                .numpy()
            )
            d.ctrl[self.maps["waist_act"]] = (
                (tensor(self.ctrl0[self.maps["waist_act"]]) + self.waist_offset[i])
                .clamp(self.waist_limits[:, 0], self.waist_limits[:, 1])
                .numpy()
            )
            d.ctrl[self.maps["hand_act"]] = hands[i].numpy()
        power_monitor = getattr(self, "contact_power_monitor", None)
        if power_monitor is not None:
            power_monitor.begin_step()
        for _ in range(cfg["control_decimation"]):
            before_step = getattr(self, "before_physics_step", None)
            if before_step is not None:
                before_step()
            speed_before = self.v[:, self.spins[0]].clone()
            for d in self.data:
                mujoco.mj_step(self.m, d)
            self.refresh()
            if substep_callback is not None or power_monitor is not None:
                from bicycle_sim.rl.contact_power import sample_power_substep

                sample_power_substep(self, speed_before, substep_callback)
        for d in self.data:
            mujoco.mj_forward(self.m, d)
        self.refresh()
        self.length += 1
        self.previous.copy_(actions)
        pelvis = (
            self.sim.data.xpos[:, self.pelvis_body] - self.sim.data.geom_xpos[:, self.seat_geom]
        )
        tilt = torch.acos(
            self.sim.data.xmat[:, self.pelvis_body].reshape(-1, 3, 3)[:, 2, 2].clamp(-1, 1)
        )
        failure = (pelvis.norm(dim=-1) > cfg["rider_separation_limit_m"]) | (
            tilt > cfg["rider_fall_angle_rad"]
        )
        if not torch.isfinite(self.q).all() or any(d.warning.number.any() for d in self.data):
            raise RuntimeError("Native solver warning/nonfinite state")
        return (
            None,
            None,
            failure[:, None],
            torch.zeros(self.num_envs, 1, dtype=torch.bool),
            {"crank_speed_rad_s": self.v[:, self.spins[0]].clone()},
        )


class NativeClone:
    def __init__(self, source, target):
        self.source, self.target = source, target
        self.sig = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        self.state = np.empty(mujoco.mj_stateSize(source.m, self.sig))

    def capture(self):
        mujoco.mj_getState(self.source.m, self.source.data[0], self.state, self.sig)
        self.buffers = {
            name: getattr(self.source, name).clone()
            for name in ("length", "offset", "closure", "waist_offset", "leg_target", "previous")
        }

    def restore(self):
        for d in self.target.data:
            mujoco.mj_setState(self.target.m, d, self.state, self.sig)
            mujoco.mj_forward(self.target.m, d)
            mujoco.mj_setState(self.target.m, d, self.state, self.sig)
        self.target.refresh()
        for name, value in self.buffers.items():
            getattr(self.target, name).copy_(value.expand_as(getattr(self.target, name)))
