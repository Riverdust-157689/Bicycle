"""Explicit CPU IL diagnostic; this is not a substitute for the GPU rollout."""

import torch

from bicycle_sim.control.pedaling_native_audit import NativeBatch, tensor
from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv


class NativePedalingIlEnv(NativeBatch):
    """Native MuJoCo physics with the same tensor observation/contact functions."""

    state = RiderGpuEnv.state
    observe = RiderGpuEnv.observe
    update_support_contacts = RiderGpuEnv.update_support_contacts

    def __init__(self, cfg, built, *, worlds=1):
        super().__init__(cfg, built, worlds)
        self.q0 = tensor(built[1])
        self.num_actions, self.num_observations = 35, 207
        self.natural_grasp = self.whole_body = self.direct_legs = True
        self.observe_pedal_joints = True
        self.frame = self.m.body("bike_frame").id
        root = self.m.joint("floating_base_joint")
        self.pelvis_q, self.pelvis_v = int(root.qposadr[0]), int(root.dofadr[0])
        self.steer_q = int(self.m.joint("steer").qposadr[0])
        self.steer_v = int(self.m.joint("steer").dofadr[0])
        self.spins = torch.tensor(
            [
                int(self.m.joint(n).dofadr[0])
                for n in ("crank_spin", "rear_wheel_spin", "front_wheel_spin")
            ]
        )
        gyro = int(self.m.sensor("bike_gyro").adr[0])
        self.gyro_slice = slice(gyro, gyro + 3)
        self.support_forces = torch.zeros(worlds, 3)
        self.pedal_torque = torch.zeros(worlds)
        self.pelvis_geom = torch.tensor(
            [self.m.geom_bodyid[g] == self.pelvis_body for g in range(self.m.ngeom)]
        )
        self.foot_body_lut = torch.tensor(
            [
                next(
                    (
                        i
                        for i, side in enumerate(("left", "right"))
                        if self.m.body(self.m.geom_bodyid[g]).name == f"{side}_ankle_roll_link"
                    ),
                    -1,
                )
                for g in range(self.m.ngeom)
            ]
        )
        self.update_finger_contacts()
        from bicycle_sim.rl.contact_power import initialize_power_monitor

        initialize_power_monitor(self)

    def update_finger_contacts(self, *, include_support_metrics=True):
        super().update_finger_contacts(include_support_metrics=include_support_metrics)
        if include_support_metrics:
            contact = self.sim.data.contact
            self.update_support_contacts(contact.geom.long(), contact.worldid.long())

    def step(self, actions, *, substep_callback=None):
        result = super().step(actions, substep_callback=substep_callback)
        self.update_finger_contacts()
        return (
            self.observe(),
            result[1],
            result[2],
            self.length[:, None] >= self.max_steps,
            result[4],
        )

    def before_physics_step(self):
        """Match the GPU's roll aid for explicit released-frame CPU diagnostics."""
        if not self.cfg.get("d_curriculum") or self.cfg.get("d_stationary_trainer"):
            return
        from bicycle_sim.rl.d_curriculum import curriculum_scales, roll_support

        scale, _ = curriculum_scales(0, self.cfg)
        rotation, _, omega = self.state()
        torque, _ = roll_support(rotation, omega, scale, self.cfg["d_curriculum"])
        for world, data in enumerate(self.data):
            data.xfrc_applied[self.frame, :3] = 0
            data.xfrc_applied[self.frame, 3:] = torque[world].numpy()
