"""Mechanical-energy diagnostics for fixed joint/tendon transmissions; no control changes."""

import copy

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.rider_model import model_fingerprint


def assert_xml_roundtrip_match(live, recorded):
    """Allow only <1e-7 m geom number rounding from mj_saveLastXML on a CPU copy."""
    comparison = copy.copy(live)
    differences = {}
    for name in ("geom_pos", "geom_size"):
        a, b = getattr(live, name), getattr(recorded, name)
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)
        differences[name] = float(np.max(abs(a - b)))
        getattr(comparison, name)[:] = b
    assert model_fingerprint(comparison) == model_fingerprint(recorded)
    return differences


def transmission_matrix(model):
    """Constant actuator velocity map for the joint/fixed-tendon actuators used here."""
    result = np.zeros((model.nu, model.nv))
    for i in range(model.nu):
        kind = model.actuator_trntype[i]
        obj = int(model.actuator_trnid[i, 0])
        gear = float(model.actuator_gear[i, 0])
        if kind == mujoco.mjtTrn.mjTRN_JOINT:
            if model.jnt_type[obj] not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                raise ValueError("Only scalar joint transmissions are supported")
            result[i, model.jnt_dofadr[obj]] = gear
        elif kind == mujoco.mjtTrn.mjTRN_TENDON:
            adr = model.tendon_adr[obj]
            for k in range(adr, adr + model.tendon_num[obj]):
                if model.wrap_type[k] != mujoco.mjtWrap.mjWRAP_JOINT:
                    raise ValueError("Only fixed joint tendons are supported")
                joint = model.wrap_objid[k]
                result[i, model.jnt_dofadr[joint]] += gear * model.wrap_prm[k]
        else:
            raise ValueError(f"Unsupported actuator transmission {kind}")
    return result


def actuator_groups(model):
    groups = {k: [] for k in ("legs", "arms", "waist", "fingers", "freewheel", "crank_motor")}
    for i in range(model.nu):
        name = model.actuator(i).name
        if name == "freewheel":
            key = "freewheel"
        elif name == "crank_drive":
            key = "crank_motor"
        elif "hand_" in name:
            key = "fingers"
        elif name.startswith("waist_"):
            key = "waist"
        elif any(s in name for s in ("hip_", "knee_", "ankle_")):
            key = "legs"
        elif any(s in name for s in ("shoulder_", "elbow_", "wrist_")):
            key = "arms"
        else:
            raise ValueError(f"Unaccounted actuator: {name}")
        groups[key].append(i)
    assert sorted(i for ids in groups.values() for i in ids) == list(range(model.nu))
    return groups


def mechanical_energy(model, qpos, qvel):
    """Native CPU position/velocity calculations only; never integrate CPU dynamics."""
    qpos, qvel = np.asarray(qpos), np.asarray(qvel)
    shape = qpos.shape[:-1]
    result = np.empty((*shape, 2))
    data = mujoco.MjData(model)
    for q, v, out in zip(
        qpos.reshape(-1, model.nq), qvel.reshape(-1, model.nv), result.reshape(-1, 2), strict=True
    ):
        data.qpos[:] = q
        data.qvel[:] = v
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mujoco.mj_energyPos(model, data)
        mujoco.mj_energyVel(model, data)
        out[:] = data.energy  # potential, kinetic; includes physical springs and armature
    return result


class SubstepEnergyAudit:
    """Integrate cached forces against pre-step and midpoint velocities at physics rate.

    These are mechanical work quadratures, not electrical consumption. Constraint work
    includes contact stabilization and friction and is not labelled pure dissipation.
    The remaining endpoint energy residual is explicitly reported, never forced to zero.
    """

    def __init__(self, inner):
        self.inner = inner
        self.dt = inner.m.opt.timestep
        self.matrix = torch.tensor(
            transmission_matrix(inner.m), device=inner.device, dtype=inner.v.dtype
        )
        n, nu = inner.num_envs, inner.m.nu
        self.active = torch.ones(n, dtype=torch.bool, device=inner.device)
        self.work = torch.zeros(n, nu, dtype=torch.float64, device=inner.device)
        self.positive = torch.zeros_like(self.work)
        self.pre_work = torch.zeros_like(self.work)
        self.unclamped_work = torch.zeros_like(self.work)
        joint_actuators = [
            i for i in range(nu) if inner.m.actuator(i).name not in ("freewheel", "crank_drive")
        ]
        self.joint_actuators = torch.tensor(joint_actuators, device=inner.device)
        joints = inner.m.actuator_trnid[joint_actuators, 0]
        self.joint_dofs = torch.tensor(inner.m.jnt_dofadr[joints], device=inner.device)
        self.joint_gears = torch.tensor(
            inner.m.actuator_gear[joint_actuators, 0], dtype=inner.v.dtype, device=inner.device
        )
        assert len(set(self.joint_dofs.cpu().tolist())) == len(joint_actuators)
        assert not np.any(inner.m.jnt_actgravcomp)
        self.delivered_force_max_error = torch.zeros((), device=inner.device)
        self.implicit_work = torch.zeros_like(self.work)
        self.implicit_passive_work = torch.zeros(n, dtype=torch.float64, device=inner.device)
        self.bias_velocity_slope = inner.sim.model.actuator_biasprm[:, :, 2].clone()
        self.force_limited = torch.tensor(inner.m.actuator_forcelimited, device=inner.device)
        self.force_range = torch.tensor(inner.m.actuator_forcerange, device=inner.device)
        self.damping = torch.tensor(inner.m.dof_damping, device=inner.device)
        self.effective_force_max = torch.zeros(n, nu, device=inner.device)
        # Match MuJoCo-Warp's implicitfast smooth-force Jacobian for this model.
        assert np.all(inner.m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
        assert np.all(inner.m.actuator_dyntype == mujoco.mjtDyn.mjDYN_NONE)
        assert inner.m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        assert inner.m.opt.density == 0 and inner.m.opt.viscosity == 0
        self.passive_work = torch.zeros(n, dtype=torch.float64, device=inner.device)
        self.constraint_work = torch.zeros_like(self.passive_work)
        self.foot_mid_work = torch.zeros_like(self.passive_work)
        self.transmission_max_error = torch.zeros((), device=inner.device)
        self.force_max = torch.zeros(n, nu, device=inner.device)
        self.calls = 0
        # Physical spring potential is included in endpoint energy, so exclude its force here.
        assert np.max(np.abs(inner.m.jnt_stiffness), initial=0) == 0
        assert np.max(np.abs(inner.m.tendon_stiffness), initial=0) == 0

    def after_step(self, before_velocity):
        inner, data = self.inner, self.inner.sim.data
        pre = before_velocity @ self.matrix.T
        post = inner.v @ self.matrix.T
        actual = data.actuator_velocity[:]
        self.transmission_max_error = torch.maximum(
            self.transmission_max_error, (actual - pre).abs().max()
        )
        middle = (pre + post) * 0.5
        active = self.active[:, None]
        raw_force = data.actuator_force[:]
        delivered_force = raw_force.clone()
        # Native joint-level actuatorfrcrange acts AFTER actuator_force is computed.
        # Read the actual generalized torque on each uniquely actuated robot joint.
        delivered_force[:, self.joint_actuators] = (
            data.qfrc_actuator[:, self.joint_dofs] / self.joint_gears
        )
        self.delivered_force_max_error = torch.maximum(
            self.delivered_force_max_error,
            (delivered_force @ self.matrix - data.qfrc_actuator[:]).abs().max(),
        )
        work = delivered_force * middle * self.dt
        self.work += (work * active).double()
        self.positive += (work.clamp_min(0) * active).double()
        self.pre_work += (delivered_force * actual * self.dt * active).double()
        self.unclamped_work += (raw_force * middle * self.dt * active).double()
        # implicitfast integrates with M-dt*D; the cached actuator force remains at v_pre.
        # Its linearized force correction is D*(v_post-v_pre), with zero derivative
        # for force-clamped actuators, exactly as derivative.py in MuJoCo-Warp.
        force = data.actuator_force[:]
        clamped = self.force_limited & (
            (force <= self.force_range[:, 0]) | (force >= self.force_range[:, 1])
        )
        slope = torch.where(clamped, 0.0, self.bias_velocity_slope)
        correction_force = slope * (post - pre)
        self.implicit_work += (correction_force * middle * self.dt * active).double()
        self.effective_force_max = torch.maximum(
            self.effective_force_max, (delivered_force + correction_force).abs() * active
        )
        velocity = (before_velocity + inner.v) * 0.5
        self.implicit_passive_work += (
            (-self.damping * (inner.v - before_velocity) * velocity).sum(-1).double()
            * self.dt
            * self.active
        )
        self.passive_work += (
            (data.qfrc_passive[:] * velocity).sum(-1).double() * self.dt * self.active
        )
        self.constraint_work += (
            (data.qfrc_constraint[:] * velocity).sum(-1).double() * self.dt * self.active
        )
        self.foot_mid_work += (
            (inner.pedal_torque * velocity[:, inner.spins[0]]).double() * self.dt * self.active
        )
        self.force_max = torch.maximum(self.force_max, delivered_force.abs() * active)
        self.calls += 1

    def snapshot(self):
        return {
            name: getattr(self, name).cpu().numpy().copy()
            for name in (
                "work",
                "positive",
                "pre_work",
                "unclamped_work",
                "implicit_work",
                "implicit_passive_work",
                "passive_work",
                "constraint_work",
                "foot_mid_work",
            )
        }
