"""Real MuJoCo/Warp interface for stage-three reference-state initialization."""

import copy

import mujoco
import torch

from bicycle_sim.control.hand_synergy import finger_targets_tensor
from bicycle_sim.control.pedaling_contact import PedalingContactMonitor
from bicycle_sim.control.pedaling_mpc import PedalingMpcSettings, require_unassisted
from bicycle_sim.rl.pedaling_dppo_rollout import require_roll_support_only
from bicycle_sim.tracking.state import schema_from_model


class TrackingEnv:
    def __init__(self, reference, manifest, worlds=24, device="cuda:0", *, cpu_diagnostic=False):
        self.ref, self.spec = reference, reference.spec
        cfg = copy.deepcopy(manifest["environment"])
        cfg["num_envs"] = worlds
        self.cfg = cfg
        if cpu_diagnostic:
            if worlds != 1 or device != "cpu":
                raise ValueError("CPU diagnostic requires one world and device cpu")
            from bicycle_sim.control.pedaling_il_native import NativePedalingIlEnv
            from bicycle_sim.rl.rider_model import build_rider_model

            built = build_rider_model(cfg)
            self.raw = NativePedalingIlEnv(cfg, built)
            model, q0, ctrl0, maps = built
        else:
            if not device.startswith("cuda") or not torch.cuda.is_available():
                raise RuntimeError(
                    "Tracker training requires visible CUDA; use --cpu-diagnostic explicitly"
                )
            from bicycle_sim.rl.rider_gpu_env import RiderGpuEnv

            self.raw = RiderGpuEnv(cfg, device=device)
            model, q0, ctrl0 = self.raw.m, self.raw.q0.cpu().numpy(), self.raw.ctrl0.cpu().numpy()
            maps = {k: v.cpu().numpy() for k, v in self.raw.maps.items()}
        self.cpu_diagnostic = cpu_diagnostic
        self.num_envs, self.device, self.dt = worlds, device, self.raw.dt
        self.m = model
        self.unassisted_road = manifest.get("environment_mode") == "unassisted_road"
        if self.unassisted_road and (
            model.neq != 0
            or cfg.get("d_stationary_trainer") is not None
            or cfg.get("d_curriculum") is not None
            or cfg.get("d_load") is not None
            or cfg.get("crank_assistance_override") != 0
        ):
            raise ValueError(
                "Unassisted road must have no equality constraints, support, load scaling or crank motor"
            )
        if schema_from_model(model, maps, cfg, q0, ctrl0) != manifest["schema"]:
            raise ValueError("Rebuilt physical/controller schema differs from the reference")
        self.monitor = PedalingContactMonitor(
            worlds, device, PedalingMpcSettings(), measure_work=False
        )
        self.raw._planning_pedal_halfsize = torch.as_tensor(
            model.geom_size[self.raw.contact_geometry.pedals], dtype=torch.float32, device=device
        )

    def state(self):
        e = self.raw
        context = torch.cat((e.offset, e.closure, e.leg_target, e.waist_offset, e.previous), -1)
        return torch.cat((e.q, e.v, context), -1).clone()

    def controls(self, ctx):
        e = self.raw
        ctrl = (
            torch.as_tensor(self.spec.schema["ctrl0"], device=self.device, dtype=torch.float32)
            .expand(len(ctx), -1)
            .clone()
        )
        ctrl[:, e.maps["arm_act"]] = (ctrl[:, e.maps["arm_act"]] + ctx[:, :14]).clamp(
            e.arm_limits[:, 0], e.arm_limits[:, 1]
        )
        ctrl[:, e.maps["hand_act"]] = finger_targets_tensor(
            ctx[:, 14:20],
            e.maps["hand_open"],
            e.maps["hand_closed"],
            e.maps["hand_columns"],
            e.hand_limits,
        )
        ctrl[:, e.maps["leg_act"]] = ctx[:, 20:32]
        ctrl[:, e.maps["waist_act"]] = (ctrl[:, e.maps["waist_act"]] + ctx[:, 32:35]).clamp(
            e.waist_limits[:, 0], e.waist_limits[:, 1]
        )
        ctrl[:, e.crank_act] = 0
        return ctrl

    @torch.no_grad()
    def reset(self, ids, tau):
        ids, tau = ids.long(), tau.long()
        if not len(ids):
            return self.state()
        e = self.raw
        q, v, ctx = self.spec.split(self.ref.x[tau])
        controls = self.controls(ctx)
        if self.cpu_diagnostic:
            for i, qq, vv, cc in zip(
                ids.tolist(), q.cpu().numpy(), v.cpu().numpy(), controls.cpu().numpy()
            ):
                d = e.data[i]
                mujoco.mj_resetData(e.m, d)
                d.qpos[:], d.qvel[:], d.ctrl[:] = qq, vv, cc
                mujoco.mj_forward(e.m, d)
                d.qacc_warmstart[:] = 0
            e.refresh()
        else:
            e.sim.reset(ids)
            e.sim.data.qpos[ids] = q
            e.sim.data.qvel[ids] = v
            e.sim.data.ctrl[ids] = controls
            e.sim.data.qacc_warmstart[ids] = 0
            e.sim.forward()
            e.sim.data.qacc_warmstart[ids] = 0
        e.offset[ids], e.closure[ids] = ctx[:, :14], ctx[:, 14:20]
        e.leg_target[ids], e.waist_offset[ids] = ctx[:, 20:32], ctx[:, 32:35]
        e.previous[ids] = ctx[:, 35:]
        e.length[ids] = 0
        e.assistance[ids] = 0
        if hasattr(e, "returns"):
            e.returns[ids] = 0
        if getattr(e, "speed_metrics", None) is not None:
            e.speed_metrics.reset(ids)
        if hasattr(e, "d_start_phase"):
            e.d_start_phase[ids] = q[:, e.crank_q]
            e.d_max_support[ids], e.d_max_auxiliary[ids] = 0, 0
        e.update_finger_contacts()
        self.monitor.reset_worlds(ids)
        return self.state()

    @torch.no_grad()
    def step(self, action):
        self.monitor.begin_step()
        _, _, terminated, truncated, _ = self.raw.step(
            action, substep_callback=self.monitor.sample_gpu
        )
        if self.unassisted_road or self.cfg.get("d_stationary_trainer"):
            require_unassisted(self.raw)
        else:
            require_roll_support_only(self.raw)
        x = self.state()
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite real tracker state")
        failed = terminated.flatten() | self.monitor.failed | self.spec.physical_failure(x)
        return x, failed, truncated.flatten(), self.monitor.metrics()
