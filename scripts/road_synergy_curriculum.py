"""Restore recorded full boundaries into selected road worlds, preserving other worlds."""

import json

import numpy as np
import torch
from train_road_phase_bc import sha
from train_road_synergy_sac import raw_features
from train_road_synergy_sac_staged import Road20


def check_configuration(source, target):
    allowed = {"num_envs", "d_start_phases_deg"}
    changed = {k for k in source.keys() | target.keys() if source.get(k) != target.get(k)}
    if changed - allowed or target.get("d_start_phases_deg", [0.0]) != [0.0]:
        raise ValueError(f"Recovery configuration differs: {sorted(changed)}")
    return sorted(changed)


def choose_late(ids, reset_count):
    return (ids + reset_count[ids]) % 2 == 1


def check_fixed_support(cfg):
    if cfg.get("d_curriculum_fixed_transitions") != 0 or cfg.get("crank_assistance_override") != 0:
        raise ValueError(
            "Batched recovery requires fixed support stage zero and zero crank assistance"
        )


def load_boundaries(collection):
    from bicycle_sim.control.pedaling_snapshot import configuration_digest

    config = json.loads((collection / "run.json").read_text())["environment"]
    manifest = json.loads((collection / "mpc/manifest.json").read_text())
    if not manifest["finished"] or manifest["error"]:
        raise ValueError("Complete accepted recovery collection required")
    result = {}
    for row in manifest["branches"]:
        path = collection / "mpc" / row["path"] / "start_state.npz"
        if not row["result"]["accepted_correction"] or sha(path) != row["start_state_sha256"]:
            raise ValueError("Unaccepted or modified recovery boundary")
        snapshot = dict(np.load(path, allow_pickle=False))
        if snapshot["configuration_digest"].item() != configuration_digest(config):
            raise ValueError("Original boundary configuration checksum differs")
        if int(snapshot["controller_length"][0]) != row["source_step"]:
            raise ValueError("Boundary source clock differs")
        if snapshot["contact_failed"].any():
            raise ValueError("Unsafe recovery boundary")
        if row["role"] in result:
            raise ValueError("Duplicate boundary role")
        result[row["role"]] = (path, snapshot, row)
    if set(result) != {"training", "validation"}:
        raise ValueError("Disjoint training and validation boundaries required")
    if result["training"][0] == result["validation"][0]:
        raise ValueError("Boundary roles overlap")
    return config, result


class BoundaryInstaller:
    def __init__(self, env, monitor, snapshot, source_cfg):
        import mujoco
        import mujoco_warp as mjwarp
        import warp as wp
        from bicycle_sim.control.pedaling_mpc import ENV_BUFFERS, SPEED_BUFFERS

        from bicycle_sim.rl.rider_model import model_fingerprint

        self.config_changes = check_configuration(source_cfg, env.cfg)
        if snapshot["model_fingerprint"].item() != model_fingerprint(env.m):
            raise ValueError("Boundary physical model differs")
        self.signature = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        if snapshot["backend"].item() != "gpu" or snapshot["state_signature"] != self.signature:
            raise ValueError("Boundary integration signature/backend differs")
        if (
            snapshot["snapshot_version"] != 1
            or not np.isfinite(snapshot["integration_state"]).all()
        ):
            raise ValueError("Invalid boundary state")
        self.env, self.monitor, self.snapshot = env, monitor, snapshot
        self.wp, self.mjwarp = wp, mjwarp
        self.controller_names, self.speed_names = ENV_BUFFERS, SPEED_BUFFERS
        size = mujoco.mj_stateSize(env.m, self.signature)
        self.storage = wp.zeros((env.num_envs, size), dtype=wp.float32, device=env.device)
        self.values = {
            k: torch.as_tensor(v.copy(), device=env.device)
            for k, v in snapshot.items()
            if k.startswith(("controller_", "speed_", "contact_")) and v.dtype.kind not in "US"
        }
        self.state = torch.as_tensor(snapshot["integration_state"], device=env.device)
        self.expected_obs = torch.as_tensor(snapshot["observation"], device=env.device)
        for flag in ("include_force_vectors", "include_support_metrics"):
            if getattr(monitor, flag) != bool(snapshot["contact_" + flag]):
                raise ValueError(f"Contact measurement flag differs: {flag}")
        # The global sample counter is shared by the batch; physical support
        # uses the explicit fixed stage, independent of that counter.
        check_fixed_support(env.cfg)

    def get_state(self):
        env = self.env
        self.mjwarp.get_state(env.sim.wp_model, env.sim.wp_data, self.storage, self.signature)
        return self.wp.to_torch(self.storage).clone()

    def capture(self):
        env = self.env
        return {
            "state": self.get_state(),
            "observation": env.observe().clone(),
            "controller": {k: getattr(env, k).clone() for k in self.controller_names},
            "speed": {k: getattr(env.speed_metrics, k).clone() for k in self.speed_names},
        }

    def install(self, reset_ids, late_ids, before):
        env = self.env
        keep = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        keep[reset_ids] = False
        desired = self.get_state()
        desired[keep] = before["state"][keep]
        desired[late_ids] = self.state
        storage = self.wp.from_torch(desired.contiguous(), dtype=self.wp.float32)
        self.mjwarp.set_state(env.sim.wp_model, env.sim.wp_data, storage, self.signature)
        env.sim.forward()
        self.mjwarp.set_state(env.sim.wp_model, env.sim.wp_data, storage, self.signature)
        for prefix, owner, previous, names in (
            ("controller_", env, before["controller"], self.controller_names),
            ("speed_", env.speed_metrics, before["speed"], self.speed_names),
        ):
            for name in names:
                value = getattr(owner, name)
                value[keep] = previous[name][keep]
                value[late_ids] = self.values[prefix + name].to(value.dtype)
        for name, value in vars(self.monitor).items():
            if isinstance(value, torch.Tensor):
                value[late_ids] = self.values["contact_" + name].to(value.dtype)
        actual = self.get_state()
        state_error = float((actual - desired).abs().max())
        obs = env.observe()
        obs_error = float((obs[late_ids] - self.expected_obs).abs().max()) if len(late_ids) else 0
        keep_error = (
            float((obs[keep] - before["observation"][keep]).abs().max()) if keep.any() else 0
        )
        if state_error != 0 or obs_error > 2e-5 or keep_error > 2e-5:
            raise RuntimeError(
                f"Batched boundary mismatch: {state_error}, {obs_error}, {keep_error}"
            )
        return {
            "integration_max_error": state_error,
            "late_observation_max_error": obs_error,
            "untouched_observation_max_error": keep_error,
        }


class CurriculumRoad(Road20):
    def __init__(self, cfg, task, device, collection):
        super().__init__(cfg, task, device)
        source_cfg, boundaries = load_boundaries(collection)
        self.boundary_path, snapshot, _ = boundaries["training"]
        self.installer = BoundaryInstaller(self.inner, self.stand.monitor, snapshot, source_cfg)
        self.origin_length = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.origin_crank = torch.zeros(self.num_envs, device=device)
        self.late = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.reset_log = []

    def reset(self, ids):
        ids = ids.long()
        if not len(ids):
            return self.observe()
        late = choose_late(ids, self.stand.reset_count)
        before = self.installer.capture()
        super().reset(ids)
        errors = self.installer.install(ids, ids[late], before)
        self.late[ids] = late
        self.origin_length[ids] = self.inner.length[ids]
        self.origin_crank[ids] = self.inner.q[ids, self.inner.crank_q]
        raw = raw_features(self.inner, self.phase)
        if late.any():
            expected = torch.as_tensor(
                self.installer.snapshot["source_input45"], device=self.device
            )
            raw_error = float((raw[ids[late]] - expected).abs().max())
            if raw_error > 1e-6:
                raise RuntimeError(f"Restored policy input differs: {raw_error}")
        else:
            raw_error = 0
        self.reset_log.append(
            {
                "cold_ids": ids[~late].tolist(),
                "late_ids": ids[late].tolist(),
                "source_step": int(self.installer.snapshot["controller_length"][0]),
                "raw45_max_error": raw_error,
                **errors,
            }
        )
        return self.observe()

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        info["original_clock_seconds"] = info["episode_seconds"].clone()
        info["episode_seconds"] = (self.inner.length - self.origin_length) * self.dt
        info["net_crank_turns"] = (self.inner.q[:, self.inner.crank_q] - self.origin_crank) / (
            2 * torch.pi
        )
        info["late_start"] = self.late.clone()
        info["source_step"] = self.origin_length.clone()
        return obs, reward, term, trunc, info
