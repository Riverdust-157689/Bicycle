"""Complete single-world pedaling boundaries, including controller/contact history."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.control.pedaling_mpc import ENV_BUFFERS, SPEED_BUFFERS
from bicycle_sim.rl.rider_model import model_fingerprint


def configuration_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def integration_state(env, backend):
    signature = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    size = mujoco.mj_stateSize(env.m, signature)
    if backend == "native":
        state = np.zeros(size)
        mujoco.mj_getState(env.m, env.data[0], state, signature)
    else:
        import mujoco_warp as mjwarp
        import warp as wp

        storage = wp.zeros((1, size), dtype=wp.float32, device=env.device)
        mjwarp.get_state(env.sim.wp_model, env.sim.wp_data, storage, signature)
        state = wp.to_torch(storage)[0].cpu().numpy().copy()
    return state


def capture_boundary(env, monitor, backend):
    if env.num_envs != 1:
        raise ValueError("Boundary snapshots require exactly one world")
    values = {
        "snapshot_version": np.array(1),
        "model_fingerprint": np.array(model_fingerprint(env.m)),
        "configuration_digest": np.array(configuration_digest(env.cfg)),
        "backend": np.array(backend),
        "integration_state": integration_state(env, backend),
        "state_signature": np.array(int(mujoco.mjtState.mjSTATE_INTEGRATION)),
        "observation": env.observe().detach().cpu().numpy().copy(),
        "training_transitions": np.array(getattr(env, "training_transitions", 0)),
        "contact_elapsed_s": np.array(monitor.elapsed),
        "contact_include_force_vectors": np.array(monitor.include_force_vectors),
        "contact_include_support_metrics": np.array(monitor.include_support_metrics),
    }
    for name in ENV_BUFFERS:
        value = getattr(env, name, None)
        if isinstance(value, torch.Tensor):
            values["controller_" + name] = value.detach().cpu().numpy().copy()
    for name in SPEED_BUFFERS:
        value = getattr(getattr(env, "speed_metrics", None), name, None)
        if isinstance(value, torch.Tensor):
            values["speed_" + name] = value.detach().cpu().numpy().copy()
    for name, value in vars(monitor).items():
        if isinstance(value, torch.Tensor):
            values["contact_" + name] = value.detach().cpu().numpy().copy()
    return values


def restore_boundary(env, monitor, snapshot, backend):
    expected = {
        "snapshot_version": 1,
        "model_fingerprint": model_fingerprint(env.m),
        "configuration_digest": configuration_digest(env.cfg),
        "backend": backend,
        "state_signature": int(mujoco.mjtState.mjSTATE_INTEGRATION),
    }
    if any(key not in snapshot or snapshot[key].item() != value for key, value in expected.items()):
        raise ValueError("Snapshot version/model/configuration/backend differs")
    state = snapshot["integration_state"]
    if not np.isfinite(state).all():
        raise ValueError("Nonfinite integration snapshot")
    signature = expected["state_signature"]
    if backend == "native":
        mujoco.mj_setState(env.m, env.data[0], state, signature)
        mujoco.mj_forward(env.m, env.data[0])
        mujoco.mj_setState(env.m, env.data[0], state, signature)
        env.refresh()
    else:
        import mujoco_warp as mjwarp
        import warp as wp

        # Without dtype, Warp interprets a 2-D NumPy array as an array of
        # vectors. MuJoCo-Warp requires scalar float32 with shape (world, state).
        storage = wp.from_numpy(state[None].astype(np.float32), dtype=wp.float32, device=env.device)
        mjwarp.set_state(env.sim.wp_model, env.sim.wp_data, storage, signature)
        env.sim.forward()
        # Forward refreshes derived geometry, but may mutate the solver warmstart.
        mjwarp.set_state(env.sim.wp_model, env.sim.wp_data, storage, signature)
        env.sim.data.overflow[:] = 0
    monitor.include_force_vectors = bool(snapshot["contact_include_force_vectors"])
    monitor.include_support_metrics = bool(snapshot["contact_include_support_metrics"])
    for name in ENV_BUFFERS:
        value = getattr(env, name, None)
        if isinstance(value, torch.Tensor):
            value.copy_(torch.as_tensor(snapshot["controller_" + name], device=value.device))
    for name in SPEED_BUFFERS:
        value = getattr(getattr(env, "speed_metrics", None), name, None)
        if isinstance(value, torch.Tensor):
            value.copy_(torch.as_tensor(snapshot["speed_" + name], device=value.device))
    for name, value in vars(monitor).items():
        if isinstance(value, torch.Tensor):
            value.copy_(torch.as_tensor(snapshot["contact_" + name], device=value.device))
    env.training_transitions = int(snapshot["training_transitions"])
    monitor.elapsed = float(snapshot["contact_elapsed_s"])
    error = float(np.abs(env.observe().detach().cpu().numpy() - snapshot["observation"]).max())
    state_error = float(np.abs(integration_state(env, backend) - state).max())
    if not np.isfinite(error) or error > 2e-5 or state_error != 0:
        raise RuntimeError(f"Snapshot restore mismatch: observation={error}, state={state_error}")
    return {"observation_max_error": error, "integration_state_max_error": state_error}


def save_snapshot(path, snapshot):
    np.savez_compressed(Path(path), **snapshot)


def load_recorded_boundaries(source, env, monitor, anchors, backend, checkpoint):
    """Load boundaries captured during the source rollout, never reconstructed poses."""
    source = Path(source)
    manifest = json.loads((source / "boundary_snapshots.json").read_text())
    if manifest.get("version") != 1 or manifest.get("backend") != backend:
        raise ValueError("Boundary manifest version/backend differs")
    for key, path in (
        ("checkpoint_sha256", Path(checkpoint)),
        ("trajectory_sha256", source / "trajectory.npz"),
        ("policy_inputs_sha256", source / "policy_inputs.npz"),
    ):
        if manifest.get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Boundary manifest {key} differs from source")
    entries = {entry["step"]: entry for entry in manifest["snapshots"]}
    missing = set(anchors) - entries.keys()
    if missing:
        raise ValueError(
            f"No safe recorded boundary for steps {sorted(missing)}; inspect boundary_snapshots.json and source results"
        )
    snapshots, reports = {}, []
    with (
        np.load(source / "trajectory.npz", allow_pickle=False) as trajectory,
        np.load(source / "policy_inputs.npz", allow_pickle=False) as inputs,
    ):
        for step in anchors:
            entry = entries[step]
            if Path(entry["file"]).name != entry["file"]:
                raise ValueError("Boundary filename must be local to the source run")
            path = source / entry["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError("Recorded boundary checksum differs")
            with np.load(path, allow_pickle=False) as archive:
                snapshot = {k: archive[k] for k in archive.files}
            report = restore_boundary(env, monitor, snapshot, backend)
            if int(env.length[0]) != step or bool(monitor.failed.any()):
                raise ValueError("Recorded boundary is unsafe or has the wrong clock")
            for key, actual in (
                ("qpos", env.q[0].cpu().numpy()),
                ("qvel", env.v[0].cpu().numpy()),
                ("leg_executed_target_rad", env.leg_target[0].cpu().numpy()),
                ("action", env.previous[0].cpu().numpy()),
            ):
                if not np.array_equal(actual, trajectory[key][step]):
                    raise ValueError(f"Recorded boundary {key} differs from its source frame")
            if step < len(inputs["observations"]) and not np.allclose(
                env.observe()[0].cpu().numpy(), inputs["observations"][step], rtol=0, atol=2e-5
            ):
                raise ValueError("Recorded boundary observation differs from source")
            snapshots[step] = snapshot
            reports.append(
                {
                    "step": step,
                    "time_s": step * env.dt,
                    "method": "recorded_full_boundary",
                    **report,
                }
            )
    return snapshots, reports
