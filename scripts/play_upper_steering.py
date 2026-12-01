"""Load upper_policy.pt and run neural-only steering in a lit MuJoCo viewer."""

import argparse
import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from bicycle_sim.rl.cuda_context import shared_cuda_stream
from bicycle_sim.rl.skrl_agents import deterministic_actions
from bicycle_sim.rl.steering_env import SteeringGpuEnv
from bicycle_sim.rl.steering_policy import load_deployment
from bicycle_sim.visualization.riding_presentation import (
    floor_reference,
    follow_shadow,
    load_white_model,
)


def set_pose(model, data, frame):
    for key in ("qpos", "qvel", "ctrl"):
        value = frame[key]
        assert np.isfinite(value).all()
        getattr(data, key)[:] = value
    data.time = frame["time"]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    follow_shadow(model, data)


def saved_frames(folder, world, seconds):
    with np.load(folder / "initial_states.npz") as f:
        yield {"time": 0.0, **{k: f[k][world].copy() for k in ("qpos", "qvel", "ctrl")}}
    with np.load(folder / "states.npz") as f:
        states = {k: f[k][:, world].copy() for k in ("qpos", "qvel", "ctrl", "active")}
        times = f["time_s"].copy()
    for i, t in enumerate(times):
        if t > seconds + 1e-8 or not states["active"][i]:
            break
        yield {"time": float(t), **{k: states[k][i] for k in ("qpos", "qvel", "ctrl")}}


@contextlib.contextmanager
def neural_frames(path, folder, world, seconds):
    if not torch.cuda.is_available():
        raise RuntimeError("Live neural control requires visible CUDA")
    torch.set_num_threads(1)
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        policy, saved = load_deployment(path, "cuda:0")
        assert not saved["uses_analytic_balance_feedback"]
        cfg = dict(saved["task"], num_envs=1, episode_seconds=max(5.0, seconds + 0.04))
        env = SteeringGpuEnv(cfg)
        assert env.upper.joint_names == saved["upper_joint_names"]
        torch.testing.assert_close(
            env.vector,
            torch.tensor(saved["steering_vector_normalized"], device=env.device),
            atol=0,
            rtol=0,
        )
        env.reset(torch.tensor([0], device=env.device))
        with np.load(folder / "initial_states.npz") as f:
            for key, dst in (
                ("qpos", env.inner.q),
                ("qvel", env.inner.v),
                ("ctrl", env.inner.sim.data.ctrl[:]),
            ):
                dst[0] = torch.tensor(f[key][world], dtype=dst.dtype, device=env.device)
        env.inner.sim.data.qacc_warmstart[:].zero_()
        env.inner.sim.forward()
        env.inner.update_finger_contacts()
        env.upper.leg_env.initial_position.copy_(env.inner.q[:, :3])
        env.upper.leg_env.initial_crank.copy_(env.inner.q[:, env.inner.crank_q])
        env.upper.leg_env.initial_forward.copy_(
            env.inner.sim.data.xmat[:, env.inner.frame].reshape(-1, 3, 3)[:, :, 0]
        )

        def snapshot(t, done=False):
            return {
                "time": t,
                "qpos": env.inner.q[0].cpu().numpy().copy(),
                "qvel": env.inner.v[0].cpu().numpy().copy(),
                "ctrl": env.inner.sim.data.ctrl[0].cpu().numpy().copy(),
                "done": done,
            }

        def frames():
            yield snapshot(0.0)
            for step in range(round(seconds / env.dt)):
                action = deterministic_actions(policy, env.observe(), "sac")
                _, _, terminated, truncated, _ = env.step(action)
                done = bool((terminated | truncated).any())
                yield snapshot((step + 1) * env.dt, done)
                if done:
                    break

        iterator = frames()
        try:
            yield iterator
        finally:
            iterator.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--evaluation", type=Path)
    p.add_argument("--mode", choices=("policy", "trajectory"), default="policy")
    p.add_argument("--duration", type=float, default=30)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--speed", type=float, default=1)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--loop", action="store_true", help="Loop saved trajectories")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    if args.evaluation:
        args.evaluation = args.evaluation.resolve()
    if args.report:
        args.report = args.report.resolve()
    if (
        args.duration <= 0
        or args.speed <= 0
        or not np.isfinite([args.duration, args.speed]).all()
        or (args.report and args.report.exists())
        or (args.loop and (args.mode != "trajectory" or args.headless))
    ):
        p.error("Use positive duration/speed and a new report")
    _, metadata = load_deployment(args.checkpoint, "cpu")
    if "runtime_root" in metadata:
        os.chdir((args.checkpoint.parent / metadata["runtime_root"]).resolve())
    folder = args.evaluation or Path(
        metadata.get("evaluation_directory", args.checkpoint.parent / "holdout")
    )
    run = json.loads((folder / "run.json").read_text())
    if not 0 <= args.sample < run["pairs"]:
        p.error("Invalid sample")
    control = (
        "bc_nn"
        if metadata.get("training_stage") == "bc_balance_only"
        or args.checkpoint.name == "initializer.pt"
        else "sac_nn"
    )
    world = run["controls"].index(control) * run["pairs"] + args.sample
    model = load_white_model(folder / "model.xml")
    data = mujoco.MjData(model)
    frame_id = model.body("bike_frame").id
    paused = [False]

    def keyboard(key):
        if key == 32:
            paused[0] = not paused[0]

    manager = (
        neural_frames(args.checkpoint, folder, world, args.duration)
        if args.mode == "policy"
        else contextlib.nullcontext(saved_frames(folder, world, args.duration))
    )
    last, count = None, 0
    with manager as frames, contextlib.ExitStack() as stack:
        viewer = None
        if not args.headless:
            from mujoco import viewer as mj_viewer

            viewer = stack.enter_context(
                mj_viewer.launch_passive(
                    model, data, key_callback=keyboard, show_left_ui=False, show_right_ui=False
                )
            )
            with viewer.lock():
                viewer.cam.distance = 3.0
                viewer.cam.elevation = -15
                viewer.cam.azimuth = 90
        while viewer is None or viewer.is_running():
            if paused[0] and viewer:
                viewer.sync()
                time.sleep(0.02)
                continue
            started = time.monotonic()
            frame = next(frames, None)
            if frame is None:
                if args.loop:
                    frames = saved_frames(folder, world, args.duration)
                    continue
                break
            if viewer:
                with viewer.lock():
                    set_pose(model, data, frame)
                    R = data.xmat[frame_id].reshape(3, 3)
                    viewer.cam.azimuth = float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) + 90
                    viewer.cam.lookat[:] = data.xpos[frame_id] + 0.35 * R[:, 0] + [0, 0, 0.8]
                    viewer.user_scn.ngeom = 0
                    floor_reference(viewer.user_scn, data.xpos[frame_id])
                viewer.set_texts(
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_150,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        (
                            f"Upper neural policy | {args.mode} | t={frame['time']:.2f}s\n"
                            "Frozen learned legs | support=0 | motor=0\nSPACE: pause"
                        ),
                        None,
                    )
                )
                viewer.sync()
            else:
                set_pose(model, data, frame)
            last, count = frame, count + 1
            if args.headless and count % 250 == 1:
                print(f"{args.mode}: {frame['time']:.2f}s", flush=True)
            if viewer:
                time.sleep(max(0, 0.02 / args.speed - (time.monotonic() - started)))
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "mode": args.mode,
        "neural_control": control,
        "headless": args.headless,
        "sample": args.sample,
        "frames": count,
        "last_time_s": last["time"] if last else None,
        "terminated": last.get("done", False) if last else None,
        "analytic_feedback_used": False,
        "policy_inference": args.mode == "policy",
        "cpu_physics_steps": 0,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
