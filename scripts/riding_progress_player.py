"""Portable progress demo: recorded CPU playback or frozen 190D policy on CUDA."""

import argparse
import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.visualization.riding_presentation import (
    floor_reference,
    follow_shadow,
    load_white_model,
)


def pose(model, data, frame):
    for key in ("qpos", "qvel", "ctrl"):
        getattr(data, key)[:] = frame[key]
    data.time = frame["time_s"]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    follow_shadow(model, data)


def recorded(bundle, world, duration):
    run = json.loads((bundle / "recordings/evaluation.json").read_text())
    row = run["episodes"][world]
    with np.load(bundle / "recordings/initial_states.npz") as initial:
        yield {
            "time_s": 0.0,
            **{k: initial[k][world] for k in ("qpos", "qvel", "ctrl")},
            "done": False,
        }
    with np.load(bundle / "recordings/states.npz") as states:
        times = states["time_s"].copy()
        arrays = {k: states[k][:, world].copy() for k in ("qpos", "qvel", "ctrl")}
    for i, t in enumerate(times):
        if t > min(duration, row["seconds"]) + 1e-8:
            break
        yield {
            "time_s": float(t),
            **{k: arrays[k][i] for k in arrays},
            "done": not row["completed"] and t >= row["seconds"] - 1e-8,
        }


@contextlib.contextmanager
def live(bundle, world, duration):
    import torch

    from bicycle_sim.rl.cuda_context import shared_cuda_stream
    from bicycle_sim.rl.leg_student import load_student
    from bicycle_sim.rl.observable_pedaling import ObservableLegEnv
    from bicycle_sim.rl.sensor_robustness import SensorStream
    from bicycle_sim.rl.upper_imu_filter import UpperImuFilter

    if not torch.cuda.is_available():
        raise RuntimeError("Policy mode requires CUDA. Use --mode trajectory for CPU playback.")
    torch.set_num_threads(1)
    run = json.loads((bundle / "recordings/run.json").read_text())
    cfg = dict(run["task"], upper_checkpoint=str(bundle / "policies/upper_bc/upper_policy.pt"))
    pairs = run["pairs"]
    with shared_cuda_stream("cuda:0"), torch.no_grad():
        env = ObservableLegEnv(cfg, load_mask=[False] * (2 * pairs) + [True] * (2 * pairs))
        with np.load(bundle / "recordings/initial_states.npz") as initial:
            for key, dst in (
                ("qpos", env.inner.q),
                ("qvel", env.inner.v),
                ("ctrl", env.inner.sim.data.ctrl[:]),
            ):
                dst.copy_(torch.tensor(initial[key], device=env.device))
        env.inner.sim.data.qacc_warmstart[:].zero_()
        env.inner.sim.forward()
        env.inner.update_finger_contacts()
        env.leg.initial_position.copy_(env.inner.q[:, :3])
        env.leg.initial_crank.copy_(env.inner.q[:, env.inner.crank_q])
        env.leg.initial_forward.copy_(
            env.inner.sim.data.xmat[:, env.inner.frame].reshape(-1, 3, 3)[:, :, 0]
        )
        env.stream = SensorStream(
            ["noise_ema20"] * 4, pairs, seed=cfg["noise_seed"], device=env.device, shared_noise=True
        )
        env.control.stream = env.stream
        env.control.advance_sensors()
        env.imu_filter = UpperImuFilter(["noise_ema20"] * 4, pairs, device=env.device)
        student, _ = load_student(bundle / "policies/leg_student/model.pt", env.device)
        candidate, _ = load_student(bundle / "policies/leg_observable_sac/model.pt", env.device)

        def snapshot(t, done=False):
            return {
                "time_s": t,
                "qpos": env.inner.q[world].cpu().numpy().copy(),
                "qvel": env.inner.v[world].cpu().numpy().copy(),
                "ctrl": env.inner.sim.data.ctrl[world].cpu().numpy().copy(),
                "done": done,
            }

        def frames():
            yield snapshot(0.0)
            for i in range(round(duration / env.dt)):
                obs = env.observe()
                actions = torch.cat(
                    (
                        student.actions(obs[:pairs]),
                        candidate.actions(obs[pairs : 2 * pairs]),
                        student.actions(obs[2 * pairs : 3 * pairs]),
                        candidate.actions(obs[3 * pairs :]),
                    )
                )
                _, _, terminated, _, _ = env.step(actions)
                done = bool(terminated[world])
                yield snapshot((i + 1) * env.dt, done)
                if done:
                    break

        iterator = frames()
        try:
            yield iterator
        finally:
            iterator.close()


def main(bundle=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ride"], default="ride")
    parser.add_argument("--mode", choices=["trajectory", "policy"], default="policy")
    parser.add_argument("--controller", choices=["student", "leg_sac"], default="student")
    parser.add_argument("--challenge", choices=["normal", "brake"], default="normal")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    bundle = (
        Path(bundle).resolve()
        if bundle
        else Path(__file__).resolve().parents[1] / "demos/zero_support_riding"
    )
    if (
        not 0 <= args.sample < 8
        or not 0 < args.duration <= 30
        or not np.isfinite(args.speed)
        or args.speed <= 0
    ):
        parser.error("Use sample 0..7, duration (0,30], and positive finite speed")
    if args.loop and (args.mode != "trajectory" or args.headless):
        parser.error("Loop is for trajectory GUI only")
    report = args.report.resolve() if args.report else None
    if report and report.exists():
        parser.error("Use a new report path")
    for name, digest in json.loads((bundle / "manifest.json").read_text())["files_sha256"].items():
        p = bundle / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            parser.error("Changed demo file: " + name)
    os.chdir(bundle)
    group = (2 if args.challenge == "brake" else 0) + (1 if args.controller == "leg_sac" else 0)
    world = group * 8 + args.sample
    model = load_white_model(bundle / "model.xml")
    data = mujoco.MjData(model)
    paused = [False]

    def key(code):
        if code == 32:
            paused[0] = not paused[0]

    manager = (
        live(bundle, world, args.duration)
        if args.mode == "policy"
        else contextlib.nullcontext(recorded(bundle, world, args.duration))
    )
    viewer_manager = contextlib.nullcontext(None)
    if not args.headless:
        from mujoco import viewer as mjviewer

        viewer_manager = mjviewer.launch_passive(model, data, key_callback=key)
    count = 0
    last = None
    with viewer_manager as viewer:
        while True:
            with manager as frames:
                start = time.monotonic()
                for frame in frames:
                    pose(model, data, frame)
                    last = frame
                    count += 1
                    if viewer:
                        while paused[0] and viewer.is_running():
                            time.sleep(0.02)
                            start += 0.02
                        if not viewer.is_running():
                            break
                        R = data.xmat[model.body("bike_frame").id].reshape(3, 3)
                        viewer.cam.azimuth = np.degrees(np.arctan2(R[1, 0], R[0, 0])) + 90
                        viewer.cam.elevation = -15
                        viewer.cam.distance = 3.0
                        viewer.cam.lookat[:] = data.xpos[model.body("bike_frame").id] + [0, 0, 0.8]
                        with viewer.lock():
                            viewer.user_scn.ngeom = 0
                            floor_reference(viewer.user_scn, data.xpos[model.body("bike_frame").id])
                        viewer.sync()
                        delay = frame["time_s"] / args.speed - (time.monotonic() - start)
                        if delay > 0:
                            time.sleep(delay)
            if not args.loop or not viewer or not viewer.is_running():
                break
            manager = contextlib.nullcontext(recorded(bundle, world, args.duration))
    result = {
        "mode": args.mode,
        "controller": args.controller,
        "challenge": args.challenge,
        "sample": args.sample,
        "frames": count,
        "last_time_s": last["time_s"],
        "terminated": bool(last["done"]),
        "closed_loop_policy": args.mode == "policy",
        "physics_dt_s": 0.002,
        "control_dt_s": 0.02,
        "experimental_policy": args.controller == "leg_sac",
        "bundle": str(bundle),
    }
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
