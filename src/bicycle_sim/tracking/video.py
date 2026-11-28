"""Render actual recorded states without rerunning dynamics."""

import subprocess
from pathlib import Path

import mujoco
import numpy as np


def render_video(recording):
    recording = Path(recording)
    model = mujoco.MjModel.from_binary_path(str(recording / "scene.mjb"))
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
    data = mujoco.MjData(model)
    with np.load(recording / "trajectory.npz") as arrays:
        qpos, times = arrays["qpos"], arrays["time_s"]
    if len(qpos) < 2:
        raise ValueError("At least two frames are required")
    dt = float(times[1] - times[0])
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance, camera.azimuth, camera.elevation = 2.8, 125, -15
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "640x480",
            "-r",
            str(1 / dt),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(recording / "replay.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            for q in qpos:
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                camera.lookat[:] = q[:3] + [0.25, 0, 0.6]
                renderer.update_scene(data, camera=camera)
                encoder.stdin.write(renderer.render().tobytes())
    finally:
        encoder.stdin.close()
        code = encoder.wait()
    if code:
        raise RuntimeError(f"ffmpeg failed with exit {code}")
