"""Render actual MPC/BC recordings, including failures, without physics integration."""

import importlib.util
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(output, *, fit_name="leg_bc", evaluation_name="bc_evaluation"):
    from train_road_leg_bc import accepted_source, sha, write

    from bicycle_sim.rl.rider_model import build_rider_model

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "road_presentation", root / "src/bicycle_sim/visualization/riding_presentation.py"
    )
    presentation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(presentation)
    source = accepted_source(output)
    folders = [source, output / evaluation_name / "bc"]
    traces = [np.load(p / "trajectory.npz") for p in folders]
    reports = [json.loads((p / "results.json").read_text()) for p in folders]
    media = output / "media"
    media.mkdir(exist_ok=False)
    cfg = json.loads((source / "run.json").read_text())["environment"]
    model = build_rider_model(cfg)[0]
    scene = media / "display_scene.xml"
    mujoco.mj_saveLastXML(str(scene), model)
    model = presentation.load_white_model(scene)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation = 3.2, -15
    frame = model.body("bike_frame").id
    cq = int(model.joint("crank_spin").qposadr[0])
    font_path = next(
        p
        for p in [
            Path("/mnt/c/Windows/Fonts/msyh.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        ]
        if p.exists()
    )
    font = ImageFont.truetype(str(font_path), 22)
    small = ImageFont.truetype(str(font_path), 19)
    labels = ["MPC 参考控制", "腿部 BC（起步加权）" if fit_name != "leg_bc" else "腿部 BC（首版）"]
    movie = media / "road_start_mpc_vs_bc.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(movie),
        (1280, 720),
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "21", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        with mujoco.Renderer(model, height=500, width=640) as renderer:
            for index in range(500):
                time_s = (index + 1) / 25
                canvas = Image.new("RGB", (1280, 720), "white")
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (18, 8), "新版道路起步 · 临时抗侧倾支撑 · 零曲柄助力", font=font, fill="#14283c"
                )
                draw.text((1130, 8), f"{time_s:5.2f} s", font=font, fill="#14283c")
                for panel, (trace, report) in enumerate(zip(traces, reports, strict=True)):
                    j = min(round(time_s / 0.02), len(trace["time_s"]) - 1)
                    data.qpos[:] = trace["qpos"][j]
                    data.qvel[:] = trace["qvel"][j]
                    data.time = float(trace["time_s"][j])
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_comPos(model, data)
                    presentation.follow_shadow(model, data)
                    rotation = data.xmat[frame].reshape(3, 3)
                    camera.azimuth = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])) + 90
                    camera.lookat[:] = data.xpos[frame] + [0, 0, 0.8]
                    renderer.update_scene(data, camera=camera)
                    presentation.floor_reference(renderer.scene, data.xpos[frame])
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
                    canvas.paste(Image.fromarray(renderer.render()), (panel * 640, 80))
                    x = panel * 640 + 18
                    turns = (trace["qpos"][j, cq] - trace["qpos"][0, cq]) / (2 * np.pi)
                    draw.text((x, 45), labels[panel], font=font, fill="#0769a5")
                    draw.text(
                        (x, 590),
                        f"速度 {trace['speed_mps'][j]:.2f} m/s    曲柄 {turns:.2f} 圈",
                        font=font,
                        fill="#14283c",
                    )
                    ended = report["duration_s"] < 20 - 1e-6 and time_s >= report["duration_s"]
                    status = (
                        f"{report['duration_s']:.2f} s 终止，保持末帧"
                        if ended
                        else "实际 GPU 轨迹 · 正常播放速度"
                    )
                    draw.text((x, 630), status, font=small, fill="#b71c1c" if ended else "#14283c")
                draw.line((640, 45, 640, 700), fill="#cbd5df", width=2)
                if index == 249:
                    canvas.save(media / "road_start_preview.png")
                writer.send(np.asarray(canvas))
    finally:
        writer.close()
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(movie))
    if frames != 500 or abs(seconds - 20) > 0.05:
        raise ValueError("Video frame/duration check failed")
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for name, trace in zip(("MPC reference", "Leg BC"), traces, strict=True):
        t = trace["time_s"]
        axes[0].plot(t, trace["speed_mps"], label=name)
        axes[1].plot(t, (trace["qpos"][:, cq] - trace["qpos"][0, cq]) / (2 * np.pi), label=name)
    bc = traces[1]
    for side, name in enumerate(("BC left", "BC right")):
        axes[2].plot(bc["time_s"], bc["correct_foot_mean_normal_N"][:, side], label=name)
    for ax, ylabel in zip(
        axes, ("Forward speed (m/s)", "Net crank turns", "Pedal normal force (N)"), strict=True
    ):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[2].set_xlabel("Time (s)")
    fig.suptitle("New road physics: temporary roll support, zero crank assistance")
    fig.tight_layout()
    fig.savefig(media / "road_start_comparison.png", dpi=160)
    plt.close(fig)
    write(
        media / "validation.json",
        {
            "frames": frames,
            "seconds": seconds,
            "fps": 25,
            "simulation_reintegrated": False,
            "labels": labels,
            "support_enabled": True,
            "model_sha256": sha(output / fit_name / "model.pt"),
            "trajectory_sha256": {str(p): sha(p / "trajectory.npz") for p in folders},
            "video_sha256": sha(movie),
            "ended_frames_held": True,
        },
    )
    print(json.dumps({"video": str(movie), "frames": frames, "seconds": seconds}), flush=True)
