"""Render saved dual-arm BC versus IK traces with physical motion and scope labels."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_phase_bc import sha, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--speed", type=float, default=1.25)
    p.add_argument("--repeat", type=int, default=0)
    args = p.parse_args()
    args.evaluation = args.evaluation.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    run = json.loads((args.evaluation / "run.json").read_text())
    result = json.loads((args.evaluation / "results.json").read_text())
    args.speed = run["initial_speed_mps"]
    worlds = [
        next(
            i
            for i, c in enumerate(run["cases"])
            if c.get("arm_mode") == mode and c["repeat"] == args.repeat
        )
        for mode in ["bc", "ik"]
    ]
    d = np.load(args.evaluation / "states.npz")
    initial = np.load(args.evaluation / "initial_states.npz")
    np.testing.assert_array_equal(initial["qpos"][worlds[0]], initial["qpos"][worlds[1]])
    np.testing.assert_array_equal(initial["qvel"][worlds[0]], initial["qvel"][worlds[1]])
    sources = {
        str(f): sha(f)
        for f in [
            args.evaluation / "states.npz",
            args.evaluation / "results.json",
            args.evaluation / "run.json",
            args.evaluation / "initial_states.npz",
        ]
    }
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    model = build_rider_model(run["environment"])[0]
    fingerprint = model_fingerprint(model)
    assert fingerprint == model_fingerprint(
        mujoco.MjModel.from_binary_path(str(args.evaluation / "scene.mjb"))
    )
    xml = args.output / "display_scene.xml"
    mujoco.mj_saveLastXML(str(xml), model)
    spec = importlib.util.spec_from_file_location(
        "presentation", ROOT / "src/bicycle_sim/visualization/riding_presentation.py"
    )
    presentation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(presentation)
    model = presentation.load_white_model(xml)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance = 3.4
    camera.elevation = -15
    camera.azimuth = 90
    frame = model.body("bike_frame").id
    crank = int(model.joint("crank_spin").qposadr[0])
    fontpath = next(
        f
        for f in [
            Path("/mnt/c/Windows/Fonts/msyh.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        ]
        if f.exists()
    )
    fonts = {s: ImageFont.truetype(str(fontpath), s) for s in [19, 22, 25]}
    duration = min(result["episodes"][i]["duration_s"] for i in worlds)
    fps = 25
    count = round(duration * fps)
    movie = args.output / f"arm_bc_vs_ik_{duration:g}s.mp4"
    work = np.cumsum(d["correct_foot_work_J"], axis=0)
    writer = imageio_ffmpeg.write_frames(
        str(movie),
        (1280, 704),
        fps=fps,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "20", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        with mujoco.Renderer(model, height=450, width=640) as renderer:
            for index in range(count):
                time = (index + 1) / fps
                j = min(round(time / 0.02) - 1, len(d["active"]) - 1)
                canvas = Image.new("RGB", (1280, 704), "white")
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (18, 10),
                    f"新版模型 · 初速 {args.speed:g} m/s · 临时防倾倒支撑 · 曲柄电机 0",
                    font=fonts[22],
                    fill="#14283c",
                )
                draw.text((1090, 12), f"{time:.2f} s", font=fonts[22], fill="#14283c")
                for panel, (world, label) in enumerate(
                    zip(worlds, ["双臂 BC（两轮数据聚合）", "当前姿态 IK 参考"])
                ):
                    n = int(d["active"][:, world].sum())
                    k = min(j, n - 1)
                    data.qpos[:] = d["qpos_after"][k, world]
                    data.qvel[:] = d["qvel_after"][k, world]
                    data.time = (k + 1) * 0.02
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_comPos(model, data)
                    presentation.follow_shadow(model, data)
                    camera.lookat[:] = data.xpos[frame] + [0, 0, 0.8]
                    renderer.update_scene(data, camera=camera)
                    presentation.floor_reference(renderer.scene, data.xpos[frame])
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
                    canvas.paste(Image.fromarray(renderer.render()), (640 * panel, 85))
                    x = 640 * panel + 18
                    draw.text((x, 50), label, font=fonts[25], fill="#0769a5")
                    turns = (float(data.qpos[crank]) - float(initial["qpos"][world, crank])) / (
                        2 * np.pi
                    )
                    distance = float(data.qpos[0] - initial["qpos"][world, 0])
                    draw.text(
                        (x, 550),
                        f"速度 {d['forward_speed_mps'][k, world]:.2f} m/s    曲柄 {turns:.2f} 圈",
                        font=fonts[22],
                        fill="#14283c",
                    )
                    draw.text(
                        (x, 590),
                        f"前进 {distance:.1f} m    双脚对曲柄净功 {work[k, world].sum():.1f} J",
                        font=fonts[22],
                        fill="#14283c",
                    )
                draw.text(
                    (18, 650),
                    "实际状态轨迹 · 1×播放 · BC 输入含仿真身体相对位姿",
                    font=fonts[19],
                    fill="#41576b",
                )
                draw.line((640, 45, 640, 635), fill="#cbd5df", width=2)
                writer.send(np.asarray(canvas))
                if index == min(count - 1, 249):
                    canvas.save(args.output / "preview.png")
                if index == count - 1:
                    canvas.save(args.output / "end.png")
                if (index + 1) % 100 == 0:
                    print(f"Rendered {index + 1}/{count}", flush=True)
    finally:
        writer.close()
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(movie))
    assert frames == count and abs(seconds - duration) < 0.02
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(movie), "-f", "null", "-"],
        check=True,
    )
    assert all(sha(Path(f)) == h for f, h in sources.items())
    write(
        args.output / "validation.json",
        {
            "passed": True,
            "video": movie.name,
            "frames": frames,
            "seconds": seconds,
            "fps": fps,
            "playback_speed": 1,
            "simulation_reintegrated": False,
            "interpolated": False,
            "worlds": worlds,
            "repeat": args.repeat,
            "source_sha256": sources,
            "source_model_fingerprint": fingerprint,
            "video_sha256": sha(movie),
            "script_sha256": sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    main()
