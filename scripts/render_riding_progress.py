"""Render paired recorded evidence without integrating or changing physics."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bicycle_sim.visualization.riding_presentation import (
    floor_reference,
    follow_shadow,
    load_white_model,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--challenge", choices=["normal", "brake"], default="normal")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--preview-time", type=float, default=10.0)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    name = "normal_comparison" if args.challenge == "normal" else "brake_failure_comparison"
    video = args.output / (name + ".mp4")
    if video.exists() and not args.preview_only:
        parser.error("Use a new video path")
    evaluation = json.loads((bundle / "recordings/evaluation.json").read_text())
    group = 0 if args.challenge == "normal" else 2
    worlds = [group * 8 + args.sample, (group + 1) * 8 + args.sample]
    rows = [evaluation["episodes"][i] for i in worlds]
    with np.load(bundle / "recordings/states.npz") as f:
        states = {
            k: f[k][:, worlds].copy()
            for k in ("qpos", "qvel", "ctrl", "speed_mps", "roll_rad", "crank_turns", "foot_work_J")
        }
        times = f["time_s"].copy()
    model = load_white_model(bundle / "model.xml")
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.elevation = -15
    camera.distance = 3.1
    frame_id = model.body("bike_frame").id
    chinese_fonts = [
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    fonts_path = next((p for p in chinese_fonts if p.is_file()), None)
    chinese = fonts_path is not None
    fonts_path = fonts_path or Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    fonts = {s: ImageFont.truetype(str(fonts_path), s) for s in (20, 22, 26)}

    def label(zh, en):
        return zh if chinese else en

    ids = np.arange(1, len(times), 2)
    assert len(ids) == 750 and times[ids[-1]] == 30
    writer = None
    if not args.preview_only:
        writer = imageio_ffmpeg.write_frames(
            str(video),
            (1280, 800),
            fps=25,
            codec="libx264",
            pix_fmt_out="yuv420p",
            output_params=["-crf", "20", "-movflags", "+faststart"],
        )
        writer.send(None)
    indices = [ids[np.argmin(abs(times[ids] - args.preview_time))]] if args.preview_only else ids
    try:
        with mujoco.Renderer(model, height=580, width=640) as renderer:
            for i in indices:
                canvas = Image.new("RGB", (1280, 800), "white")
                draw = ImageDraw.Draw(canvas)
                title = (
                    label("正常骑行", "Normal riding")
                    if args.challenge == "normal"
                    else label("短时阻力测试", "Brake challenge")
                )
                draw.text((20, 10), title, font=fonts[26], fill="#14283c")
                draw.text((1070, 15), f"{times[i]:5.2f} s", font=fonts[22], fill="#14283c")
                for panel, row in enumerate(rows):
                    last = round(row["seconds"] / 0.02) - 1
                    j = min(i, last)
                    for key in ("qpos", "qvel", "ctrl"):
                        getattr(data, key)[:] = states[key][j, panel]
                    data.time = times[j]
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_comPos(model, data)
                    follow_shadow(model, data)
                    R = data.xmat[frame_id].reshape(3, 3)
                    camera.azimuth = np.degrees(np.arctan2(R[1, 0], R[0, 0])) + 90
                    camera.lookat[:] = data.xpos[frame_id] + [0, 0, 0.8]
                    renderer.update_scene(data, camera=camera)
                    floor_reference(renderer.scene, data.xpos[frame_id])
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
                    canvas.paste(Image.fromarray(renderer.render()), (panel * 640, 82))
                    x = panel * 640 + 18
                    policy_label = (
                        label("BC 蒸馏策略", "BC-distilled policy")
                        if panel == 0
                        else label("SAC 微调策略（试验版）", "SAC fine-tuned policy (trial)")
                    )
                    draw.text(
                        (x, 50),
                        policy_label,
                        font=fonts[22],
                        fill="#0769a5" if panel == 0 else "#a65700",
                    )
                    values = [
                        label("速度", "Speed")
                        + f" {states['speed_mps'][j, panel]:.2f} m/s   "
                        + label("侧倾", "Roll")
                        + f" {np.degrees(states['roll_rad'][j, panel]):+.2f}°",
                        label("曲柄", "Crank")
                        + f" {states['crank_turns'][j, panel]:.2f} "
                        + label("圈", "turns")
                        + "   "
                        + label("脚踏净功", "Foot net work")
                        + f" {states['foot_work_J'][j, panel]:.1f} J",
                    ]
                    for k, line in enumerate(values):
                        draw.text((x, 681 + k * 34), line, font=fonts[22], fill="#14283c")
                    if not row["completed"] and times[i] >= row["seconds"]:
                        status = (
                            label("侧倾终止", "Tilt termination") + f" · {row['seconds']:.2f} s · "
                        )
                        status += label("画面停止", "Frame held")
                        draw.text((x, 757), status, font=fonts[20], fill="#b71c1c")
                draw.line((640, 50, 640, 787), fill="#cbd5df", width=2)
                if args.challenge == "brake" and 5 <= times[i] < 7:
                    draw.text(
                        (490, 15),
                        label("阻力施加中", "Brake active"),
                        font=fonts[22],
                        fill="#a65700",
                    )
                if args.preview_only or i == ids[249]:
                    canvas.save(args.output / (name + ".png"))
                if not args.preview_only and i == ids[-1]:
                    canvas.save(args.output / (name + "_end.png"))
                if writer:
                    writer.send(np.asarray(canvas))
    finally:
        if writer:
            writer.close()
    (args.output / (name + ".json")).write_text(
        json.dumps(
            {
                "video": str(video),
                "sample": args.sample,
                "challenge": args.challenge,
                "frames": 750 if not args.preview_only else 1,
                "fps": 25,
                "duration_s": 30,
                "simulation_reintegrated": False,
                "termination_frame_held": args.challenge == "brake",
                "policy_labels": ["BC 蒸馏策略", "SAC 微调策略（试验版）"],
                "telemetry": ["time_s", "speed_mps", "roll_deg", "crank_turns", "foot_net_work_J"],
                "annotation_language": "zh" if chinese else "en",
                "source_rows": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(str(video if not args.preview_only else args.output / (name + ".png")), flush=True)


if __name__ == "__main__":
    main()
