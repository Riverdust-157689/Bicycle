"""Render stored teacher/BC states without advancing or modifying their simulations."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]


def annotated_frame(
    renderer, model, data, track, result, playback_time, label, camera, font, no_shadows=False
):
    index = min(int(np.argmin(np.abs(track["time_s"] - playback_time))), len(track["time_s"]) - 1)
    data.qpos[:] = track["qpos"][index]
    data.qvel[:] = track["qvel"][index]
    data.ctrl[:] = track["ctrl"][index]
    data.time = float(track["time_s"][index])
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    renderer.update_scene(data, camera=camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = not no_shadows
    pixels = renderer.render()
    height, width = pixels.shape[:2]
    canvas = Image.new("RGB", (width, height + 64), "#f4f6f8")
    canvas.paste(Image.fromarray(pixels), (0, 64))
    draw = ImageDraw.Draw(canvas)
    turns = result["physics_samples"][index]["crank_rad"] / (2 * np.pi)
    draw.text((12, 5), label, font=font, fill="#16263b")
    draw.text(
        (12, 32),
        f"t = {data.time:.2f} s   crank = {turns:+.3f} turns   1x speed",
        font=font,
        fill="#16263b",
    )
    if playback_time > track["time_s"][-1] + 0.003:
        draw.text((12, 80), f"STOPPED at {track['time_s'][-1]:.3f} s", font=font, fill="#ff5555")
    return np.asarray(canvas)


def render_videos(directory, results, tracks, fps=50, width=640, height=480, no_shadows=False):
    model = mujoco.MjModel.from_xml_path(str(directory / "fixed_bench.xml"))
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.43, 0, 0.88]
    camera.distance = 2.5
    camera.azimuth = 90
    camera.elevation = -10
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = (
        ImageFont.truetype(str(font_path), 18) if font_path.is_file() else ImageFont.load_default()
    )
    conditions = json.loads((directory / "summary.json").read_text())["conditions"]
    duration = conditions["seconds"]
    control_hz = 1 / conditions["control_interval_s"]
    filenames = {
        "teacher": "script_control.mp4",
        "bc": "bc_control.mp4",
        "combined": "side_by_side.mp4",
    }
    for name in filenames.values():
        if (directory / name).exists():
            raise FileExistsError(f"Video exists: {directory / name}")
    writers = {}
    try:
        for key, filename in filenames.items():
            writers[key] = imageio_ffmpeg.write_frames(
                str(directory / filename),
                (2 * width, height + 64) if key == "combined" else (width, height + 64),
                fps=fps,
                codec="libx264",
                pix_fmt_out="yuv420p",
                macro_block_size=16,
                output_params=["-crf", "20", "-movflags", "+faststart"],
            )
            writers[key].send(None)
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for i in range(round(duration * fps)):
                # Capture after each display interval; duration and playback speed stay unchanged.
                playback_time = (i + 1) / fps
                frames = {}
                for key, label in (("teacher", "Script control"), ("bc", "BC closed loop")):
                    frames[key] = annotated_frame(
                        renderer,
                        model,
                        data,
                        tracks[key],
                        results[key],
                        playback_time,
                        f"{label} ({control_hz:g} Hz control)",
                        camera,
                        font,
                        no_shadows=no_shadows,
                    )
                    writers[key].send(frames[key])
                combined = np.concatenate((frames["teacher"], frames["bc"]), axis=1)
                writers["combined"].send(combined)
                if i == 0:
                    Image.fromarray(combined).save(directory / "first_frame.png")
                if i == round(duration * fps) - 1:
                    Image.fromarray(combined).save(directory / "last_frame.png")
                if (i + 1) % max(1, round(5 * fps)) == 0:
                    print(f"Rendered {playback_time:g}/{duration:g} simulation seconds", flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    metadata = {}
    for key, filename in filenames.items():
        count, seconds = imageio_ffmpeg.count_frames_and_secs(str(directory / filename))
        if count != round(duration * fps) or abs(seconds - duration) > 0.03:
            raise RuntimeError(f"Unexpected video duration/count: {filename}: {count}, {seconds}")
        metadata[key] = {
            "file": filename,
            "frame_count": count,
            "duration_s": seconds,
            "fps": fps,
            "playback_speed": 1,
        }
    metadata["camera"] = {
        "lookat": camera.lookat.tolist(),
        "distance": camera.distance,
        "azimuth": camera.azimuth,
        "elevation": camera.elevation,
    }
    metadata["rendering"] = "saved states + mj_kinematics/mj_comPos/mj_camlight; no dynamics"
    metadata["panel_size"] = [width, height + 64]
    metadata["shadows"] = not no_shadows
    metadata["physics_timestep_s"] = conditions["physics_timestep_s"]
    metadata["control_interval_s"] = conditions["control_interval_s"]
    return metadata


def plot_curves(directory, results):
    os.environ.setdefault("MPLCONFIGDIR", str(directory / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for key, color, label in (
        ("teacher", "#2563eb", "Script control"),
        ("bc", "#dc2626", "BC closed loop"),
    ):
        rows = results[key]["physics_samples"]
        axes[0].plot(
            [r["time_s"] for r in rows],
            [r["crank_rad"] / (2 * np.pi) for r in rows],
            color=color,
            label=label,
        )
    rows = results["bc"]["physics_samples"]
    for i, color, label in ((1, "#16a34a", "BC left foot"), (2, "#d97706", "BC right foot")):
        axes[1].plot(
            [r["time_s"] for r in rows],
            [r["support_N"][i] for r in rows],
            color=color,
            label=label,
            linewidth=1,
        )
    conditions = json.loads((directory / "summary.json").read_text())["conditions"]
    control_hz = 1 / conditions["control_interval_s"]
    axes[0].set(
        title=f"Fixed-frame pedaling: script vs frozen BC ({control_hz:g} Hz control)",
        ylabel="Cumulative crank turns",
    )
    axes[1].set(
        xlabel="Simulation time (s)",
        ylabel="Pedal normal contact force (N)",
        title="BC left/right foot contact force (every 0.002 s)",
    )
    axes[1].axhline(1, color="gray", linestyle="--", linewidth=0.8, label="Contact threshold: 1 N")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(loc="best")
    fig.savefig(directory / "crank_and_bc_contact.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, default=REPO / "tmp/leg_bc_rollout")
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--no-shadows", action="store_true")
    args = parser.parse_args()
    if min(args.fps, args.width, args.height) <= 0:
        parser.error("Use positive fps and dimensions")
    directory = args.rollout.resolve()
    results = {
        key: json.loads((directory / f"{key}_results.json").read_text())
        for key in ("teacher", "bc")
    }
    tracks = {key: np.load(directory / f"{key}_trajectory.npz") for key in results}
    metadata = render_videos(
        directory,
        results,
        tracks,
        fps=args.fps,
        width=args.width,
        height=args.height,
        no_shadows=args.no_shadows,
    )
    plot_curves(directory, results)
    (directory / "visualization.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
