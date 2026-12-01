"""Visualize supported free-bike propulsion without re-running dynamics."""

import argparse
import contextlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, default=REPO / "tmp/free_leg_propulsion")
    args = parser.parse_args()
    root = args.recording.resolve()
    summary = json.loads((root / "summary.json").read_text())
    results = {
        key: json.loads((root / f"{key}_results.json").read_text()) for key in ["bc", "hold"]
    }
    tracks = {key: np.load(root / f"{key}_trajectory.npz") for key in results}
    m = mujoco.MjModel.from_xml_path(str(root / "scene.xml"))
    # A plane is physically infinite; enlarge its finite display patch for the moving camera.
    m.geom_size[m.geom("ground").id, :2] = 50
    d = mujoco.MjData(m)
    bq = int(m.joint("bike_root").qposadr[0])
    camera = mujoco.MjvCamera()
    camera.azimuth = 90
    camera.elevation = -10
    camera.distance = 2.5
    fps = 10
    duration = summary["conditions"]["seconds"]
    width, height = 512, 480
    names = {"bc": "bc_supported.mp4", "hold": "hold_supported.mp4", "combined": "bc_vs_hold.mp4"}
    for name in names.values():
        if (root / name).exists():
            raise FileExistsError(root / name)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = (
        ImageFont.truetype(str(font_path), 18) if font_path.is_file() else ImageFont.load_default()
    )
    writers = {}
    with contextlib.ExitStack() as stack:
        for key, name in names.items():
            writer = imageio_ffmpeg.write_frames(
                str(root / name),
                (2 * width, height) if key == "combined" else (width, height),
                fps=fps,
                codec="libx264",
                pix_fmt_out="yuv420p",
                output_params=["-crf", "20", "-movflags", "+faststart"],
            )
            writer.send(None)
            stack.callback(writer.close)
            writers[key] = writer
        with mujoco.Renderer(m, height=384, width=512) as renderer:
            for i in range(round(duration * fps)):
                time = (i + 1) / fps
                panels = {}
                for key, label in [("bc", "BC pedaling"), ("hold", "Legs held")]:
                    track = tracks[key]
                    j = int(np.argmin(abs(track["time_s"] - time)))
                    row = results[key]["physics_samples"][j]
                    d.qpos[:] = track["qpos"][j]
                    d.qvel[:] = track["qvel"][j]
                    d.ctrl[:] = track["ctrl"][j]
                    mujoco.mj_kinematics(m, d)
                    mujoco.mj_comPos(m, d)
                    mujoco.mj_camlight(m, d)
                    camera.lookat[:] = d.qpos[bq : bq + 3] + [0.43, 0, 0.88]
                    renderer.update_scene(d, camera=camera)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    canvas = Image.new("RGB", (width, height), "#f4f6f8")
                    canvas.paste(Image.fromarray(renderer.render()), (0, 96))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((10, 5), label + " | ROLL SUPPORT ON", font=font, fill="#16263b")
                    draw.text(
                        (10, 33),
                        f"t={row['time_s']:.1f}s  x={row['forward_displacement_m']:+.3f}m  v={row['forward_speed_mps']:.3f}m/s",
                        font=font,
                        fill="#16263b",
                    )
                    draw.text(
                        (10, 61),
                        f"crank={row['crank_rad'] / (2 * np.pi):+.3f} turns  motor=0 Nm",
                        font=font,
                        fill="#16263b",
                    )
                    if time > track["time_s"][-1] + 0.003:
                        draw.text(
                            (10, 110),
                            "STOPPED: " + str(results[key]["summary"]["interruption"]),
                            font=font,
                            fill="red",
                        )
                    panels[key] = np.array(canvas)
                    writers[key].send(panels[key])
                combined = np.concatenate([panels["bc"], panels["hold"]], axis=1)
                writers["combined"].send(combined)
                if i == round(duration * fps) - 1:
                    Image.fromarray(combined).save(root / "last_frame.png")
                if (i + 1) % (5 * fps) == 0:
                    print(f"Rendered {time:g}/{duration:g}s", flush=True)
    metadata = {}
    for key, name in names.items():
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(root / name))
        if frames != round(duration * fps) or abs(seconds - duration) > 0.03:
            raise RuntimeError(name)
        metadata[key] = {
            "file": name,
            "frames": frames,
            "seconds": seconds,
            "fps": fps,
            "playback_speed": 1,
        }
    metadata["camera"] = (
        "same relative camera: follows each bike root + [0.43,0,0.88], azimuth 90, elevation -10, distance 2.5"
    )
    metadata["visualization"] = (
        "kinematics only, no dynamics or controller changes; roll support explicitly labeled"
    )
    metadata["ground_display_half_size_m"] = 50
    metadata["ground_display_scope"] = "render-only plane patch enlargement; saved scene unchanged"
    (root / "visualization.json").write_text(json.dumps(metadata, indent=2) + "\n")
    plot(root, results, summary)
    print(json.dumps(metadata, indent=2))


def plot(root, results, summary):
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    dt = summary["conditions"]["physics_timestep_s"]
    for key, color, label in [("bc", "#dc2626", "BC pedaling"), ("hold", "#2563eb", "Legs held")]:
        r = results[key]["physics_samples"]
        t = np.array([x["time_s"] for x in r])
        axes[0, 0].plot(t, [x["forward_displacement_m"] for x in r], color=color, label=label)
        axes[0, 1].plot(t, [x["forward_speed_mps"] for x in r], color=color, label=label)
        axes[1, 0].plot(t, [x["crank_rad"] / (2 * np.pi) for x in r], color=color, label=label)
        power = np.array([x["foot_to_crank_torque_Nm"] * x["crank_speed_rad_s"] for x in r])
        axes[2, 0].plot(t, np.cumsum(power) * dt, color=color, label=label)
        axes[2, 1].plot(
            t, np.cumsum([x["roll_support_power_W"] for x in r]) * dt, color=color, label=label
        )
    bc = results["bc"]["physics_samples"]
    t = [r["time_s"] for r in bc]
    for i, color, label in [(1, "#16a34a", "BC left"), (2, "#d97706", "BC right")]:
        axes[1, 1].plot(t, [r["support_N"][i] for r in bc], color=color, label=label, linewidth=0.8)
    titles = [
        ["Forward displacement (m)", "Body forward speed (m/s)"],
        ["Cumulative crank turns", "Foot-pedal normal force (N)"],
        ["Cumulative foot-to-crank work (J)", "Cumulative roll-support work (J)"],
    ]
    for i in range(3):
        for j in range(2):
            ax = axes[i, j]
            ax.set(title=titles[i][j], xlabel="Time (s)")
            ax.grid(alpha=0.25)
            ax.legend(loc="best")
    fig.suptitle("Free bike from rest | temporary roll support | crank motor OFF")
    fig.savefig(root / "propulsion_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
