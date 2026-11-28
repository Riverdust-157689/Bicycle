"""Estimate passive stand loads from measured road contacts, without replaying physics.

GPU structural coast reports provide a preliminary rolling-only estimate. New
probe recordings provide signed front/rear axle moments and rolling/bearing/
freewheel power. Traction axle moments are reported separately from dissipation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0}
    return dict(
        count=len(values), **{f"p{q}": float(np.percentile(values, q)) for q in (10, 50, 90)}
    )


def steady_drivetrain_estimate(road_power, speed):
    """Current 2:1 viscous freewheel, steady straight motion; no crank motor.

    Uses external road loss, excluding freewheel loss to avoid counting it twice.
    Bearing drag at the crank and transient wheel inertia are not included.
    """
    rear_speed = speed / 0.27
    rear_torque = road_power / rear_speed
    if rear_torque > 6:
        return None
    crank_speed = (rear_speed + rear_torque / 0.5) / 2
    crank_torque = 2 * rear_torque
    return {
        "required_crank_speed_rad_s": crank_speed,
        "freewheel_slip_loss_W": rear_torque**2 / 0.5,
        "load_equivalent_damping_Nm_s_rad": crank_torque / crank_speed,
    }


def summarize_samples(samples, cadence=3.7037037037):
    if not np.isfinite(cadence) or cadence <= 0:
        raise ValueError("Target cadence must be finite and positive")
    bins = []
    for lower, upper in ((0.25, 0.75), (0.75, 1.25), (1.25, 1.75), (1.75, 2.25), (2.25, 2.75)):
        subset = [s for s in samples if lower <= s["speed_mps"] < upper]
        power = np.array([s["passive_loss_W"] for s in subset])
        # Steady, straight, near-no-slip equivalent; freewheel is not a rigid gear.
        equivalent_cadence = np.array([s["speed_mps"] / (0.27 * 2) for s in subset])
        torque = power / equivalent_cadence
        estimates = [
            steady_drivetrain_estimate(
                s.get("rolling_loss_W", s["passive_loss_W"]) + s.get("bearing_loss_W", 0),
                s["speed_mps"],
            )
            for s in subset
        ]
        estimates = [e for e in estimates if e is not None]
        drive = {
            k: distribution([e[k] for e in estimates])
            for k in (
                "required_crank_speed_rad_s",
                "freewheel_slip_loss_W",
                "load_equivalent_damping_Nm_s_rad",
            )
        }
        bins.append(
            {
                "speed_bin_mps": [lower, upper],
                "steady_viscous_freewheel_estimate": drive,
                "passive_loss_W": distribution(power),
                "equivalent_crank_resisting_torque_Nm": distribution(torque),
                "road_loss_equivalent_damping_at_target_Nm_s_rad": distribution(torque / cadence),
            }
        )
    return {
        "target_crank_speed_rad_s": cadence,
        "speed_bins": bins,
        "samples": samples,
        "limitations": [
            "Steady power equivalence is an estimate, not measured robot-to-crank torque.",
            "Acceleration, contact slip, impacts and robot joint losses are not matched by this damping.",
            "Freewheel slip means rear speed is not exactly twice crank speed.",
            "Drive estimates use current G=2, k=0.5, rear torque cap=6; crank bearing drag omitted.",
            "Use target-speed bins; pooled low-speed damping quantiles are misleading.",
            "Road-loss equivalent is not automatically an added stand damping: existing stand losses remain.",
        ],
    }


def analyze_coast(path, bench, cadence):
    raw = json.loads(Path(path).read_text())
    case = raw["benches"][bench]
    samples = []
    for row in case["samples"]:
        speed = row["speed_mps"]
        if (
            row["time_s"] < 0.5
            or speed < 0.25
            or row["wheel_contacts"] != 2
            or abs(row["rear_rim_speed_mps"] - speed) > 0.2
        ):
            continue
        samples.append(
            {
                "time_s": row["time_s"],
                "speed_mps": speed,
                "passive_loss_W": max(0.0, -row["rolling_power_W"]),
            }
        )
    report = summarize_samples(samples, cadence)
    report.update(
        source=str(path),
        bench=bench,
        backend=case["backend"],
        device=case.get("device"),
        evidence="simplified contact-ballast coast: rolling-only preliminary estimate",
    )
    report["limitations"].append(
        "Not a whole-body riding measurement; bearings/transmission excluded."
    )
    return report


def analyze_recording(path, cadence):
    path = Path(path)
    meta = json.loads((path / "run.json").read_text())
    if meta["environment"].get("d_stationary_trainer") is not None:
        raise ValueError("Load calibration requires road contact, not a stationary stand")
    cohort = (path / "cohort_trajectory.npz").exists()
    archive = path / ("cohort_trajectory.npz" if cohort else "trajectory.npz")
    with np.load(archive) as data:
        required = {
            "wheel_ground_normal_N",
            "wheel_ground_axle_torque_Nm",
            "wheel_ground_rolling_torque_Nm",
            "wheel_passive_spin_power_W",
            "freewheel_passive_power_W",
        }
        if not required.issubset(data.files):
            raise ValueError(
                "Recording lacks actual GPU wheel wrenches; record again with the new probe"
            )
        tracks = {k: data[k] for k in data.files}
    import mujoco

    from bicycle_sim.rl.rider_recording import extract_cohort_episode

    model = mujoco.MjModel.from_xml_path(str((path / "scene.xml").resolve()))
    wheel_v = [model.joint(f"{s}_wheel_spin").dofadr[0] for s in ("rear", "front")]
    samples, selected, available = [], 0, 0
    for env in range(tracks["qpos"].shape[1] if cohort else 1):
        if cohort:
            if not tracks["valid_first_episode"][:, env].any():
                continue
            t = extract_cohort_episode(tracks, env)
        else:
            mask = tracks.get("episode_id", np.zeros(len(tracks["time_s"]))) == 0
            t = {k: v[mask] for k, v in tracks.items()}
        if len(t["time_s"]) < 3:
            continue
        time, speed = t["time_s"], t["speed_mps"]
        if np.any(np.diff(time) <= 0):
            raise ValueError("Recording times must increase within the first episode")
        acceleration = np.gradient(speed, time)
        spin = t["qvel"][:, wheel_v]
        rolling = np.sum(t["wheel_ground_rolling_torque_Nm"] * spin, axis=-1)
        bearings = np.sum(t["wheel_passive_spin_power_W"], axis=-1)
        transmission = t["freewheel_passive_power_W"]
        mask = (
            (time >= 0.5)
            & (speed >= 0.25)
            & (np.abs(acceleration) <= 0.5)
            & (np.abs(t["roll_rad"]) < 0.15)
            & (np.abs(t["actual_steer_rad"]) < 0.1)
            & np.all(t["wheel_ground_normal_N"] > 1, axis=-1)
            & np.all(np.abs(spin * 0.27 - speed[:, None]) < 0.2, axis=-1)
            & (np.abs(t["motor_power_W"]) < 1e-6)
        )
        mask &= np.isfinite(rolling) & np.isfinite(bearings) & np.isfinite(transmission)
        if "d_roll_support_torque_world_Nm" in t:
            mask &= np.linalg.norm(t["d_roll_support_torque_world_Nm"], axis=-1) < 1e-6
        available += len(time)
        selected += int(mask.sum())
        for i in np.flatnonzero(mask):
            losses = [max(0.0, -float(p[i])) for p in (rolling, bearings, transmission)]
            samples.append(
                {
                    "env": env,
                    "time_s": float(time[i]),
                    "speed_mps": float(speed[i]),
                    "rolling_loss_W": losses[0],
                    "bearing_loss_W": losses[1],
                    "freewheel_loss_W": losses[2],
                    "passive_loss_W": sum(losses),
                    "wheel_axle_torque_Nm": t["wheel_ground_axle_torque_Nm"][i].tolist(),
                }
            )
    report = summarize_samples(samples, cadence)
    report.update(
        source=str(path),
        backend=meta["backend"],
        evidence=f"actual recorded endpoint contacts ({meta['backend']}); no force reconstruction",
        selected_samples=selected,
        available_samples=available,
        scene_sha256=hashlib.sha256((path / "scene.xml").read_bytes()).hexdigest(),
    )
    report["limitations"].append(
        "Endpoint samples, not substep work integration; rare impacts are filtered."
    )
    return report


def plot_distribution(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = report["samples"]
    if not samples:
        return
    speed = np.array([s["speed_mps"] for s in samples])
    power = np.array([s["passive_loss_W"] for s in samples])
    damping = power / (speed / 0.54) / report["target_crank_speed_rad_s"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(speed, power, s=12, alpha=0.6)
    axes[0].set(xlabel="Forward speed (m/s)", ylabel="Measured passive loss (W)")
    near = (speed >= 1.75) & (speed < 2.25)
    axes[1].hist(damping[near], bins=12, alpha=0.7)
    for value in (0.1, 0.3, 0.6, 1.0):
        axes[1].axvline(value, linestyle="--", alpha=0.6, label=f"trial {value}")
    axes[1].set(
        xlabel="Nominal equivalent damping at target (Nm s/rad)", ylabel="Samples near 2 m/s"
    )
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(report["evidence"], fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "load_distribution.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--coasting-report", type=Path)
    source.add_argument("--recording", type=Path)
    parser.add_argument("--bench", default="elliptic_wheel_friction_5ms")
    parser.add_argument("--target-cadence", type=float, default=3.7037037037)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    try:
        report = (
            analyze_coast(args.coasting_report, args.bench, args.target_cadence)
            if args.coasting_report
            else analyze_recording(args.recording, args.target_cadence)
        )
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_distribution(report, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
