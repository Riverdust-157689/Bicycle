"""Investigate C coast-down using saved GPU states and passive structural controls.

No policy or training configuration is modified. Native state reconstruction is
labelled separately from the optional actual MuJoCo-Warp bench simulations.
"""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.cli.audit_coasting import build_coast_bench
from bicycle_sim.rl.rider_recording import load_recorded_episode

CASES = (
    ("rigid_guided", True, False, 1.0),
    ("contact_guided", True, True, 1.0),
    ("contact_free", False, True, 1.0),
    ("contact_free_impratio10", False, True, 10.0),
    ("contact_free_impratio100", False, True, 100.0),
)

SOLVER_CASES = (
    ("pyramidal_impratio1", "pyramidal", 1.0, None),
    ("pyramidal_impratio10", "pyramidal", 10.0, None),
    ("elliptic_impratio1", "elliptic", 1.0, None),
    ("elliptic_wheel_friction_10ms", "elliptic", 1.0, 0.01),
    ("elliptic_wheel_friction_5ms", "elliptic", 1.0, 0.005),
)


def configure_solver_candidate(model, *, cone, impratio=1.0, friction_time=None):
    """Diagnostic-only solver choice; retain wheel friction and normal response."""
    model.opt.cone = getattr(mujoco.mjtCone, "mjCONE_" + cone.upper())
    model.opt.impratio = impratio
    if friction_time is not None:
        if cone != "elliptic":
            raise ValueError("Independent friction response requires elliptic cones")
        for index in range(model.npair):
            if model.pair(index).name.endswith("_ground_rolling"):
                model.pair_solreffriction[index] = (friction_time, 1.0)


def state_energy(model, data):
    """Energy of the supplied state, without advancing time or solving controls."""
    mujoco.mj_fwdPosition(model, data)
    mujoco.mj_fwdVelocity(model, data)
    mujoco.mj_energyPos(model, data)
    mujoco.mj_energyVel(model, data)
    return data.energy.copy()


def wheel_contact_summary(model, data, forces=None):
    """Read physical contact wrenches; optional forces come from actual Warp data."""
    rows = []
    tires = {model.geom(f"{s}_wheel_tire").id for s in ("rear", "front")}
    floor = model.geom("ground").id
    for index, ct in enumerate(data.contact):
        if floor not in ct.geom or not tires.intersection(ct.geom):
            continue
        force = np.zeros(6)
        if forces is None:
            mujoco.mj_contactForce(model, data, index, force)
        else:
            force[:] = forces[index]
        angular = []
        for geom in ct.geom:
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, int(geom), velocity, 0)
            angular.append(velocity[:3])
        relative = ct.frame.reshape(3, 3) @ (angular[1] - angular[0])
        capacity = np.asarray(ct.friction[3:5]) * max(float(force[0]), 0)
        rows.append(
            {
                "normal_N": float(force[0]),
                "rolling_torque_Nm": float(np.linalg.norm(force[4:6])),
                "rolling_capacity_ratio": float(np.linalg.norm(force[4:6] / capacity))
                if np.all(capacity > 1e-10)
                else 0.0,
                "rolling_power_W": float(force[4:6] @ relative[1:3]),
                # Warp's exported contact forces are genuine, but native solver
                # workspaces must not be interpreted as GPU regularization data.
                "constraint_R": float(data.efc_R[ct.efc_address]) if forces is None else None,
            }
        )
    return rows


def run_structure_bench(model, *, seconds=20.0, backend="native", device="cuda:0"):
    """Unpowered straight coast with either rigid or contact-supported ballast."""
    if np.any(model.actuator_gainprm[:, 0] != 0):
        raise ValueError("Structural audit permits only passive actuators")
    guided = any(model.joint(j).name == "coast_x" for j in range(model.njnt))
    root = model.joint("coast_x" if guided else "bike_root")
    wheels = [model.joint(f"{s}_wheel_spin").dofadr[0] for s in ("rear", "front")]
    ballast = next(
        (model.joint(j) for j in range(model.njnt) if model.joint(j).name == "ballast_x"), None
    )
    data = mujoco.MjData(model)
    sim = None
    if backend == "warp":
        from mjlab.sim import Simulation, SimulationCfg

        from bicycle_sim.rl.warp_capacity import configure_epa_horizon

        configure_epa_horizon(128)
        cfg = SimulationCfg(nconmax=64, njmax=256)
        cfg.mujoco.timestep = model.opt.timestep
        cfg.mujoco.iterations = model.opt.iterations
        cfg.mujoco.impratio = float(model.opt.impratio)
        cfg.mujoco.cone = (
            "elliptic" if model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else "pyramidal"
        )
        cfg.mujoco.ccd_iterations = int(model.opt.ccd_iterations)
        sim = Simulation(1, cfg, model, device=device)
        sim.reset()
    for _ in range(round(1.0 / model.opt.timestep)):
        if sim is None:
            mujoco.mj_step(model, data)
        else:
            sim.step()
    if sim is None:
        data.qvel[:] = 0
        data.qvel[root.dofadr[0]] = 2.0
        data.qvel[wheels] = 2.0 / 0.27
        if ballast is not None:
            data.qvel[ballast.dofadr[0]] = 2.0
    else:
        sim.data.qvel[:] = 0
        sim.data.qvel[0, root.dofadr[0]] = 2.0
        for wheel in wheels:
            sim.data.qvel[0, wheel] = 2.0 / 0.27
        if ballast is not None:
            sim.data.qvel[0, ballast.dofadr[0]] = 2.0
    samples = []
    stride = max(1, round(0.1 / model.opt.timestep))
    total = round(seconds / model.opt.timestep)
    peak_passive_power = -np.inf
    for step in range(total + 1):
        if step % stride == 0 or step == total:
            forces = None
            if sim is None:
                mujoco.mj_forward(model, data)
            else:
                import mujoco_warp as mjwarp
                import warp as wp

                from bicycle_sim.rl.physics_diagnostics import physics_failure_report

                sim.forward()
                failure = physics_failure_report(
                    sim.data.qpos[:], sim.data.qvel[:], sim.data.overflow[:]
                )
                if failure:
                    raise FloatingPointError(json.dumps(failure))
                mjwarp.get_data_into(data, model, sim.wp_data)
                count = int(sim.data.nacon[0])
                if count != data.ncon:
                    raise RuntimeError("Exported GPU contact count mismatch")
                forces = np.zeros((count, 6))
                if count:
                    ids = wp.array(np.arange(count, dtype=np.int32), device=device)
                    buffer = wp.zeros(count, dtype=wp.spatial_vector, device=device)
                    mjwarp.contact_force(sim.wp_model, sim.wp_data, ids, False, buffer)
                    forces[:] = buffer.numpy()
            contacts = wheel_contact_summary(model, data, forces)
            power = float(data.qfrc_actuator @ data.qvel)
            peak_passive_power = max(peak_passive_power, power)
            samples.append(
                {
                    "time_s": step * model.opt.timestep,
                    "speed_mps": float(data.qvel[root.dofadr[0]]),
                    "rear_rim_speed_mps": float(data.qvel[wheels[0]] * 0.27),
                    "wheel_normal_load_N": sum(c["normal_N"] for c in contacts),
                    "rolling_power_W": sum(c["rolling_power_W"] for c in contacts),
                    "rolling_capacity_ratio": float(
                        np.mean([c["rolling_capacity_ratio"] for c in contacts])
                    )
                    if contacts
                    else None,
                    "constraint_R": float(np.mean([c["constraint_R"] for c in contacts]))
                    if contacts and forces is None
                    else None,
                    "wheel_contacts": len(contacts),
                    "passive_actuator_power_W": power,
                }
            )
        if step < total:
            if sim is None:
                mujoco.mj_step(model, data)
            else:
                sim.step()

    def at(seconds):
        return next((s["speed_mps"] for s in samples if abs(s["time_s"] - seconds) < 1e-8), None)

    below = [s["time_s"] for s in samples if abs(s["speed_mps"]) < 0.1]
    return {
        "backend": backend,
        "device": device if sim is not None else "cpu",
        "speed_at_10s_mps": at(10),
        "speed_at_20s_mps": at(20),
        "time_below_0_1mps_s": min(below, default=None),
        "maximum_sampled_passive_actuator_power_W": peak_passive_power,
        "solver_warnings": int(data.warning.number.sum()),
        "samples": samples,
    }


def audit_recorded_state(recording, env_id):
    """Reconstruct kinematics/energy only, never integrate the recorded policy."""
    meta, track = load_recorded_episode(recording, env_id=env_id)
    path = Path(recording) / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(path.resolve()))
    data = mujoco.MjData(model)
    rows = []
    frame = model.body("bike_frame").id
    wheel_v = [model.joint(f"{s}_wheel_spin").dofadr[0] for s in ("rear", "front")]
    for index, (time, q, v) in enumerate(
        zip(track["time_s"], track["qpos"], track["qvel"], strict=True)
    ):
        data.qpos[:], data.qvel[:] = q, v
        energy = state_energy(model, data)
        rotation = data.xmat[frame].reshape(3, 3)
        world_velocity = v[:3]
        row = {
            "time_s": float(time),
            "recorded_forward_speed_mps": float(track["speed_mps"][index]),
            "reconstructed_forward_speed_mps": float(rotation[:, 0] @ world_velocity),
            "world_horizontal_speed_mps": float(np.linalg.norm(world_velocity[:2])),
            "bike_xy_m": q[:2].astype(float).tolist(),
            "rear_rim_speed_mps": float(v[wheel_v[0]] * 0.27),
            "front_rim_speed_mps": float(v[wheel_v[1]] * 0.27),
            "potential_J": float(energy[0]),
            "kinetic_J": float(energy[1]),
            "mechanical_J": float(energy.sum()),
            "com_height_m": float(data.subtree_com[0, 2]),
        }
        rows.append(row)
    times = np.asarray([r["time_s"] for r in rows])
    positions = np.asarray([r["bike_xy_m"] for r in rows])
    dt = np.diff(times)
    finite_difference = np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt
    midpoint_speed = np.mean(
        np.stack(
            (
                [r["world_horizontal_speed_mps"] for r in rows[:-1]],
                [r["world_horizontal_speed_mps"] for r in rows[1:]],
            )
        ),
        axis=0,
    )

    def at(seconds):
        if seconds > times[-1] + 1e-5:
            return None
        return rows[int(np.argmin(abs(times - seconds)))]

    return {
        "env": env_id,
        "provenance": "native kinematic/energy reconstruction of saved GPU states; no CPU stepping",
        "scene_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "recorded_backend": meta["backend"],
        "duration_s": float(times[-1]),
        "maximum_forward_speed_reconstruction_error_mps": max(
            abs(r["recorded_forward_speed_mps"] - r["reconstructed_forward_speed_mps"])
            for r in rows
        ),
        "median_position_difference_speed_error_mps": float(
            np.median(abs(finite_difference - midpoint_speed))
        ),
        "horizontal_path_length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
        "maximum_recorded_crank_motor_power_W": float(np.max(abs(track["motor_power_W"]))),
        "snapshots": {str(t): at(t) for t in (0, 0.02, 0.1, 1, 3, 5, 10, 15)},
        "samples": rows,
    }


def plot_results(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for name, case in report["benches"].items():
        s = case["samples"]
        time = [r["time_s"] for r in s]
        axes[0, 0].plot(time, [r["speed_mps"] for r in s], label=name)
        axes[0, 1].plot(time, [r["rolling_capacity_ratio"] for r in s], label=name)
    axes[0, 0].set(ylabel="Speed (m/s)", title="Unpowered structural controls")
    axes[0, 1].set(ylabel="|rolling moment| / (b N)", title="Actual moment vs nominal bound")
    for episode in report["recordings"]:
        s = episode["samples"]
        time = [r["time_s"] for r in s]
        axes[1, 0].plot(
            time, [r["recorded_forward_speed_mps"] for r in s], label=f"env{episode['env']}"
        )
        axes[1, 1].plot(
            time,
            [r["mechanical_J"] - s[0]["mechanical_J"] for r in s],
            label=f"env{episode['env']}",
        )
    axes[1, 0].set(ylabel="Speed (m/s)", title="Saved GPU episodes")
    axes[1, 1].set(ylabel="Change in K + U (J)", title="Saved-state energy; not an energy ledger")
    for ax in axes.flat:
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "coasting_gap.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recording", type=Path, default=Path("output/phase2/b_whole_body_rolling_speed_16m_eval")
    )
    parser.add_argument("--env-id", type=int, action="append", help="Default: 0 and 111")
    parser.add_argument("--backend", choices=("native", "warp"), default="native")
    parser.add_argument("--suite", choices=("structure", "solver"), default="structure")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("seconds must be finite and positive")
    if args.output.exists():
        parser.error("Use a new output directory")
    if args.backend == "warp":
        import torch

        if not args.device.startswith("cuda:") or not torch.cuda.is_available():
            parser.error("Warp audit requires visible CUDA; no CPU fallback")
    args.output.mkdir(parents=True)
    scene = mujoco.MjModel.from_xml_path(str((args.recording / "scene.xml").resolve()))
    report = {
        "purpose": "C coast-down investigation; no training/physics configuration changes",
        "rolling_friction_m": 0.00405,
        "suite": args.suite,
        "benches": {},
        "recordings": [audit_recorded_state(args.recording, i) for i in (args.env_id or [0, 111])],
        "limitations": [
            "Saved C recordings lack GPU tire wrenches, full controls and substep energy ledgers.",
            "Recorded-state energy does not determine actuator work or numerical energy error.",
            "Separate ballast is a passive simplified control, not a humanoid policy replay.",
            "impratio variants are diagnostic only; existing training remains unchanged.",
        ],
    }
    from bicycle_sim.rl.cuda_context import shared_cuda_stream

    context = shared_cuda_stream(args.device) if args.backend == "warp" else nullcontext()
    with context:
        cases = (
            [
                (name, guided, separate, ratio, "pyramidal", None)
                for name, guided, separate, ratio in CASES
            ]
            if args.suite == "structure"
            else [
                (name, False, True, ratio, cone, friction_time)
                for name, cone, ratio, friction_time in SOLVER_CASES
            ]
        )
        for name, guided, separate, impratio, cone, friction_time in cases:
            model = build_coast_bench(
                mass_kg=float(scene.body_mass.sum()),
                rolling_m=0.00405,
                guided=guided,
                separate_ballast=separate,
            )
            configure_solver_candidate(
                model, cone=cone, impratio=impratio, friction_time=friction_time
            )
            mujoco.mj_saveLastXML(str(args.output / f"{name}.xml"), model)
            result = run_structure_bench(
                model, seconds=args.seconds, backend=args.backend, device=args.device
            )
            report["benches"][name] = dict(
                result,
                impratio=impratio,
                cone=cone,
                wheel_friction_time_s=friction_time,
                guided=guided,
                separate_ballast=separate,
            )
            print(
                json.dumps({"case": name, **{k: v for k, v in result.items() if k != "samples"}}),
                flush=True,
            )
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_results(report, args.output)
    print(args.output / "results.json")


if __name__ == "__main__":
    main()
