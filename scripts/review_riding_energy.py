"""Independently check a saved energy audit and plot its paired control comparison."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.rl.energy_audit import actuator_groups, mechanical_energy


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    folder = args.directory.resolve()
    run, report = read(folder / "run.json"), read(folder / "results.json")
    assert report["completed_without_exception"]
    assert report["interruption"] is None
    for name, digest in run["source_sha256"].items():
        snapshot = folder / "sources" / Path(name).name
        actual = snapshot if Path(name).suffix == ".py" and snapshot.exists() else Path(name)
        assert hashlib.sha256(actual.read_bytes()).hexdigest() == digest, str(actual)
    model = mujoco.MjModel.from_xml_path(str(folder / "model.xml"))
    assert model.neq == 0 and model.opt.timestep == 0.002 and model.nu == 45
    groups = actuator_groups(model)
    pairs = run["pairs"]
    with np.load(folder / "initial_states.npz") as f:
        for key in f.files:
            values = f[key].reshape(3, pairs, -1)
            np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape))
    with np.load(folder / "actuator_variants.npz") as f:
        for name in f.files:
            original = np.asarray(getattr(model, name), dtype=np.float32)
            values = f[name]
            np.testing.assert_array_equal(
                values[: 2 * pairs], np.broadcast_to(original, values[: 2 * pairs].shape)
            )
            np.testing.assert_array_equal(values[2 * pairs :, groups["legs"]], 0)
            others = [i for i in range(model.nu) if i not in groups["legs"]]
            np.testing.assert_array_equal(
                values[2 * pairs :, others],
                np.broadcast_to(original[others], values[2 * pairs :, others].shape),
            )
    with np.load(folder / "states.npz") as f:
        arrays = {key: f[key].copy() for key in f.files}
    if "unclamped_work" not in arrays:
        p.error("Old raw-force audit: use a joint-limit-aware run")
    for name, values in arrays.items():
        assert np.isfinite(values).all(), name
    t = arrays["time_s"]
    np.testing.assert_allclose(t, np.arange(len(t)) * 0.02, atol=1e-10, rtol=0)
    assert report["substep_calls"] == (len(t) - 1) * 10
    assert report["transmission_velocity_max_error"] < 1e-4
    assert report["delivered_joint_force_reconstruction_max_error"] < 1e-4
    np.testing.assert_array_equal(arrays["ctrl"][:, :, groups["crank_motor"]], 0)
    np.testing.assert_array_equal(arrays["work"][:, 2 * pairs :, groups["legs"]], 0)
    np.testing.assert_array_equal(
        np.asarray(report["maximum_actuator_force"])[2 * pairs :, groups["legs"]], 0
    )
    assert (arrays["positive"] >= -1e-12).all()
    assert (arrays["positive"] - arrays["work"] >= -1e-7).all()
    np.testing.assert_allclose(
        arrays["balance_residual_J"],
        arrays["energy_change_J"]
        - arrays["work"].sum(-1)
        - arrays["passive_work"]
        - arrays["constraint_work"],
        atol=1e-9,
        rtol=0,
    )
    np.testing.assert_allclose(
        arrays["integration_residual_J"],
        arrays["balance_residual_J"]
        - arrays["implicit_work"].sum(-1)
        - arrays["implicit_passive_work"],
        atol=1e-9,
        rtol=0,
    )
    joint_ids = [
        i for i in range(model.nu) if model.actuator(i).name not in ("freewheel", "crank_drive")
    ]
    joint_limits = model.jnt_actfrcrange[model.actuator_trnid[joint_ids, 0]]
    assert (
        np.asarray(report["maximum_actuator_force"])[:, joint_ids]
        <= np.max(abs(joint_limits), axis=-1) + 1e-4
    ).all()
    held = arrays["ctrl"][:, pairs : 2 * pairs][:, :, groups["legs"]]
    np.testing.assert_array_equal(held, np.broadcast_to(held[0], held.shape))
    # Independently reload selected endpoint states into native energy functions.
    selected = sorted({0, len(t) // 2, len(t) - 1})
    energy = mechanical_energy(model, arrays["qpos"][selected], arrays["qvel"][selected])
    np.testing.assert_allclose(
        energy[..., 0], arrays["energy_potential_J"][selected], atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(
        energy[..., 1], arrays["energy_kinetic_J"][selected], atol=1e-7, rtol=0
    )
    contract = read(folder / "observation_contract.json")
    assert contract["leg_sac"]["input_dim"] == len(contract["leg_sac"]["features"]) == 227
    assert [r["index"] for r in contract["leg_sac"]["features"]] == list(range(227))
    validation = {
        "data_checks_passed": True,
        "paired_initial_states_identical": True,
        "source_snapshots_and_input_hashes_match": True,
        "baseline_and_fixed_actuator_parameters_unchanged": True,
        "off_group_leg_gain_bias_and_force_zero": True,
        "zero_crank_motor": True,
        "no_equality_constraints": True,
        "fixed_leg_targets_exactly_held": True,
        "native_energy_reloaded_at_initial_middle_final": True,
        "raw_energy_closure_passed": all(
            r["raw_energy_closure_passed"] for r in report["episodes"]
        ),
        "integration_energy_closure_passed": all(
            r["integration_energy_closure_passed"] for r in report["episodes"]
        ),
        "native_joint_force_limits_accounted": True,
        "baseline_closure_passed": sum(
            r["raw_energy_closure_passed"] for r in report["episodes"][:pairs]
        ),
        "energy_closure_scope": "raw mechanical force-velocity quadrature with declared residual tolerance; not electrical energy or exact integrator energy conservation",
        "cpu_physics_steps": 0,
        "physics_steps": report["substep_calls"],
        "controls": run["controls"],
        "pairs": pairs,
    }
    (folder / "independent_validation.json").write_text(json.dumps(validation, indent=2) + "\n")

    os.environ.setdefault("MPLCONFIGDIR", str(folder / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    for j, name in enumerate(run["controls"]):
        i = j * pairs
        last = int(np.flatnonzero(arrays["active"][:, i])[-1]) + 1
        axs[0, 0].plot(t[:last], arrays["speed_mps"][:last, i], label=name)
        axs[2, 1].plot(t[:last], arrays["integration_residual_J"][:last, i], label=name)
    i = 0
    last = int(np.flatnonzero(arrays["active"][:, i])[-1]) + 1
    ts = t[:last]
    for name in ("legs", "arms", "waist", "fingers"):
        axs[0, 1].plot(ts, arrays["work"][:last, i][:, groups[name]].sum(-1), label=name)
    for key, label in (
        ("foot_work_J", "foot/crank (existing)"),
        ("foot_mid_work", "foot/crank (midpoint)"),
        ("rear_work_J", "rear transfer"),
    ):
        axs[1, 0].plot(ts, arrays[key][:last, i], label=label)
    axs[1, 1].plot(
        ts,
        arrays["energy_kinetic_J"][:last, i] - arrays["energy_kinetic_J"][0, i],
        label="kinetic change",
    )
    axs[1, 1].plot(
        ts,
        arrays["energy_potential_J"][:last, i] - arrays["energy_potential_J"][0, i],
        label="potential change",
    )
    axs[1, 1].plot(ts, arrays["energy_change_J"][:last, i], label="total mechanical change")
    for key, label in (
        ("passive_work", "passive forces"),
        ("constraint_work", "constraints incl. stabilization"),
    ):
        axs[2, 0].plot(ts, arrays[key][:last, i], label=label)
    axs[2, 0].plot(
        ts, arrays["work"][:last, i][:, groups["freewheel"]].sum(-1), label="freewheel dissipation"
    )
    for ax, title, unit in zip(
        axs.flat,
        (
            "Paired sample 0: speed",
            "Learned sample 0: applied joint-limit net work",
            "Contact / drivetrain transfers (not extra energy sources)",
            "Stored mechanical energy",
            "Non-motor work terms",
            "Energy residual with implicitfast adjustment",
        ),
        ("m/s", "J", "J", "J", "J", "J"),
        strict=True,
    ):
        ax.set(title=title, xlabel="Time (s)", ylabel=unit)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Free frame | support=0 | crank motor=0 | frozen policies | 500 Hz work integration\nCurves stop at each episode ending; only speed/residual panels compare all controls"
    )
    fig.savefig(folder / "energy_audit.png", dpi=150)
    plt.close(fig)
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
