"""Isolated drivetrain checks. These are not road or pedaling demonstrations."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from bicycle_sim.models.bicycle import build_bicycle
from bicycle_sim.models.transmission import configure_transmission


def audit_model(settings, dt=0.002):
    cfg = json.loads(Path("configs/bicycle_v0.json").read_text())
    root = build_bicycle(cfg, fixed_frame=True)
    root.find("worldbody").remove(root.find("./worldbody/geom[@name='ground']"))
    root.find("option").set("timestep", str(dt))
    configure_transmission(root, settings, dt)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.gravity[:] = 0
    return model


def isolated_cases(model):
    c, r = (int(model.joint(name).dofadr[0]) for name in ("crank_spin", "rear_wheel_spin"))
    cq, rq = (int(model.joint(name).qposadr[0]) for name in ("crank_spin", "rear_wheel_spin"))
    cases = []
    for name, vc, vr, torque in (
        ("drive", 0, 0, 4),
        ("coast", 0, 10, 0),
        ("backpedal", -4, 0, 0),
        ("overrun", 2, 10, 0),
        ("reengage_after_overrun", 0, 10, 4),
    ):
        d = mujoco.MjData(model)
        d.qvel[c], d.qvel[r], d.qfrc_applied[c] = vc, vr, torque
        if name == "reengage_after_overrun":
            # Coasting must NOT leave hundreds of turns of accumulated slack.
            d.qpos[cq], d.qpos[rq] = -1000, 1000
        cases.append((name, d))
    return c, r, cases


def summarize(cases, velocities, reactions, c, r, ratio, tolerance):
    records = []
    for i, (name, _) in enumerate(cases):
        v, f = velocities[:, i], reactions[:, i]
        tail = v[-min(25, len(v)) :]
        slip = ratio * tail[:, c] - tail[:, r]
        checks = {
            "finite": bool(np.isfinite(v).all() and np.isfinite(f).all()),
            "one_way_reaction": bool(f[:, r].min() >= -tolerance),
            "equal_opposite_geared_reaction": bool(
                np.max(np.abs(f[:, c] + ratio * f[:, r])) <= tolerance
            ),
        }
        if name in ("drive", "reengage_after_overrun"):
            checks["engaged_ratio"] = bool(np.max(np.abs(slip)) <= tolerance)
            checks["positive_drive"] = bool(tail[:, c].mean() > 0 and f[:, r].max() > 0)
        else:
            checks["released"] = bool(np.max(np.abs(f[:, [c, r]])) <= tolerance)
        records.append(
            {
                "case": name,
                "passed": all(checks.values()),
                "checks": checks,
                "final_crank_rad_s": float(v[-1, c]),
                "final_rear_rad_s": float(v[-1, r]),
                "tail_max_abs_slip_rad_s": float(np.max(np.abs(slip))),
                "peak_rear_reaction_Nm": float(f[:, r].max()),
            }
        )
    return records


def audit_native(settings):
    rows, states = [], []
    ratio = settings["rear_wheel_revolutions_per_crank_revolution"]
    for dt in (0.002, 0.001, 0.0005):
        m = audit_model(settings, dt)
        c, r, cases = isolated_cases(m)
        velocities, reactions = [], []
        for _ in range(round(1 / dt)):
            for _, d in cases:
                mujoco.mj_step(m, d)
            velocities.append(np.stack([d.qvel.copy() for _, d in cases]))
            reactions.append(np.stack([d.qfrc_constraint.copy() for _, d in cases]))
        records = summarize(
            cases, np.asarray(velocities), np.asarray(reactions), c, r, ratio, 0.002
        )
        warnings = sum(int(d.warning.number.sum()) for _, d in cases)
        rows.append({"timestep_s": dt, "cases": records, "solver_warnings": warnings})
        states.append(cases[0][1].qvel[[c, r]].copy())
    relative_error = float(np.max(np.abs((states[0] - states[-1]) / states[-1])))
    return {
        "backend": "native MuJoCo",
        "scope": "isolated airborne drivetrain; no rider",
        "passed": all(r["passed"] for row in rows for r in row["cases"])
        and not any(row["solver_warnings"] for row in rows)
        and relative_error < 0.01,
        "drive_step_size_relative_error": relative_error,
        "results": rows,
    }


def audit_warp(settings, device):
    """Validate the ACTUAL GPU constraint path before paying for MPC collection."""
    import mujoco_warp as mjwarp
    import torch
    import warp as wp

    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("GPU transmission audit requires visible CUDA; no CPU fallback")
    m = audit_model(settings)
    c, r, cases = isolated_cases(m)
    with wp.ScopedDevice(device):
        wm = mjwarp.put_model(m)
        wd = mjwarp.put_data(m, cases[0][1], nworld=len(cases), nconmax=8, njmax=32)
        wd.qpos.assign(np.stack([d.qpos for _, d in cases]).astype(np.float32))
        wd.qvel.assign(np.stack([d.qvel for _, d in cases]).astype(np.float32))
        wd.qfrc_applied.assign(np.stack([d.qfrc_applied for _, d in cases]).astype(np.float32))
        velocities, reactions = [], []
        for _ in range(100):
            mjwarp.step(wm, wd)
            velocities.append(wd.qvel.numpy().copy())
            reactions.append(wd.qfrc_constraint.numpy().copy())
        overflow = wd.overflow.numpy().tolist()
    records = summarize(
        cases,
        np.asarray(velocities),
        np.asarray(reactions),
        c,
        r,
        settings["rear_wheel_revolutions_per_crank_revolution"],
        0.005,
    )
    return {
        "backend": "MuJoCo-Warp",
        "device": device,
        "scope": "isolated drivetrain; no rider",
        "passed": all(r["passed"] for r in records) and not np.any(overflow),
        "results": records,
        "overflow": overflow,
    }


def require_gpu_transmission_audit(cfg, device, output):
    if cfg.get("transmission") is None:
        return
    report = audit_warp(cfg["transmission"], device)
    path = Path(output) / "transmission_gpu_audit.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"stage": "transmission_gpu_audit", "passed": report["passed"], "output": str(path)}
        ),
        flush=True,
    )
    if not report["passed"]:
        raise RuntimeError(f"GPU transmission check failed; see {path}")
