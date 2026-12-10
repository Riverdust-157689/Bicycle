"""Label live BC-reached states offline with current-pose IK; reference never controls the rollout."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_new_model_road import DEFAULT_OUTPUT, DEFAULT_SOURCE, prepare
from train_road_arm_pose_bc import features
from train_road_phase_bc import sha, write


def collect(args):
    from bicycle_sim.control.balance_mpc import BalanceMpcSettings, HandlebarIK

    from bicycle_sim.rl.rider_model import build_rider_model

    run = json.loads((args.rollout / "run.json").read_text())
    meta = json.loads((Path(run["bc_model"]) / "preprocessing.json").read_text())
    d = np.load(args.rollout / "states.npz")
    cfg = run["environment"]
    m, q0, ctrl, maps = build_rider_model(cfg)
    qnom = q0.copy()
    qnom[maps["arm_q"]] = ctrl[maps["arm_act"]]
    qnom[int(m.joint("steer").qposadr[0])] = 0
    ik = HandlebarIK((m, qnom, ctrl, maps), cfg, BalanceMpcSettings(ik_orientation_scale_m=0.05))
    rows = []
    rejected = 0
    feature_error = 0
    for i, c in enumerate(run["cases"]):
        if c.get("arm_mode") != "bc":
            continue
        indices = np.flatnonzero(
            d["active"][:, i]
            & ~d["contact_constraint_failure"][:, i]
            & ~d["physical_terminated"][:, i]
        )
        for t in indices:
            q = d["qpos_before"][t, i]
            v = d["qvel_before"][t, i]
            prev = d["previous_arm_offset"][t, i]
            ref = float(d["requested_steer_rad"][t, i])
            a, pos, _ori = ik.solve(q, ref, q[maps["waist_q"]] - ik.waist_nominal, prev, 0.02)
            if pos.max() > 0.02:
                rejected += 1
                continue
            raw = features(
                torch.tensor(q[None]),
                torch.tensor(v[None]),
                torch.tensor(prev[None]),
                torch.tensor([ref]),
                meta,
            ).numpy()[0]
            feature_error = max(feature_error, float(abs(raw - d["bc_raw63"][t, i]).max()))
            rows.append(
                {
                    "features63": raw,
                    "reference_rad": np.float32(ref),
                    "arm_action": a.astype(np.float32),
                    "source_world": i,
                    "step": int(t),
                    "ik_position_error_m": pos.astype(np.float32),
                }
            )
    assert rows and feature_error < 1e-6
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "corrections.npz", **{k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    )
    write(
        args.output / "manifest.json",
        {
            "rows": len(rows),
            "rejected_ik_infeasible_rows": rejected,
            "feature_max_error": feature_error,
            "source_rollout": str(args.rollout),
            "source_states_sha256": sha(args.rollout / "states.npz"),
            "bc_model_sha256": run["bc_model_sha256"],
            "script_sha256": sha(Path(__file__)),
            "reference_control_used_in_source_rollout": False,
            "scope": "offline kinematically feasible IK labels on active BC-reached states; no dynamic recovery guarantee",
        },
    )
    print(
        json.dumps({"rows": len(rows), "rejected": rejected, "feature_error": feature_error}),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollout", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.rollout = args.rollout.resolve()
    args.output = args.output.resolve()
    torch.set_num_threads(1)
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=DEFAULT_OUTPUT, seed=2026))
    collect(args)
