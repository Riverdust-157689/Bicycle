"""Entry point for the supported-road research release (CPU check or CUDA evaluation)."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))


def check(output):
    import numpy as np
    import torch
    from run_new_model_road import DEFAULT_SOURCE, prepare
    from train_road_arm_pose_bc import load_arm_pose

    torch.set_num_threads(1)
    manifest = json.loads((DEMO / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    actor, meta = load_arm_pose(DEMO / "policies/arm_bc")
    saved = np.load(DEMO / "training/arm_bc_dataset.npz")
    with torch.no_grad():
        prediction = actor(torch.tensor(saved["features63"]), torch.tensor(saved["reference_rad"]))
        error = (prediction - torch.tensor(saved["arm_action"])).abs().mean(-1) * 500
    metrics = json.loads((DEMO / "policies/arm_bc/results.json").read_text())
    for label, mask in [("training", saved["train"]), ("related_validation", ~saved["train"])]:
        assert abs(float(error[mask].mean()) - metrics["after"][label]["target_mae_mrad"]) < 1e-4
    prepare(SimpleNamespace(source_root=DEFAULT_SOURCE, output_root=ROOT / "tmp/road_release_check", seed=2026))
    from bicycle_sim.rl.rider_model import build_rider_model, model_fingerprint

    reference = json.loads((DEMO / "policies/leg_phase/controller.json").read_text())
    model, _, _, maps = build_rider_model(reference["environment"])
    names = [model.joint(int(model.dof_jntid[int(v)])).name for v in maps["arm_v"]]
    assert names == meta["joint_names"]
    assert model.neq == 0 and model_fingerprint(model) == meta["physics_fingerprint"]
    report = {"passed": True, "scope": "files, CPU policy reload, related fit error, model and joint order; no new closed-loop qualification",
              "training_mae_mrad": float(error[saved["train"]].mean()),
              "related_validation_mae_mrad": float(error[~saved["train"]].mean()),
              "physics_fingerprint": model_fingerprint(model), "joint_names": names,
              "support_scale": 1, "zero_support_balance_passed": False}
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    verify = subs.add_parser("check", help="CPU verification; no training or simulation rollout")
    verify.add_argument("--report", type=Path)
    evaluate = subs.add_parser("evaluate", help="CUDA BC and IK paired closed-loop evaluation")
    evaluate.add_argument("--seconds", type=float, default=30)
    evaluate.add_argument("--speed", type=float, default=1.25)
    evaluate.add_argument("--repeats", type=int, default=3)
    evaluate.add_argument("--output", type=Path, required=True)
    render = subs.add_parser("render", help="Render a saved evaluation; no physics reintegration")
    render.add_argument("--evaluation", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "check":
        check(args.report.resolve() if args.report else None)
        return
    output = args.output.resolve()
    if args.mode == "evaluate":
        command = [sys.executable, "-B", "-I", str(ROOT / "scripts/evaluate_road_grip_tracking.py"),
                   "--reference", str(DEMO / "policies/leg_phase/controller.json"),
                   "--table", str(DEMO / "policies/arm_table"),
                   "--bc-model", str(DEMO / "policies/arm_bc"),
                   "--cases", str(DEMO / "cases.json"), "--output", str(output),
                   "--seconds", str(args.seconds), "--speed", str(args.speed),
                   "--repeats", str(args.repeats), "--support", "1"]
    else:
        command = [sys.executable, "-B", "-I", str(ROOT / "scripts/render_road_arm_bc.py"),
                   "--evaluation", str(args.evaluation.resolve()), "--output", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
