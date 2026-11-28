"""Audit the revised freewheel independently of policy and road contact."""

import argparse
import json
from pathlib import Path

from bicycle_sim.control.transmission_audit import audit_native, audit_warp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config", type=Path, default=Path("configs/rl/bicycle_d_supported_road_mpc.json")
    )
    p.add_argument("--device", default="cpu", help="cpu runs explicit native isolated checks only")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    settings = json.loads(args.config.read_text())["transmission"]
    report = {"transmission": settings, "native": audit_native(settings)}
    if args.device != "cpu":
        report["gpu"] = audit_warp(settings, args.device)
    report["passed"] = report["native"]["passed"] and report.get("gpu", {"passed": True})["passed"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "output": str(args.output),
                "native_step_size_relative_error": report["native"][
                    "drive_step_size_relative_error"
                ],
            }
        )
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
