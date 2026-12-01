"""Template copied as run.py into the self-contained data/code bundle."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Free-frame riding demo: trained neural arms or feedback baseline"
    )
    parser.add_argument("--task", choices=("ride",), default="ride")
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--mode", choices=("policy", "trajectory"), default="policy")
    parser.add_argument("--controller", choices=("neural_bc", "neural_sac", "p30", "p15"), default="neural_bc")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    manifest = json.loads((bundle / "manifest.json").read_text())
    for name, digest in manifest["files_sha256"].items():
        path = bundle / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            parser.error(f"Demo file changed or missing: {name}")
    report = args.report.resolve() if args.report else None
    sys.path.insert(0, str(bundle / "runtime"))
    os.chdir(bundle)
    import bicycle_sim

    if not Path(bicycle_sim.__file__).resolve().is_relative_to(bundle / "runtime"):
        parser.error("Demo must use its frozen runtime snapshot")
    neural = args.controller.startswith("neural_")
    player_path = bundle / ("player_neural.py" if neural else "player.py")
    spec = importlib.util.spec_from_file_location("riding_demo_player", player_path)
    player = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(player)
    source_args = (["--checkpoint", str(bundle / "policies" / ("upper_bc" if args.controller == "neural_bc" else "upper_sac") / "upper_policy.pt")]
                   if neural else ["--run", ".", "--controller", f"policies/balance_{args.controller}.json"])
    sys.argv = [
        str(player_path),
        *source_args,
        "--mode",
        args.mode,
        "--duration" if neural else "--seconds",
        str(args.duration),
        "--sample",
        str(args.sample),
        "--speed",
        str(args.speed),
    ]
    if args.loop:
        sys.argv.append("--loop")
    if args.headless:
        sys.argv.append("--headless")
    if report:
        sys.argv.extend(["--report", str(report)])
    player.main()


if __name__ == "__main__":
    main()
