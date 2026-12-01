"""Verify a self-contained demo directory, or an explicitly requested ZIP, on CPU."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "demos/zero_support_riding")
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional ZIP; omitted means validate the published demo directory",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "tmp/riding_release_validation.json",
    )
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    archive = args.archive.resolve() if args.archive else None
    if args.report.exists():
        parser.error("Use a new report path")
    (ROOT / "tmp").mkdir(exist_ok=True)
    manifest = json.loads((bundle / "manifest.json").read_text())["files_sha256"]
    for name, digest in manifest.items():
        p = bundle / name
        assert p.resolve().is_relative_to(bundle) and p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, name
    results = []
    with tempfile.TemporaryDirectory(prefix="progress_demo_", dir=ROOT / "tmp") as work:
        work = Path(work)
        unpacked = bundle
        if archive:
            receipt = json.loads(archive.with_suffix(".validation.json").read_text())
            assert receipt["passed"]
            assert receipt["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
            with zipfile.ZipFile(archive) as z:
                assert z.testzip() is None
                for info in z.infolist():
                    assert (work / info.filename).resolve().is_relative_to(work)
                    assert (info.external_attr >> 16) & 0o170000 != 0o120000
                for name, digest in manifest.items():
                    actual = hashlib.sha256(z.read("zero_support_riding/" + name)).hexdigest()
                    assert actual == digest, name
                z.extractall(work)
            unpacked = work / "zero_support_riding"
        for controller, challenge, sample in (
            ("student", "normal", 0),
            ("leg_sac", "normal", 0),
            ("student", "brake", 1),
            ("leg_sac", "brake", 1),
        ):
            report = work / f"{controller}_{challenge}.json"
            command = [
                sys.executable,
                "-B",
                "-I",
                str(unpacked / "run.py"),
                "--mode",
                "trajectory",
                "--headless",
                "--controller",
                controller,
                "--challenge",
                challenge,
                "--sample",
                str(sample),
                "--report",
                str(report),
            ]
            run = subprocess.run(
                command, check=False, cwd="/tmp", capture_output=True, text=True, timeout=60
            )
            assert run.returncode == 0, run.stdout + run.stderr
            result = json.loads(report.read_text())
            failed = controller == "leg_sac" and challenge == "brake"
            assert abs(result["last_time_s"] - (27.9 if failed else 30)) < 1e-8
            assert result["terminated"] == failed
            results.append(result)
    result = {
        "passed": True,
        "manifest_files_verified": len(manifest),
        "zip_hash_and_crc_passed": True if archive else None,
        "validated_demo_directory": archive is None,
        "unpacked_cpu_replays": results,
        "original_tmp_required": False,
        "working_directory": "/tmp",
        "gpu_live_test": "separate validation; CPU trajectory is not a policy rollout",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
