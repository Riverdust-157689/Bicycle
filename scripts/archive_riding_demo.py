"""Pack an already validated demo; materialize shared file links in the ZIP."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("demos/zero_support_riding"))
    parser.add_argument("--output", type=Path, default=Path(
        "output/phase2/riding_demo_20261126/bicycle_riding_demo.zip"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new archive path")
    bundle = args.bundle.resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    files = manifest["files_sha256"]
    for name, digest in files.items():
        path = bundle / name
        assert path.is_relative_to(bundle) and path.is_file() and sha(path) == digest, name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in [*files, "manifest.json"]:
            z.write(bundle / name, "zero_support_riding/" + name)
    with zipfile.ZipFile(args.output) as z:
        assert z.testzip() is None
        for name, digest in files.items():
            assert hashlib.sha256(z.read("zero_support_riding/" + name)).hexdigest() == digest, name
    receipt = {"passed": True, "archive": str(args.output), "archive_sha256": sha(args.output),
               "archive_size_bytes": args.output.stat().st_size, "bundle_files": len(files) + 1,
               "file_links_materialized": True, "original_tmp_required_at_runtime": False,
               "checks": "source manifest, ZIP CRC, every archived file SHA-256"}
    args.output.with_suffix(".validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
