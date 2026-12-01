"""Compatibility entry for the current paired progress video renderer."""
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    if "--bundle" not in sys.argv:
        sys.argv.extend(["--bundle", str(root / "demos/zero_support_riding")])
    runpy.run_path(str(root / "scripts/render_riding_progress.py"), run_name="__main__")
