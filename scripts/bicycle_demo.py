"""One-command entry for the archived riding demo."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    demo = Path(__file__).resolve().parents[1] / "demos/zero_support_riding/run.py"
    runpy.run_path(str(demo), run_name="__main__")
