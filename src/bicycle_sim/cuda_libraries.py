"""Launch CUDA CLIs with the current interpreter's pip libraries first.

The dynamic loader reads LD_LIBRARY_PATH at process startup. Updating os.environ
after importing torch cannot fix an already loaded mix of cuDNN versions.
"""

import ctypes
import json
import os
import sys
import sysconfig
from pathlib import Path


def pip_cuda_library_dirs():
    result = []
    roots = dict.fromkeys(sysconfig.get_path(k) for k in ("purelib", "platlib"))
    for root in roots:
        if root is None:
            continue
        base = Path(root)
        for directory in sorted((base / "nvidia").glob("*/lib")):
            if directory.is_dir() and any(directory.glob("*.so*")):
                result.append(str(directory.resolve()))
        torch_lib = base / "torch" / "lib"
        if torch_lib.is_dir() and result:
            result.append(str(torch_lib.resolve()))
    return list(dict.fromkeys(result))


def cuda_library_environment(environment, directories):
    """Idempotent, process-local prioritization; preserve unrelated loader paths."""
    updated = dict(environment)
    previous = environment.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    paths = [p for p in dict.fromkeys([*directories, *previous]) if p]
    if directories:
        updated["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    return updated


def ensure_pip_cuda_libraries(module):
    """Re-exec once if needed; the child sees correct paths before torch import."""
    if sys.platform != "linux":
        return
    directories = pip_cuda_library_dirs()
    environment = cuda_library_environment(os.environ, directories)
    if environment.get("LD_LIBRARY_PATH") == os.environ.get("LD_LIBRARY_PATH"):
        return
    print(
        json.dumps(
            {
                "stage": "cuda_library_path",
                "source": "current_python_environment",
                "library_directories": len(directories),
                "restarting_process": True,
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    os.execve(sys.executable, [sys.executable, "-m", module, *sys.argv[1:]], environment)


def probe_cudnn_libraries():
    """Load by soname, as cuDNN does internally, not by an absolute-path bypass."""
    import torch

    directories = [Path(p) for p in pip_cuda_library_dirs() if Path(p).parent.name == "cudnn"]
    libraries = sorted(
        {p.name for directory in directories for p in directory.glob("libcudnn*.so.*")}
    )
    if not libraries:
        raise ValueError("No pip-installed cuDNN libraries found in the current Python environment")
    for name in libraries:
        try:
            ctypes.CDLL(name)
        except OSError as exc:
            raise ValueError(f"cuDNN sublibrary load failed for {name}: {exc}") from exc
    paths = []
    maps = Path("/proc/self/maps")
    if maps.is_file():
        paths = sorted(
            {line.split()[-1] for line in maps.read_text().splitlines() if "/libcudnn" in line}
        )
        expected = {p.resolve() for p in directories}
        if any(Path(p).resolve().parent not in expected for p in paths):
            raise ValueError(f"cuDNN libraries loaded from another environment: {paths}")
    return {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_visible": torch.cuda.is_available(),
        "libraries_loaded": libraries,
        "loaded_cudnn_paths": paths,
        "gpu_convolution_checked": False,
    }


def main():
    ensure_pip_cuda_libraries("bicycle_sim.cuda_libraries")
    print(json.dumps(probe_cudnn_libraries(), indent=2))


if __name__ == "__main__":
    main()
