"""Process-local IEEE FP32 and zero-update likelihood consistency checks."""

from contextlib import contextmanager

import torch

PRECISION_PROTOCOL = "ieee_fp32_v1"


def precision_settings():
    return {
        "matmul": torch.backends.cuda.matmul.fp32_precision,
        "convolution": torch.backends.cudnn.conv.fp32_precision,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }


@contextmanager
def precision_mode(mode):
    previous = precision_settings()
    if mode not in ("default", "ieee"):
        raise ValueError("Expected default or ieee precision")
    try:
        if mode == "ieee":
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        yield precision_settings()
    finally:
        if mode == "ieee":
            torch.backends.cuda.matmul.fp32_precision = previous["matmul"]
            torch.backends.cudnn.conv.fp32_precision = previous["convolution"]


def check_probability_consistency(old, new, clip):
    """Reduced log probabilities for the SAME frozen-policy samples, before updating."""
    with torch.no_grad():
        delta = new - old
        ratio = delta.clamp(-20, 20).exp()
        tolerance = min(1e-4, clip * 0.1)
        maximum = float(delta.abs().max())
        clipped = float(((ratio - 1).abs() > clip).float().mean())
        report = {
            "samples": len(old),
            "max_abs_log_ratio": maximum,
            "ratio_mean": float(ratio.mean()),
            "clip_fraction": clipped,
            "clip_ratio_tested": clip,
            "log_ratio_tolerance": tolerance,
            "passed": bool(torch.isfinite(delta).all()) and maximum <= tolerance and clipped == 0,
        }
    if not report["passed"]:
        raise RuntimeError(
            f"Zero-update probability consistency failed before optimizer step: {report}"
        )
    return report
