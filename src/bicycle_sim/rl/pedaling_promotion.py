"""Explicit supported-stage progress gates, separate from final riding acceptance."""

import math

PROTOCOL = "supported_progress_then_unassisted_final_v1"


def validate_promotion_profile(profile):
    keys = {
        "name",
        "min_net_crank_turns",
        "min_tail_speed_fraction",
        "min_pass_fraction",
        "require_full_speed",
    }
    if not isinstance(profile, dict) or set(profile) != keys:
        raise ValueError("Unexpected stage promotion profile")
    if profile["name"] not in ("supported_progress", "unassisted_final"):
        raise ValueError("Unknown stage promotion profile name")
    if type(profile["require_full_speed"]) is not bool:
        raise ValueError("Promotion require_full_speed must be boolean")
    for key in ("min_net_crank_turns", "min_tail_speed_fraction", "min_pass_fraction"):
        v = profile[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"Invalid promotion parameter: {key}")
    if profile["min_tail_speed_fraction"] > 1 or profile["min_pass_fraction"] > 1:
        raise ValueError("Promotion fractions must be in (0,1]")
    if profile["name"] == "unassisted_final" and (
        profile["min_net_crank_turns"] < 8
        or profile["min_tail_speed_fraction"] < 0.9
        or profile["min_pass_fraction"] != 1
        or not profile["require_full_speed"]
    ):
        raise ValueError("Final riding gate must retain strict acceptance")
    return dict(profile)
