"""Progress and anchor decisions for the bounded A-only IL recovery loop."""

import math

import numpy as np


def score(result):
    episodes = result["episodes"]
    passed = sum(
        bool(e.get("first_two_turns") and e["first_two_turns"]["qualified_demonstration"])
        for e in episodes
    )
    turns = [max(0.0, min(2.0, e["startup_protocol"]["net_crank_turns"])) for e in episodes]
    return [passed, float(np.median(turns)), float(min(turns))]


def success(result):
    return len(result["episodes"]) == 3 and score(result)[0] == 3


def improves(candidate, best, minimum_turn_gain=0.05):
    if best is None:
        return True
    if candidate[0] != best[0]:
        return candidate[0] > best[0]
    if candidate[1] > best[1] + minimum_turn_gain:
        return True
    return (
        abs(candidate[1] - best[1]) <= minimum_turn_gain
        and candidate[2] > best[2] + minimum_turn_gain
    )


def anchor_for_event(candidates, event_step, dt, *, lead_seconds=0.2, lookback_seconds=1.0):
    latest = event_step - round(lead_seconds / dt)
    earliest = max(1, event_step - round(lookback_seconds / dt))
    eligible = [s for s in candidates if earliest <= s <= latest]
    return max(eligible) if eligible else None


def stalled(phases, dt, *, window_seconds=2.0, minimum_turns=0.05):
    n = round(window_seconds / dt)
    return len(phases) > n and (phases[-1] - phases[-1 - n]) / (2 * math.pi) < minimum_turns


class ContactDegradation:
    """Trigger on sustained foot drift/unloading, not a single contact fluctuation."""

    def __init__(self, dt, seconds=0.2):
        if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Positive finite contact detection times required")
        self.required = max(1, math.ceil(seconds / dt - 1e-9))
        self.count = 0

    def update(self, frame):
        bad = bool(
            (np.asarray(frame["max_foot_position_error_m"]) > 0.03).any()
            or (np.asarray(frame["correct_foot_loaded_fraction"]) < 0.8).any()
        )
        self.count = self.count + 1 if bad else 0
        return self.count >= self.required
