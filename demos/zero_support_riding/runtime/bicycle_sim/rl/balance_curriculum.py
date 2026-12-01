"""Apply a qualified end-of-budget support transition when training resumes."""

import json
from pathlib import Path


def prepare_balance_resume(cfg, metadata, source_run):
    history = cfg.setdefault("curriculum_history", [])
    for event in history:
        event.setdefault(
            "evaluation_directory", str(Path(source_run) / f"stage_eval_{event['vector_steps']}")
        )
    if not history:
        return False
    last = history[-1]
    if (
        last["vector_steps"] != metadata["vector_steps"]
        or last["advanced"]
        or not last["evaluation_passed"]
    ):
        return False
    if cfg["support_stage"] + 1 >= len(cfg["support_levels"]):
        return False
    assessment = json.loads((Path(last["evaluation_directory"]) / "evaluation.json").read_text())
    if (
        assessment["support_strength"] != cfg["support_strength"]
        or not assessment["groups"][1]["promotion_passed"]
    ):
        raise ValueError("The recorded support promotion does not match its independent evaluation")
    cfg["support_stage"] += 1
    cfg["support_strength"] = cfg["support_levels"][cfg["support_stage"]]
    last["advanced"] = True
    last["advance_reason"] = "qualified final evaluation applied when resuming"
    return True
