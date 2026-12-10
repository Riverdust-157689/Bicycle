"""Absolute posture corrections remain bounded and independent of target history."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_road_absolute_bc import FEATURE_IDS, AbsoluteActor, load_absolute


def metadata():
    return {
        "format": "absolute_phase_synergy_residual_bc_v1",
        "feature_ids_in_raw45": FEATURE_IDS,
        "input_mean": [0.0] * 33,
        "input_scale": [1.0] * 33,
        "phase_coefficients": torch.randn(5, 12).tolist(),
        "coordinate_basis": torch.eye(12).tolist(),
        "correction_cap_rad": [0.03] * 12,
    }


def test_previous_target_cannot_integrate_into_absolute_output():
    actor = AbsoluteActor(metadata())
    raw = torch.randn(8, 45)
    changed = raw.clone()
    changed[:, 27:39] += 100
    torch.testing.assert_close(actor(raw), actor(changed), rtol=0, atol=0)


def test_corrections_stay_inside_posture_box_at_large_inputs():
    actor = AbsoluteActor(metadata())
    raw = torch.randn(100, 45) * 1000
    raw[:, 24:26] = torch.tensor([0.0, 1.0])
    c = actor.components(raw)
    assert torch.isfinite(c["desired"]).all()
    assert ((c["desired"] - c["phase"]).abs() <= 0.030001).all()


def test_checkpoint_and_metadata_reconstruct_identical_controller(tmp_path):
    meta = metadata()
    actor = AbsoluteActor(meta)
    (tmp_path / "preprocessing.json").write_text(json.dumps(meta))
    torch.save(actor.state_dict(), tmp_path / "model.pt")
    loaded, _ = load_absolute(tmp_path)
    raw = torch.randn(5, 45)
    torch.testing.assert_close(actor(raw), loaded(raw), rtol=0, atol=0)


def test_changed_normalizer_metadata_is_rejected(tmp_path):
    meta = metadata()
    actor = AbsoluteActor(meta)
    meta["input_mean"][0] = 0.5
    (tmp_path / "preprocessing.json").write_text(json.dumps(meta))
    torch.save(actor.state_dict(), tmp_path / "model.pt")
    with pytest.raises(ValueError, match="Buffer differs"):
        load_absolute(tmp_path)
