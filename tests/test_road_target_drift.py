"""Diagnostic pulse scheduling and difference compensation have explicit algebraic semantics."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_road_target_drift import MODES, difference_mask, perturbations, requested_target


def test_pulse_constant_and_learned_actions_use_only_specified_coordinates():
    ids = torch.arange(len(MODES))
    learned = torch.full((len(MODES), 12), 0.02)
    first = perturbations(ids, 0, 0.001, 2, learned)
    later = perturbations(ids, 1, 0.001, 2, learned)
    assert not first[0].any()
    assert first[1, 2] == 0.001 and first[2, 2] == -0.001
    assert not later[1:3].any()
    torch.testing.assert_close(first[3:7], later[3:7])
    assert first[:7].count_nonzero() == 6
    torch.testing.assert_close(first[-2:], learned[-2:])


def test_difference_correction_telescopes_while_increment_repeats():
    ids = torch.tensor([MODES.index("constant_pos"), MODES.index("difference_pos")])
    previous = torch.zeros(2, 12)
    total = torch.zeros_like(previous)
    base = torch.zeros_like(previous)
    deltas = []
    for t in range(100):
        delta = torch.full_like(previous, (1 + t / 100) * 0.001)
        target, actual = requested_target(base, base + delta, previous, difference_mask(ids))
        total += target - base
        deltas.append(delta)
        previous = actual
    torch.testing.assert_close(total[0], sum(d[0] for d in deltas))
    torch.testing.assert_close(total[1], deltas[-1][1])
    assert total[0].max() > 50 * total[1].max()


def test_zero_correction_is_exact_base_under_both_mappings():
    ids = torch.arange(len(MODES))
    base = torch.randn(len(MODES), 12)
    target, delta = requested_target(base, base, torch.zeros_like(base), difference_mask(ids))
    assert torch.equal(target, base) and not delta.any()
