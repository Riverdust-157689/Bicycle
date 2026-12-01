"""Pulse timing, paired subtraction and conservative steering-basis selection."""

import numpy as np

from bicycle_sim.rl.upper_identification import response_estimate, smooth_pulse, steering_basis


def test_pulse_has_zero_endpoints_and_a_smooth_single_peak():
    t = np.array([0.8, 1.0, 1.0 + 1e-6, 1.2, 1.4 - 1e-6, 1.4, 1.6])
    value = smooth_pulse(t, 1.0, 0.4)
    np.testing.assert_allclose(value[[0, 1, 5, 6]], 0, atol=1e-14)
    assert value[3] == 1
    assert 0 < value[2] < 1e-8 and 0 < value[4] < 1e-8


def test_response_removes_preexisting_offset_and_shared_drift():
    t = np.arange(1, 101) * 0.02
    base = np.c_[np.sin(t), 2 * t]
    values = base + np.array([0.1, -0.2])
    values[t >= 1.0] += np.array([0.04, -0.03])
    mean, rms = response_estimate(t, values, base, 1.0, 0.4)
    np.testing.assert_allclose(mean, [0.04, -0.03], atol=1e-12)
    np.testing.assert_allclose(rms, [0.04, 0.03], atol=1e-12)


def test_basis_excludes_phase_reversal_noise_and_waist():
    gains = np.zeros((2, 17))
    gains[:, 0] = [0.2, 0.3]
    gains[:, 7] = [-0.1, -0.2]
    gains[:, 1] = [0.2, -0.2]
    gains[:, 2] = [0.0001, 0.0002]
    gains[:, 15] = [2.0, 3.0]
    vector, keep = steering_basis(gains, 0.0001, 0.2)
    assert keep[0] and keep[7]
    assert not keep[1] and not keep[2] and not keep[15]
    assert vector[0] == 1 and vector[7] < 0
    assert np.count_nonzero(vector) == 2
