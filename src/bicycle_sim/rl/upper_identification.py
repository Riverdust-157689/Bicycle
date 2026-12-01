"""Small-signal upper-body excitation and paired response measurements."""

import numpy as np


def smooth_pulse(time, start, duration):
    phase = (np.asarray(time) - start) / duration
    inside = (phase >= 0) & (phase <= 1)
    return np.where(inside, 0.5 * (1 - np.cos(2 * np.pi * phase)), 0.0)


def response_estimate(time, values, baseline, start, duration, response_tail=0.3):
    """Subtract paired zero-command trace and the pre-pulse offset, then average response."""
    before = (time >= start - 0.2) & (time < start - 1e-8)
    window = (time >= start) & (time <= start + duration + response_tail + 1e-8)
    if not before.any() or not window.any():
        raise ValueError("Trace does not cover the pre-pulse and response windows")
    delta = values - baseline
    delta = delta - delta[before].mean(axis=0)
    return delta[window].mean(axis=0), np.sqrt(np.mean(delta[window] ** 2, axis=0))


def steering_basis(gains, noise_rms_rad, amplitude):
    """Keep arm channels whose steering sign repeats across calibration phases.

    gains shape is (phase, joint), normalized command -> steering radians.
    Waist channels stay zero so they cannot silently change the pedaling posture.
    """
    gains = np.asarray(gains)
    mean = gains.mean(axis=0)
    same_sign = (np.sign(gains) == np.sign(mean)).all(axis=0)
    meaningful = np.min(np.abs(gains), axis=0) * amplitude > 3 * noise_rms_rad
    keep = same_sign & meaningful
    keep[14:] = False
    vector = np.where(keep, mean, 0.0)
    scale = np.max(np.abs(vector))
    if scale < 1e-8:
        raise ValueError("No repeatable arm steering channel exceeded the zero-command noise floor")
    return vector / scale, keep
