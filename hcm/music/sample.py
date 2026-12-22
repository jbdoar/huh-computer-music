"""Threshold, trigger and sample playback utilities."""

import numpy as np


def comparator(x, threshold):
    """Return a gate that is high while the signal exceeds the threshold."""
    return (np.asarray(x) > threshold).astype(float)


def trigger(x, threshold):
    """Emit one-sample pulses on threshold crossings in either direction."""
    high = comparator(x, threshold).astype(bool)
    if high.ndim != 1:
        raise ValueError("trigger input must be one-dimensional")
    return (high != np.r_[False, high][:-1]).astype(float)


def sampler(sample, trig):
    """Restart a sample at each trigger, truncating playback at the next one."""
    sample = np.asarray(sample)
    trig = np.asarray(trig)
    if sample.ndim < 1 or trig.ndim != 1:
        raise ValueError("sample must have a sample axis and triggers must be one-dimensional")
    output = np.zeros((len(trig),) + sample.shape[1:], dtype=sample.dtype)
    indices = np.flatnonzero(trig == 1)
    for start, stop in zip(indices, np.r_[indices[1:], len(trig)]):
        length = min(len(sample), stop - start)
        output[start:start + length] = sample[:length]
    return output
