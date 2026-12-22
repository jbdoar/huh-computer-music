import numpy as np


def time(t0, T, sample_rate):
    """Return audio sample times for a duration in seconds, excluding the endpoint."""
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive and finite")
    if not np.isfinite(T) or T < 0 or not np.isfinite(t0):
        raise ValueError("start time and nonnegative duration must be finite")
    return t0 + np.arange(round(T * sample_rate)) / sample_rate


def _sample_count(num_samples):
    if not isinstance(num_samples, (int, np.integer)) or num_samples < 0:
        raise ValueError("num_samples must be a nonnegative integer")
    return int(num_samples)
