import numpy as np


def normalize(signal):
    """Scale the absolute peak of a signal to one, preserving its polarity."""
    signal = np.asarray(signal, dtype=float)
    peak = np.max(np.abs(signal), initial=0.0)
    return signal / peak if peak else signal.copy()


def AM(signal, modulation):
    """Amplitude modulation of two signals by pairwise multiplication."""
    return np.multiply(signal, modulation)


def sample_and_hold(signal, sample_rate, hold):
    """Capture the input at `hold` Hz and hold between captures.

    Both rates are in Hz. The output has the same shape as the input, with
    time on the first axis. Noninteger rate ratios retain their average timing.
    """
    signal = np.asarray(signal)
    if signal.ndim == 0:
        raise ValueError("signal must have a sample axis")
    if not np.isfinite(sample_rate) or not np.isfinite(hold) or not 0 < hold <= sample_rate:
        raise ValueError("rates must be finite with 0 < hold <= sample_rate")
    if not len(signal):
        return signal.copy()

    samples = np.arange(len(signal))
    periods = np.floor(samples * (hold / sample_rate))
    starts = np.flatnonzero(np.diff(periods, prepend=-1))
    indices = np.repeat(starts, np.diff(np.append(starts, len(signal))))
    return signal[indices]
