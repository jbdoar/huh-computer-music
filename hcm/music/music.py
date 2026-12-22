import numpy as np


def scale_constructor(f0, key, num_octaves):
    """Construct equal-tempered frequencies across the given number of octaves."""
    key = np.asarray(key, dtype=float)
    if key.ndim != 1 or not key.size or not np.all(np.isfinite(key)):
        raise ValueError("key must contain a sequence of finite semitone intervals")
    if not np.isfinite(f0) or f0 <= 0:
        raise ValueError("root frequency must be positive and finite")
    if not isinstance(num_octaves, (int, np.integer)) or num_octaves < 1:
        raise ValueError("num_octaves must be a positive integer")

    offsets = (12 * np.arange(num_octaves)[:, None] + key).ravel()
    # The upper tonic of one octave is also the lower tonic of the next.
    offsets = offsets[np.r_[True, np.diff(offsets) != 0]]
    return f0 * 2 ** (offsets / 12.0)


def frequency_map(signal, scale):
    """Map a control signal in [-1, 1] to the nearest position in a scale."""
    signal = np.asarray(signal, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if scale.ndim != 1 or not scale.size or not np.all(np.isfinite(scale)):
        raise ValueError("scale must contain a sequence of finite frequencies")
    if not np.all(np.isfinite(signal)) or np.any(np.abs(signal) > 1):
        raise ValueError("control signal must be finite and in [-1, 1]")
    indices = np.rint((signal + 1) * (len(scale) - 1) / 2).astype(int)
    return scale[indices]


def tempo_to_frequency(tempo, note_duration):
    """Return a note subdivision rate in Hz for the given tempo in BPM."""
    subdivisions = {'whole': 0.25, 'half': 0.5, 'quarter': 1.0,
                    'eighth': 2.0, 'sixteenth': 4.0}
    if not np.isfinite(tempo) or tempo <= 0:
        raise ValueError("tempo must be positive and finite")
    if note_duration not in subdivisions:
        raise ValueError(f"unknown note duration: {note_duration}")
    return (tempo / 60.0) * subdivisions[note_duration]
