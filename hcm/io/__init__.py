"""Audio file and channel helpers, with optional live audio support."""

import numpy as np

from hcm.ts import normalize
from .channel import add_channels
from .output import AudioOutput, WavFileOutput
from .wav import wav_read, wav_write


def append(*signals):
    """Concatenate audio blocks along their sample axis."""
    return np.concatenate(signals, axis=0)


def sample_reader(filename):
    """Read and peak-normalize a WAV sample for playback."""
    return normalize(wav_read(filename))


__all__ = ['AudioOutput', 'WavFileOutput', 'add_channels', 'append', 'sample_reader', 'wav_read', 'wav_write']
