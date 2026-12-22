"""Phase-continuous oscillators for offline and block-based synthesis."""

import numpy as np
from scipy.signal import firwin, lfilter

from hcm.signal import _synthesis_kernels
from hcm.signal.osc.oscillator import sine
from hcm.signal.signal import _sample_count


class Oscillator:
    """A mono oscillator with phase in cycles, retained across audio blocks.

    Frequency (Hz) and amplitude can be scalar or per-sample controls. The
    waveform is a callable taking phase in cycles and unit frequency, like
    the waveforms in hcm.signal.osc.oscillator. Optional integer oversampling
    uses a causal antialiasing FIR with a ten-output-sample group delay.
    """

    def __init__(self, sample_rate, frequency=440.0, *, waveform=sine,
                 amplitude=1.0, phase=0.0, oversample=1):
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("sample_rate must be positive and finite")
        if not isinstance(oversample, (int, np.integer)) or oversample < 1:
            raise ValueError("oversample must be a positive integer")
        if not np.isfinite(phase):
            raise ValueError("phase must be finite")
        self.sample_rate = sample_rate
        self.frequency = frequency
        self.waveform = waveform
        self.amplitude = amplitude
        self._oversample = oversample
        self._initial_phase = phase
        self._coefficients = (firwin(20 * oversample + 1, 1 / oversample, window=('kaiser', 5.0))
                              if oversample > 1 else np.array([1.0]))
        self.reset()

    @property
    def phase(self):
        """Phase of the next sample, in cycles in [0, 1)."""
        return self._phase

    @property
    def latency(self):
        """Antialiasing filter group delay in output samples."""
        return (len(self._coefficients) - 1) // (2 * self._oversample)

    def reset(self, phase=None):
        """Reset phase and antialiasing filter memory."""
        phase = self._initial_phase if phase is None else phase
        if not np.isfinite(phase):
            raise ValueError("phase must be finite")
        self._phase = phase % 1.0
        if self._phase >= 1.0:
            self._phase = 0.0
        self._filter_state = np.zeros(len(self._coefficients) - 1)

    def _snapshot(self):
        return self._phase, self._filter_state.copy()

    def _restore(self, state):
        self._phase, self._filter_state = state

    def process(self, num_samples, *, frequency=None, amplitude=None):
        """Generate the next block. Overrides apply only to this block."""
        num_samples = _sample_count(num_samples)
        frequency = np.asarray(self.frequency if frequency is None else frequency, dtype=float)
        amplitude = np.asarray(self.amplitude if amplitude is None else amplitude, dtype=float)
        if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(amplitude)):
            raise ValueError("frequency and amplitude must be finite")
        frequency = np.broadcast_to(frequency, (num_samples,))
        amplitude = np.broadcast_to(amplitude, (num_samples,))
        if not num_samples:
            return np.empty(0)

        increments = np.repeat(frequency, self._oversample) / (self.sample_rate * self._oversample)
        if not np.all(np.isfinite(increments)):
            raise ValueError("frequency increments must be finite")
        phases = np.empty_like(increments)
        phase = _synthesis_kernels.oscillator_phase(increments, self._phase, phases)
        source = np.broadcast_to(np.asarray(self.waveform(phases, 1.0), dtype=float), phases.shape)
        filter_state = self._filter_state.copy()
        if self._oversample > 1:
            source, filter_state = lfilter(self._coefficients, [1.0], source, zi=filter_state)
            source = source[::self._oversample]
        output = source * amplitude
        if not np.all(np.isfinite(output)) or not np.all(np.isfinite(filter_state)):
            raise FloatingPointError("oscillator produced a nonfinite result")
        self._phase = phase
        self._filter_state = filter_state
        return output


def VCO(t, f, osc):
    """Render an oscillator with a scalar or sample-by-sample frequency in Hz.

    Frequency is integrated over time to keep phase continuous as pitch changes.
    The oscillator callable takes time and frequency, like sine, square or
    triangle in hcm.signal.osc.oscillator. Arbitrary increasing time grids
    are supported by this offline function.
    """
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("t must contain finite, strictly increasing sample times")

    f = np.broadcast_to(np.asarray(f, dtype=float), t.shape)
    if not np.all(np.isfinite(f)):
        raise ValueError("frequency must be finite")
    if not len(t):
        return np.empty(0)

    # Express integrated phase in cycles and evaluate at unit frequency.
    cycles = np.empty_like(t)
    cycles[0] = t[0] * f[0]
    cycles[1:] = cycles[0] + np.cumsum(f[:-1] * np.diff(t))
    return osc(cycles, 1.0)
