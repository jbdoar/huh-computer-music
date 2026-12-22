"""Composable instruments built from the signal processing primitives."""

import numpy as np

from hcm.signal.envelope import ADSR, adsr
from hcm.signal.filter import Filter, LadderFilter, StateVariableFilter, VCF
from hcm.signal.noise.noise import brownian_noise, white_noise
from hcm.signal.osc.oscillator import (sawtooth, sine_wave, square_wave,
                                       sawtooth_wave, sine, square, triangle)
from hcm.signal.signal import _sample_count, time as _time
from hcm.signal.vco import Oscillator, VCO
from hcm.ts import normalize, sample_and_hold as _sample_and_hold
from hcm.music.music import frequency_map


def time(T, t0=0, sample_rate=44100):
    """Return sample times using the original duration-first signature."""
    return _time(t0, T, sample_rate)


def sample_and_hold(t, x, hold):
    """Hold a signal on a time grid, or accept (signal, sample_rate, hold)."""
    if np.ndim(x) == 0:
        return _sample_and_hold(t, x, hold)
    t, x = np.asarray(t, dtype=float), np.asarray(x)
    if t.ndim != 1 or len(t) != len(x) or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("time must contain strictly increasing finite sample times matching the signal")
    if not np.isfinite(hold) or hold <= 0:
        raise ValueError("hold rate must be positive and finite")
    if len(t) < 2:
        return x.copy()
    ticks = np.floor((t - t[0]) * hold + 1e-12)
    starts = np.flatnonzero(np.diff(ticks, prepend=-1))
    return x[np.repeat(starts, np.diff(np.append(starts, len(t))))]


def amplifier(x1, x2, gain=1, bias=0):
    """Apply gain, amplitude modulation and bias to a signal."""
    return np.multiply(gain, np.multiply(x1, x2)) + bias


VCA = amplifier


def gate(x, threshold=0.5):
    """Return a gate that is high at or above the threshold."""
    return (np.asarray(x) >= threshold).astype(float)


def envelope(gate, A, D, S, R, sample_rate=44100):
    """Render an ADSR envelope with the original positional parameters."""
    return adsr(gate, sample_rate, attack=A, decay=D, sustain=S, release=R)


def lowpass(x, fc, k, sample_rate=44100):
    """Four-pole lowpass with cutoff fc and ladder feedback gain k."""
    return LadderFilter(sample_rate, fc, resonance=k).process(x)


def highpass(x, fc, k, sample_rate=44100):
    """Four-pole highpass with cutoff fc and ladder feedback gain k."""
    x = np.asarray(x, dtype=float)
    # Frequency mirroring converts the lowpass ladder into a highpass ladder.
    sign = 1 - 2 * (np.arange(len(x)) % 2)
    return sign * lowpass(sign * x, sample_rate / 2 - np.asarray(fc), k, sample_rate)


class SubtractiveVoice:
    """A stateful monophonic oscillator, resonant filter and ADSR amplifier.

    Render a whole array or consecutive blocks, with scalar or sample-by-sample
    frequency, gate and filter controls. The oscillator, envelope and filter
    are separately accessible for patch edits. Use an independent voice for
    each independently articulated note.
    """

    def __init__(self, sample_rate, frequency=440.0, *, waveform=sawtooth,
                 amplitude=1.0, cutoff=None, resonance=None, attack=0.01,
                 decay=0.1, sustain=0.7, release=0.2, oversample=4,
                 filter_model=None, filter_controls=None):
        self.oscillator = Oscillator(sample_rate, frequency, waveform=waveform,
                                     amplitude=amplitude, oversample=oversample)
        self.envelope = ADSR(sample_rate, attack=attack, decay=decay,
                             sustain=sustain, release=release)
        self.filter_controls = dict(filter_controls or {})
        if filter_model is None:
            self.filter = StateVariableFilter(sample_rate)
            if cutoff is not None:
                self.filter.cutoff = cutoff
                self.filter_controls.pop('cutoff', None)
            if resonance is not None:
                self.filter.resonance = resonance
                self.filter_controls.pop('resonance', None)
        else:
            self.filter = filter_model
            if cutoff is not None:
                self.filter_controls['cutoff'] = cutoff
            if resonance is not None:
                self.filter_controls['resonance'] = resonance

    @property
    def is_active(self):
        """Whether the amplifier has a held note or an audible release tail."""
        return self.envelope.is_active

    def note_on(self, frequency=None):
        """Latch a note-on event, optionally changing the default pitch."""
        if frequency is not None:
            if np.ndim(frequency) != 0 or not np.isfinite(frequency):
                raise ValueError("note frequency must be a finite scalar")
            self.oscillator.frequency = float(frequency)
        self.envelope.note_on()

    def note_off(self):
        """Latch note-off so the amplifier begins its release."""
        self.envelope.note_off()

    def reset(self):
        """Restore oscillator, filter and envelope to their initial states."""
        self.oscillator.reset()
        self.envelope.reset()
        self.filter.reset()

    def _snapshot(self):
        filter_state = self.filter._snapshot() if isinstance(self.filter, Filter) else None
        return self.oscillator._snapshot(), self.envelope._snapshot(), filter_state

    def _restore(self, state):
        oscillator_state, envelope_state, filter_state = state
        self.oscillator._restore(oscillator_state)
        self.envelope._restore(envelope_state)
        if filter_state is not None:
            self.filter._restore(filter_state)

    def process(self, num_samples, *, frequency=None, gate=None, amplitude=None,
                cutoff=None, resonance=None, filter_controls=None):
        """Render consecutive samples while preserving all three component states."""
        num_samples = _sample_count(num_samples)
        controls = dict(self.filter_controls)
        controls.update(filter_controls or {})
        if cutoff is not None:
            controls['cutoff'] = cutoff
        if resonance is not None:
            controls['resonance'] = resonance
        state = self._snapshot()
        try:
            envelope = self.envelope.process(gate, num_samples=num_samples)
            source = self.oscillator.process(num_samples, frequency=frequency, amplitude=amplitude)
            filtered = self.filter.process(source, **controls)
            output = np.asarray(filtered, dtype=float) * envelope
            if output.shape != (num_samples,) or not np.all(np.isfinite(output)):
                raise FloatingPointError("voice must produce one finite sample per requested sample")
        except Exception:
            self._restore(state)
            raise
        return output


def subtractive(frequency, gate, sample_rate, *, waveform=sawtooth,
                cutoff=None, resonance=None,
                attack=0.01, decay=0.1, sustain=0.7, release=0.2,
                oversample=4, filter_model=None, filter_controls=None):
    """Render a monophonic subtractive voice to a NumPy array.

    Frequency, cutoff and resonance may be independent control arrays. Include
    enough gate-off samples for the release tail. Oversampling uses a causal
    antialiasing filter, whose delay is ten output samples when enabled.
    Resonance can raise the signal's peak above one. Supply a Filter instance
    to select a different topology, with optional filter_controls.
    """
    gate = np.asarray(gate, dtype=float)
    if gate.ndim != 1:
        raise ValueError("gate must be a one-dimensional array")
    voice = SubtractiveVoice(sample_rate, frequency, waveform=waveform,
                              cutoff=cutoff, resonance=resonance,
                              attack=attack, decay=decay, sustain=sustain, release=release,
                              oversample=oversample, filter_model=filter_model,
                              filter_controls=filter_controls)
    return voice.process(len(gate), gate=gate)
