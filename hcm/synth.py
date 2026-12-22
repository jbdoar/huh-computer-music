"""Composable instruments built from the signal processing primitives."""

import numpy as np

from hcm.signal.envelope import ADSR
from hcm.signal.filter import Filter, StateVariableFilter
from hcm.signal.osc.oscillator import sawtooth
from hcm.signal.signal import _sample_count
from hcm.signal.vco import Oscillator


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
