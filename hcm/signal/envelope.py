"""Gate-controlled envelopes for sampled signals."""

from dataclasses import dataclass, replace

import numpy as np

from hcm.signal.signal import _sample_count


@dataclass
class _EnvelopeState:
    gate: bool = False
    active: bool = False
    retrigger: bool = False
    position: int = 0
    level: float = 0.0
    start: float = 0.0
    attack: int = 0
    decay: int = 0
    sustain: float = 0.0
    release: int = 0


class ADSR:
    """A linear envelope with retained gate, level and stage across blocks.

    Attack, decay and release are in seconds and sustain is a level from zero
    to one. Attack, decay and sustain settings are captured on note-on;
    release is captured on note-off. A retrigger starts from the last emitted
    level. Use a sampled gate or note_on/note_off events to control the envelope.
    """

    def __init__(self, sample_rate, *, attack=0.01, decay=0.1, sustain=0.7, release=0.2):
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("sample_rate must be positive and finite")
        self.sample_rate = sample_rate
        self.attack = attack
        self.decay = decay
        self.sustain = sustain
        self.release = release
        self._settings()
        self.reset()

    def _settings(self):
        durations = np.array([self.attack, self.decay, self.release], dtype=float)
        if not np.all(np.isfinite(durations)) or np.any(durations < 0):
            raise ValueError("envelope times must be nonnegative and finite")
        if not np.isfinite(self.sustain) or not 0 <= self.sustain <= 1:
            raise ValueError("sustain must be between zero and one")
        samples = durations * self.sample_rate
        if not np.all(np.isfinite(samples)):
            raise ValueError("envelope durations in samples must be finite")
        return tuple(round(value) for value in samples)

    @property
    def level(self):
        """The last envelope sample, or zero before processing."""
        return self._state.level

    @property
    def gate(self):
        """The latched gate level used when no gate signal is provided."""
        return self._state.gate

    @property
    def stage(self):
        """The stage of the next sample for the most recently rendered gate."""
        state = self._state
        if state.active:
            if state.position < state.attack:
                return 'attack'
            if state.position < state.attack + state.decay:
                return 'decay'
            return 'sustain'
        if state.position < state.release:
            return 'release'
        return 'idle'

    @property
    def is_active(self):
        """Whether a note is held or an audible envelope tail remains."""
        return self.gate or self.level > 0

    def note_on(self):
        """Latch a gate-on event and retrigger at the next rendered sample."""
        self._state.gate = True
        self._state.retrigger = True

    def note_off(self):
        """Latch a gate-off event to begin release on the next sample."""
        self._state.gate = False
        self._state.retrigger = False

    def reset(self):
        """Clear the gate and envelope state."""
        self._state = _EnvelopeState()

    def _snapshot(self):
        return replace(self._state)

    def _restore(self, state):
        self._state = state

    def process(self, gate=None, *, num_samples=None):
        """Render the next block from a gate array or a latched scalar gate.

        For latch-based rendering (including note events), pass num_samples.
        Positive gate samples hold the note, and zero or negative samples
        release it. A supplied gate overrides the latch for that block and
        leaves the gate at its last value. Empty blocks consume no events.
        """
        attack, decay, release = self._settings()
        gate = np.asarray(self.gate if gate is None else gate, dtype=float)
        if gate.ndim > 1 or not np.all(np.isfinite(gate)):
            raise ValueError("gate must be a finite scalar or one-dimensional signal")
        if gate.ndim == 0:
            if num_samples is None:
                raise ValueError("num_samples is required for a scalar gate")
            active = np.full(_sample_count(num_samples), gate > 0, dtype=bool)
        else:
            if num_samples is not None and _sample_count(num_samples) != len(gate):
                raise ValueError("gate length must match num_samples")
            active = gate > 0
        envelope = np.zeros(len(active))
        if not len(active):
            return envelope

        state = self._snapshot()
        boundaries = np.r_[0, np.flatnonzero(active[1:] != active[:-1]) + 1, len(active)]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            held = bool(active[start])
            if held != state.active or (held and state.retrigger):
                state.active = held
                state.position = 0
                state.start = state.level
                if held:
                    state.attack, state.decay, state.sustain = attack, decay, self.sustain
                else:
                    state.release = release
            state.retrigger = False

            length = stop - start
            if held:
                attack_length = min(length, max(state.attack - state.position, 0))
                if attack_length:
                    progress = (state.position + np.arange(attack_length)) / state.attack
                    envelope[start:start + attack_length] = state.start + (1 - state.start) * progress

                decay_start = start + attack_length
                decay_position = max(state.position - state.attack, 0)
                decay_length = min(stop - decay_start, max(state.decay - decay_position, 0))
                if decay_length:
                    progress = (decay_position + np.arange(decay_length)) / state.decay
                    envelope[decay_start:decay_start + decay_length] = 1 + (state.sustain - 1) * progress

                envelope[decay_start + decay_length:stop] = state.sustain
                state.position = min(state.position + length, state.attack + state.decay)
            elif state.release:
                progress = (state.position + np.arange(length)) / state.release
                envelope[start:stop] = state.start * np.maximum(1 - progress, 0)
                state.position = min(state.position + length, state.release)
            state.level = envelope[stop - 1]

        state.gate = bool(active[-1])
        self._state = state
        return envelope


def adsr(gate, sample_rate, *, attack=0.01, decay=0.1, sustain=0.7, release=0.2):
    """Render a gate-controlled ADSR envelope from initial rest."""
    return ADSR(sample_rate, attack=attack, decay=decay,
                sustain=sustain, release=release).process(gate)
