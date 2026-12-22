"""Voice allocation and stereo mixing for independent subtractive voices."""

from dataclasses import dataclass

import numpy as np

from hcm.music.notes import note_frequency
from hcm.signal.filter import Filter, FilterCascade
from hcm.signal.signal import _sample_count
from hcm.synth import SubtractiveVoice


_PATCH_GROUPS = {
    'waveform': 'oscillator', 'amplitude': 'oscillator',
    'attack': 'envelope', 'decay': 'envelope', 'sustain': 'envelope', 'release': 'envelope',
    'cutoff': 'filter', 'resonance': 'filter', 'drive': 'filter',
    'mode': 'filter', 'mix': 'filter',
}


def _filter_ids(model):
    if isinstance(model, FilterCascade):
        return [id(model)] + [identity for child in model.filters for identity in _filter_ids(child)]
    return [id(model)]


@dataclass
class _VoiceSlot:
    voice: SubtractiveVoice
    note: object = None
    held: bool = False
    order: int = 0
    gains: np.ndarray | None = None


class PolyphonicSynth:
    """An independently stateful voice pool with stereo equal-power mixing.

    `voice_factory` is called once per voice with the sample rate. If omitted,
    voice options configure independent SubtractiveVoice instances. Note IDs
    are MIDI note numbers, pitch names, or any hashable ID with explicit Hz.
    Repeated held IDs retrigger their voice; a new note allocates an idle
    voice, the quietest released voice, or the oldest held voice, in that
    order. Release tails continue after note-off.
    """

    def __init__(self, sample_rate=44100, max_voices=8, *, voice_factory=None,
                 gain=None, **voice_options):
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("sample_rate must be positive and finite")
        if not isinstance(max_voices, (int, np.integer)) or max_voices < 1:
            raise ValueError("max_voices must be a positive integer")
        if voice_factory is not None and voice_options:
            raise ValueError("configure the voices in voice_factory or pass voice options")
        if 'filter_model' in voice_options:
            raise ValueError("use voice_factory to create an independent filter for each voice")
        self.sample_rate = sample_rate
        self.gain = 0.8 / np.sqrt(max_voices) if gain is None else gain
        self._check_gain(self.gain)
        if voice_factory is None:
            voices = [SubtractiveVoice(sample_rate, **voice_options) for _ in range(max_voices)]
        else:
            voices = [voice_factory(sample_rate) for _ in range(max_voices)]
        if not all(isinstance(voice, SubtractiveVoice) and isinstance(voice.filter, Filter)
                   for voice in voices):
            raise TypeError("voice_factory must create SubtractiveVoice instances with a Filter")
        if not all(voice.oscillator.sample_rate == sample_rate and voice.envelope.sample_rate == sample_rate
                   for voice in voices):
            raise ValueError("every voice must use the instrument sample rate")
        identities = []
        for voice in voices:
            identities.extend([id(voice), id(voice.oscillator), id(voice.envelope)])
            identities.extend(_filter_ids(voice.filter))
        if len(set(identities)) != len(identities):
            raise ValueError("all voices must own independent oscillator, envelope and filter state")
        self._slots = [_VoiceSlot(voice) for voice in voices]
        self._held = {}
        self._order = 0

    @staticmethod
    def _check_gain(gain):
        if np.ndim(gain) != 0 or not np.isfinite(gain) or gain < 0:
            raise ValueError("gain must be a nonnegative finite scalar")

    @property
    def voices(self):
        """The independent voices, including idle and releasing voices."""
        return tuple(slot.voice for slot in self._slots)

    @property
    def active_notes(self):
        """Currently held note IDs, in note-on order."""
        return tuple(self._held)

    @property
    def active_voice_count(self):
        """Number of voices with held notes or audible release tails."""
        return sum(slot.voice.is_active for slot in self._slots)

    @property
    def is_active(self):
        return bool(self.active_voice_count)

    def note_on(self, note, frequency=None, *, velocity=1.0, pan=0.0):
        """Start or retrigger a note; return the allocated voice index.

        Frequency overrides the pitch name or MIDI number. Velocity is in
        [0, 1] and pan in [-1, 1], with zero centered. A repeated held ID
        retriggers that voice. Use distinct IDs for overlapping unisons.
        """
        if note is None:
            raise ValueError("note ID cannot be None")
        hash(note)
        frequency = note_frequency(note) if frequency is None else frequency
        if np.ndim(frequency) != 0 or not np.isfinite(frequency) or frequency <= 0:
            raise ValueError("note frequency must be positive and finite")
        if np.ndim(velocity) != 0 or not np.isfinite(velocity) or not 0 <= velocity <= 1:
            raise ValueError("velocity must be in [0, 1]")
        if np.ndim(pan) != 0 or not np.isfinite(pan) or not -1 <= pan <= 1:
            raise ValueError("pan must be in [-1, 1]")
        if note in self._held:
            index = self._held.pop(note)
        else:
            free = [i for i, slot in enumerate(self._slots) if not slot.held and not slot.voice.is_active]
            releasing = [i for i, slot in enumerate(self._slots) if not slot.held]
            if free:
                index = free[0]
                self._slots[index].voice.reset()
            elif releasing:
                index = min(releasing, key=lambda i: (self._slots[i].voice.envelope.level, self._slots[i].order))
            else:
                index = min(range(len(self._slots)), key=lambda i: self._slots[i].order)
                del self._held[self._slots[index].note]

        slot = self._slots[index]
        self._order += 1
        slot.note, slot.held, slot.order = note, True, self._order
        angle = (pan + 1) * np.pi / 4
        slot.gains = velocity * np.array([np.cos(angle), np.sin(angle)])
        slot.voice.note_on(frequency)
        self._held[note] = index
        return index

    def note_off(self, note):
        """Release a held note; return False if it was absent or stolen."""
        index = self._held.pop(note, None)
        if index is None:
            return False
        slot = self._slots[index]
        slot.held = False
        slot.voice.note_off()
        return True

    def chord(self, *notes, velocity=1.0, pan=0.0):
        """Start several named or MIDI notes at the same sample boundary."""
        pitches = [note_frequency(note) for note in notes]
        return tuple(self.note_on(note, pitch, velocity=velocity, pan=pan)
                     for note, pitch in zip(notes, pitches))

    def all_notes_off(self):
        """Release every held note, letting its envelope tail finish."""
        for note in tuple(self._held):
            self.note_off(note)

    def reset(self):
        """Silence all voices immediately and clear their state."""
        for slot in self._slots:
            slot.voice.reset()
            slot.note, slot.held, slot.order, slot.gains = None, False, 0, None
        self._held.clear()
        self._order = 0

    def _snapshot(self):
        return self._held.copy(), self._order, [
            (slot.note, slot.held, slot.order, slot.gains, slot.voice.oscillator.frequency,
             slot.voice._snapshot()) for slot in self._slots
        ]

    def _restore(self, state):
        self._held, self._order, slots = state
        for slot, previous in zip(self._slots, slots):
            slot.note, slot.held, slot.order, slot.gains, frequency, voice_state = previous
            slot.voice.oscillator.frequency = frequency
            slot.voice._restore(voice_state)

    def set_patch(self, **parameters):
        """Edit the same oscillator, envelope, filter or gain settings on all voices.

        These are patch defaults, so use scalar settings (or a waveform, mode,
        or three scalar mix weights). Per-sample controls belong in process.
        Invalid edits are rolled back before any samples are consumed.
        """
        changes = []
        controls = []
        if 'gain' in parameters:
            self._check_gain(parameters['gain'])
            changes.append((self, 'gain', self.gain, parameters['gain']))
        for name, value in parameters.items():
            if name == 'gain':
                continue
            if name not in _PATCH_GROUPS:
                raise ValueError(f"unknown patch parameter: {name}")
            if name == 'waveform':
                if not callable(value):
                    raise ValueError("waveform must be callable")
            elif name == 'mode':
                if not isinstance(value, str):
                    raise ValueError("mode must be a string")
            elif name == 'mix':
                if value is not None and np.asarray(value).shape != (3,):
                    raise ValueError("mix must contain three scalar weights or None")
            elif np.ndim(value) != 0 or value is None:
                raise ValueError(f"{name} must be a scalar patch setting")
            group = _PATCH_GROUPS[name]
            for voice in self.voices:
                component = getattr(voice, group)
                if not hasattr(component, name):
                    raise ValueError(f"{type(component).__name__} does not have parameter {name}")
                changes.append((component, name, getattr(component, name), value))
                if group == 'filter':
                    controls.append((voice, name))
                    if name == 'mode' and 'mix' not in parameters and hasattr(component, 'mix'):
                        changes.append((component, 'mix', component.mix, None))
                        controls.append((voice, 'mix'))
        saved_controls = [(voice, dict(voice.filter_controls)) for voice in self.voices]
        try:
            for component, name, _, value in changes:
                setattr(component, name, value)
            for voice, name in controls:
                voice.filter_controls.pop(name, None)
            # Use the same validation as rendering a block. No component state
            # advances when a zero-length block is processed.
            for voice in self.voices:
                voice.process(0)
        except Exception:
            for component, name, previous, _ in reversed(changes):
                setattr(component, name, previous)
            for voice, previous in saved_controls:
                voice.filter_controls = previous
            raise

    def process(self, num_samples, *, pitch=None, pitch_ratio=None, cutoff=None,
                resonance=None, amplitude=None, filter_controls=None):
        """Render stereo samples, applying optional common block controls to all voices."""
        num_samples = _sample_count(num_samples)
        self._check_gain(self.gain)
        mixed = np.zeros((num_samples, 2))
        if not num_samples:
            return mixed
        if pitch is not None:
            pitch = np.broadcast_to(np.asarray(pitch, dtype=float), (num_samples,))
            if not np.all(np.isfinite(pitch)) or np.any(pitch <= 0):
                raise ValueError("pitch must be positive and finite")
        if pitch_ratio is not None:
            pitch_ratio = np.broadcast_to(np.asarray(pitch_ratio, dtype=float), (num_samples,))
            if not np.all(np.isfinite(pitch_ratio)) or np.any(pitch_ratio <= 0):
                raise ValueError("pitch_ratio must be positive and finite")
        active = [slot for slot in self._slots if slot.voice.is_active]
        states = [(slot, slot.voice._snapshot()) for slot in active]
        try:
            for slot in active:
                frequency = pitch
                if pitch_ratio is not None:
                    frequency = pitch_ratio * (slot.voice.oscillator.frequency if pitch is None else pitch)
                signal = slot.voice.process(num_samples, frequency=frequency, cutoff=cutoff, resonance=resonance,
                                            amplitude=amplitude, filter_controls=filter_controls)
                mixed += signal[:, None] * slot.gains
            mixed *= self.gain
            if not np.all(np.isfinite(mixed)):
                raise FloatingPointError("polyphonic mix produced a nonfinite result")
        except Exception:
            for slot, state in states:
                slot.voice._restore(state)
            raise
        return mixed
