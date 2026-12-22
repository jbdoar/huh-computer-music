"""Modulation routing and sample-accurate musical events for a polyphonic patch."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from hcm.modulation import Signal, SignalBlock, reset_signals
from hcm.music.clock import Clock, beat_fraction, subdivision_beats
from hcm.music.notes import note_frequency
from hcm.polyphony import PolyphonicSynth
from hcm.signal.filter import LadderFilter, StateVariableFilter
from hcm.signal.signal import _sample_count


_ROUTES = {'pitch', 'pitch_ratio', 'cutoff', 'resonance', 'drive', 'amplitude'}
_FILTER_ROUTES = {'cutoff', 'resonance', 'drive'}


@dataclass(frozen=True)
class _Event:
    beat: Fraction
    on: bool
    note: object
    pitch: object = None
    velocity: float = 1.0
    pan: float = 0.0


@dataclass
class _Pattern:
    pitch: object
    period: Fraction
    gate: Fraction
    velocity: float
    pan: float
    start: Fraction
    next_on: Fraction
    next_off: Fraction | None = None


def _event_key(event):
    return event.beat, event.on


def _note_controls(velocity, pan):
    for value, low, high, name in ((velocity, 0, 1, 'velocity'), (pan, -1, 1, 'pan')):
        if np.ndim(value) != 0 or not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be in [{low}, {high}]")


def _pitch_value(pitch):
    if isinstance(pitch, str):
        pitch = note_frequency(pitch)
    if np.ndim(pitch) != 0 or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("pitch must be positive and finite in Hz")
    return float(pitch)


class Patch:
    """Wrap a polyphonic instrument with a shared modulation graph and clock.

    Routes process continuously even when the instrument is silent. Scheduled
    notes and repeating patterns are evaluated at exact sample boundaries;
    source nodes shared across routes and sequences advance only once per block.
    """

    def __init__(self, instrument, *, tempo=120):
        if not isinstance(instrument, PolyphonicSynth):
            raise TypeError("Patch requires a PolyphonicSynth")
        self.instrument = instrument
        self.sample_rate = instrument.sample_rate
        self.clock = Clock(self.sample_rate, tempo)
        self._routes = {}
        self._patterns = {}
        self._score = []
        self._pending = []

    @property
    def active_notes(self):
        return self.instrument.active_notes

    @property
    def active_voice_count(self):
        return self.instrument.active_voice_count

    @property
    def is_active(self):
        return self.instrument.is_active

    @property
    def routes(self):
        return self._routes.copy()

    @property
    def sequences(self):
        return tuple(self._patterns)

    def route(self, target, source):
        """Connect a Signal or scalar to pitch, pitch_ratio or another control."""
        if target not in _ROUTES:
            raise ValueError(f"unknown modulation target: {target}")
        if target in _FILTER_ROUTES and any(not hasattr(voice.filter, target) for voice in self.instrument.voices):
            raise ValueError(f"all instrument filters must support {target}")
        if not isinstance(source, Signal):
            if np.ndim(source) != 0 or not np.isfinite(source):
                raise ValueError("use a finite scalar or Signal; use ArraySource for data")
            self._validate_control(target, np.array([source], dtype=float))
        else:
            self._probe({target: source}, ())
        self._routes[target] = source

    def unroute(self, target):
        """Disconnect a modulation destination, restoring the patch default."""
        return self._routes.pop(target, None) is not None

    def set_source(self, source, **parameters):
        """Change a running source's parameters without restarting its state."""
        if not isinstance(source, Signal):
            raise TypeError("source must be a Signal")
        previous = {name: getattr(source, name) for name in parameters if name in source._parameters}
        source.set_params(**parameters)
        try:
            self._probe(self._routes, (pattern.pitch for pattern in self._patterns.values()))
        except Exception:
            source.set_params(**previous)
            raise

    def _probe(self, routes, pitches):
        """Validate the next control sample without consuming source state."""
        block = SignalBlock(1, self.sample_rate)
        try:
            for target, source in routes.items():
                self._validate_control(target, block.mono(source))
            for pitch in pitches:
                _pitch_value(block.mono(pitch)[0])
        finally:
            block.rollback()

    def _validate_control(self, target, values):
        if target in ('pitch', 'pitch_ratio') and np.any(values <= 0):
            raise ValueError(f"{target} must be positive")
        if target == 'cutoff' and np.any((values <= 0) | (values >= self.sample_rate / 2)):
            raise ValueError("cutoff must be strictly between zero and Nyquist")
        if target == 'drive' and np.any(values < 0):
            raise ValueError("drive must be nonnegative")
        if target == 'resonance':
            for voice in self.instrument.voices:
                if isinstance(voice.filter, LadderFilter) and np.any((values < 0) | (values >= 4)):
                    raise ValueError("ladder resonance must be in [0, 4)")
                if isinstance(voice.filter, StateVariableFilter) and np.any(values <= 0):
                    raise ValueError("resonance Q must be positive")

    def set_tempo(self, tempo):
        """Change the clock tempo, retaining beat phase and future beat events."""
        tempo = beat_fraction(tempo)
        if tempo <= 0:
            raise ValueError("tempo must be positive")
        if any(pattern.period < tempo / (60 * self.clock.sample_rate)
               for pattern in self._patterns.values()):
            raise ValueError("pattern interval cannot be shorter than one sample")
        self.clock.set_tempo(tempo)

    def position(self):
        """Return the next sample's index and exact beat position."""
        return self.clock.sample, self.clock.beat

    def schedule_note(self, note, beat, duration, *, frequency=None, velocity=1.0, pan=0.0):
        """Schedule a note-on and note-off at absolute quarter-note beats."""
        beat, duration = beat_fraction(beat), beat_fraction(duration)
        if beat < self.clock.beat or duration <= 0:
            raise ValueError("note beat must be in the future or present, with positive duration")
        if note is None:
            raise ValueError("note ID cannot be None")
        hash(note)
        pitch = note_frequency(note) if frequency is None else _pitch_value(frequency)
        _note_controls(velocity, pan)
        events = [_Event(beat, True, note, pitch, velocity, pan),
                  _Event(beat + duration, False, note)]
        self._score.extend(events)
        self._pending.extend(events)
        self._score.sort(key=_event_key)
        self._pending.sort(key=_event_key)

    def sequence(self, name, pitch, *, every='eighth', gate=0.65, velocity=0.8, pan=0.0, start=None):
        """Run a repeating note pattern, sampling a pitch signal at each onset."""
        if not isinstance(name, str) or not name:
            raise ValueError("sequence name must be a nonempty string")
        period, gate = subdivision_beats(every), beat_fraction(gate)
        if period < self.clock.beats_per_sample:
            raise ValueError("pattern interval cannot be shorter than one sample")
        if not 0 < gate <= 1:
            raise ValueError("gate must be in (0, 1]")
        _note_controls(velocity, pan)
        if not isinstance(pitch, Signal):
            pitch = _pitch_value(pitch)
        else:
            self._probe({}, (pitch,))
        start = self.clock.next_grid(every) if start is None else beat_fraction(start)
        if start < self.clock.beat:
            raise ValueError("sequence start must be in the future or present")
        self.stop_sequence(name)
        self._patterns[name] = _Pattern(pitch, period, gate, velocity, pan, start, start)

    def stop_sequence(self, name):
        """Stop a named pattern and release its current voice."""
        if self._patterns.pop(name, None) is None:
            return False
        self.instrument.note_off(('sequence', name))
        return True

    def note_on(self, *args, **kwargs):
        return self.instrument.note_on(*args, **kwargs)

    def note_off(self, note):
        return self.instrument.note_off(note)

    def chord(self, *notes, **kwargs):
        return self.instrument.chord(*notes, **kwargs)

    def all_notes_off(self):
        self.instrument.all_notes_off()

    def set_patch(self, **parameters):
        self.instrument.set_patch(**parameters)

    def panic(self):
        """Silence every voice and cancel scheduled notes and patterns."""
        self._patterns.clear()
        self._score.clear()
        self._pending.clear()
        self.instrument.reset()

    def reset(self):
        """Rewind the configured score, pattern clocks, sources and instrument."""
        reset_signals([*self._routes.values(), *(pattern.pitch for pattern in self._patterns.values())])
        self.clock.reset()
        self.instrument.reset()
        self._pending = self._score.copy()
        for pattern in self._patterns.values():
            pattern.next_on, pattern.next_off = pattern.start, None

    def _events_for_block(self, block):
        events = []
        due = 0
        for event in self._pending:
            offset = self.clock.offset(event.beat)
            if offset >= block.num_samples:
                break
            events.append((offset, event))
            due += 1
        cursors = {}
        for name, pattern in self._patterns.items():
            pitch = block.mono(pattern.pitch)
            next_on, next_off = pattern.next_on, pattern.next_off
            note = ('sequence', name)
            while True:
                off = next_off is not None and next_off <= next_on
                beat = next_off if off else next_on
                offset = self.clock.offset(beat)
                if offset >= block.num_samples:
                    break
                if off:
                    events.append((offset, _Event(beat, False, note)))
                    next_off = None
                else:
                    events.append((offset, _Event(beat, True, note, _pitch_value(pitch[offset]),
                                                  pattern.velocity, pattern.pan)))
                    next_off = next_on + pattern.gate * pattern.period
                    next_on += pattern.period
            cursors[name] = (next_on, next_off)
        events.sort(key=lambda item: (item[0], item[1].beat, item[1].on))
        return events, due, cursors

    def process(self, num_samples):
        """Render stereo, evaluating shared sources once and splitting at note events."""
        count = _sample_count(num_samples)
        if not count:
            return np.zeros((0, 2))
        block = SignalBlock(count, self.sample_rate)
        state = None
        try:
            values = {target: block.mono(source) for target, source in self._routes.items()}
            for target, value in values.items():
                self._validate_control(target, value)
            events, due, cursors = self._events_for_block(block)
            if events:
                state = self.instrument._snapshot()
            result = np.empty((count, 2))

            def render_segment(start, stop):
                if stop <= start:
                    return
                controls = {target: value[start:stop] for target, value in values.items() if target != 'drive'}
                if 'drive' in values:
                    controls['filter_controls'] = {'drive': values['drive'][start:stop]}
                result[start:stop] = self.instrument.process(stop - start, **controls)

            cursor = 0
            for offset, event in events:
                render_segment(cursor, offset)
                if event.on:
                    self.instrument.note_on(event.note, event.pitch, velocity=event.velocity, pan=event.pan)
                else:
                    self.instrument.note_off(event.note)
                cursor = offset
            render_segment(cursor, count)
        except Exception:
            block.rollback()
            if state is not None:
                self.instrument._restore(state)
            raise

        self._pending = self._pending[due:]
        for name, (next_on, next_off) in cursors.items():
            self._patterns[name].next_on, self._patterns[name].next_off = next_on, next_off
        self.clock.advance(count)
        return result
