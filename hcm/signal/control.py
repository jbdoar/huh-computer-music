"""Composable, stateful modulation signals on an audio sample timeline."""

from abc import ABC, abstractmethod
from copy import deepcopy
from fractions import Fraction
import operator

import numpy as np

from hcm.music.keys import keys
from hcm.music.music import frequency_map, scale_constructor
from hcm.music.notes import note_frequency
from hcm.signal.osc.oscillator import sine
from hcm.signal.signal import _sample_count
from hcm.signal.vco import Oscillator


class Signal(ABC):
    """A control source or transform evaluated once per shared render block."""

    _parameters = ()

    @abstractmethod
    def _render(self, block):
        pass

    def _inputs(self):
        return ()

    def _snapshot(self):
        return None

    def _restore(self, state):
        pass

    def _reset(self):
        pass

    def _validate(self):
        pass

    def set_params(self, **parameters):
        """Change supported controls without restarting signal state."""
        unknown = parameters.keys() - set(self._parameters)
        if unknown:
            raise ValueError(f"unknown signal parameters: {', '.join(sorted(unknown))}")
        previous = {key: getattr(self, key) for key in parameters}
        try:
            for key, value in parameters.items():
                setattr(self, key, value)
            self._validate()
        except Exception:
            for key, value in previous.items():
                setattr(self, key, value)
            raise

    def reset(self):
        reset_signals([self])

    def process(self, num_samples, sample_rate=44100):
        """Render a block directly, retaining the states of all inputs."""
        block = SignalBlock(num_samples, sample_rate)
        try:
            return block.evaluate(self).copy()
        except Exception:
            block.rollback()
            raise

    def __add__(self, other):
        return _Binary(self, other, operator.add)

    def __radd__(self, other):
        return _Binary(other, self, operator.add)

    def __sub__(self, other):
        return _Binary(self, other, operator.sub)

    def __rsub__(self, other):
        return _Binary(other, self, operator.sub)

    def __mul__(self, other):
        return _Binary(self, other, operator.mul)

    def __rmul__(self, other):
        return _Binary(other, self, operator.mul)

    def __truediv__(self, other):
        return _Binary(self, other, operator.truediv)

    def __rtruediv__(self, other):
        return _Binary(other, self, operator.truediv)

    def __neg__(self):
        return _Binary(0, self, operator.sub)


class _Binary(Signal):
    def __init__(self, left, right, operation):
        self.left, self.right, self.operation = left, right, operation

    def _inputs(self):
        return self.left, self.right

    def _render(self, block):
        return self.operation(block.mono(self.left), block.mono(self.right))


def _signal_nodes(roots):
    visited = set()
    pending = list(roots)
    while pending:
        signal = pending.pop()
        if isinstance(signal, Signal) and signal not in visited:
            visited.add(signal)
            yield signal
            pending.extend(signal._inputs())


def reset_signals(roots):
    """Reset a graph, including each shared source exactly once."""
    for signal in _signal_nodes(roots):
        signal._reset()


class SignalBlock:
    """Evaluate multiple modulation destinations on the same sample grid."""

    def __init__(self, num_samples, sample_rate):
        self.num_samples = _sample_count(num_samples)
        if not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("sample_rate must be positive and finite")
        self.sample_rate = sample_rate
        self._cache = {}
        self._states = {}
        self._visiting = set()

    def evaluate(self, source):
        if not isinstance(source, Signal):
            result = np.broadcast_to(np.asarray(source, dtype=float), (self.num_samples,))
            if not np.all(np.isfinite(result)):
                raise ValueError("control values must be finite")
            return result
        if source in self._cache:
            return self._cache[source]
        if source in self._visiting:
            raise ValueError("modulation graph contains a cycle")
        self._visiting.add(source)
        self._states[source] = source._snapshot()
        try:
            result = np.asarray(source._render(self), dtype=float)
            if result.ndim == 0 or result.shape[0] != self.num_samples or not np.all(np.isfinite(result)):
                raise ValueError("a signal must return one finite value per sample and channel")
            self._cache[source] = result
            return result
        finally:
            self._visiting.remove(source)

    def mono(self, source):
        result = self.evaluate(source)
        if result.shape != (self.num_samples,):
            raise ValueError("use a mono control signal or select a source channel")
        return result

    def rollback(self):
        for signal, state in reversed(tuple(self._states.items())):
            signal._restore(state)
        self._cache.clear()
        self._states.clear()


def _finite_scalar(value, name):
    if np.ndim(value) != 0 or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite scalar")


def validate_controls(source):
    """Validate scalar defaults; signal-valued parameters are sampled later."""
    for name in source._parameters:
        value = getattr(source, name)
        if not isinstance(value, Signal):
            _finite_scalar(value, name)
            source._check_parameter(name, np.asarray(value, dtype=float))


def parameter_ticks(source, block, offsets):
    """Evaluate shared controls once and sample them on a source's control clock."""
    parameters = {}
    for name in source._parameters:
        value = getattr(source, name)
        if isinstance(value, Signal):
            sampled = block.mono(value)[offsets]
        else:
            sampled = np.full(len(offsets), value, dtype=float)
        source._check_parameter(name, sampled)
        parameters[name] = sampled
    return parameters


def _tick_indices(position, count, rate, sample_rate):
    """Index a fixed-rate control clock without rounding interval lengths."""
    ratio = Fraction(str(rate)) / Fraction(str(sample_rate))
    numerator, denominator = ratio.numerator, ratio.denominator
    last = position + max(count - 1, 0)
    if last * numerator <= np.iinfo(np.int64).max and denominator <= np.iinfo(np.int64).max:
        return np.arange(position, position + count, dtype=np.int64) * numerator // denominator
    return np.fromiter((i * numerator // denominator for i in range(position, position + count)),
                       dtype=np.int64, count=count)


class LFO(Signal):
    """An audio-rate, phase-continuous low-frequency oscillator."""

    _parameters = ('rate', 'amplitude', 'waveform')

    def __init__(self, rate=1.0, *, waveform=sine, phase=0.0, amplitude=1.0):
        self.rate, self.waveform, self.phase, self.amplitude = rate, waveform, phase, amplitude
        self._osc = None
        self._validate()

    def _validate(self):
        for name in ('rate', 'amplitude'):
            value = getattr(self, name)
            if not isinstance(value, Signal):
                _finite_scalar(value, name)
        _finite_scalar(self.phase, 'phase')
        if not callable(self.waveform):
            raise ValueError("waveform must be callable")

    def _inputs(self):
        return self.rate, self.amplitude

    def _render(self, block):
        self._validate()
        if not block.num_samples:
            return np.empty(0)
        if self._osc is None:
            self._osc = Oscillator(block.sample_rate, phase=self.phase)
        if self._osc.sample_rate != block.sample_rate:
            raise ValueError("reset the LFO before changing sample rate")
        self._osc.waveform = self.waveform
        rate = block.mono(self.rate) if isinstance(self.rate, Signal) else self.rate
        amplitude = block.mono(self.amplitude) if isinstance(self.amplitude, Signal) else self.amplitude
        return self._osc.process(block.num_samples, frequency=rate, amplitude=amplitude)

    def _snapshot(self):
        return self._osc, self._osc._snapshot() if self._osc is not None else None

    def _restore(self, state):
        self._osc, oscillator_state = state
        if self._osc is not None:
            self._osc._restore(oscillator_state)

    def _reset(self):
        self._osc = None


class ControlSource(Signal):
    """A source stepped on a separate control clock, held between ticks."""

    _shape = ()

    def __init__(self, rate):
        if rate is not None and (not np.isfinite(rate) or rate <= 0):
            raise ValueError("control rate must be positive and finite")
        self._control_rate = rate
        self._reset()

    @property
    def control_rate(self):
        return self._control_rate

    def _reset(self):
        self._position, self._tick, self._current, self._sample_rate = 0, -1, None, None
        self._reset_source()

    def _reset_source(self):
        pass

    def _source_snapshot(self):
        return None

    def _restore_source(self, state):
        pass

    def _snapshot(self):
        return self._position, self._tick, self._current, self._sample_rate, self._source_snapshot()

    def _restore(self, state):
        self._position, self._tick, self._current, self._sample_rate, source_state = state
        self._restore_source(source_state)

    @abstractmethod
    def _generate_ticks(self, block, offsets, dt):
        """Generate the values at new control-tick offsets in this block."""

    def _render(self, block):
        rate = block.sample_rate if self.control_rate is None else self.control_rate
        if rate > block.sample_rate:
            raise ValueError("control rate cannot exceed the sample rate")
        if self._sample_rate is not None and self._sample_rate != block.sample_rate:
            raise ValueError("reset the control source before changing sample rate")
        self._validate()
        if not block.num_samples:
            return np.empty((0, *self._shape))
        ticks = _tick_indices(self._position, block.num_samples, rate, block.sample_rate)
        offsets = np.flatnonzero(np.diff(ticks, prepend=self._tick))
        generated = self._generate_ticks(block, offsets, 1 / rate)
        if self._current is None:
            values = generated
            origin = 0
        else:
            values = np.concatenate((self._current[None], generated), axis=0)
            origin = self._tick
        result = values[ticks - origin]
        self._current = values[-1].copy()
        self._tick = int(ticks[-1])
        self._position += block.num_samples
        self._sample_rate = block.sample_rate
        return result


class _RandomSource(ControlSource):
    def __init__(self, rate, seed):
        self._rng = np.random.default_rng(seed)
        self._initial_rng = deepcopy(self._rng.bit_generator.state)
        super().__init__(rate)

    def _reset_source(self):
        self._rng.bit_generator.state = deepcopy(self._initial_rng)

    def _source_snapshot(self):
        return deepcopy(self._rng.bit_generator.state)

    def _restore_source(self, state):
        self._rng.bit_generator.state = state


class Noise(_RandomSource):
    """Uniform bipolar noise; rate=None generates one value per audio sample."""

    def __init__(self, rate=None, *, seed=None):
        super().__init__(rate, seed)

    def _generate_ticks(self, block, offsets, dt):
        return self._rng.uniform(-1, 1, len(offsets))


class ArraySource(ControlSource):
    """Replay a finite array; hold its last value or loop when exhausted."""

    def __init__(self, values, rate=None, *, loop=False):
        self.values = np.asarray(values, dtype=float).copy()
        if self.values.ndim != 1 or not len(self.values) or not np.all(np.isfinite(self.values)):
            raise ValueError("values must be a nonempty finite mono array")
        self.loop = bool(loop)
        super().__init__(rate)

    def _generate_ticks(self, block, offsets, dt):
        indices = np.arange(self._tick + 1, self._tick + 1 + len(offsets))
        indices = indices % len(self.values) if self.loop else np.minimum(indices, len(self.values) - 1)
        return self.values[indices]


class MapRange(Signal):
    """Map a mono control from an input interval to a linear or exponential range."""

    _parameters = ('low', 'high')

    def __init__(self, source, low, high, *, input_range=(-1.0, 1.0), exponential=False, clip=True):
        self.source, self.low, self.high = source, low, high
        self.input_range, self.exponential, self.clip = input_range, exponential, clip
        self._validate()

    def _inputs(self):
        return (self.source,)

    def _validate(self):
        _finite_scalar(self.low, 'low')
        _finite_scalar(self.high, 'high')
        start, end = self.input_range
        if not np.all(np.isfinite(self.input_range)) or not start < end:
            raise ValueError("input_range must contain two increasing finite values")
        if self.exponential and not (self.low > 0 and self.high > 0):
            raise ValueError("exponential range endpoints must be positive")

    def _render(self, block):
        self._validate()
        start, end = self.input_range
        position = (block.mono(self.source) - start) / (end - start)
        if self.clip:
            position = np.clip(position, 0, 1)
        if self.exponential:
            return self.low * (self.high / self.low) ** position
        return self.low + (self.high - self.low) * position


class Clip(Signal):
    """Constrain a control signal to an inclusive interval."""

    _parameters = ('low', 'high')

    def __init__(self, source, low, high):
        self.source, self.low, self.high = source, low, high
        self._validate()

    def _inputs(self):
        return (self.source,)

    def _validate(self):
        _finite_scalar(self.low, 'low')
        _finite_scalar(self.high, 'high')
        if self.low > self.high:
            raise ValueError("clip endpoints must be increasing")

    def _render(self, block):
        self._validate()
        return np.clip(block.mono(self.source), self.low, self.high)


class Quantize(Signal):
    """Map bipolar values to frequencies in a scale or named mode."""

    def __init__(self, source, scale='C Major', *, octave=3, octaves=2):
        self.source = source
        if isinstance(scale, str):
            root, mode = scale.split(maxsplit=1)
            if not any(character.isdigit() for character in root):
                root += str(octave)
            modes = {name.casefold(): intervals for name, intervals in keys.items()}
            if mode.casefold() not in modes:
                raise ValueError(f"unknown scale mode: {mode}")
            scale = scale_constructor(note_frequency(root), modes[mode.casefold()], octaves)
        self.scale = np.asarray(scale, dtype=float).copy()
        if self.scale.ndim != 1 or not len(self.scale) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("scale must be positive finite frequencies")

    def _inputs(self):
        return (self.source,)

    def _render(self, block):
        return frequency_map(block.mono(self.source), self.scale)


class Hold(Signal):
    """Sample and hold a control at a fixed rate across block boundaries."""

    def __init__(self, source, rate):
        self.source = source
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("hold rate must be positive and finite")
        self._rate = rate
        self._reset()

    @property
    def rate(self):
        return self._rate

    def _inputs(self):
        return (self.source,)

    def _reset(self):
        self._position, self._tick, self._value, self._sample_rate = 0, -1, 0., None

    def _snapshot(self):
        return self._position, self._tick, self._value, self._sample_rate

    def _restore(self, state):
        self._position, self._tick, self._value, self._sample_rate = state

    def _render(self, block):
        if self.rate > block.sample_rate:
            raise ValueError("hold rate cannot exceed the sample rate")
        if self._sample_rate is not None and self._sample_rate != block.sample_rate:
            raise ValueError("reset the hold before changing sample rate")
        values = block.mono(self.source)
        if not block.num_samples:
            return values
        ticks = _tick_indices(self._position, block.num_samples, self.rate, block.sample_rate)
        starts = np.diff(ticks, prepend=self._tick) != 0
        indices = np.maximum.accumulate(np.where(starts, np.arange(len(values)), -1))
        held = np.where(indices < 0, self._value, values[np.maximum(indices, 0)])
        self._position += len(values)
        self._tick, self._value, self._sample_rate = int(ticks[-1]), held[-1], block.sample_rate
        return held
