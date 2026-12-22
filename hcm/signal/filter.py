"""Stateful digital filters for offline synthesis and block processing."""

from abc import ABC, abstractmethod

import numpy as np
from scipy.signal import butter, sosfilt

from hcm.signal import _filter_kernels


def _audio(signal):
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or not np.all(np.isfinite(signal)):
        raise ValueError("signal must be a one-dimensional finite array")
    return np.ascontiguousarray(signal)


def _check_sample_rate(sample_rate):
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive and finite")


def _cutoff(value, sample_rate):
    cutoff = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(cutoff)) or np.any((cutoff <= 0) | (cutoff >= sample_rate / 2)):
        raise ValueError("cutoff must be strictly between zero and Nyquist")
    return cutoff


def _control(value, shape, name):
    value = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be finite")
    return np.ascontiguousarray(np.broadcast_to(value, shape))


class Filter(ABC):
    """A mono streaming filter. Process consecutive blocks or reset to silence."""

    @abstractmethod
    def process(self, signal, **controls):
        """Filter a block, retaining state for the next call."""

    def reset(self):
        """Clear the filter's memory."""
        self._state.fill(0)

    def _snapshot(self):
        return self._state.copy()

    def _restore(self, state):
        self._state = state

    def _finish(self, output, state):
        if not np.all(np.isfinite(output)) or not np.all(np.isfinite(state)):
            raise FloatingPointError("filter produced a nonfinite result")
        self._state = state
        return output


class SOSFilter(Filter):
    """A cascade of fixed-coefficient second-order sections using SciPy.

    Each row of `sos` contains b0, b1, b2, a0, a1, a2. Coefficients are
    normalized by a0. Use `butterworth` for a convenient filter design.
    """

    def __init__(self, sos):
        sos = np.array(sos, dtype=float, order='C', copy=True)
        if sos.ndim != 2 or not len(sos) or sos.shape[1] != 6:
            raise ValueError("sos must have shape (sections, 6)")
        if not np.all(np.isfinite(sos)) or np.any(sos[:, 3] == 0):
            raise ValueError("SOS coefficients must be finite with nonzero a0")
        sos /= sos[:, 3:4].copy()
        if not np.all(np.isfinite(sos)):
            raise ValueError("normalized SOS coefficients must be finite")
        self._sos = sos
        self._state = np.zeros((len(sos), 2))

    @classmethod
    def butterworth(cls, sample_rate, cutoff, *, order=2, mode='lowpass'):
        """Design a Butterworth lowpass, highpass, bandpass or bandstop filter."""
        _check_sample_rate(sample_rate)
        return cls(butter(order, cutoff, btype=mode, fs=sample_rate, output='sos'))

    @property
    def sos(self):
        """Return a copy of the normalized filter coefficients."""
        return self._sos.copy()

    def process(self, signal):
        signal = _audio(signal)
        if not len(signal):
            return signal.copy()
        output, state = sosfilt(self._sos, signal, zi=self._snapshot())
        return self._finish(output, state)


class StateVariableFilter(Filter):
    """A resonant two-pole trapezoidal state-variable filter.

    Cutoff (Hz) and resonance (quality factor Q) can be scalar or per-sample
    controls. Modes are lowpass, bandpass, highpass, notch and allpass. A mix
    of (low, band, high) gains overrides the mode and can vary per sample.
    Set attributes to change defaults for subsequent blocks, or supply
    keyword controls to process for an individual block.
    """

    def __init__(self, sample_rate, cutoff=1000.0, *, resonance=1 / np.sqrt(2),
                 mode='lowpass', mix=None):
        _check_sample_rate(sample_rate)
        self.sample_rate = sample_rate
        self.cutoff = cutoff
        self.resonance = resonance
        self.mode = mode
        self.mix = mix
        self._state = np.zeros(2)

    def process(self, signal, *, cutoff=None, resonance=None, mode=None, mix=None):
        signal = _audio(signal)
        cutoff = _cutoff(self.cutoff if cutoff is None else cutoff, self.sample_rate)
        resonance = np.asarray(self.resonance if resonance is None else resonance, dtype=float)
        if not np.all(np.isfinite(resonance)) or np.any(resonance <= 0):
            raise ValueError("resonance Q must be positive and finite")
        g = np.tan(np.pi * np.broadcast_to(cutoff, signal.shape) / self.sample_rate)
        k = 1 / np.broadcast_to(resonance, signal.shape)
        a1 = 1 / (1 + g * (g + k))
        a2 = g * a1
        a3 = g * a2

        selected_mix = self.mix if mix is None and mode is None else mix
        if selected_mix is None:
            modes = {'lowpass': (1, 0, 0), 'bandpass': (0, 1, 0),
                     'highpass': (0, 0, 1), 'notch': (1, 0, 1),
                     'allpass': (1, -k, 1)}
            selected_mode = self.mode if mode is None else mode
            if selected_mode not in modes:
                raise ValueError(f"unknown filter mode: {selected_mode}")
            selected_mix = modes[selected_mode]
        low, band, high = selected_mix
        low = _control(low, signal.shape, 'low mix')
        band = _control(band, signal.shape, 'band mix')
        high = _control(high, signal.shape, 'high mix')

        # highpass = input - k * bandpass - lowpass. The three weights can
        # be folded into a single output expression without another filter.
        state = self._snapshot()
        output = np.empty_like(signal)
        _filter_kernels.state_variable(signal, a1, a2, a3, low - high,
                                       band - k * high, high, state, output)
        return self._finish(output, state)


class LadderFilter(Filter):
    """A four-pole lowpass ladder with feedback around all four stages.

    Cutoff is in Hz. Resonance is a feedback gain in [0, 4), with values
    approaching four producing strong resonance. Drive is nonnegative;
    zero is linear, while positive values saturate the input summing node
    inside the feedback loop. All three controls can vary sample by sample.
    """

    def __init__(self, sample_rate, cutoff=1000.0, *, resonance=0.0, drive=0.0):
        _check_sample_rate(sample_rate)
        self.sample_rate = sample_rate
        self.cutoff = cutoff
        self.resonance = resonance
        self.drive = drive
        self._state = np.zeros(4)

    def process(self, signal, *, cutoff=None, resonance=None, drive=None):
        signal = _audio(signal)
        cutoff = _cutoff(self.cutoff if cutoff is None else cutoff, self.sample_rate)
        resonance = np.asarray(self.resonance if resonance is None else resonance, dtype=float)
        drive = np.asarray(self.drive if drive is None else drive, dtype=float)
        if not np.all(np.isfinite(resonance)) or np.any((resonance < 0) | (resonance >= 4)):
            raise ValueError("ladder resonance must be in [0, 4)")
        if not np.all(np.isfinite(drive)) or np.any(drive < 0):
            raise ValueError("drive must be nonnegative and finite")

        g = np.tan(np.pi * np.broadcast_to(cutoff, signal.shape) / self.sample_rate)
        coefficient = g / (1 + g)
        feedback = _control(resonance, signal.shape, 'resonance')
        drive = _control(drive, signal.shape, 'drive')
        state = self._snapshot()
        output = np.empty_like(signal)
        _filter_kernels.ladder(signal, coefficient, feedback, drive, state, output)
        return self._finish(output, state)


class FilterCascade(Filter):
    """Process consecutive filter stages, preserving each stage's memory.

    A cascade owns independent filter instances. `controls` is an optional
    sequence of keyword dictionaries, one per stage, for that block.
    """

    def __init__(self, *filters):
        if not filters or not all(isinstance(stage, Filter) for stage in filters):
            raise ValueError("a cascade requires one or more Filter instances")
        if len({id(stage) for stage in filters}) != len(filters):
            raise ValueError("each cascade stage must have independent state")
        self.filters = tuple(filters)

    def reset(self):
        for stage in self.filters:
            stage.reset()

    def _snapshot(self):
        return tuple(stage._snapshot() for stage in self.filters)

    def _restore(self, state):
        for stage, stage_state in zip(self.filters, state):
            stage._restore(stage_state)

    def process(self, signal, *, controls=None):
        output = _audio(signal)
        controls = [{} for stage in self.filters] if controls is None else list(controls)
        if len(controls) != len(self.filters):
            raise ValueError("controls must contain one dictionary per filter stage")
        state = self._snapshot()
        try:
            for stage, parameters in zip(self.filters, controls):
                output = stage.process(output, **parameters)
        except Exception:
            self._restore(state)
            raise
        return output


def VCF(signal, sample_rate, cutoff, *, resonance=1 / np.sqrt(2), mode='lowpass'):
    """Render a resonant filter from initial rest, preserving the original API."""
    return StateVariableFilter(sample_rate, cutoff, resonance=resonance, mode=mode).process(signal)
