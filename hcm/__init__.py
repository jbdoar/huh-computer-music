"""HCM's original notebook API and the stateful synthesis engine."""

from . import dynamical, io, music, synth
from .music import (DURATIONS, KEYS, NOTES, SEVENTHS, TRIADS, comparator,
                    frequency_map, note_frequency, sampler, scale_constructor,
                    tempo_to_frequency, trigger)
from .synth import (ADSR, Oscillator, SubtractiveVoice, VCA, VCF, VCO,
                    adsr, amplifier, brownian_noise, envelope, gate, highpass,
                    lowpass, normalize, sample_and_hold, sawtooth, sawtooth_wave,
                    sine, sine_wave, square, square_wave, subtractive, time,
                    triangle, white_noise)
from .dynamical.lorenz import dlorenz


def lorenz(t, X0=(2, 3, 4), time_scale=1, **parameters):
    """Original notebook argument order for the offline Lorenz solver."""
    parameters.setdefault('initial_state', X0)
    return dynamical.lorenz.lorenz(t, time_scale, **parameters)

__all__ = ['dynamical', 'io', 'music', 'synth', 'DURATIONS', 'KEYS', 'NOTES',
           'SEVENTHS', 'TRIADS', 'comparator', 'frequency_map', 'note_frequency',
           'sampler', 'scale_constructor', 'tempo_to_frequency', 'trigger',
           'ADSR', 'Oscillator', 'SubtractiveVoice', 'VCA', 'VCF', 'VCO', 'adsr',
           'amplifier', 'brownian_noise', 'envelope', 'gate', 'highpass', 'lowpass',
           'normalize', 'sample_and_hold', 'sawtooth', 'sawtooth_wave', 'sine',
           'sine_wave', 'square', 'square_wave', 'subtractive', 'time', 'triangle',
           'white_noise', 'lorenz', 'dlorenz', 'cli']


def __getattr__(name):
    if name == 'cli':
        from .bish import cli
        return cli
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
