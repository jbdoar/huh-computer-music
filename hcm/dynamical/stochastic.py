"""Stochastic models with time-varying parameters."""

import math

import numpy as np

from hcm.signal.control import _RandomSource, _finite_scalar, parameter_ticks, validate_controls


class RandomWalk(_RandomSource):
    """Brownian walk with diffusion per square root second and optional reflection."""

    _parameters = ('diffusion', 'drift')

    def __init__(self, rate=100, *, diffusion=0.5, drift=0.0, initial=0.0,
                 bounds=(-1.0, 1.0), seed=None):
        self.diffusion, self.drift, self.initial = diffusion, drift, initial
        self.bounds = bounds
        _finite_scalar(initial, 'initial')
        if bounds is not None:
            low, high = bounds
            if not np.all(np.isfinite(bounds)) or not low < high or not low <= initial <= high:
                raise ValueError("bounds must be increasing and contain the initial value")
        self._validate()
        super().__init__(rate, seed)

    def _validate(self):
        validate_controls(self)

    def _inputs(self):
        return self.diffusion, self.drift

    def _check_parameter(self, name, value):
        if name == 'diffusion' and np.any(value < 0):
            raise ValueError("diffusion must be nonnegative")

    def _reset_source(self):
        super()._reset_source()
        self._value = float(self.initial)

    def _source_snapshot(self):
        return super()._source_snapshot(), self._value

    def _restore_source(self, state):
        rng_state, self._value = state
        super()._restore_source(rng_state)

    def _generate_ticks(self, block, offsets, dt):
        count = len(offsets)
        initial_tick = self._tick == -1
        controls = parameter_ticks(self, block, offsets)
        first = int(initial_tick)
        increments = self._rng.normal(controls['drift'][first:] * dt,
                                      controls['diffusion'][first:] * math.sqrt(dt), count-first)
        path = np.cumsum(np.r_[self._value, increments])
        self._value = path[-1]
        values = path if initial_tick else path[1:]
        if self.bounds is not None:
            low, high = self.bounds
            width = high - low
            values = high - np.abs((values - low) % (2 * width) - width)
        return values


class OrnsteinUhlenbeck(_RandomSource):
    """Mean-reverting Gaussian process, with exact transitions for each held parameter set.

    `theta` is the mean reversion rate per second and diffusion is the
    standard deviation per square root second. Mean, theta and diffusion
    can each be a scalar or Signal. Output is the raw state.
    """

    _parameters = ('mean', 'theta', 'diffusion')

    def __init__(self, rate=100, *, mean=0.0, theta=1.0, diffusion=0.5, initial=0.0, seed=None):
        self.mean, self.theta, self.diffusion, self.initial = mean, theta, diffusion, initial
        _finite_scalar(initial, 'initial')
        self._validate()
        super().__init__(rate, seed)

    def _inputs(self):
        return tuple(getattr(self, name) for name in self._parameters)

    def _validate(self):
        validate_controls(self)

    def _check_parameter(self, name, value):
        if name in ('theta', 'diffusion') and np.any(value < 0):
            raise ValueError(f"{name} must be nonnegative")

    def _reset_source(self):
        super()._reset_source()
        self._value = float(self.initial)

    def _source_snapshot(self):
        return super()._source_snapshot(), self._value

    def _restore_source(self, state):
        rng_state, self._value = state
        super()._restore_source(rng_state)

    def _generate_ticks(self, block, offsets, dt):
        controls = parameter_ticks(self, block, offsets)
        values = np.empty(len(offsets))
        for index in range(len(offsets)):
            if self._tick != -1 or index:
                mean, theta, diffusion = (controls[name][index] for name in self._parameters)
                decay = math.exp(-theta*dt)
                variance = -math.expm1(-2*theta*dt)/(2*theta) if theta else dt
                self._value = mean + decay*(self._value-mean) + diffusion*math.sqrt(variance)*self._rng.standard_normal()
            values[index] = self._value
        return values
