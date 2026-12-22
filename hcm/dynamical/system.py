"""Stateful adapters for user-defined differential equations and discrete maps."""

import math

import numpy as np

from hcm.signal.control import ControlSource, Signal, _finite_scalar, parameter_ticks, validate_controls


class _Coordinate(Signal):
    def __init__(self, model, index, bounds=None):
        self.model, self.index, self.bounds = model, index, bounds

    def _inputs(self):
        return (self.model,)

    def _render(self, block):
        values = block.evaluate(self.model)[:, self.index]
        if self.bounds is not None:
            low, high = self.bounds
            return np.clip(2 * (values - low) / (high - low) - 1, -1, 1)
        return values


class _Model(ControlSource):
    _extra_parameters = ()

    def __init__(self, initial_state, *, rate, parameters, names, ranges):
        self._initial = np.atleast_1d(np.asarray(initial_state, dtype=float)).copy()
        if self._initial.ndim != 1 or not self._initial.size or not np.all(np.isfinite(self._initial)):
            raise ValueError("initial_state must be a finite nonempty state vector")
        self._shape = self._initial.shape
        parameters = dict(parameters or {})
        self._model_parameters = tuple(parameters)
        self._parameters = (*self._extra_parameters, *self._model_parameters)
        for name, value in parameters.items():
            if not isinstance(name, str) or not name.isidentifier() or name.startswith('_') or hasattr(self, name):
                raise ValueError(f"invalid model parameter name: {name}")
            setattr(self, name, value)
        super().__init__(rate)
        self._validate()

        names = tuple(f'x{i}' for i in range(len(self._initial))) if names is None else tuple(names)
        if names and len(names) != len(self._initial):
            raise ValueError("coordinate names must match the state vector")
        if len(set(names)) != len(names):
            raise ValueError("coordinate names must be unique")
        ranges = dict(ranges or {})
        if ranges.keys() - set(names):
            raise ValueError("coordinate ranges must refer to named coordinates")
        self.names = names
        for index, name in enumerate(names):
            if not isinstance(name, str) or not name.isidentifier() or name.startswith('_'):
                raise ValueError(f"invalid coordinate name: {name}")
            if hasattr(self, name) or hasattr(self, 'raw_' + name):
                raise ValueError(f"coordinate name conflicts with model attribute: {name}")
            bounds = ranges.get(name)
            if bounds is not None:
                low, high = bounds
                if not np.all(np.isfinite(bounds)) or low >= high:
                    raise ValueError(f"range for {name} must be finite and increasing")
                bounds = (low, high)
            setattr(self, 'raw_' + name, _Coordinate(self, index))
            setattr(self, name, _Coordinate(self, index, bounds))

    @property
    def state(self):
        """A copy of the most recent physical state."""
        return self._state.copy()

    def _inputs(self):
        return tuple(getattr(self, name) for name in self._parameters)

    def _validate(self):
        validate_controls(self)

    def _check_parameter(self, name, value):
        pass

    def _reset_source(self):
        self._state = self._initial.copy()

    def _source_snapshot(self):
        return self._state.copy()

    def _restore_source(self, state):
        self._state = state

    def _format(self, trajectory):
        return trajectory

    def _generate_ticks(self, block, offsets, dt):
        controls = parameter_ticks(self, block, offsets)
        trajectory = np.empty((len(offsets), len(self._initial)))
        for index in range(len(offsets)):
            if self._tick != -1 or index:
                parameters = {name: values[index] for name, values in controls.items()}
                state = np.atleast_1d(np.asarray(self._advance(dt, parameters), dtype=float))
                if state.shape != self._initial.shape or not np.all(np.isfinite(state)):
                    raise ValueError("model must return a finite state vector matching initial_state")
                self._state = state
            trajectory[index] = self._state
        return self._format(trajectory)


class ODE(_Model):
    """Integrate rhs(t, state, **parameters) with fourth-order Runge–Kutta.

    The time argument is simulation time. Speed is simulation units per
    audio second. The initial value is emitted at the first control tick;
    each subsequent tick advances the previous state using the parameters
    sampled at that tick, held constant during that integration interval.
    All model parameters, including speed, accept scalars or mono Signals.
    Named coordinates expose raw values and optionally fixed bipolar ranges.
    """

    _extra_parameters = ('speed',)

    def __init__(self, rhs, initial_state, *, parameters=None, rate=200, speed=1.0,
                 max_step=0.0025, max_substeps=1024, names=None, ranges=None):
        if not callable(rhs):
            raise ValueError("rhs must be callable")
        _finite_scalar(max_step, 'max_step')
        if max_step <= 0 or not isinstance(max_substeps, (int, np.integer)) or max_substeps < 1:
            raise ValueError("max_step and max_substeps must be positive")
        self.rhs, self.speed = rhs, speed
        self.max_step, self.max_substeps = max_step, max_substeps
        super().__init__(initial_state, rate=rate, parameters=parameters, names=names, ranges=ranges)

    @property
    def simulation_time(self):
        return self._time

    def _check_parameter(self, name, value):
        if name == 'speed':
            if np.any(value < 0):
                raise ValueError("speed must be nonnegative")
            rate = getattr(self, '_control_rate', None)
            if rate is not None and np.any(value / rate > self.max_step * self.max_substeps):
                raise ValueError("simulation speed requires too many substeps for the control rate")

    def _reset_source(self):
        super()._reset_source()
        self._time = 0.0

    def _source_snapshot(self):
        return super()._source_snapshot(), self._time

    def _restore_source(self, state):
        model_state, self._time = state
        super()._restore_source(model_state)

    def _derivative(self, t, state, parameters):
        derivative = np.atleast_1d(np.asarray(self.rhs(t, state, **parameters), dtype=float))
        if derivative.shape != self._initial.shape:
            raise ValueError("rhs must return a derivative vector matching initial_state")
        return derivative

    def _advance(self, dt, parameters):
        step = parameters.pop('speed') * dt
        if not np.isfinite(step) or step > self.max_step * self.max_substeps:
            raise ValueError("simulation speed requires too many substeps for the control rate")
        if not step:
            return self._state
        substeps = max(1, math.ceil(step / self.max_step))
        h = step / substeps
        state = self._state
        for index in range(substeps):
            t = self._time + index * h
            k1 = self._derivative(t, state, parameters)
            k2 = self._derivative(t + h/2, state + h*k1/2, parameters)
            k3 = self._derivative(t + h/2, state + h*k2/2, parameters)
            k4 = self._derivative(t + h, state + h*k3, parameters)
            state = state + h*(k1 + 2*k2 + 2*k3 + k4)/6
        self._time += step
        return state


class DiscreteMap(_Model):
    """Iterate step(state, **parameters) once per control tick.

    Emit the initial state on the first tick, then use parameter values
    sampled at each subsequent tick to compute the next state. The step
    function receives a one-dimensional vector, even for a scalar map.
    """

    def __init__(self, step, initial_state, *, parameters=None, rate=8, names=None, ranges=None):
        if not callable(step):
            raise ValueError("step must be callable")
        self.step = step
        super().__init__(initial_state, rate=rate, parameters=parameters, names=names, ranges=ranges)

    def _advance(self, dt, parameters):
        return self.step(self._state, **parameters)
