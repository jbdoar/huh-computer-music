"""Canonical discrete-time maps."""

import numpy as np

from hcm.dynamical.system import DiscreteMap


def _logistic_step(state, r):
    x = state[0]
    return (r*x*(1-x),)


def _tent_step(state, r):
    x = state[0]
    return (r*min(x, 1-x),)


class _BipolarMap(DiscreteMap):
    """One-dimensional maps whose direct output is scaled from [0, 1] to [-1, 1]."""

    def __init__(self, step, initial, rate, r):
        if np.ndim(initial) != 0 or not np.isfinite(initial) or not 0 <= initial <= 1:
            raise ValueError("initial must be in [0, 1]")
        super().__init__(step, (initial,), rate=rate, parameters={'r': r}, names=())
        self._shape = ()

    @property
    def initial(self):
        return self._initial[0]

    def _format(self, trajectory):
        return 2*trajectory[:, 0]-1


class LogisticMap(_BipolarMap):
    """The logistic map x[n+1] = r*x[n]*(1-x[n]), emitted as a bipolar signal."""

    def __init__(self, rate=8, *, r=3.9, initial=0.2):
        super().__init__(_logistic_step, initial, rate, r)

    def _check_parameter(self, name, value):
        if np.any((value < 0) | (value > 4)):
            raise ValueError("r must be in [0, 4]")


class TentMap(_BipolarMap):
    """The tent map x[n+1] = r*min(x[n], 1-x[n]), emitted as a bipolar signal."""

    def __init__(self, rate=8, *, r=1.95, initial=0.2):
        super().__init__(_tent_step, initial, rate, r)

    def _check_parameter(self, name, value):
        if np.any((value < 0) | (value > 2)):
            raise ValueError("r must be in [0, 2]")


def _henon_step(state, a, b):
    x, y = state
    return 1-a*x*x+y, b*x


class HenonMap(DiscreteMap):
    """Hénon map with raw and bipolar x and y channels."""

    def __init__(self, rate=8, *, a=1.4, b=0.3, initial_state=(0., 0.)):
        super().__init__(_henon_step, initial_state, rate=rate, parameters={'a': a, 'b': b},
                         names=('x', 'y'), ranges={'x': (-1.5, 1.5), 'y': (-0.5, 0.5)})
