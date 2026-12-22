"""Canonical continuous-time dynamical systems for modulation experiments."""

import numpy as np

from hcm.dynamical.lorenz import _derivative
from hcm.dynamical.system import ODE
from hcm.signal.control import Signal


def _lorenz_rhs(t, state, sigma, rho, beta):
    return _derivative(state, sigma, rho, beta)


class Lorenz(ODE):
    """Lorenz flow with raw coordinates and fixed bipolar control channels."""

    def __init__(self, speed=4.0, *, rate=200, sigma=10.0, rho=28.0, beta=8/3,
                 initial_state=(2.0, 3.0, 4.0)):
        super().__init__(_lorenz_rhs, initial_state, speed=speed, rate=rate,
                         parameters={'sigma': sigma, 'rho': rho, 'beta': beta},
                         names=('x', 'y', 'z'), ranges={'x': (-25, 25), 'y': (-35, 35), 'z': (0, 60)})

    def _check_parameter(self, name, value):
        super()._check_parameter(name, value)
        if name in ('sigma', 'beta') and np.any(value <= 0):
            raise ValueError(f"{name} must be positive")


def _rossler_rhs(t, state, a, b, c):
    x, y, z = state
    return (-y - z, x + a*y, b + z*(x - c))


class Rossler(ODE):
    """Rössler flow, with parameters a and b and bifurcation parameter c."""

    def __init__(self, speed=4, *, rate=200, a=0.2, b=0.2, c=5.7, initial_state=(1., 1., 1.)):
        super().__init__(_rossler_rhs, initial_state, rate=rate, speed=speed,
                         parameters={'a': a, 'b': b, 'c': c}, names=('x', 'y', 'z'),
                         ranges={'x': (-15, 15), 'y': (-15, 15), 'z': (0, 30)})


def _chua_rhs(t, state, alpha, beta, m0, m1):
    x, y, z = state
    diode = m1*x + 0.5*(m0-m1)*(abs(x+1) - abs(x-1))
    return (alpha*(y-x-diode), x-y+z, -beta*y)


class Chua(ODE):
    """Dimensionless Chua circuit with a piecewise-linear characteristic."""

    def __init__(self, speed=1, *, rate=200, alpha=15.6, beta=28, m0=-1.143, m1=-0.714,
                 initial_state=(0.1, 0., 0.)):
        super().__init__(_chua_rhs, initial_state, rate=rate, speed=speed,
                         parameters={'alpha': alpha, 'beta': beta, 'm0': m0, 'm1': m1},
                         names=('x', 'y', 'z'), ranges={'x': (-3, 3), 'y': (-1, 1), 'z': (-5, 5)})


def _vdp_rhs(t, state, mu):
    x, v = state
    return (v, mu*(1-x*x)*v-x)


class VanDerPol(ODE):
    """Van der Pol oscillator; mu controls nonlinear damping."""

    def __init__(self, speed=1, *, rate=200, mu=1, initial_state=(1., 0.)):
        super().__init__(_vdp_rhs, initial_state, rate=rate, speed=speed,
                         parameters={'mu': mu}, names=('x', 'v'),
                         ranges={'x': (-3, 3), 'v': (-5, 5)})


class _PhaseSignal(Signal):
    def __init__(self, model, index):
        self.model, self.index = model, index

    def _inputs(self):
        return (self.model,)

    def _render(self, block):
        return np.sin(block.evaluate(self.model)[:, self.index])


class _OrderSignal(Signal):
    def __init__(self, model):
        self.model = model

    def _inputs(self):
        return (self.model,)

    def _render(self, block):
        return np.abs(np.mean(np.exp(1j * block.evaluate(self.model)), axis=1))


class Kuramoto(ODE):
    """Globally coupled phase oscillators with fixed natural frequencies in Hz.

    Coupling is measured in radians per simulation second and may be modulated.
    Phases are raw radians. `oscillators[i]` emits a bounded sine of each
    phase, and `order` emits the synchronization order parameter in [0, 1].
    """

    def __init__(self, frequencies=(0.8, 0.9, 1.0, 1.1), *, coupling=1.0, speed=1.0,
                 rate=200, initial_state=None):
        frequencies = np.asarray(frequencies, dtype=float)
        if frequencies.ndim != 1 or not len(frequencies) or not np.all(np.isfinite(frequencies)):
            raise ValueError("frequencies must be a finite nonempty array")
        omega = 2*np.pi*frequencies
        if initial_state is None:
            initial_state = np.linspace(0, 2*np.pi, len(omega), endpoint=False)

        def rhs(t, state, coupling):
            unit = np.exp(1j*state)
            return omega + coupling*np.imag(np.mean(unit)*np.conj(unit))

        super().__init__(rhs, initial_state, rate=rate, speed=speed, parameters={'coupling': coupling},
                         names=tuple(f'phase{i}' for i in range(len(omega))))
        self.oscillators = tuple(_PhaseSignal(self, index) for index in range(len(omega)))
        self.order = _OrderSignal(self)
