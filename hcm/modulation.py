"""Public modulation sources, transforms, and model adapters."""

from hcm.signal.control import (
    ArraySource, Clip, ControlSource, Hold, LFO, MapRange, Noise, Quantize,
    Signal, SignalBlock, reset_signals,
)
from hcm.dynamical import (
    Chua, DiscreteMap, HenonMap, Kuramoto, LogisticMap, Lorenz, ODE,
    OrnsteinUhlenbeck, RandomWalk, Rossler, TentMap, VanDerPol,
)
from hcm.io.xarray import XarraySource

__all__ = [
    'ArraySource', 'Clip', 'ControlSource', 'Hold', 'LFO', 'MapRange', 'Noise',
    'Quantize', 'RandomWalk', 'Signal', 'SignalBlock', 'reset_signals',
    'ODE', 'DiscreteMap', 'Lorenz', 'Rossler', 'Chua', 'VanDerPol', 'Kuramoto',
    'LogisticMap', 'HenonMap', 'TentMap', 'OrnsteinUhlenbeck', 'XarraySource',
]
