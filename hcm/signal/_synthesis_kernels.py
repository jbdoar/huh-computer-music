# cython: wraparound=False
"""Recursive synthesis kernels, compiled from this Python source."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cython
    from cython.cimports.libc import math
else:
    import math


def oscillator_phase(increments: cython.const[cython.double][::1],
                     phase: cython.double,
                     output: cython.double[::1]) -> cython.double:
    """Emit the current phase before advancing by each frequency increment."""
    i: cython.Py_ssize_t
    for i in range(len(increments)):
        output[i] = phase
        phase += increments[i]
        phase -= math.floor(phase)
        if phase >= 1.0:
            phase = 0.0
    return phase
