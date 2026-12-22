# cython: wraparound=False, cdivision=True
"""Sample-by-sample filter recurrences, compiled from this Python source."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cython
    from cython.cimports.libc import math
else:
    import math


def state_variable(source: cython.const[cython.double][::1],
                   a1: cython.const[cython.double][::1],
                   a2: cython.const[cython.double][::1],
                   a3: cython.const[cython.double][::1],
                   low_gain: cython.const[cython.double][::1],
                   band_gain: cython.const[cython.double][::1],
                   input_gain: cython.const[cython.double][::1],
                   state: cython.double[::1], output: cython.double[::1]):
    i: cython.Py_ssize_t
    state1: cython.double = state[0]
    state2: cython.double = state[1]
    value: cython.double
    v3: cython.double
    band: cython.double
    low: cython.double

    for i in range(len(source)):
        value = source[i]
        v3 = value - state2
        band = a1[i] * state1 + a2[i] * v3
        low = state2 + a2[i] * state1 + a3[i] * v3
        state1 = 2 * band - state1
        state2 = 2 * low - state2
        output[i] = low_gain[i] * low + band_gain[i] * band + input_gain[i] * value

    state[0] = state1
    state[1] = state2


def ladder(source: cython.const[cython.double][::1],
           coefficient: cython.const[cython.double][::1],
           feedback: cython.const[cython.double][::1],
           drive: cython.const[cython.double][::1],
           state: cython.double[::1], output: cython.double[::1]):
    i: cython.Py_ssize_t
    iteration: cython.int
    g: cython.double
    remaining: cython.double
    g4: cython.double
    k: cython.double
    d: cython.double
    memory: cython.double
    level: cython.double
    a: cython.double
    b: cython.double
    lower: cython.double
    upper: cython.double
    position: cython.double
    saturated: cython.double
    error: cython.double
    candidate: cython.double
    y1: cython.double
    y2: cython.double
    y3: cython.double
    y4: cython.double
    s1: cython.double = state[0]
    s2: cython.double = state[1]
    s3: cython.double = state[2]
    s4: cython.double = state[3]

    for i in range(len(source)):
        g = coefficient[i]
        remaining = 1 - g
        g4 = g * g * g * g
        k = feedback[i]
        d = drive[i]
        # Given the four stored integrator states, the final stage output is
        # g**4 * level + memory. Solve the feedback equation at this sample.
        memory = remaining * (g * (g * (g * s1 + s2) + s3) + s4)
        level = (source[i] - k * memory) / (1 + k * g4)
        if d > 0:
            # Saturate the summing node inside the feedback loop. For the
            # scaled input p, solve p = tanh(a - b*p) on [-1, 1].
            a = d * (source[i] - k * memory)
            b = k * g4
            lower = -1.0
            upper = 1.0
            position = max(lower, min(upper, d * level))
            for iteration in range(24):
                saturated = math.tanh(a - b * position)
                error = position - saturated
                if math.fabs(error) < 1e-14:
                    break
                if error > 0:
                    upper = position
                else:
                    lower = position
                candidate = position - error / (1 + b * (1 - saturated * saturated))
                if lower < candidate < upper:
                    position = candidate
                else:
                    position = (lower + upper) / 2
            # This form also approaches the linear solution for very small drive.
            level = math.tanh(a - b * position) / d

        y1 = g * level + remaining * s1
        y2 = g * y1 + remaining * s2
        y3 = g * y2 + remaining * s3
        y4 = g * y3 + remaining * s4
        s1 = 2 * y1 - s1
        s2 = 2 * y2 - s2
        s3 = 2 * y3 - s3
        s4 = 2 * y4 - s4
        output[i] = y4

    state[0] = s1
    state[1] = s2
    state[2] = s3
    state[3] = s4
