import numpy as np
from scipy import signal


def sine(t, f):
    """
    Sine wave with frequency f, amplitude 1.
    """
    return np.sin(2*np.pi*f*t)

def square(t, f):
    """
    Square wave with frequency f, amplitude 1.
    """
    return np.sign(np.sin(2*np.pi*f*t))

def triangle(t, f):
    """
    Triangle wave with frequency f, amplitude 1.
    """
    return (2/np.pi)*np.arcsin(np.sin(2*np.pi*f*t))


def sawtooth(t, f):
    """Sawtooth wave with frequency f and amplitude one."""
    return 2 * np.mod(np.asarray(t) * f, 1) - 1


def sine_wave(t, f, phi=0, A=1):
    """Sine wave with phase in radians and adjustable amplitude."""
    return np.asarray(A) * np.sin(2 * np.pi * np.asarray(f) * t + phi)


def square_wave(t, f, d=0.5, phi=0, A=1):
    """Pulse wave with duty cycle d, phase in radians and amplitude A."""
    return np.asarray(A) * signal.square(2 * np.pi * np.asarray(f) * t + phi, duty=d)


def sawtooth_wave(t, f, d=0, phi=0, A=1):
    """Sawtooth wave with adjustable width (0.5 gives a triangle)."""
    return np.asarray(A) * signal.sawtooth(2 * np.pi * np.asarray(f) * t + phi, width=d)
