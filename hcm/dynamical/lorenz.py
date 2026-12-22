import numpy as np
from scipy.integrate import solve_ivp

from hcm.ts import normalize


def _derivative(state, sigma, rho, beta):
    x, y, z = state
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])


def lorenz(t, time_scale=1.0, *, sigma=10.0, rho=28.0, beta=8.0 / 3.0,
           initial_state=(2.0, 3.0, 4.0), normalize_output=True):
    """Sample the Lorenz system on a time grid in seconds.

    `time_scale` is the number of simulation time units per output second.
    Return x, y and z as separate arrays. By default each coordinate is peak
    normalized for use as a control signal. Set normalize_output=False to
    obtain the physical trajectory instead.
    """
    t = np.asarray(t, dtype=float)
    initial_state = np.asarray(initial_state, dtype=float)
    if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("t must contain finite, strictly increasing sample times")
    if not np.isfinite(time_scale) or time_scale < 0:
        raise ValueError("time_scale must be nonnegative and finite")
    if initial_state.shape != (3,) or not np.all(np.isfinite(initial_state)):
        raise ValueError("initial_state must contain three finite coordinates")
    if not np.all(np.isfinite([sigma, rho, beta])):
        raise ValueError("Lorenz parameters must be finite")

    def derivative(_, state):
        return _derivative(state, sigma, rho, beta)

    if len(t) < 2 or time_scale == 0:
        trajectory = np.repeat(initial_state[:, None], len(t), axis=1)
    else:
        simulation_time = (t - t[0]) * time_scale
        solution = solve_ivp(
            derivative, (0.0, simulation_time[-1]), initial_state,
            t_eval=simulation_time, method="DOP853", rtol=1e-8, atol=1e-10,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        trajectory = solution.y

    if normalize_output:
        return tuple(normalize(coordinate) for coordinate in trajectory)
    return tuple(trajectory)
