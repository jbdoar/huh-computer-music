"""Optional adapters from labeled scientific arrays to HCM control signals."""

import numpy as np

from hcm.signal.control import Signal


def _xarray():
    try:
        import xarray as xr
    except ImportError as error:
        raise RuntimeError("install HCM's data extra to use xarray: pip install 'huh-computer-music[data]'") from error
    return xr


def _elapsed(coordinates):
    """Convert coordinates to elapsed seconds (dates) or native numeric units."""
    values = np.asarray(coordinates)
    if values.ndim != 1 or not len(values):
        raise ValueError("the timeline coordinate must be a nonempty one-dimensional array")
    if values.dtype.kind in ('M', 'm'):
        if np.any(np.isnat(values)):
            raise ValueError("timeline coordinates cannot contain missing dates")
        unit, count = np.datetime_data(values.dtype)
        if unit in ('Y', 'M'):
            if values.dtype.kind == 'm':
                raise ValueError("month and year timedelta coordinates need explicit numeric units")
            values = values.astype('datetime64[D]')
            unit, count = np.datetime_data(values.dtype)
        # Subtract integer ticks in a wider type to avoid overflow across
        # long climate records represented as nanosecond timestamps.
        ticks = values.view('int64').astype(np.longdouble)
        elapsed = (ticks - ticks[0]) * (np.timedelta64(count, unit) / np.timedelta64(1, 's'))
        units = 'seconds'
    elif values.dtype.kind in 'iuf':
        precise = values.astype(np.longdouble)
        elapsed = precise - precise[0]
        units = 'coordinate units'
    elif values.dtype.kind == 'O':
        try:
            # Python datetime and CFTimeIndex calendar objects both expose a
            # timedelta difference. Subtract before converting to seconds.
            elapsed = np.array([(value - values[0]).total_seconds() for value in values])
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError("timeline coordinates must be numeric or datetime-like") from error
        units = 'seconds'
    else:
        raise ValueError("timeline coordinates must be numeric or datetime-like")
    elapsed = np.asarray(elapsed, dtype=float)
    if not np.all(np.isfinite(elapsed)) or np.any(np.diff(elapsed) <= 0):
        raise ValueError("timeline coordinate must be finite and strictly increasing; sort and deduplicate first")
    return elapsed, units


class _Timeline(Signal):
    """Shared interpolation indices and weights for all channels of a dataset."""

    def __init__(self, elapsed, scale, method, loop):
        self.elapsed, self.scale, self.method, self.loop = elapsed, scale, method, loop
        self._reset()

    def _reset(self):
        self._position, self._sample_rate = 0, None

    def _snapshot(self):
        return self._position, self._sample_rate

    def _restore(self, state):
        self._position, self._sample_rate = state

    def _render(self, block):
        if self._sample_rate is not None and block.sample_rate != self._sample_rate:
            raise ValueError("reset the xarray timeline before changing sample rate")
        if not block.num_samples:
            return np.empty((0, 3))
        positions = np.arange(self._position, self._position + block.num_samples) * (self.scale / block.sample_rate)
        end = self.elapsed[-1]
        if self.loop and end > 0:
            positions %= end
        else:
            positions = np.minimum(positions, end)
        before = np.searchsorted(self.elapsed, positions, side='right') - 1
        after = np.minimum(before + 1, len(self.elapsed)-1)
        width = self.elapsed[after] - self.elapsed[before]
        weight = np.zeros_like(positions, dtype=float)
        if self.method == 'linear':
            np.divide(positions - self.elapsed[before], width, out=weight, where=width > 0)
        self._position += block.num_samples
        self._sample_rate = block.sample_rate
        return np.column_stack((before, after, weight))


class _LabeledSignal(Signal):
    """An array or selected channel sharing a coordinate playback clock."""

    def _inputs(self):
        return (self._timeline,)

    def _render(self, block):
        indices = block.evaluate(self._timeline)
        before, after = indices[:, 0].astype(np.intp), indices[:, 1].astype(np.intp)
        weight = indices[:, 2].reshape((-1,) + (1,) * (self._values.ndim-1))
        first = self._values[before]
        return first + weight * (self._values[after] - first)


class _SelectedChannel(_LabeledSignal):
    def __init__(self, data, values, timeline):
        self.data, self._values, self._timeline = data, values, timeline


class XarraySource(_LabeledSignal):
    """Play an xarray DataArray or Dataset variable on its labeled timeline.

    `dim` is the coordinate of playback, usually time. `duration` stretches
    the coordinate span to the given number of audio seconds. Alternatively,
    `time_scale` specifies data seconds per audio second for dates, or native
    coordinate units per audio second for numeric coordinates; it defaults to
    one. Irregular coordinates are respected. Input values and labels are
    loaded at construction, outside the real-time callback.

    Additional dimensions are retained. Select a mono channel with `channel`
    to route a labeled location without rendering the entire spatial grid at
    audio rate. Channels selected from the same source share playback state.
    """

    def __init__(self, data, dim='time', *, variable=None, duration=None, time_scale=None,
                 interpolation='linear', missing='raise', loop=False, selection=None, method=None):
        xr = _xarray()
        if isinstance(data, xr.Dataset):
            if variable is None:
                if len(data.data_vars) != 1:
                    raise ValueError("select a Dataset variable explicitly")
                variable = next(iter(data.data_vars))
            data = data[variable]
        elif not isinstance(data, xr.DataArray):
            raise TypeError("XarraySource requires a DataArray or Dataset")
        elif variable is not None:
            raise ValueError("variable is only needed for a Dataset")
        if selection is not None:
            data = data.sel(selection, method=method)
        if dim not in data.dims:
            raise ValueError(f"playback dimension {dim!r} was not found")
        if dim not in data.coords:
            data = data.assign_coords({dim: np.arange(data.sizes[dim])})
        if data[dim].dims != (dim,):
            raise ValueError("playback coordinate must be one-dimensional along the playback dimension")
        if data.dtype.kind not in 'biuf':
            raise ValueError("xarray data values must be real numeric values")
        if interpolation not in ('linear', 'hold'):
            raise ValueError("interpolation must be 'linear' or 'hold'")
        if missing not in ('raise', 'interpolate'):
            raise ValueError("missing must be 'raise' or 'interpolate'")
        if duration is not None and time_scale is not None:
            raise ValueError("choose either duration or time_scale")

        self.dim = dim
        self.spatial_dims = tuple(name for name in data.dims if name != dim)
        data = data.transpose(dim, *self.spatial_dims)
        elapsed, self.coordinate_units = _elapsed(data[dim].to_numpy())
        if self.coordinate_units == 'coordinate units':
            self.coordinate_units = data[dim].attrs.get('units', self.coordinate_units)
        span = elapsed[-1]
        if duration is not None:
            if np.ndim(duration) != 0 or not np.isfinite(duration) or duration <= 0:
                raise ValueError("duration must be positive and finite")
            scale = span / duration
        else:
            scale = 1.0 if time_scale is None else time_scale
            if np.ndim(scale) != 0 or not np.isfinite(scale) or scale <= 0:
                raise ValueError("time_scale must be positive and finite")
        if not np.isfinite(scale) or (span > 0 and scale <= 0):
            raise ValueError("coordinate span and duration require a positive finite time scale")
        self.duration = duration if duration is not None else span / scale
        self.coordinate_span = span
        values = np.array(data.to_numpy(), dtype=float, order='C', copy=True)
        if values.size == 0:
            raise ValueError("at least one coordinate channel is required")
        if not np.all(np.isfinite(values)):
            if missing == 'raise':
                raise ValueError("data contain missing or nonfinite values; select valid data or choose missing='interpolate'")
            flat = values.reshape((len(elapsed), -1))
            for index in np.flatnonzero(~np.all(np.isfinite(flat), axis=0)):
                channel = flat[:, index]
                valid = np.isfinite(channel)
                if not np.any(valid):
                    raise ValueError("cannot interpolate an entirely missing channel")
                channel[~valid] = np.interp(elapsed[~valid], elapsed[valid], channel[valid])
        self.data = data.copy(deep=True, data=values)
        self._values = values
        self._timeline = _Timeline(elapsed, scale, interpolation, loop)

    @property
    def time_scale(self):
        return self._timeline.scale

    def channel(self, *, method=None, **coordinates):
        """Select one scalar coordinate on every non-playback dimension."""
        if set(coordinates) != set(self.spatial_dims):
            raise ValueError("select exactly one coordinate for every non-playback dimension")
        indices = {}
        for dim in self.spatial_dims:
            index = self.data.get_index(dim).get_indexer([coordinates[dim]], method=method)[0]
            if index < 0:
                raise KeyError(f"no coordinate {coordinates[dim]!r} on {dim!r}")
            indices[dim] = int(index)
        values = self._values[(slice(None), *(indices[dim] for dim in self.spatial_dims))]
        return _SelectedChannel(self.data.isel(indices), values, self._timeline)
