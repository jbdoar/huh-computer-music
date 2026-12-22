"""Sonify three locations in a labeled temperature field.

The defaults target xarray's NCEP air_temperature tutorial dataset:
https://github.com/pydata/xarray-data/blob/master/air_temperature.nc
Pass a NetCDF file and choose appropriate coordinate names and temperature units.
"""

import argparse
from pathlib import Path

import numpy as np

from hcm.io.wav import wav_write
from hcm.modulation import LogisticMap, MapRange, Quantize, XarraySource
from hcm.patch import Patch
from hcm.polyphony import PolyphonicSynth
from hcm.signal.filter import LadderFilter
from hcm.signal.signal import time
from hcm.synth import SubtractiveVoice
from hcm.ts import normalize


DEFAULT_LOCATIONS = ((47.5, 237.5), (40, 255), (40, 285))


def make_patch(data, duration=16.0, sample_rate=44100, *, variable='air', time_dim='time',
               lat_dim='lat', lon_dim='lon', locations=DEFAULT_LOCATIONS,
               value_range=(250., 290.), tempo=120):
    """Build a coordinate-aware patch from three temperature time series."""
    source = XarraySource(data, variable=variable if hasattr(data, 'data_vars') else None,
                          dim=time_dim, duration=duration)
    west, middle, east = (source.channel(method='nearest', **{lat_dim: lat, lon_dim: lon})
                          for lat, lon in locations)

    def make_voice(sr):
        return SubtractiveVoice(sr, attack=0.008, decay=0.09, sustain=0.6, release=0.18,
                                filter_model=LadderFilter(sr, resonance=2.8, drive=0.65))

    patch = Patch(PolyphonicSynth(sample_rate, max_voices=8, voice_factory=make_voice), tempo=tempo)
    # The central location drives the bifurcation parameter of a discrete map.
    # All three series retain their common physical time coordinates.
    model = LogisticMap(rate=8, r=MapRange(middle, 2.8, 3.99, input_range=value_range))
    patch.route('cutoff', MapRange(east, min(200, 0.1*sample_rate), min(5500, 0.45*sample_rate),
                                   input_range=value_range, exponential=True))
    patch.route('resonance', MapRange(model, 1.5, 3.7))
    patch.sequence('west', Quantize(MapRange(west, -1, 1, input_range=value_range), 'D4 Dorian'),
                   every='quarter', gate=0.7, velocity=0.55, pan=-0.7)
    patch.sequence('east', Quantize(MapRange(east, -1, 1, input_range=value_range), 'D3 Dorian'),
                   every='quarter', gate=0.7, velocity=0.55, pan=0.7)
    patch.sequence('center-map', Quantize(model, 'D2 Dorian'),
                   every='eighth', gate=0.7, velocity=0.7)
    return patch


def render(data, duration=16.0, sample_rate=44100, *, block_size=512, **options):
    samples = len(time(0, duration, sample_rate))
    if not samples or not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("duration and block_size must be positive")
    patch = make_patch(data, duration, sample_rate, **options)
    blocks = []
    for index in range(0, samples, block_size):
        blocks.append(patch.process(min(block_size, samples-index)))
    for name in patch.sequences:
        patch.stop_sequence(name)
    blocks.append(patch.process(round(0.18*sample_rate)+1))
    return 0.85*normalize(np.concatenate(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Local labeled weather dataset')
    parser.add_argument('--variable', default='air')
    parser.add_argument('--time-dim', default='time')
    parser.add_argument('--lat-dim', default='lat')
    parser.add_argument('--lon-dim', default='lon')
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--locations', nargs=6, type=float,
                        default=[number for pair in DEFAULT_LOCATIONS for number in pair],
                        help='Three latitude-longitude pairs in the dataset coordinate convention')
    parser.add_argument('--value-range', nargs=2, type=float, default=(250., 290.),
                        help='Physical temperature range, in the dataset units')
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--duration', type=float, default=16.0)
    parser.add_argument('--tempo', type=float, default=120.0)
    parser.add_argument('--output', type=Path, default=Path('weather-etude.wav'))
    args = parser.parse_args()
    import xarray as xr

    with xr.open_dataset(args.input) as dataset:
        data = dataset[args.variable]
        if args.start or args.end:
            data = data.sel({args.time_dim: slice(args.start, args.end)})
        locations = list(zip(args.locations[::2], args.locations[1::2]))
        audio = render(data, args.duration, args.sample_rate, time_dim=args.time_dim,
                       lat_dim=args.lat_dim, lon_dim=args.lon_dim, locations=locations,
                       value_range=args.value_range, tempo=args.tempo)
    wav_write(args.output, args.sample_rate, np.rint(audio*32767).astype(np.int16))
    print(f"Wrote {len(audio)/args.sample_rate:.2f} seconds to {args.output}")


if __name__ == '__main__':
    main()
