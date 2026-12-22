"""A three-voice Mixolydian étude driven by the Lorenz attractor.

Run from the repository root with python -m Demos.lorenz_etude.
"""

import argparse
from pathlib import Path

import numpy as np

from hcm.dynamical.lorenz import lorenz
from hcm.io.wav import wav_write
from hcm.music.keys import keys
from hcm.music.music import frequency_map, scale_constructor, tempo_to_frequency
from hcm.music.notes import notes
from hcm.signal.osc.oscillator import triangle
from hcm.signal.signal import time
from hcm.signal.vco import VCO
from hcm.ts import normalize, sample_and_hold


def render(duration=60.0, sample_rate=44100, tempo=150.0, time_scale=4.0):
    """Return the étude as a stereo floating-point audio array."""
    t = time(0, duration, sample_rate)
    if not len(t):
        raise ValueError("duration must contain at least one audio sample")

    # Simulate at control rate, then interpolate onto the audio sample grid.
    control_time = np.arange(0.0, duration, 1 / 200)
    coordinates = lorenz(control_time, time_scale)

    # Each coordinate has its own register, rhythmic subdivision and stereo pan.
    parts = (
        ('C4', 'eighth', 2, 0.20),
        ('C3', 'quarter', 2, 0.80),
        ('C2', 'half', 1, 0.50),
    )
    audio = np.zeros((len(t), 2))
    for coordinate, (root, subdivision, octaves, pan) in zip(coordinates, parts):
        control = np.interp(t, control_time, coordinate)
        rate = tempo_to_frequency(tempo, subdivision)
        held = sample_and_hold(control, sample_rate, rate)
        scale = scale_constructor(notes[root], keys['Mixolydian'], octaves)
        pitch = frequency_map(held, scale)

        # A brief attack and release articulate each rhythmic division.
        elapsed = (t * rate % 1) / rate
        remaining = 1 / rate - elapsed
        attack = np.minimum(elapsed / 0.015, 1.0)
        release = np.minimum(remaining / 0.05, 1.0)
        voice = VCO(t, pitch, triangle) * attack * release

        # Continuous motion of the attractor also shapes each voice's dynamics.
        voice *= 0.45 + 0.25 * control
        gains = np.array([np.cos(pan * np.pi / 2), np.sin(pan * np.pi / 2)])
        audio += voice[:, None] * gains

    fade = np.minimum(np.minimum(t / 0.05, (t[-1] - t) / 0.2), 1.0)
    return 0.85 * normalize(audio * fade[:, None])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=60.0)
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--tempo', type=float, default=150.0)
    parser.add_argument('--time-scale', type=float, default=4.0)
    parser.add_argument('--output', type=Path, default=Path('lorenz-etude.wav'))
    args = parser.parse_args()

    audio = render(args.duration, args.sample_rate, args.tempo, args.time_scale)
    wav_write(args.output, args.sample_rate, np.rint(audio * 32767).astype(np.int16))
    print(f"Wrote {len(audio) / args.sample_rate:.2f} seconds to {args.output}")


if __name__ == '__main__':
    main()
