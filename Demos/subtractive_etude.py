"""A subtractive synth étude using the Lorenz attractor as a control source.

Run with python -m Demos.subtractive_etude.
"""

import argparse
from pathlib import Path

import numpy as np

from hcm.dynamical.lorenz import lorenz
from hcm.io.wav import wav_write
from hcm.music.keys import keys
from hcm.music.music import frequency_map, scale_constructor, tempo_to_frequency
from hcm.music.notes import notes
from hcm.signal.envelope import adsr
from hcm.signal.filter import LadderFilter, StateVariableFilter
from hcm.signal.signal import time
from hcm.synth import subtractive
from hcm.ts import normalize, sample_and_hold


def render(duration=16.0, sample_rate=44100, tempo=120.0, *, filter_type='svf'):
    """Render a Lorenz melody with independent amplitude and filter envelopes."""
    t = time(0, duration, sample_rate)
    if not len(t):
        raise ValueError("duration must contain at least one audio sample")
    control_time = np.arange(0.0, duration, 1 / 200)
    x, y, z = lorenz(control_time, time_scale=3)
    rate = tempo_to_frequency(tempo, 'eighth')

    pitch_control = np.interp(t, control_time, x)
    scale = scale_constructor(notes['D3'], keys['Dorian'], 2)
    pitch = frequency_map(sample_and_hold(pitch_control, sample_rate, rate), scale)

    # Each note articulates separately, with a short release at the end.
    gate = (t * rate % 1 < 0.58) & (t < duration - 0.2)
    filter_env = adsr(gate, sample_rate, attack=0.006, decay=0.08,
                      sustain=0.15, release=0.12)
    brightness = (np.interp(t, control_time, z) + 1) / 2
    resonance = 0.8 + 2.5 * (np.interp(t, control_time, y) + 1) / 2
    cutoff = 150 + 300 * brightness + (700 + 2200 * brightness) * filter_env
    cutoff = np.minimum(cutoff, 0.45 * sample_rate)

    if filter_type == 'svf':
        model = StateVariableFilter(sample_rate)
    elif filter_type == 'ladder':
        model = LadderFilter(sample_rate, drive=1.5)
    else:
        raise ValueError(f"unknown filter type: {filter_type}")

    audio = subtractive(pitch, gate, sample_rate, cutoff=cutoff, resonance=resonance,
                        filter_model=model,
                        attack=0.008, decay=0.09, sustain=0.5, release=0.09)
    return 0.85 * normalize(audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=16.0)
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--tempo', type=float, default=120.0)
    parser.add_argument('--filter', choices=('svf', 'ladder'), default='svf')
    parser.add_argument('--output', type=Path, default=Path('subtractive-etude.wav'))
    args = parser.parse_args()
    audio = render(args.duration, args.sample_rate, args.tempo, filter_type=args.filter)
    wav_write(args.output, args.sample_rate, np.rint(32767 * audio).astype(np.int16))
    print(f"Wrote {len(audio) / args.sample_rate:.2f} seconds to {args.output}")


if __name__ == '__main__':
    main()
