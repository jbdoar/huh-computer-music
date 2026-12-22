"""A saturated four-pole ladder sweeping down over a sustained sawtooth."""

import argparse
from pathlib import Path

import numpy as np

from hcm.io.wav import wav_write
from hcm.signal.filter import LadderFilter
from hcm.signal.signal import time
from hcm.synth import subtractive
from hcm.ts import normalize


def render(duration=8.0, sample_rate=44100, *, pitch=82.41, start=6500.0,
           stop=65.0, resonance=3.95, drive=0.7):
    """Return a mono resonant ladder sweep with a short amplitude release."""
    t = time(0, duration, sample_rate)
    if len(t) < 2 or duration <= 0.35:
        raise ValueError("duration must exceed 0.35 seconds")
    if not 0 < stop < start < sample_rate / 2:
        raise ValueError("cutoff sweep requires 0 < stop < start < Nyquist")

    cutoff = np.geomspace(start, stop, len(t))
    gate = t < duration - 0.3
    ladder = LadderFilter(sample_rate, resonance=resonance, drive=drive)
    audio = subtractive(pitch, gate, sample_rate, cutoff=cutoff,
                        filter_model=ladder, attack=0.015, decay=0,
                        sustain=1, release=0.25)
    return 0.95 * normalize(audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=8.0)
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--pitch', type=float, default=82.41)
    parser.add_argument('--start', type=float, default=6500.0)
    parser.add_argument('--stop', type=float, default=65.0)
    parser.add_argument('--resonance', type=float, default=3.95)
    parser.add_argument('--drive', type=float, default=0.7)
    parser.add_argument('--output', type=Path, default=Path('ladder-sweep.wav'))
    args = parser.parse_args()

    audio = render(args.duration, args.sample_rate, pitch=args.pitch,
                   start=args.start, stop=args.stop, resonance=args.resonance,
                   drive=args.drive)
    wav_write(args.output, args.sample_rate, np.rint(32767 * audio).astype(np.int16))
    print(f"Wrote {len(audio) / args.sample_rate:.2f} seconds to {args.output}")


if __name__ == '__main__':
    main()
