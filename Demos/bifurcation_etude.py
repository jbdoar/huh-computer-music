"""A melody tracing a parameter sweep through the logistic map."""

import argparse
from pathlib import Path

import numpy as np

from hcm.io.wav import wav_write
from hcm.modulation import ArraySource, LogisticMap, MapRange, Quantize
from hcm.music.music import tempo_to_frequency
from hcm.patch import Patch
from hcm.polyphony import PolyphonicSynth
from hcm.signal.filter import LadderFilter
from hcm.signal.signal import time
from hcm.synth import SubtractiveVoice
from hcm.ts import normalize


def render(duration=24.0, sample_rate=44100, *, tempo=120, block_size=512):
    """Sweep r from 2.8 to 3.99, sampling a map iteration on each eighth note."""
    samples = len(time(0, duration, sample_rate))
    if not samples or not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("duration and block_size must be positive")
    rate = tempo_to_frequency(tempo, 'eighth')
    num_ticks = max(2, int(np.ceil(duration * rate)))
    parameter = ArraySource(np.linspace(2.8, 3.99, num_ticks), rate=rate)
    model = LogisticMap(rate=rate, r=parameter)

    def make_voice(sr):
        return SubtractiveVoice(sr, attack=0.008, decay=0.09, sustain=0.6, release=0.12,
                                filter_model=LadderFilter(sr, resonance=3.2, drive=0.65))

    patch = Patch(PolyphonicSynth(sample_rate, max_voices=2, voice_factory=make_voice), tempo=tempo)
    patch.route('cutoff', MapRange(parameter, min(180, 0.1*sample_rate), min(4500, 0.45*sample_rate),
                                   input_range=(2.8, 3.99), exponential=True))
    patch.sequence('map', Quantize(model, 'D3 Dorian', octaves=2), every='eighth', gate=0.72)
    blocks = []
    for index in range(0, samples, block_size):
        blocks.append(patch.process(min(block_size, samples-index)))
    patch.stop_sequence('map')
    blocks.append(patch.process(round(0.12*sample_rate)+1))
    return 0.85*normalize(np.concatenate(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=24.0)
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--tempo', type=float, default=120)
    parser.add_argument('--block-size', type=int, default=512)
    parser.add_argument('--output', type=Path, default=Path('bifurcation-etude.wav'))
    args = parser.parse_args()
    audio = render(args.duration, args.sample_rate, tempo=args.tempo, block_size=args.block_size)
    wav_write(args.output, args.sample_rate, np.rint(audio*32767).astype(np.int16))
    print(f"Wrote {len(audio)/args.sample_rate:.2f} seconds to {args.output}")


if __name__ == '__main__':
    main()
