"""A running Lorenz patch, with a random-walk harmony and LFO vibrato."""

import argparse
from pathlib import Path

import numpy as np

from hcm.io.wav import wav_write
from hcm.modulation import LFO, Lorenz, MapRange, Quantize, RandomWalk
from hcm.patch import Patch
from hcm.polyphony import PolyphonicSynth
from hcm.signal.filter import LadderFilter
from hcm.signal.signal import time
from hcm.synth import SubtractiveVoice
from hcm.ts import normalize


def make_patch(sample_rate=44100, tempo=120):
    """Build the same reusable patch for offline rendering or a live stream."""
    def make_voice(rate):
        return SubtractiveVoice(rate, attack=0.008, decay=0.09, sustain=0.6, release=0.18,
                                filter_model=LadderFilter(rate, resonance=2.5, drive=0.7))

    instrument = PolyphonicSynth(sample_rate, max_voices=8, voice_factory=make_voice)
    patch = Patch(instrument, tempo=tempo)
    chaos = Lorenz(speed=4, rate=min(200, sample_rate))
    walk = RandomWalk(rate=min(40, sample_rate), diffusion=0.9, seed=42)
    vibrato = LFO(4.7)

    patch.route('cutoff', MapRange(chaos.y, min(180, 0.1*sample_rate),
                                   min(5500, 0.45*sample_rate), exponential=True))
    patch.route('resonance', MapRange(chaos.z, 1.4, 3.9))
    patch.route('drive', MapRange(walk, 0.35, 1.1))
    patch.route('pitch_ratio', MapRange(vibrato, 0.997, 1.003))

    patch.sequence('lead', Quantize(chaos.x, 'D4 Dorian', octaves=1),
                   every='eighth', gate=0.68, velocity=0.58, pan=-0.65)
    patch.sequence('harmony', Quantize(walk, 'D3 Dorian', octaves=1),
                   every='quarter', gate=0.8, velocity=0.5, pan=0.65)
    patch.sequence('bass', Quantize(chaos.z, 'D2 Dorian', octaves=1),
                   every='half', gate=0.8, velocity=0.75)
    return patch


def render(duration=12.0, sample_rate=44100, *, tempo=120, block_size=512):
    """Render the patch in blocks, retaining all source and instrument state."""
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    count = len(time(0, duration, sample_rate))
    if not count:
        raise ValueError("duration must contain at least one sample")
    patch = make_patch(sample_rate, tempo)
    blocks = []

    def process_samples(samples):
        for index in range(0, samples, block_size):
            blocks.append(patch.process(min(block_size, samples - index)))

    process_samples(count)
    for name in patch.sequences:
        patch.stop_sequence(name)
    process_samples(round(0.18 * sample_rate) + 1)
    return 0.85 * normalize(np.concatenate(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=12.0)
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--tempo', type=float, default=120.0)
    parser.add_argument('--block-size', type=int, default=512)
    parser.add_argument('--output', type=Path, default=Path('modulated-etude.wav'))
    args = parser.parse_args()
    audio = render(args.duration, args.sample_rate, tempo=args.tempo, block_size=args.block_size)
    wav_write(args.output, args.sample_rate, np.rint(audio * 32767).astype(np.int16))
    print(f"Wrote {len(audio) / args.sample_rate:.2f} seconds to {args.output}")


if __name__ == '__main__':
    main()
