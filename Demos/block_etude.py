"""A Lorenz-generated bass étude played through a stateful subtractive voice."""

import argparse
from pathlib import Path

import numpy as np

from hcm.dynamical.lorenz import lorenz
from hcm.io.wav import wav_write
from hcm.music.keys import keys
from hcm.music.music import frequency_map, scale_constructor
from hcm.music.notes import notes
from hcm.signal.filter import LadderFilter
from hcm.synth import SubtractiveVoice
from hcm.ts import normalize


def render(sample_rate=44100, block_size=128, *, tempo=120, note_count=32):
    """Play eighth notes using note events and independently sized audio blocks."""
    if (not isinstance(block_size, (int, np.integer)) or block_size < 1
            or not isinstance(note_count, (int, np.integer)) or note_count < 1):
        raise ValueError("block_size and note_count must be positive integers")
    if not np.isfinite(tempo) or tempo <= 0 or not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("tempo and sample_rate must be positive and finite")
    samples_per_note = round(sample_rate * 30 / tempo)
    if samples_per_note < 2:
        raise ValueError("each note must contain at least two samples")
    duration = note_count * samples_per_note / sample_rate
    control_time = np.arange(0, duration, 1 / 200)
    x, y, z = lorenz(control_time, time_scale=3)
    note_times = np.arange(note_count) * samples_per_note / sample_rate
    scale = scale_constructor(notes['D2'], keys['Dorian'], 2)
    pitches = frequency_map(np.interp(note_times, control_time, x), scale)
    drive = 0.5 + 0.7 * (np.interp(note_times, control_time, y) + 1) / 2
    t = np.arange(note_count * samples_per_note) / sample_rate
    cutoff = 300 + 2700 * (np.interp(t, control_time, z) + 1) / 2
    cutoff = np.minimum(cutoff, 0.45 * sample_rate)

    voice = SubtractiveVoice(sample_rate, filter_model=LadderFilter(sample_rate, resonance=3.6),
                             attack=0.006, decay=0.07, sustain=0.55, release=0.08)
    blocks = []

    def play_until(start, stop):
        for index in range(start, stop, block_size):
            end = min(index + block_size, stop)
            blocks.append(voice.process(end - index, cutoff=cutoff[index:end]))

    for note, pitch in enumerate(pitches):
        start = note * samples_per_note
        release = start + round(0.58 * samples_per_note)
        stop = start + samples_per_note
        voice.filter.drive = drive[note]
        voice.note_on(pitch)
        play_until(start, release)
        voice.note_off()
        play_until(release, stop)

    # Let the last release finish, including at faster tempos, with the same
    # number of samples regardless of block size.
    release_samples = round(voice.envelope.release * sample_rate)
    remaining = max(0, release_samples + 1 - (samples_per_note - round(0.58 * samples_per_note)))
    for start in range(0, remaining, block_size):
        blocks.append(voice.process(min(block_size, remaining - start), cutoff=cutoff[-1]))
    return 0.85 * normalize(np.concatenate(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--block-size', type=int, default=128)
    parser.add_argument('--tempo', type=float, default=120)
    parser.add_argument('--notes', type=int, default=32)
    parser.add_argument('--output', type=Path, default=Path('block-etude.wav'))
    args = parser.parse_args()
    audio = render(args.sample_rate, args.block_size, tempo=args.tempo, note_count=args.notes)
    wav_write(args.output, args.sample_rate, np.rint(audio * 32767).astype(np.int16))
    print(f"Wrote {len(audio) / args.sample_rate:.2f} seconds to {args.output}")


if __name__ == '__main__':
    main()
