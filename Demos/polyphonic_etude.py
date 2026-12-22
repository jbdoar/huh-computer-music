"""Three Lorenz-controlled voices played as polyphonic note events."""

import argparse
from pathlib import Path

import numpy as np

from hcm.dynamical.lorenz import lorenz
from hcm.io.wav import wav_write
from hcm.music.keys import keys
from hcm.music.music import frequency_map, scale_constructor, tempo_to_frequency
from hcm.music.notes import notes
from hcm.polyphony import PolyphonicSynth
from hcm.signal.filter import LadderFilter
from hcm.signal.signal import time
from hcm.synth import SubtractiveVoice
from hcm.ts import normalize


def render(duration=12.0, sample_rate=44100, *, tempo=120.0, block_size=512):
    """Render stereo from note events, splitting blocks at exact event times."""
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    t = time(0, duration, sample_rate)
    if not len(t):
        raise ValueError("duration must contain at least one sample")
    control_time = np.arange(0.0, duration, 1 / 200)
    coordinates = lorenz(control_time, time_scale=3)
    parts = (('lead', 'D4', 'eighth', -0.65, 0.65),
             ('harmony', 'D3', 'quarter', 0.65, 0.5),
             ('bass', 'D2', 'half', 0.0, 0.8))
    events = []
    for coordinate, (note_id, root, subdivision, pan, velocity) in zip(coordinates, parts):
        rate = tempo_to_frequency(tempo, subdivision)
        if rate > sample_rate:
            raise ValueError("note rate cannot exceed sample rate")
        starts = np.unique(np.rint(np.arange(0, duration, 1 / rate) * sample_rate).astype(int))
        starts = starts[starts < len(t)]
        ends = np.r_[starts[1:], len(t)]
        scale = scale_constructor(notes[root], keys['Dorian'], 2)
        pitches = frequency_map(np.interp(starts / sample_rate, control_time, coordinate), scale)
        for start, end, pitch in zip(starts, ends, pitches):
            release = min(end, start + max(1, round(0.72 * (end - start))))
            events.append((start, 1, note_id, pitch, velocity, pan))
            events.append((release, 0, note_id, None, None, None))
    # At a shared timestamp, release the old note before starting a new one.
    events.sort(key=lambda event: event[:2])

    def make_voice(rate):
        return SubtractiveVoice(rate, attack=0.008, decay=0.09, sustain=0.6, release=0.16,
                                filter_model=LadderFilter(rate, resonance=3.2, drive=0.7))

    instrument = PolyphonicSynth(sample_rate, max_voices=8, voice_factory=make_voice)
    release_samples = round(0.16 * sample_rate) + 1
    total = len(t) + release_samples
    audio_time = np.arange(total) / sample_rate
    brightness = (np.interp(audio_time, control_time, coordinates[2]) + 1) / 2
    cutoff = np.minimum(500 + 2600 * brightness, 0.45 * sample_rate)
    blocks = []

    def play_until(start, stop):
        for index in range(start, stop, block_size):
            end = min(index + block_size, stop)
            blocks.append(instrument.process(end - index, cutoff=cutoff[index:end]))

    cursor = 0
    for index, on, note_id, pitch, velocity, pan in events:
        play_until(cursor, index)
        if on:
            instrument.note_on(note_id, pitch, velocity=velocity, pan=pan)
        else:
            instrument.note_off(note_id)
        cursor = index
    play_until(cursor, total)
    return 0.85 * normalize(np.concatenate(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=12.0)
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--tempo', type=float, default=120.0)
    parser.add_argument('--block-size', type=int, default=512)
    parser.add_argument('--output', type=Path, default=Path('polyphonic-etude.wav'))
    args = parser.parse_args()
    audio = render(args.duration, args.sample_rate, tempo=args.tempo, block_size=args.block_size)
    wav_write(args.output, args.sample_rate, np.rint(audio * 32767).astype(np.int16))
    print(f"Wrote {len(audio) / args.sample_rate:.2f} seconds to {args.output}")


if __name__ == '__main__':
    main()
