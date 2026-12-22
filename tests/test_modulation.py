import unittest
from fractions import Fraction
from unittest.mock import patch as mock_patch

import numpy as np

from Demos.modulated_etude import render
from hcm.dynamical.lorenz import lorenz
from hcm.modulation import ArraySource, Clip, Hold, LFO, LogisticMap, Lorenz, MapRange, Noise, Quantize, RandomWalk, SignalBlock
from hcm.music.clock import Clock
from hcm.music.notes import note_frequency
from hcm.patch import Patch
from hcm.polyphony import PolyphonicSynth


class ModulationTests(unittest.TestCase):
    def test_sources_are_block_invariant_and_resettable(self):
        sources = [LFO(3.7), Noise(rate=137, seed=1), RandomWalk(rate=137, seed=4),
                   ArraySource([1, 2, 3], rate=137, loop=True),
                   Hold(LFO(1.7), 137), Lorenz(rate=137, speed=1.5), LogisticMap(rate=137)]
        for source in sources:
            with self.subTest(source=type(source).__name__):
                whole = source.process(1000, 8000)
                source.reset()
                chunks = [source.process(count, 8000) for count in (43, 0, 125, 131, 701)]
                np.testing.assert_allclose(np.concatenate(chunks), whole, atol=1e-13)
                source.reset()
                np.testing.assert_allclose(source.process(1000, 8000), whole, atol=1e-13)

    def test_shared_lorenz_source_advances_once(self):
        chaos = Lorenz(rate=200)
        reference = Lorenz(rate=200)
        block = SignalBlock(1000, 8000)
        x = block.evaluate(chaos.raw_x)
        y = block.evaluate(chaos.raw_y)
        z = block.evaluate(chaos.raw_z)
        np.testing.assert_allclose(np.column_stack((x, y, z)), reference.process(1000, 8000))
        np.testing.assert_allclose(chaos.process(1000, 8000), reference.process(1000, 8000))

    def test_lorenz_online_matches_short_offline_trajectory(self):
        t = np.arange(200) / 200
        expected = np.column_stack(lorenz(t, 1, normalize_output=False))
        chaos = Lorenz(speed=1, rate=200)
        actual = chaos.process(len(t), 200)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        chaos.set_params(speed=0)
        frozen = chaos.process(10, 200)
        np.testing.assert_allclose(frozen, np.repeat(actual[-1:], 10, axis=0))

    def test_transforms_and_exact_hold_grid(self):
        source = ArraySource([-1, 0, 1])
        block = SignalBlock(3, 10)
        np.testing.assert_allclose(block.mono(MapRange(source, 100, 10000, exponential=True)), [100, 1000, 10000])
        pitches = block.mono(Quantize(source, 'D3 Dorian', octaves=1))
        np.testing.assert_allclose(pitches[[0, 2]], [note_frequency('D3'), note_frequency('D4')])
        held = Hold(ArraySource(np.arange(11)), 3)
        np.testing.assert_array_equal(held.process(11, 10), [0, 0, 0, 0, 4, 4, 4, 7, 7, 7, 10])

    def test_logistic_map(self):
        x = [0.2]
        for _ in range(4):
            x.append(3.9 * x[-1] * (1-x[-1]))
        expected = 2 * np.asarray(x) - 1
        np.testing.assert_allclose(LogisticMap(rate=10).process(5, 10), expected)

    def test_arithmetic_shares_source_and_clips(self):
        source = ArraySource([-1, 0, 1])
        combined = Clip(1 + source * 2 - source / 2, 0, 2)
        np.testing.assert_allclose(combined.process(3), [0, 1, 2])
        self.assertEqual(source.process(1)[0], 1)

    def test_clock_exact_beats_and_tempo_change(self):
        clock = Clock(44100, 137)
        offset = clock.offset(8)
        clock.advance(offset - 1)
        self.assertLess(clock.beat, 8)
        self.assertEqual(clock.offset(8), 1)
        clock.advance(1)
        self.assertGreaterEqual(clock.beat, 8)
        self.assertEqual(clock.beat, Fraction(offset * 137, 60 * 44100))
        beat = clock.beat
        clock.set_tempo(120)
        self.assertEqual(clock.beat, beat)
        clock.advance(44100)
        self.assertEqual(clock.beat, beat + 2)

    def test_scheduled_events_at_exact_samples(self):
        opts = dict(max_voices=1, attack=0, decay=0, sustain=1, release=0, oversample=1, cutoff=100)
        driven = Patch(PolyphonicSynth(1000, **opts), tempo=137)
        reference = PolyphonicSynth(1000, **opts)
        driven.schedule_note('A3', Fraction(1, 4), Fraction(1, 2))
        onset = driven.clock.offset(Fraction(1, 4))
        release = driven.clock.offset(Fraction(3, 4))
        expected = [reference.process(onset)]
        reference.note_on('A3')
        expected.append(reference.process(release - onset))
        reference.note_off('A3')
        expected.append(reference.process(100))
        actual = np.concatenate((driven.process(77), driven.process(release+100-77)))
        np.testing.assert_allclose(actual, np.concatenate(expected), atol=1e-13)
        driven.reset()
        np.testing.assert_allclose(driven.process(len(actual)), actual, atol=1e-13)

    def test_tempo_changes_keep_future_events_in_beats(self):
        driven = Patch(PolyphonicSynth(1000, max_voices=1, cutoff=100), tempo=120)
        driven.schedule_note('C3', 2, 1)
        driven.process(250)
        self.assertEqual(driven.clock.beat, Fraction(1, 2))
        driven.set_tempo(60)
        self.assertEqual(driven.clock.offset(2), 1500)
        driven.process(1500)
        self.assertEqual(driven.active_notes, ())
        driven.process(1)
        self.assertEqual(driven.active_notes, ('C3',))

    def test_pitch_ratio_preserves_chord_intervals(self):
        driven = Patch(PolyphonicSynth(8000, max_voices=2))
        reference = PolyphonicSynth(8000, max_voices=2)
        driven.chord('C3', 'E3')
        driven.route('pitch_ratio', 2)
        reference.chord('C4', 'E4')
        np.testing.assert_allclose(driven.process(1000), reference.process(1000), atol=1e-13)

    def test_failed_edit_and_render_preserve_source_and_clock(self):
        driven = Patch(PolyphonicSynth(8000, max_voices=1))
        source = ArraySource([0., 1.])
        mapping = MapRange(source, 200, 800)
        driven.route('cutoff', mapping)
        with self.assertRaises(ValueError):
            driven.set_source(mapping, low=-1000)
        self.assertEqual(mapping.low, 200)
        self.assertEqual(source.process(1, 8000)[0], 0)
        source.reset()
        bad = ArraySource([200, -1])
        driven.route('cutoff', bad)
        with self.assertRaises(ValueError):
            driven.process(2)
        self.assertEqual(driven.position(), (0, Fraction(0)))
        self.assertEqual(bad.process(1, 8000)[0], 200)

    def test_failed_segment_rolls_back_events_and_voice_state(self):
        driven = Patch(PolyphonicSynth(8000, max_voices=2), tempo=120)
        driven.schedule_note('C3', 0, 1)
        driven.schedule_note('E3', Fraction(1, 8), 1)
        render_block = driven.instrument.process
        calls = 0

        def fail_second(count, **controls):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError('test failure')
            return render_block(count, **controls)

        with mock_patch.object(driven.instrument, 'process', side_effect=fail_second):
            with self.assertRaises(ValueError):
                driven.process(1000)
        self.assertEqual(driven.position(), (0, Fraction(0)))
        self.assertEqual(driven.active_notes, ())
        retried = driven.process(1000)
        driven.reset()
        np.testing.assert_allclose(driven.process(1000), retried, atol=1e-13)

    def test_modulated_etude_is_block_invariant(self):
        a = render(1.5, 8000, block_size=127)
        b = render(1.5, 8000, block_size=512)
        np.testing.assert_allclose(a, b, atol=1e-13)
        self.assertGreater(np.max(np.abs(a)), 0.1)
        np.testing.assert_array_equal(a[-1], 0)

    def test_panic_cancels_patterns_and_scheduled_score(self):
        driven = Patch(PolyphonicSynth(8000, max_voices=2))
        driven.sequence('line', 220, every='sixteenth')
        driven.schedule_note('C3', 2, 1)
        driven.process(10)
        self.assertTrue(driven.is_active)
        driven.panic()
        self.assertEqual(driven.sequences, ())
        np.testing.assert_array_equal(driven.process(12000), 0)
        driven.reset()
        np.testing.assert_array_equal(driven.process(12000), 0)


if __name__ == '__main__':
    unittest.main()
