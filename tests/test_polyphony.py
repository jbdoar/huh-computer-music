import unittest

import numpy as np

from Demos.polyphonic_etude import render
from hcm.music.notes import note_frequency
from hcm.polyphony import PolyphonicSynth
from hcm.signal.filter import LadderFilter, StateVariableFilter
from hcm.signal.osc.oscillator import sine
from hcm.synth import SubtractiveVoice


class PolyphonyTests(unittest.TestCase):
    def test_note_names_and_midi(self):
        self.assertEqual(note_frequency('A4'), 440)
        self.assertEqual(note_frequency(69), 440)
        self.assertAlmostEqual(note_frequency('C#4'), note_frequency('Db4'))
        self.assertAlmostEqual(note_frequency('C4'), note_frequency(60))
        with self.assertRaises(ValueError):
            note_frequency('unknown')

    def test_stereo_mix_and_velocity(self):
        options = dict(waveform=sine, attack=0, decay=0, sustain=1, oversample=1)
        synth = PolyphonicSynth(8000, max_voices=2, gain=1.0, **options)
        synth.note_on('left', 220, velocity=0.6, pan=-1)
        synth.note_on('right', 330, velocity=0.8, pan=1)
        left = SubtractiveVoice(8000, 220, **options)
        right = SubtractiveVoice(8000, 330, **options)
        left.note_on()
        right.note_on()
        expected = np.column_stack((0.6 * left.process(320), 0.8 * right.process(320)))
        np.testing.assert_allclose(synth.process(320), expected, atol=1e-13)

    def test_chord_starts_notes_together(self):
        synth = PolyphonicSynth(8000, max_voices=3)
        self.assertEqual(synth.chord('C4', 'E4', 'G4'), (0, 1, 2))
        self.assertEqual(synth.active_notes, ('C4', 'E4', 'G4'))
        self.assertTrue(all(voice.oscillator.phase == 0 for voice in synth.voices))
        with self.assertRaises(ValueError):
            synth.chord('B4', 'bad')
        self.assertEqual(synth.active_notes, ('C4', 'E4', 'G4'))

    def test_voice_stealing_and_note_retrigger(self):
        synth = PolyphonicSynth(8000, max_voices=2)
        first = synth.note_on('C4')
        second = synth.note_on('E4')
        self.assertEqual(synth.note_on('C4'), first)
        synth.process(50)
        self.assertEqual(synth.note_on('G4'), second)  # E4 is now oldest.
        self.assertFalse(synth.note_off('E4'))
        self.assertEqual(synth.active_notes, ('C4', 'G4'))
        synth.note_off('C4')
        self.assertEqual(synth.active_voice_count, 2)
        self.assertEqual(synth.note_on('B4'), first)  # Prefer releasing C4.
        synth.all_notes_off()
        self.assertEqual(synth.active_notes, ())
        tail = synth.process(2000)
        self.assertGreater(np.max(np.abs(tail)), 0.001)
        self.assertFalse(synth.is_active)
        np.testing.assert_array_equal(synth.process(32), 0)

    def test_release_tail_and_overlapping_unison(self):
        synth = PolyphonicSynth(8000, max_voices=2, release=0.05)
        synth.note_on('first', 220)
        synth.process(200)
        synth.note_off('first')
        synth.note_on('second', 220)
        self.assertEqual(synth.active_notes, ('second',))
        self.assertEqual(synth.active_voice_count, 2)
        synth.process(500)
        self.assertEqual(synth.active_voice_count, 1)
        synth.reset()
        self.assertFalse(synth.is_active)
        np.testing.assert_array_equal(synth.process(16), 0)

    def test_patch_edits_apply_to_all_voices_and_rollback(self):
        synth = PolyphonicSynth(8000, max_voices=3, cutoff=800)
        synth.note_on(60)
        synth.process(100)
        synth.set_patch(cutoff=500, resonance=2.5, attack=0.03, gain=0.2, mode='highpass')
        for voice in synth.voices:
            self.assertEqual(voice.filter.cutoff, 500)
            self.assertEqual(voice.filter.resonance, 2.5)
            self.assertEqual(voice.filter.mode, 'highpass')
            self.assertEqual(voice.envelope.attack, 0.03)
        with self.assertRaises(ValueError):
            synth.set_patch(cutoff=-1, gain=0.7)
        self.assertEqual(synth.gain, 0.2)
        self.assertTrue(all(voice.filter.cutoff == 500 for voice in synth.voices))

    def test_rejected_common_block_rolls_back_all_voices(self):
        def make_model():
            filters = iter((StateVariableFilter(8000), LadderFilter(8000, resonance=3)))
            model = PolyphonicSynth(8000, max_voices=2,
                                    voice_factory=lambda sr: SubtractiveVoice(sr, filter_model=next(filters)))
            model.note_on(60)
            model.note_on(67)
            return model
        synth = make_model()
        reference = make_model()
        first = synth.process(73)
        with self.assertRaises(ValueError):
            synth.process(128, resonance=5)  # Valid for the SVF, rejected by the ladder.
        second = synth.process(128)
        np.testing.assert_allclose(np.concatenate((first, second)), reference.process(201), atol=1e-13)

    def test_independent_filter_factory_required(self):
        shared = LadderFilter(8000)
        with self.assertRaises(ValueError):
            PolyphonicSynth(8000, max_voices=2,
                            voice_factory=lambda sr: SubtractiveVoice(sr, filter_model=shared))

    def test_polyphonic_etude_block_invariance(self):
        first = render(1.3, 8000, block_size=23)
        second = render(1.3, 8000, block_size=128)
        np.testing.assert_allclose(first, second, atol=1e-13)
        self.assertEqual(first.shape[1], 2)
        self.assertGreater(np.max(np.abs(first)), 0.1)
        np.testing.assert_array_equal(first[-1], 0)


if __name__ == '__main__':
    unittest.main()
