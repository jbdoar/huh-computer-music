import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from Demos.block_etude import render
from hcm.signal.envelope import ADSR, adsr
from hcm.signal.filter import LadderFilter
from hcm.signal.osc.oscillator import sawtooth
from hcm.signal.vco import Oscillator
from hcm.synth import SubtractiveVoice, subtractive


class StreamingTests(unittest.TestCase):
    def test_oscillator_phase_and_frequency_change(self):
        osc = Oscillator(8, 1)
        first = osc.process(4)
        second = osc.process(4, frequency=2)
        cycles = np.array([0, 1, 2, 3, 4, 6, 8, 10]) / 8
        np.testing.assert_allclose(np.r_[first, second], np.sin(2 * np.pi * cycles), atol=1e-14)
        self.assertAlmostEqual(osc.phase, 0.5)
        osc.reset(phase=0.25)
        np.testing.assert_allclose(osc.process(1, frequency=0), [1])
        self.assertAlmostEqual(osc.phase, 0.25)

    def test_oscillator_block_invariance_with_oversampling(self):
        frequency = np.r_[np.full(100, 250), np.linspace(0, 1200, 400), np.full(43, -80)]
        amplitude = np.linspace(0.2, 0.9, len(frequency))
        for oversample in (1, 4):
            with self.subTest(oversample=oversample):
                osc = Oscillator(8000, waveform=sawtooth, oversample=oversample)
                expected = osc.process(len(frequency), frequency=frequency, amplitude=amplitude)
                phase = osc.phase
                osc.reset()
                blocks = []
                for start, stop in [(0, 1), (1, 100), (100, 100), (100, 231), (231, 543)]:
                    blocks.append(osc.process(stop - start, frequency=frequency[start:stop],
                                              amplitude=amplitude[start:stop]))
                np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-14)
                self.assertEqual(phase, osc.phase)
                self.assertEqual(osc.latency, 0 if oversample == 1 else 10)

    def test_python_and_compiled_phase_kernels_agree(self):
        source = Path(__file__).resolve().parents[1] / 'hcm/signal/_synthesis_kernels.py'
        spec = importlib.util.spec_from_file_location('python_synthesis_kernels', source)
        fallback = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fallback)
        frequency = np.linspace(-300, 3000, 1000)
        oscillator = Oscillator(8000, waveform=sawtooth, oversample=4)
        expected = oscillator.process(len(frequency), frequency=frequency)
        oscillator.reset()
        with patch('hcm.signal.vco._synthesis_kernels', fallback):
            actual = oscillator.process(len(frequency), frequency=frequency)
        np.testing.assert_allclose(actual, expected, atol=1e-14)

    def test_envelope_blocks_match_offline(self):
        gate = np.r_[np.zeros(2), np.ones(10), np.zeros(3), np.ones(8), np.zeros(9)]
        env = ADSR(10, attack=0.4, decay=0.3, sustain=0.5, release=0.5)
        expected = adsr(gate, 10, attack=0.4, decay=0.3, sustain=0.5, release=0.5)
        blocks = []
        for start, stop in [(0, 3), (3, 6), (6, 7), (7, 13), (13, 13), (13, 16), (16, 24), (24, 32)]:
            blocks.append(env.process(gate[start:stop]))
        np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-14)
        self.assertFalse(env.is_active)
        self.assertEqual(env.stage, 'idle')
        env.reset()
        np.testing.assert_allclose(env.process(gate), expected, atol=1e-14)

    def test_envelope_latched_events_and_retrigger(self):
        env = ADSR(10, attack=0.2, decay=0.2, sustain=0.5, release=0.2)
        env.note_on()
        np.testing.assert_allclose(env.process(num_samples=0), [])
        self.assertTrue(env.is_active)
        np.testing.assert_allclose(env.process(num_samples=3), [0, 0.5, 1])
        np.testing.assert_allclose(env.process(num_samples=3), [0.75, 0.5, 0.5])
        env.note_on()
        np.testing.assert_allclose(env.process(num_samples=2), [0.5, 0.75])
        env.note_off()
        np.testing.assert_allclose(env.process(num_samples=1), [0.75])
        env.note_on()
        np.testing.assert_allclose(env.process(num_samples=2), [0.75, 0.875])
        env.note_off()
        np.testing.assert_allclose(env.process(num_samples=4), [0.875, 0.4375, 0, 0])
        self.assertFalse(env.is_active)

    def test_envelope_zero_times_and_parameter_edits(self):
        env = ADSR(10, attack=0, decay=0, sustain=0.4, release=0)
        env.note_on()
        np.testing.assert_allclose(env.process(num_samples=2), [0.4, 0.4])
        env.sustain = 0.8
        np.testing.assert_allclose(env.process(num_samples=1), [0.4])
        env.note_on()
        np.testing.assert_allclose(env.process(num_samples=2), [0.8, 0.8])
        env.note_off()
        np.testing.assert_allclose(env.process(num_samples=2), [0, 0])

    def test_voice_block_render_matches_offline(self):
        n = 2500
        frequency = np.linspace(82, 440, n)
        gate = np.r_[np.ones(1100), np.zeros(100), np.ones(500), np.zeros(800)]
        cutoff = np.linspace(2000, 200, n)
        expected = subtractive(frequency, gate, 8000, cutoff=cutoff, release=0.05,
                               filter_model=LadderFilter(8000, resonance=3.2, drive=1))
        voice = SubtractiveVoice(8000, release=0.05,
                                 filter_model=LadderFilter(8000, resonance=3.2, drive=1))
        blocks = []
        for start in range(0, n, 127):
            stop = min(start + 127, n)
            blocks.append(voice.process(stop - start, frequency=frequency[start:stop],
                                        gate=gate[start:stop], cutoff=cutoff[start:stop]))
        np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-13)
        self.assertFalse(voice.is_active)
        self.assertEqual(expected[-1], 0)

    def test_voice_note_events_and_patch_edits(self):
        voice = SubtractiveVoice(8000, cutoff=1000, attack=0, decay=0, sustain=1,
                                 release=0.01, oversample=1)
        np.testing.assert_array_equal(voice.process(16), 0)
        voice.note_on(220)
        voice.filter.cutoff = 500
        sounding = voice.process(100)
        self.assertGreater(np.max(np.abs(sounding)), 0.1)
        voice.note_off()
        tail = voice.process(100)
        self.assertGreater(np.max(np.abs(tail[:80])), 0.01)
        np.testing.assert_array_equal(tail[80:], 0)
        self.assertFalse(voice.is_active)
        voice.reset()
        np.testing.assert_array_equal(voice.process(16), 0)

    def test_voice_rejected_block_preserves_state(self):
        model = SubtractiveVoice(8000, attack=0.01, release=0.05)
        model.note_on(220)
        first = model.process(73)
        with self.assertRaises(ValueError):
            model.process(128, cutoff=-1)
        second = model.process(128)
        correct = SubtractiveVoice(8000, attack=0.01, release=0.05)
        correct.note_on(220)
        np.testing.assert_allclose(np.r_[first, second], correct.process(201), atol=1e-13)

    def test_block_etude_is_independent_of_buffer_size(self):
        small = render(8000, 19, tempo=240, note_count=4)
        large = render(8000, 128, tempo=240, note_count=4)
        np.testing.assert_allclose(small, large, atol=1e-13)
        self.assertEqual(small[-1], 0)
        self.assertGreater(np.max(np.abs(small)), 0.1)


if __name__ == '__main__':
    unittest.main()
