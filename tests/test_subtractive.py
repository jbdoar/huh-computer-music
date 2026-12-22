import unittest

import numpy as np
from scipy.signal import butter, sosfilt

from Demos.subtractive_etude import render
from hcm.signal.envelope import adsr
from hcm.signal.filter import VCF
from hcm.signal.osc.oscillator import sawtooth
from hcm.synth import subtractive


class SubtractiveTests(unittest.TestCase):
    def test_adsr_stages(self):
        gate = np.r_[np.ones(6), np.zeros(4)]
        envelope = adsr(gate, 10, attack=0.2, decay=0.2, sustain=0.5, release=0.2)
        np.testing.assert_allclose(envelope, [0, 0.5, 1, 0.75, 0.5, 0.5, 0.5, 0.25, 0, 0])

    def test_adsr_early_release_and_retrigger(self):
        gate = [1, 1, 0, 0, 1, 1]
        envelope = adsr(gate, 10, attack=0.4, decay=0.2, sustain=0.5, release=0.2)
        np.testing.assert_allclose(envelope, [0, 0.25, 0.25, 0.125, 0.125, 0.34375])

    def test_zero_duration_envelope_stages(self):
        envelope = adsr([0, 1, 1, 0], 100, attack=0, decay=0, sustain=0.3, release=0)
        np.testing.assert_allclose(envelope, [0, 0.3, 0.3, 0])

    def test_sawtooth(self):
        np.testing.assert_array_equal(sawtooth(np.arange(5) / 4, 1), [-1, -0.5, 0, 0.5, -1])

    def test_static_lowpass_and_highpass_match_butterworth(self):
        signal = np.r_[1.0, np.zeros(999)]
        for mode in ('lowpass', 'highpass'):
            with self.subTest(mode=mode):
                expected = sosfilt(butter(2, 1000, fs=8000, btype=mode, output='sos'), signal)
                np.testing.assert_allclose(VCF(signal, 8000, 1000, mode=mode), expected, atol=1e-12)

    def test_filter_accepts_time_varying_cutoff_and_resonance(self):
        samples = 8000
        t = np.arange(samples) / samples
        signal = np.sin(2 * np.pi * 1000 * t)
        cutoff = np.linspace(100, 3000, samples)
        resonance = np.linspace(0.7, 4, samples)
        for mode in ('lowpass', 'bandpass', 'highpass'):
            with self.subTest(mode=mode):
                audio = VCF(signal, samples, cutoff, resonance=resonance, mode=mode)
                self.assertTrue(np.all(np.isfinite(audio)))
                self.assertLess(np.max(np.abs(audio)), 5)
                self.assertGreater(np.max(np.abs(audio)), 0.1)
        low = VCF(signal, samples, cutoff)
        self.assertGreater(np.std(low[-1000:]), 5 * np.std(low[:1000]))

    def test_subtractive_voice_has_release_and_silence(self):
        sample_rate = 8000
        gate = np.r_[np.ones(4000), np.zeros(4000)]
        audio = subtractive(220, gate, sample_rate, cutoff=1000, release=0.2)
        self.assertEqual(audio.shape, gate.shape)
        self.assertTrue(np.all(np.isfinite(audio)))
        self.assertGreater(np.max(np.abs(audio[:4000])), 0.1)
        self.assertGreater(np.max(np.abs(audio[4000:5600])), 0.01)
        np.testing.assert_array_equal(audio[5600:], 0)
        np.testing.assert_array_equal(subtractive(220, np.zeros(100), sample_rate), 0)

    def test_etude_renders(self):
        audio = render(duration=2, sample_rate=8000)
        self.assertEqual(audio.shape, (16000,))
        self.assertTrue(np.all(np.isfinite(audio)))
        self.assertGreater(np.max(np.abs(audio)), 0.1)
        self.assertLessEqual(np.max(np.abs(audio)), 0.85)
        self.assertEqual(audio[-1], 0)


if __name__ == '__main__':
    unittest.main()
