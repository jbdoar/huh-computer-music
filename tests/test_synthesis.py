import unittest

import numpy as np

from Demos.lorenz_etude import render
from hcm.dynamical.lorenz import lorenz
from hcm.music.music import frequency_map, scale_constructor
from hcm.signal.osc.oscillator import sine
from hcm.signal.signal import time
from hcm.signal.vco import VCO
from hcm.ts import normalize, sample_and_hold


class SynthesisTests(unittest.TestCase):
    def test_time_grid_excludes_endpoint(self):
        np.testing.assert_allclose(time(2, 0.3, 10), [2, 2.1, 2.2])

    def test_vco_integrates_variable_frequency(self):
        t = time(0, 1, 8)
        f = np.array([1, 1, 1, 1, 2, 2, 2, 2])
        cycles = np.array([0, 1, 2, 3, 4, 6, 8, 10]) / 8
        np.testing.assert_allclose(VCO(t, f, sine), np.sin(2 * np.pi * cycles))
        np.testing.assert_allclose(VCO(t, 2, sine), sine(t, 2), atol=1e-14)

    def test_held_signal_keeps_length_and_clock(self):
        signal = np.arange(11)
        expected = [0, 0, 0, 0, 4, 4, 4, 7, 7, 7, 10]
        np.testing.assert_array_equal(sample_and_hold(signal, 10, 3), expected)

    def test_normalization_preserves_polarity_and_silence(self):
        np.testing.assert_array_equal(normalize([-2, 1]), [-1, 0.5])
        np.testing.assert_array_equal(normalize([0, 0]), [0, 0])

    def test_scale_and_pitch_mapping(self):
        scale = scale_constructor(100, [0, 12], 2)
        np.testing.assert_allclose(scale, [100, 200, 400])
        np.testing.assert_allclose(frequency_map([-1, 0, 1], scale), scale)

    def test_lorenz_coordinates(self):
        t = time(0, 1, 200)
        raw = lorenz(t, 4, normalize_output=False)
        normalized = lorenz(t, 4)
        np.testing.assert_allclose(np.asarray(raw)[:, 0], [2, 3, 4])
        self.assertEqual(np.asarray(raw).shape, (3, len(t)))
        for raw_coordinate, coordinate in zip(raw, normalized):
            np.testing.assert_allclose(coordinate, normalize(raw_coordinate))

    def test_etude_renders_stereo(self):
        audio = render(duration=1.25, sample_rate=8000)
        self.assertEqual(audio.shape, (10000, 2))
        self.assertTrue(np.all(np.isfinite(audio)))
        self.assertLessEqual(np.max(np.abs(audio)), 0.85)
        self.assertGreater(np.max(np.abs(audio)), 0.1)
        self.assertFalse(np.array_equal(audio[:, 0], audio[:, 1]))
        np.testing.assert_array_equal(audio[[0, -1]], 0)


if __name__ == '__main__':
    unittest.main()
