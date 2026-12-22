import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter, sosfilt

from hcm.signal import _filter_kernels
from hcm.signal.filter import FilterCascade, LadderFilter, SOSFilter, StateVariableFilter, VCF
from hcm.synth import subtractive


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.sample_rate = 8000
        self.signal = np.random.default_rng(25).normal(size=512)
        self.cutoff = np.linspace(100, 3000, len(self.signal))
        self.resonance = np.linspace(0.8, 3.8, len(self.signal))

    def check_blocks(self, model, controls):
        expected = model.process(self.signal, **controls)
        model.reset()
        blocks = []
        for start, stop in ((0, 19), (19, 19), (19, 121), (121, 512)):
            block_controls = {name: value[start:stop] for name, value in controls.items()}
            blocks.append(model.process(self.signal[start:stop], **block_controls))
        np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-12)
        model.reset()
        np.testing.assert_allclose(model.process(self.signal, **controls), expected, atol=1e-12)

    def test_sos_is_stateful(self):
        model = SOSFilter.butterworth(self.sample_rate, 1000, order=6)
        expected = sosfilt(model.sos, self.signal)
        np.testing.assert_allclose(model.process(self.signal), expected, atol=1e-12)
        model.reset()
        self.check_blocks(model, {})

    def test_svf_block_processing_with_modulation(self):
        model = StateVariableFilter(self.sample_rate, mode='notch')
        self.check_blocks(model, {'cutoff': self.cutoff, 'resonance': self.resonance})

    def test_svf_mix_and_modes(self):
        def response(mode):
            return VCF(self.signal, self.sample_rate, 800, resonance=2, mode=mode)

        low = response('lowpass')
        band = response('bandpass')
        high = response('highpass')
        np.testing.assert_allclose(response('notch'), low + high, atol=1e-12)
        np.testing.assert_allclose(response('allpass'), low + high - band / 2, atol=1e-12)
        weights = np.linspace(0, 1, len(self.signal))
        result = StateVariableFilter(self.sample_rate, 800, resonance=2).process(
            self.signal, mix=(weights, 0, 1 - weights))
        np.testing.assert_allclose(result, weights * low + (1 - weights) * high, atol=1e-12)

    def test_linear_ladder_matches_closed_loop_transfer_function(self):
        cutoff = 1000
        feedback = 2.8
        g = np.tan(np.pi * cutoff / self.sample_rate)
        coefficient = g / (1 + g)
        b = np.polynomial.polynomial.polypow([coefficient, coefficient], 4)
        a = np.polynomial.polynomial.polypow([1, 2 * coefficient - 1], 4)
        expected = lfilter(b, a + feedback * b, self.signal)
        model = LadderFilter(self.sample_rate, cutoff, resonance=feedback)
        np.testing.assert_allclose(model.process(self.signal), expected, atol=1e-12)

    def test_ladder_nonlinear_feedback_against_root_solver(self):
        state = np.zeros(4)
        expected = []
        drive = np.linspace(0.1, 4, len(self.signal))
        for x, cutoff, feedback, d in zip(self.signal, self.cutoff, self.resonance, drive):
            g = np.tan(np.pi * cutoff / self.sample_rate)
            g /= 1 + g
            # Solve for the summing node by evaluating the entire ladder.
            def stages(value):
                outputs = []
                for memory in state:
                    value = g * value + (1 - g) * memory
                    outputs.append(value)
                return np.array(outputs)

            def residual(value):
                final = stages(value)[-1]
                return value - np.tanh(d * (x - feedback * final)) / d

            root = brentq(residual, -1 / d, 1 / d, xtol=1e-14)
            outputs = stages(root)
            expected.append(outputs[-1])
            state = 2 * outputs - state
        model = LadderFilter(self.sample_rate)
        controls = {'cutoff': self.cutoff, 'resonance': self.resonance, 'drive': drive}
        np.testing.assert_allclose(model.process(self.signal, **controls), expected, atol=1e-11)
        model.reset()
        self.check_blocks(model, controls)

    def test_cascade_state_and_rollback(self):
        model = FilterCascade(SOSFilter.butterworth(self.sample_rate, 350, mode='highpass'),
                              StateVariableFilter(self.sample_rate))
        controls = [{}, {'cutoff': self.cutoff, 'resonance': self.resonance}]
        expected = model.process(self.signal, controls=controls)
        model.reset()
        with self.assertRaises(ValueError):
            model.process(self.signal[:20], controls=[{}, {'cutoff': -1}])
        result = []
        for start, stop in ((0, 20), (20, 512)):
            result.append(model.process(self.signal[start:stop], controls=[{}, {
                'cutoff': self.cutoff[start:stop], 'resonance': self.resonance[start:stop]}]))
        np.testing.assert_allclose(np.concatenate(result), expected, atol=1e-12)
        model.reset()
        np.testing.assert_allclose(model.process(self.signal, controls=controls), expected, atol=1e-12)

    def test_python_and_compiled_kernels_agree(self):
        source = Path(__file__).resolve().parents[1] / 'hcm/signal/_filter_kernels.py'
        spec = importlib.util.spec_from_file_location('python_filter_kernels', source)
        fallback = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fallback)
        for model, controls in [
            (StateVariableFilter(self.sample_rate, mode='allpass'),
             {'cutoff': self.cutoff, 'resonance': self.resonance}),
            (LadderFilter(self.sample_rate, drive=2),
             {'cutoff': self.cutoff, 'resonance': self.resonance}),
        ]:
            expected = model.process(self.signal, **controls)
            model.reset()
            with patch('hcm.signal.filter._filter_kernels', fallback):
                actual = model.process(self.signal, **controls)
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_synth_accepts_filter_models(self):
        gate = np.r_[np.ones(400), np.zeros(400)]
        for model in [SOSFilter.butterworth(self.sample_rate, 1000),
                      StateVariableFilter(self.sample_rate),
                      LadderFilter(self.sample_rate, resonance=3, drive=1),
                      FilterCascade(StateVariableFilter(self.sample_rate),
                                    SOSFilter.butterworth(self.sample_rate, 1000))]:
            with self.subTest(model=type(model).__name__):
                result = subtractive(220, gate, self.sample_rate, filter_model=model, release=0.02)
                self.assertEqual(result.shape, gate.shape)
                self.assertTrue(np.all(np.isfinite(result)))
                self.assertGreater(np.max(np.abs(result)), 0.01)
                self.assertEqual(result[-1], 0)


if __name__ == '__main__':
    unittest.main()
