import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from click.testing import CliRunner

import hcm
from hcm.dynamical.lorenz import lorenz
from hcm.io import AudioOutput, WavFileOutput, sample_reader
from hcm.signal.filter import LadderFilter
from hcm.ts import sample_and_hold


class OriginalApiTests(unittest.TestCase):
    def test_flat_api_preserves_sample_grid_and_phase_controls(self):
        t = hcm.time(1, sample_rate=4)
        np.testing.assert_array_equal(t, [0, .25, .5, .75])
        np.testing.assert_allclose(hcm.sine_wave(t, 1, phi=np.pi / 2, A=2),
                                   [2, 0, -2, 0], atol=1e-14)
        np.testing.assert_array_equal(hcm.square_wave(t, 1, d=.25), [1, -1, -1, -1])
        np.testing.assert_allclose(hcm.sawtooth_wave(t, 1, d=.5), [-1, 0, 1, 0])
        values = np.arange(4)
        np.testing.assert_array_equal(hcm.sample_and_hold(t, values, 2), [0, 0, 2, 2])
        np.testing.assert_array_equal(hcm.sample_and_hold(values, 4, 2),
                                      sample_and_hold(values, 4, 2))
        self.assertEqual(hcm.tempo_to_frequency(120), 2)
        self.assertEqual(hcm.NOTES['A4'], 440)

    def test_lorenz_argument_order_and_derivatives(self):
        t = hcm.time(.1, sample_rate=100)
        trajectory = hcm.lorenz(t, (1, 2, 3), 2, normalize_output=False)
        np.testing.assert_allclose(trajectory, lorenz(t, 2, initial_state=(1, 2, 3), normalize_output=False))
        derivatives = hcm.dlorenz(t, *trajectory, normalize_output=False)
        np.testing.assert_allclose([axis[0] for axis in derivatives], [10, 23, -6])
        self.assertIs(hcm.dynamical.lorenz.lorenz, lorenz)

    def test_gate_envelope_and_filter_wrappers(self):
        np.testing.assert_array_equal(hcm.gate([0, .5, 1]), [0, 1, 1])
        np.testing.assert_array_equal(hcm.amplifier([1, 2], 2, gain=3, bias=1), [7, 13])
        np.testing.assert_array_equal(hcm.envelope([1, 0], 1, 1, .5, 1, sample_rate=10), [0, 0])
        source = np.ones(1000)
        np.testing.assert_allclose(hcm.lowpass(source, 500, .5, 8000),
                                   LadderFilter(8000, 500, resonance=.5).process(source))
        highpass = hcm.highpass(source, 500, .5, 8000)
        self.assertTrue(np.all(np.isfinite(highpass)))
        self.assertLess(abs(highpass[-1]), 1e-10)

    def test_sampler_restarts_and_wave_output(self):
        np.testing.assert_array_equal(hcm.comparator([0, 1, 1, 0], .5), [0, 1, 1, 0])
        np.testing.assert_array_equal(hcm.trigger([0, 1, 1, 0], .5), [0, 1, 0, 1])
        np.testing.assert_array_equal(hcm.sampler([1, 2, 3, 4], [1, 0, 1, 0, 0, 0]),
                                      [1, 2, 1, 2, 3, 4])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.wav'
            sink = WavFileOutput(path, 8000)
            sink.on_next(np.array([0., -2.], dtype=np.float32))
            sink.on_next(np.array([1.], dtype=np.float32))
            sink.write_wav()
            np.testing.assert_allclose(sample_reader(path), [0, -1, .5])

    def test_bish_pipeline_preserves_phase_and_hold_across_blocks(self):
        runner = CliRunner()

        def render(interval, count):
            commands = ['period', '-i', str(interval), '--count', str(count), 'ts', '-r', '8000',
                        'osc', '-f', '5', 'qf', '-b', '1100', '-d', 'sixteenth',
                        'sm', '-k', 'Minor', 'vco', 'mul', '-c', '.05', 'sp']
            with patch('hcm.bish.AudioOutput') as output:
                result = runner.invoke(hcm.cli, commands)
            self.assertEqual(result.exit_code, 0, result.output)
            calls = output.return_value.__enter__.return_value.on_next.call_args_list
            self.assertEqual(len(calls), count)
            return np.concatenate([call.args[0] for call in calls])

        np.testing.assert_allclose(render(23, 3), render(69, 1), atol=1e-12)

    def test_audio_sink_clips_and_closes(self):
        with patch('hcm.io.output._sounddevice') as backend:
            with AudioOutput(channels=2) as output:
                output.on_next([2., -2., .5])
            stream = backend.return_value.OutputStream.return_value
            np.testing.assert_array_equal(stream.write.call_args.args[0],
                                          [[1, 1], [-1, -1], [.5, .5]])
            stream.stop.assert_called_once()
            stream.close.assert_called_once()
