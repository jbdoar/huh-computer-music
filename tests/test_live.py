from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

import numpy as np

from hcm.io.live import LiveAudio, output_devices
from hcm.modulation import LFO, Lorenz, MapRange, Quantize
from hcm.patch import Patch
from hcm.polyphony import PolyphonicSynth


class _FakeStream:
    def __init__(self, callback, blocksize, channels, **kwargs):
        self.callback = callback
        self.blocksize = blocksize
        self.channels = channels
        self.active = False
        self.finished = Event()
        self.closed = False
        self.thread = None
        self.last_block = None

    def start(self):
        self.active = True
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        status = type('Status', (), {'output_underflow': False})()
        try:
            while not self.finished.is_set():
                buffer = np.empty((self.blocksize, self.channels), dtype=np.float32)
                self.callback(buffer, self.blocksize, None, status)
                self.last_block = buffer
                self.finished.wait(0.001)
        except _FakeBackend.CallbackAbort:
            pass
        finally:
            self.active = False

    def stop(self):
        self.finished.set()
        self.thread.join(timeout=2)
        self.active = False

    def close(self):
        self.closed = True


class _FakeBackend:
    class CallbackAbort(Exception):
        pass

    class PortAudioError(Exception):
        pass

    def OutputStream(self, **kwargs):
        self.stream = _FakeStream(**kwargs)
        return self.stream

    def query_devices(self):
        return [{'name': 'input', 'max_output_channels': 0},
                {'name': 'output', 'max_output_channels': 2}]


def _wait_until(condition):
    deadline = time.monotonic() + 2
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.002)
    return condition()


class LiveTests(unittest.TestCase):
    def test_live_modulation_sequences_and_clock(self):
        model = Patch(PolyphonicSynth(8000, max_voices=2))
        chaos = Lorenz(speed=3)
        backend = _FakeBackend()
        with patch('hcm.io.live._sounddevice', return_value=backend):
            with LiveAudio(model, block_size=128) as live:
                live.route('cutoff', MapRange(chaos.y, 200, 3000))
                live.sequence('melody', Quantize(chaos.x, 'D Dorian'), every='sixteenth')
                parameter = MapRange(LFO(0.1), 20, 35)
                live.set_source(chaos, speed=2, rho=parameter)
                live.set_tempo(150)
                _, beat = live.position()
                live.schedule_note('D3', beat + 1, 0.5)
                self.assertEqual(chaos.speed, 2)
                self.assertIs(chaos.rho, parameter)
                self.assertEqual(model.clock.tempo, 150)
                self.assertEqual(model.sequences, ('melody',))
                live.panic()
                self.assertEqual(model.sequences, ())
                self.assertFalse(model.is_active)
                self.assertIsNone(live.callback_error)

    def test_commands_are_applied_in_audio_blocks(self):
        model = PolyphonicSynth(8000, max_voices=2, gain=100, attack=0, decay=0, sustain=1)
        backend = _FakeBackend()
        with patch('hcm.io.live._sounddevice', return_value=backend):
            self.assertEqual(output_devices(), [(1, {'name': 'output', 'max_output_channels': 2})])
            live = LiveAudio(model, block_size=128)
            with self.assertRaises(RuntimeError):
                live.note_on('C4')
            with live:
                self.assertEqual(live.chord('C4', 'E4'), (0, 1))
                live.set_patch(cutoff=700)
                with self.assertRaises(ValueError):
                    live.set_patch(cutoff=-1)
                self.assertTrue(live.active)
                self.assertEqual(model.active_notes, ('C4', 'E4'))
                self.assertTrue(_wait_until(lambda: live.clipped_samples > 0))
                self.assertLessEqual(np.max(np.abs(backend.stream.last_block)), 1)
                live.note_off('C4')
                self.assertEqual(model.active_notes, ('E4',))
                live.all_notes_off()
                live.panic()
                self.assertFalse(model.is_active)
                self.assertIsNone(live.callback_error)
            self.assertFalse(live.active)
            self.assertTrue(backend.stream.closed)
            self.assertFalse(model.is_active)

    def test_callback_failure_is_reported(self):
        model = PolyphonicSynth(8000, max_voices=1)
        backend = _FakeBackend()
        with patch('hcm.io.live._sounddevice', return_value=backend), \
             patch.object(model, 'process', side_effect=ValueError('bad render')):
            with LiveAudio(model, block_size=128) as live:
                self.assertTrue(_wait_until(lambda: live.callback_error is not None))
                with self.assertRaisesRegex(RuntimeError, 'audio rendering failed'):
                    live.note_on('C4')


if __name__ == '__main__':
    unittest.main()
