"""Optional PortAudio output with block-boundary live synthesis commands."""

from concurrent.futures import Future, TimeoutError
from queue import Empty, SimpleQueue
from threading import Lock

import numpy as np

from hcm.signal.signal import _sample_count


def _sounddevice():
    try:
        import sounddevice
    except ImportError as error:
        raise RuntimeError("install HCM's live extra to use audio output: pip install 'huh-computer-music[live]'") from error
    except OSError as error:
        raise RuntimeError(f"could not load PortAudio: {error}") from error
    return sounddevice


def output_devices():
    """Return the PortAudio devices with at least one output channel."""
    backend = _sounddevice()
    try:
        return [(i, info) for i, info in enumerate(backend.query_devices())
                if info['max_output_channels'] > 0]
    except backend.PortAudioError as error:
        raise RuntimeError(f"could not enumerate audio devices: {error}") from error


class LiveAudio:
    """Run a PolyphonicSynth on a stereo audio device.

    Note and patch commands are delivered to the renderer at the beginning
    of an audio block. The caller waits for acknowledgement, so command
    errors are reported to the caller while the stream keeps running. Use
    these methods for edits while the stream owns the instrument.
    """

    def __init__(self, instrument, *, block_size=512, device=None,
                 latency='low', command_timeout=2.0):
        self.instrument = instrument
        self.block_size = _sample_count(block_size)
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        if not np.isfinite(command_timeout) or command_timeout <= 0:
            raise ValueError("command_timeout must be positive and finite")
        self.device = device
        self.latency = latency
        self.command_timeout = command_timeout
        self._commands = SimpleQueue()
        self._lock = Lock()
        self._stream = None
        self._backend = None
        self._callback_error = None
        self.blocks_rendered = 0
        self.output_underflows = 0
        self.clipped_samples = 0

    @property
    def active(self):
        """Whether the hardware stream is running."""
        stream = self._stream
        return stream is not None and stream.active

    @property
    def callback_error(self):
        """The last fatal rendering error, if any."""
        return self._callback_error

    def _finish_pending(self, error):
        while True:
            try:
                future, _, _, _ = self._commands.get_nowait()
            except Empty:
                return
            if future.set_running_or_notify_cancel():
                future.set_exception(error)

    def _callback(self, outdata, frames, time_info, status):
        if status.output_underflow:
            self.output_underflows += 1
        try:
            # Process the commands present at block start. A new command can
            # wait until the following audio block, keeping this drain bounded.
            for _ in range(self._commands.qsize()):
                try:
                    future, method, args, kwargs = self._commands.get_nowait()
                except Empty:
                    break
                if future.set_running_or_notify_cancel():
                    try:
                        result = method(*args, **kwargs)
                    except Exception as error:
                        future.set_exception(error)
                    else:
                        future.set_result(result)
            block = self.instrument.process(frames)
            if block.shape != outdata.shape or not np.all(np.isfinite(block)):
                raise ValueError("instrument must produce a finite stereo audio block")
            self.clipped_samples += int(np.count_nonzero(np.abs(block) > 1))
            np.clip(block, -1, 1, out=outdata)
            self.blocks_rendered += 1
        except Exception as error:
            outdata.fill(0)
            self._callback_error = error
            self._finish_pending(error)
            raise self._backend.CallbackAbort from error

    def start(self):
        """Open and start the output stream. Return self for context-manager use."""
        with self._lock:
            if self._stream is not None:
                if self._stream.active:
                    return self
                raise RuntimeError("close the stopped stream before starting again")
            self._backend = _sounddevice()
            self._callback_error = None
            self.blocks_rendered = self.output_underflows = self.clipped_samples = 0
            try:
                stream = self._backend.OutputStream(
                    samplerate=self.instrument.sample_rate, blocksize=self.block_size,
                    channels=2, dtype='float32', device=self.device, latency=self.latency,
                    callback=self._callback,
                )
            except self._backend.PortAudioError as error:
                raise RuntimeError(f"could not open audio output: {error}") from error
            self._stream = stream
            try:
                stream.start()
            except Exception as error:
                self._stream = None
                stream.close()
                if isinstance(error, self._backend.PortAudioError):
                    raise RuntimeError(f"could not start audio output: {error}") from error
                raise
        return self

    def stop(self):
        """Stop and close audio output, clear queued commands and silence the instrument."""
        with self._lock:
            stream = self._stream
            self._stream = None
            try:
                if stream is not None:
                    try:
                        stream.stop()
                    finally:
                        stream.close()
            finally:
                self._finish_pending(RuntimeError("audio stream stopped"))
                self.instrument.reset()

    def _submit(self, method, *args, **kwargs):
        future = Future()
        with self._lock:
            if self._callback_error is not None:
                raise RuntimeError("audio rendering failed") from self._callback_error
            if not self.active:
                raise RuntimeError("start the audio stream before submitting commands")
            self._commands.put((future, method, args, kwargs))
        try:
            return future.result(timeout=self.command_timeout)
        except TimeoutError:
            future.cancel()
            if self._callback_error is not None:
                raise RuntimeError("audio rendering failed") from self._callback_error
            raise

    def note_on(self, note, frequency=None, *, velocity=1.0, pan=0.0):
        return self._submit(self.instrument.note_on, note, frequency, velocity=velocity, pan=pan)

    def note_off(self, note):
        return self._submit(self.instrument.note_off, note)

    def chord(self, *notes, velocity=1.0, pan=0.0):
        return self._submit(self.instrument.chord, *notes, velocity=velocity, pan=pan)

    def all_notes_off(self):
        return self._submit(self.instrument.all_notes_off)

    def set_patch(self, **parameters):
        return self._submit(self.instrument.set_patch, **parameters)

    def route(self, target, source):
        """Connect a modulation source when the instrument is a Patch."""
        return self._submit(self.instrument.route, target, source)

    def unroute(self, target):
        return self._submit(self.instrument.unroute, target)

    def set_source(self, source, **parameters):
        return self._submit(self.instrument.set_source, source, **parameters)

    def set_tempo(self, tempo):
        return self._submit(self.instrument.set_tempo, tempo)

    def position(self):
        return self._submit(self.instrument.position)

    def sequence(self, name, pitch, **parameters):
        return self._submit(self.instrument.sequence, name, pitch, **parameters)

    def stop_sequence(self, name):
        return self._submit(self.instrument.stop_sequence, name)

    def schedule_note(self, note, beat, duration, **parameters):
        return self._submit(self.instrument.schedule_note, note, beat, duration, **parameters)

    def panic(self):
        """Immediately clear all voices and cancel any running sequences."""
        return self._submit(getattr(self.instrument, 'panic', self.instrument.reset))

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()
