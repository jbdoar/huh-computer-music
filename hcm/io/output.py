"""Audio and WAV sinks for sequentially generated sample blocks."""

import numpy as np

from .live import _sounddevice
from .wav import wav_write


class AudioOutput:
    """A blocking mono or multichannel PortAudio sink."""

    def __init__(self, channels=1, sample_rate=8000, period_length_sec=1):
        self.channels = channels
        self.sample_rate = sample_rate
        self.block_size = round(period_length_sec * sample_rate)
        self.stream = None

    def start(self):
        if self.stream is None:
            stream = _sounddevice().OutputStream(channels=self.channels,
                                                 samplerate=self.sample_rate,
                                                 blocksize=self.block_size, dtype='float32')
            try:
                stream.start()
            except Exception:
                stream.close()
                raise
            self.stream = stream
        return self

    def on_next(self, value):
        if self.stream is None:
            raise RuntimeError("start the audio output before writing samples")
        value = np.asarray(value, dtype=np.float32)
        if value.ndim == 1:
            value = np.repeat(value[:, None], self.channels, axis=1)
        if value.ndim != 2 or value.shape[1] != self.channels or not np.all(np.isfinite(value)):
            raise ValueError("audio must be finite and match the output channel count")
        self.stream.write(np.ascontiguousarray(np.clip(value, -1, 1)))

    def stop(self):
        stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

    def on_completed(self):
        self.stop()

    def on_error(self, error):
        self.stop()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()


class WavFileOutput:
    """Collect sequential audio blocks and write them to a WAV file."""

    def __init__(self, filename, sample_rate=8000):
        self.filename = filename
        self.sample_rate = sample_rate
        self._blocks = []

    @property
    def cache(self):
        return np.concatenate(self._blocks, axis=0) if self._blocks else None

    def on_next(self, value):
        self._blocks.append(np.array(value, copy=True))

    def on_completed(self):
        pass

    def on_error(self, error):
        raise error

    def write_wav(self):
        if not self._blocks:
            raise ValueError("no audio has been supplied")
        return wav_write(self.filename, self.sample_rate, self.cache)
