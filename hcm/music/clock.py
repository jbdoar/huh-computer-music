"""A musical clock whose beat position follows the rendered sample count."""

from fractions import Fraction

from hcm.music.music import tempo_to_frequency
from hcm.signal.signal import _sample_count


def beat_fraction(value):
    """Represent a beat or duration as a rational number."""
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError("beat must be a finite number") from error


def subdivision_beats(value):
    """Return the number of quarter-note beats in a subdivision."""
    if isinstance(value, str):
        return beat_fraction(1 / tempo_to_frequency(60, value))
    result = beat_fraction(value)
    if result <= 0:
        raise ValueError("subdivision must be positive")
    return result


class Clock:
    """Sample-based transport that preserves beat phase through tempo changes."""

    def __init__(self, sample_rate=44100, tempo=120):
        self.sample_rate = beat_fraction(sample_rate)
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.set_tempo(tempo)
        self.reset()

    @property
    def tempo(self):
        return float(self._tempo)

    @property
    def beat(self):
        """Current quarter-note beat as a fraction, starting at zero."""
        return self._beat

    @property
    def sample(self):
        return self._sample

    @property
    def beats_per_sample(self):
        return self._tempo / (60 * self.sample_rate)

    def set_tempo(self, tempo):
        tempo = beat_fraction(tempo)
        if tempo <= 0:
            raise ValueError("tempo must be positive")
        self._tempo = tempo

    def offset(self, beat):
        """Sample offset of the first sample at or after a target beat."""
        relative = (beat_fraction(beat) - self._beat) / self.beats_per_sample
        return max(0, -(-relative.numerator // relative.denominator))

    def next_grid(self, every):
        """The next beat on a grid, including the current beat if aligned."""
        step = subdivision_beats(every)
        relative = self._beat / step
        return (-(-relative.numerator // relative.denominator)) * step

    def advance(self, num_samples):
        count = _sample_count(num_samples)
        self._sample += count
        self._beat += count * self.beats_per_sample

    def reset(self):
        self._sample = 0
        self._beat = Fraction(0)
