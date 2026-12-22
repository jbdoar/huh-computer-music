"""Musical constants from the original flat HCM API."""

from .chords import triads as TRIADS, sevenths as SEVENTHS
from .keys import keys as KEYS
from .notes import notes as NOTES

DURATIONS = {'whole': -2, 'half': -1, 'quarter': 0, 'eighth': 1, 'sixteenth': 2}
