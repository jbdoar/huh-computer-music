"""The original chained sound-synthesis command line, backed by HCM blocks."""

from dataclasses import dataclass
from itertools import chain, count, islice

import click
import numpy as np

from hcm.io import AudioOutput
from hcm.music import DURATIONS, KEYS, frequency_map, scale_constructor, tempo_to_frequency
from hcm.signal.control import _tick_indices
from hcm.signal.osc.oscillator import sine, square, triangle
from hcm.signal.vco import Oscillator


WAVES = {'sine': sine, 'triangle': triangle, 'square': square}


class AliasedGroup(click.Group):
    """Accept unique command prefixes and abbreviations such as ts and vco."""

    def get_command(self, ctx, cmd_name):
        command = super().get_command(ctx, cmd_name)
        if command is not None:
            return command
        matches = [name for name in self.list_commands(ctx)
                   if name.startswith(cmd_name) or ''.join(part[0] for part in name.split('-')) == cmd_name]
        if len(matches) == 1:
            return super().get_command(ctx, matches[0])
        if matches:
            ctx.fail(f"Too many matches: {', '.join(matches)}")
        return None


@dataclass(frozen=True)
class _Period:
    index: int
    milliseconds: int


@dataclass(frozen=True)
class _Block:
    samples: np.ndarray
    sample_rate: int


def _require_block(value):
    if not isinstance(value, _Block):
        raise click.UsageError("use time-series before processing audio samples")
    return value


def _transform(operation):
    def process(blocks):
        for item in blocks:
            block = _require_block(item)
            yield _Block(operation(block.samples), block.sample_rate)
    return process


@click.group(chain=True, cls=AliasedGroup)
def cli():
    """Generate sound by chaining commands. Press Ctrl-C to stop playback."""


@cli.result_callback()
def process_commands(processors):
    blocks = iter(())
    try:
        for processor in processors:
            blocks = processor(blocks)
        for _ in blocks:
            pass
    except (ValueError, RuntimeError, OSError) as error:
        raise click.ClickException(str(error)) from error
    finally:
        if hasattr(blocks, 'close'):
            blocks.close()


@cli.command('period')
@click.option('-i', '--interval', type=click.IntRange(min=1), default=1000,
              help='Block duration in milliseconds.')
@click.option('--count', 'block_count', type=click.IntRange(min=1),
              help='Stop after this many blocks.')
def period_cmd(interval, block_count):
    """Generate a sequence of equally spaced periods."""
    def process(blocks):
        yield from (_Period(index, interval) for index in islice(count(), block_count))
    return process


@cli.command('time-series')
@click.option('-r', '--sample-rate', type=click.IntRange(min=1), default=8000)
def ts_cmd(sample_rate):
    """Convert periods to consecutive sample times in seconds."""
    def process(periods):
        for period in periods:
            if not isinstance(period, _Period):
                raise click.UsageError("time-series expects a period stream")
            start = round(period.index * period.milliseconds * sample_rate / 1000)
            stop = round((period.index + 1) * period.milliseconds * sample_rate / 1000)
            if stop > start:
                yield _Block(np.arange(start, stop) / sample_rate, sample_rate)
    return process


@cli.command('trace')
def trace_cmd():
    """Print each block and pass it along the pipeline."""
    def process(blocks):
        for block in blocks:
            click.echo(block.samples if isinstance(block, _Block) else block.index)
            yield block
    return process


@cli.command('speaker')
@click.option('-c', '--channels', type=click.IntRange(min=1), default=1)
def speaker_cmd(channels):
    """Play audio through the default output device (requires the live extra)."""
    def process(blocks):
        first = next(blocks, None)
        if first is None:
            return
        first = _require_block(first)
        with AudioOutput(channels, first.sample_rate, period_length_sec=0) as output:
            for item in chain((first,), blocks):
                block = _require_block(item)
                output.on_next(block.samples)
                yield block
    return process


@cli.command('oscillate')
@click.option('-w', '--wave', type=click.Choice(list(WAVES)), default='sine')
@click.option('-f', '--frequency', type=float, default=1.0)
def osc_cmd(wave, frequency):
    """Convert sample times into a waveform at the given frequency."""
    return _transform(lambda times: WAVES[wave](times, frequency))


@cli.command('add')
@click.option('-c', '--constant', type=float, default=0)
def add_cmd(constant):
    """Add a constant to the signal."""
    return _transform(lambda samples: samples + constant)


@cli.command('multiply')
@click.option('-c', '--constant', type=float, default=1)
def mult_cmd(constant):
    """Multiply the signal by a constant."""
    return _transform(lambda samples: samples * constant)


@cli.command('quantize-frequency')
@click.option('-b', '--bpm', type=click.FloatRange(min=0, min_open=True), default=150)
@click.option('-d', '--note-duration', type=click.Choice(list(DURATIONS)), default='quarter')
def quantize_cmd(bpm, note_duration):
    """Sample and hold the control signal at a musical subdivision."""
    rate = tempo_to_frequency(bpm, note_duration)

    def process(blocks):
        position, previous_tick, previous_value = 0, -1, 0.0
        for item in blocks:
            block = _require_block(item)
            values = block.samples
            if rate > block.sample_rate:
                raise ValueError("hold rate cannot exceed sample rate")
            ticks = _tick_indices(position, len(values), rate, block.sample_rate)
            starts = np.diff(ticks, prepend=previous_tick) != 0
            indices = np.maximum.accumulate(np.where(starts, np.arange(len(values)), -1))
            held = np.where(indices < 0, previous_value, values[np.maximum(indices, 0)])
            position += len(values)
            previous_tick, previous_value = ticks[-1], held[-1]
            yield _Block(held, block.sample_rate)
    return process


@cli.command('scale-map')
@click.option('-f', '--freq-start', type=click.FloatRange(min=0, min_open=True), default=261.63)
@click.option('-k', '--key', type=click.Choice(list(KEYS)), default='Chromatic')
@click.option('-n', '--num-octaves', type=click.IntRange(min=1), default=2)
def scale_map_cmd(freq_start, key, num_octaves):
    """Map a bipolar control signal onto a musical scale."""
    scale = scale_constructor(freq_start, KEYS[key], num_octaves)
    return _transform(lambda samples: frequency_map(samples, scale))


@cli.command('voltage-controlled-oscillator')
@click.option('-w', '--wave', type=click.Choice(list(WAVES)), default='sine')
def vco_cmd(wave):
    """Synthesize a waveform from a frequency signal, retaining phase."""
    def process(blocks):
        oscillator = None
        for item in blocks:
            block = _require_block(item)
            if oscillator is None:
                oscillator = Oscillator(block.sample_rate, waveform=WAVES[wave], oversample=4)
            yield _Block(oscillator.process(len(block.samples), frequency=block.samples), block.sample_rate)
    return process


if __name__ == '__main__':
    cli()
