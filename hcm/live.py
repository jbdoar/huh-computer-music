"""Interactive Python live coding with HCM's polyphonic synthesizer."""

import argparse
import code

from hcm.io.live import LiveAudio, output_devices
from hcm.modulation import (
    ArraySource, Chua, Clip, DiscreteMap, HenonMap, Hold, Kuramoto, LFO,
    LogisticMap, Lorenz, MapRange, Noise, ODE, OrnsteinUhlenbeck, Quantize,
    RandomWalk, Rossler, TentMap, VanDerPol, XarraySource,
)
from hcm.patch import Patch
from hcm.polyphony import PolyphonicSynth
from hcm.signal.filter import LadderFilter, StateVariableFilter
from hcm.synth import SubtractiveVoice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-rate', type=int, default=44100)
    parser.add_argument('--block-size', type=int, default=512)
    parser.add_argument('--voices', type=int, default=8)
    parser.add_argument('--device', help='PortAudio device index or name')
    parser.add_argument('--filter', choices=('ladder', 'svf'), default='ladder')
    parser.add_argument('--tempo', type=float, default=120)
    parser.add_argument('--list-devices', action='store_true')
    args = parser.parse_args()

    if args.list_devices:
        try:
            devices = output_devices()
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")
        if not devices:
            print('No audio output devices found.')
        for index, info in devices:
            print(f"{index}: {info['name']} ({info['max_output_channels']} output channels)")
        return

    device = int(args.device) if args.device is not None and args.device.isdecimal() else args.device

    def voice_factory(sample_rate):
        if args.filter == 'ladder':
            model = LadderFilter(sample_rate, cutoff=1200, resonance=2.5, drive=0.7)
        else:
            model = StateVariableFilter(sample_rate, cutoff=1200, resonance=1.5)
        return SubtractiveVoice(sample_rate, filter_model=model)

    instrument = Patch(PolyphonicSynth(args.sample_rate, max_voices=args.voices,
                                      voice_factory=voice_factory), tempo=args.tempo)
    try:
        with LiveAudio(instrument, block_size=args.block_size, device=device) as audio:
            namespace = {
                'on': audio.note_on, 'off': audio.note_off, 'all_off': audio.all_notes_off,
                'chord': audio.chord,
                'patch': audio.set_patch, 'panic': audio.panic, 'audio': audio,
                'route': audio.route, 'unroute': audio.unroute, 'edit': audio.set_source,
                'tempo': audio.set_tempo, 'seq': audio.sequence, 'stop_seq': audio.stop_sequence,
                'schedule': audio.schedule_note, 'position': audio.position,
                'Lorenz': Lorenz, 'LogisticMap': LogisticMap, 'LFO': LFO,
                'Noise': Noise, 'RandomWalk': RandomWalk,
                'ArraySource': ArraySource, 'MapRange': MapRange, 'Quantize': Quantize, 'Hold': Hold, 'Clip': Clip,
                'ODE': ODE, 'DiscreteMap': DiscreteMap, 'Rossler': Rossler,
                'Chua': Chua, 'VanDerPol': VanDerPol, 'Kuramoto': Kuramoto,
                'HenonMap': HenonMap, 'TentMap': TentMap, 'OrnsteinUhlenbeck': OrnsteinUhlenbeck,
                'XarraySource': XarraySource,
            }
            code.interact(banner=(
                "HCM live coding\n"
                "  chord('C4', 'E4', 'G4'); on('C3', pan=-0.4)\n"
                "  patch(cutoff=700, resonance=3)\n"
                "  chaos = Lorenz(); route('cutoff', MapRange(chaos.y, 200, 3000))\n"
                "  seq('melody', Quantize(chaos.x, 'D Dorian'), every='eighth')\n"
                "  edit(chaos, speed=2); tempo(100); stop_seq('melody')\n"
                "  edit(chaos, rho=MapRange(LFO(0.05), 10, 45))\n"
                "  off('C4'); all_off(); panic()\n"
                "  Ctrl-D or exit() closes audio output."
            ), local=namespace, exitmsg='Audio output closed.')
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == '__main__':
    main()
