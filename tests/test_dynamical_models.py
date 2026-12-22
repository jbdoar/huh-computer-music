import unittest

import numpy as np

from Demos.bifurcation_etude import render
from hcm.dynamical import (Chua, DiscreteMap, HenonMap, Kuramoto, LogisticMap,
                           Lorenz, ODE, OrnsteinUhlenbeck, Rossler, TentMap, VanDerPol)
from hcm.modulation import ArraySource, LFO, MapRange, Quantize, RandomWalk, SignalBlock
from hcm.patch import Patch
from hcm.polyphony import PolyphonicSynth


class DynamicalModelTests(unittest.TestCase):
    def test_generic_map_modulates_parameter_on_ticks(self):
        # Tick zero emits the initial state; subsequent ticks use the parameter
        # sampled on that tick. Audio samples in between retain the last state.
        increments = ArraySource(np.arange(10), rate=10)
        model = DiscreteMap(lambda state, increment: state + increment, 0,
                            parameters={'increment': increments}, rate=3, names=('value',))
        expected = np.repeat([0., 4., 11.], [4, 3, 3])
        np.testing.assert_array_equal(model.value.process(10, 10), expected)
        model.reset()
        blocks = [model.value.process(count, 10) for count in (1, 1, 2, 3, 3)]
        np.testing.assert_array_equal(np.concatenate(blocks), expected)

    def test_generic_time_dependent_ode(self):
        model = ODE(lambda t, state: t, 0., rate=20, speed=2, names=('value',))
        simulation_time = np.arange(25) * 2/20
        np.testing.assert_allclose(model.value.process(25, 20), simulation_time**2/2, atol=1e-12)
        self.assertAlmostEqual(model.simulation_time, simulation_time[-1])

    def test_bifurcation_parameter_signal(self):
        r = [2.8, 3.1, 3.4, 3.6, 3.9]
        source = ArraySource(r, rate=8)
        model = LogisticMap(rate=8, r=source)
        x = [0.2]
        for parameter in r[1:]:
            x.append(parameter*x[-1]*(1-x[-1]))
        block = SignalBlock(len(r), 8)
        np.testing.assert_allclose(block.evaluate(source), r)
        np.testing.assert_allclose(block.evaluate(model), np.asarray(x)*2-1)
        self.assertEqual(source.process(1, 8)[0], r[-1])
        model.reset()
        np.testing.assert_allclose(model.process(len(r), 8), np.asarray(x)*2-1)

    def test_model_parameter_sources_advance_between_ticks(self):
        lfo = LFO(1)
        model = Lorenz(rate=2, rho=MapRange(lfo, 20, 35))
        model.process(3, 10)
        model.process(1, 10)  # No new Lorenz tick, but its modulator advances.
        reference = LFO(1)
        reference.process(4, 10)
        np.testing.assert_allclose(lfo.process(1, 10), reference.process(1, 10))

    def test_named_models_and_modulated_parameters_are_block_invariant(self):
        models = [Lorenz(rho=MapRange(LFO(0.5), 20, 35)), Rossler(), Chua(), VanDerPol(),
                  Kuramoto(coupling=MapRange(LFO(1), 0, 2)), HenonMap(), TentMap(),
                  LogisticMap(r=MapRange(LFO(0.5), 2.8, 3.99)),
                  OrnsteinUhlenbeck(theta=MapRange(LFO(1), 0, 2), seed=3),
                  RandomWalk(diffusion=MapRange(LFO(1), 0, 1), seed=3),
                  LFO(rate=MapRange(LFO(0.5), 0.5, 2))]
        for model in models:
            with self.subTest(model=type(model).__name__):
                whole = model.process(1600, 8000)
                model.reset()
                blocks = [model.process(count, 8000) for count in (15, 1, 512, 0, 1072)]
                np.testing.assert_allclose(np.concatenate(blocks), whole, atol=1e-13)

    def test_ornstein_uhlenbeck_deterministic_mean_reversion(self):
        model = OrnsteinUhlenbeck(rate=10, mean=2, theta=3, diffusion=0, initial=0, seed=1)
        expected = 2*(1-np.exp(-3*np.arange(11)/10))
        np.testing.assert_allclose(model.process(11, 10), expected, atol=1e-13)

    def test_kuramoto_synchronized_channels(self):
        model = Kuramoto(frequencies=(1., 1., 1.), initial_state=(0., 0., 0.), rate=100)
        block = SignalBlock(30, 100)
        np.testing.assert_allclose(block.evaluate(model.order), 1, atol=1e-14)
        expected = np.sin(2*np.pi*np.arange(30)/100)
        np.testing.assert_allclose(block.evaluate(model.oscillators[1]), expected, atol=1e-13)

    def test_editing_model_parameter_signal_and_cycle_rejection(self):
        model = Lorenz(rate=200)
        patch = Patch(PolyphonicSynth(8000, max_voices=2))
        patch.route('cutoff', MapRange(model.x, 200, 2000))
        patch.sequence('line', Quantize(model.y, 'D Dorian'))
        patch.process(100)
        previous = model.state
        control = MapRange(LFO(1), 15, 35)
        patch.set_source(model, rho=control)
        np.testing.assert_array_equal(model.state, previous)
        patch.process(100)
        with self.assertRaisesRegex(ValueError, 'cycle'):
            patch.set_source(model, rho=MapRange(model.x, 15, 35))
        self.assertIs(model.rho, control)
        patch.process(100)

    def test_invalid_modulated_model_parameter_rolls_back(self):
        r = ArraySource([3.8, 5], rate=8)
        model = LogisticMap(rate=8, r=r)
        with self.assertRaises(ValueError):
            model.process(2, 8)
        self.assertEqual(model.state[0], 0.2)
        self.assertEqual(r.process(1, 8)[0], 3.8)

    def test_bifurcation_etude_is_block_invariant(self):
        small = render(1.5, 8000, block_size=73)
        large = render(1.5, 8000, block_size=512)
        np.testing.assert_allclose(small, large, atol=1e-13)
        self.assertGreater(np.max(np.abs(small)), 0.1)
        np.testing.assert_array_equal(small[-1], 0)


if __name__ == '__main__':
    unittest.main()
