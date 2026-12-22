import importlib.util
import unittest

import numpy as np

from hcm.io.xarray import XarraySource
from hcm.modulation import SignalBlock


_HAS_XARRAY = importlib.util.find_spec('xarray') is not None
if _HAS_XARRAY:
    import xarray as xr


@unittest.skipUnless(_HAS_XARRAY, 'requires optional xarray data support')
class XarraySourceTests(unittest.TestCase):
    def test_irregular_datetime_coordinates(self):
        dates = np.array(['2024-01-01T00', '2024-01-01T01', '2024-01-01T04'], dtype='datetime64[h]')
        data = xr.DataArray([0., 10, 40], dims='time', coords={'time': dates}, attrs={'units': 'degC'})
        source = XarraySource(data, duration=4)
        self.assertEqual(source.coordinate_units, 'seconds')
        self.assertEqual(source.coordinate_span, 14400)
        self.assertEqual(source.data.attrs['units'], 'degC')
        np.testing.assert_allclose(source.process(6, 1), [0, 10, 20, 30, 40, 40])
        source.reset()
        np.testing.assert_allclose(np.r_[source.process(2, 1), source.process(4, 1)], [0, 10, 20, 30, 40, 40])
        hold = XarraySource(data, time_scale=3600, interpolation='hold')
        np.testing.assert_array_equal(hold.process(5, 1), [0, 10, 10, 10, 40])

    def test_numeric_coordinates_loop_and_block_invariance(self):
        data = xr.DataArray([0., 1, 4], dims='distance', coords={'distance': [10, 12, 18]})
        source = XarraySource(data, dim='distance', time_scale=2, loop=True)
        expected = [0, 1, 2, 3, 0, 1, 2, 3, 0]
        np.testing.assert_allclose(source.process(len(expected), 1), expected)
        source.reset()
        np.testing.assert_allclose(np.r_[source.process(3, 1), source.process(6, 1)], expected)

    def test_labeled_channels_share_playback_clock(self):
        data = xr.DataArray(np.array([[[0, 10], [100, 110]], [[2, 12], [102, 112]], [[4, 14], [104, 114]]]),
                            dims=('time', 'lat', 'lon'), coords={'time': [0, 2, 4], 'lat': [40, 45], 'lon': [-120, -115]},
                            attrs={'units': 'K'})
        source = XarraySource(data, duration=4)
        west = source.channel(lat=40, lon=-120)
        east = source.channel(lat=44, lon=-116, method='nearest')
        block = SignalBlock(3, 1)
        np.testing.assert_allclose(block.mono(west), [0, 1, 2])
        np.testing.assert_allclose(block.mono(east), [110, 111, 112])
        self.assertEqual(east.data.lat.item(), 45)
        self.assertEqual(east.data.attrs['units'], 'K')
        np.testing.assert_allclose(west.process(2, 1), [3, 4])
        east.reset()
        np.testing.assert_allclose(west.process(1, 1), [0])
        with self.assertRaises(ValueError):
            source.channel(lat=40)

    def test_dataset_selection_and_missing_policy(self):
        data = xr.Dataset({'temperature': (('time', 'site'), [[0, 1], [np.nan, 3], [6, 5]]),
                           'pressure': ('time', [1000, 1001, 1002])},
                          coords={'time': [0, 1, 3], 'site': ['west', 'east']})
        with self.assertRaises(ValueError):
            XarraySource(data)
        with self.assertRaises(ValueError):
            XarraySource(data, variable='temperature')
        selected = XarraySource(data, variable='temperature', selection={'site': 'west'}, missing='interpolate')
        np.testing.assert_allclose(selected.process(4, 1), [0, 2, 4, 6])
        with self.assertRaises(ValueError):
            XarraySource(data.assign(temperature=data.temperature * np.nan), variable='temperature', missing='interpolate')

    def test_invalid_or_long_timeline(self):
        for coordinates in ([0, 0], [1, 0], [0, np.nan]):
            with self.subTest(coordinates=coordinates), self.assertRaises(ValueError):
                XarraySource(xr.DataArray([1, 2], dims='time', coords={'time': coordinates}))
        dates = np.array(['1700-01-01', '2200-01-01'], dtype='datetime64[ns]')
        source = XarraySource(xr.DataArray([0., 1], dims='time', coords={'time': dates}), duration=2)
        np.testing.assert_allclose(source.process(3, 1), [0, 0.5, 1])

    @unittest.skipUnless(importlib.util.find_spec('cftime'), 'requires cftime')
    def test_cftime_calendar(self):
        import cftime
        data = xr.DataArray([0., 30], dims='time', coords={'time': [cftime.Datetime360Day(2000, 1, 1),
                                                                  cftime.Datetime360Day(2000, 2, 1)]})
        source = XarraySource(data, time_scale=86400)
        self.assertEqual(source.coordinate_span, 30*86400)
        np.testing.assert_allclose(source.process(31, 1), np.arange(31))

    def test_weather_etude_block_invariance(self):
        from Demos.weather_etude import render
        data = xr.DataArray(np.array([[[265, 280], [270, 275]], [[270, 275], [280, 270]],
                                      [[280, 265], [275, 272]]]),
                            dims=('time', 'lat', 'lon'), coords={'time': [0, 1, 4], 'lat': [40, 45], 'lon': [240, 250]})
        options = dict(locations=((40,240),(40,250),(45,250)))
        a = render(data, duration=1.5, sample_rate=8000, block_size=127, **options)
        b = render(data, duration=1.5, sample_rate=8000, block_size=512, **options)
        np.testing.assert_allclose(a, b, atol=1e-13)
        self.assertEqual(a.shape[1], 2)
        self.assertGreater(np.max(np.abs(a)), 0.1)
        np.testing.assert_array_equal(a[-1], 0)


if __name__ == '__main__':
    unittest.main()
