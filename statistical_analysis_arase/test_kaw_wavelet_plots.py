"""Check that the fixed-FAC plots use the saved pair conventions and coverage."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from module_handmade import kaw_wavelet_plots as plots


class TestCachedFixedFAC(TestCase):
    def test_pair_coi_gaps_amplitude_and_signed_flux(self):
        time = np.datetime64('2022-09-01T22:35') + np.array([0, 1, 6, 7], dtype='timedelta64[s]')
        freq = [.05, .2, 1.]
        coords = dict(time=time, freq=freq)
        fields = {}
        for prefix in plots.FIELDS:
            fields[f'{prefix}_cwt'] = (('time', 'freq'), np.full((4, 3), 16. if prefix.startswith('E') else 4.))
            fields[f'{prefix}_coi'] = ('time', np.full(4, .2 if prefix == 'E64_fac_x' else .05))
        fields['E64_fac_z_cwt'][1][1, 2] = np.nan
        for suffix, flux in [('exby', 3e-6), ('eybx', -1e-6)]:
            fields[f'EB64_wco_{suffix}'] = (('time', 'freq'), np.tile([.9, .5, .6], (4, 1)))
            fields[f'EB64_phase_{suffix}'] = (('time', 'freq'), np.full((4, 3), -135.))
            fields[f'EB64_Spara_{suffix}'] = (('time', 'freq'), np.full((4, 3), flux))
        # No SVD variables in this cache.
        cache = xr.Dataset(fields, coords=coords, attrs={'sampling_interval_sec': 1.})
        speed = xr.DataArray(np.full(4, 2e6), dims='time', coords={'time': time})
        window = time[0], time[-1] + np.timedelta64(1, 's')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'fac.nc'
            cache.to_netcdf(path)
            parts = list(plots._cached_fixed_fac_samples([path], *window, max_time_points=10))
            self.assertEqual(len(parts), 2)
            np.testing.assert_array_equal(parts[0].time, time[:2])
            np.testing.assert_array_equal(parts[1].time, time[2:])
            self.assertTrue(np.isnan(parts[0].fac_phase_xy.sel(freq=.05)).all())
            self.assertTrue(np.isnan(parts[0].E64_fac_z_cwt.isel(time=1, freq=2)))
            np.testing.assert_allclose(parts[0].fac_phase_yx, 135.)
            np.testing.assert_allclose(parts[0].fac_flux_total.sel(freq=1.), 2e-6)
            fig = plots._fixed_fac_pair_figure(parts, window, (.05, 1.), 'y', 'x', speed, .5, 1e-4)
            try:
                # The native signed phase is preserved in the cache. Only the displayed
                # phase uses the absolute value and the strict coherence cutoff.
                phase = fig.axes[3].collections[0].get_array()
                self.assertTrue(np.ma.getmaskarray(phase)[1].all())
                np.testing.assert_allclose(phase.compressed(), 135.)
                np.testing.assert_allclose(fig.axes[4].collections[0].get_array().compressed(), 1.)
                np.testing.assert_allclose(fig.axes[5].collections[0].get_array().compressed(), -1e-3)
            finally:
                plt.close(fig)
            with xr.open_dataset(path) as saved:
                np.testing.assert_allclose(saved.EB64_phase_eybx, -135.)

    def test_disabled_output_does_not_open_cache(self):
        with patch.object(plots.xr, 'open_dataset', side_effect=AssertionError('cache read')):
            self.assertEqual(plots.save_fixed_fac_wavelet(
                ['unused.nc'], '2022-09-01T22:35', '2022-09-01T22:40', '/tmp',
                overview_output=dict(save=False, show=False),
            ), [])
