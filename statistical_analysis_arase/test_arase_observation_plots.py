"""Regression tests for render destinations and native observation traces."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from module_handmade.arase_observation_plots import _plot_native, save_hfa_context, save_waveforms
from module_handmade.kaw_wavelet_plots import _save, figure_output


class TestObservationPlots(TestCase):
    def test_save_and_show_are_independent(self):
        with TemporaryDirectory() as folder, patch('matplotlib.pyplot.show') as show:
            out = Path(folder) / 'destination'
            with figure_output(save=False, show=True):
                self.assertIsNone(_save(plt.figure(), out, 'display.png'))
            show.assert_called_once()
            self.assertFalse(out.exists())
            with figure_output(save=True, show=False):
                path = _save(plt.figure(), out, 'saved.png')
            self.assertTrue(path.is_file())
            show.assert_called_once()
            with figure_output(save=True, show=True):
                path = _save(plt.figure(), out, 'both.png')
            self.assertTrue(path.is_file())
            self.assertEqual(show.call_count, 2)
            self.assertFalse(plt.get_fignums())

    def test_trace_retains_extrema_and_discontinuities(self):
        offsets = np.r_[np.arange(100), np.arange(200, 300)]
        time = np.datetime64('2022-09-01') + offsets.astype('timedelta64[ms]')
        values = np.sin(1.37*offsets)
        values[41] = 10.
        values[172] = -12.
        data = xr.DataArray(values, coords={'time': time}, dims='time')
        fig, ax = plt.subplots()
        try:
            _plot_native(ax, data, time[0], time[-1], color='black', max_points=15)
            self.assertEqual(len(ax.lines), 2)
            self.assertEqual(np.max(ax.lines[0].get_ydata()), 10.)
            self.assertEqual(np.min(ax.lines[1].get_ydata()), -12.)
        finally:
            plt.close(fig)

    def test_hfa_missing_spectrum_retains_density_panel(self):
        time = pd.date_range('2022-09-01', periods=5, freq='min')
        density = xr.DataArray(np.linspace(.15, .35, 5), coords={'time': time}, dims='time')
        with TemporaryDirectory() as folder:
            output = save_hfa_context(None, density*1e3, density, density*.8,
                                      time[0], time[-1], folder)
            self.assertTrue(output.is_file())

    def test_fac_waveform_shows_full_magnetic_field_in_black(self):
        time = pd.date_range('2022-09-01', periods=5, freq='16ms')
        waveform = xr.Dataset({f'{field}64_fac_{axis}': ('time', np.arange(5.) + 20)
                               for field in 'EB' for axis in 'xyz'}, coords={'time': time})
        with patch('module_handmade.arase_observation_plots._save') as save:
            save_waveforms({'fac': [waveform]}, time[0], time[-1], '/tmp')
        fig = save.call_args.args[0]
        try:
            for ax in fig.axes:
                self.assertEqual(ax.lines[0].get_color(), 'black')
            np.testing.assert_array_equal(fig.axes[5].lines[0].get_ydata(), 20 + np.arange(5))
            np.testing.assert_array_equal(waveform.B64_fac_z, 20 + np.arange(5))
        finally:
            plt.close(fig)
