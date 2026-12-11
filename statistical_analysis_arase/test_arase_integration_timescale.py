"""Checks for transit and Taylor-cycle diagnostics without re-running wavelets."""

import unittest

import numpy as np
import xarray as xr
from scipy.constants import electron_mass, elementary_charge, mu_0, proton_mass

from module_handmade import arase_integration_timescale as integration


class IntegrationTimescaleTests(unittest.TestCase):
    def test_transit_period_and_gap_limited_cycles(self):
        start = np.datetime64('2022-09-01T00:00:00')
        end = start + np.timedelta64(6, 's')
        time = start + np.array([500, 1500, 3500, 4500], dtype='timedelta64[ms]')
        freq = [0.1, 1., 2.]
        coords = {'time': time, 'freq': freq}
        quality = np.ones((len(time), len(freq)), dtype=bool)
        quality[0, 0] = False  # One projected rate is missing despite a valid timestamp.
        spec = xr.Dataset({
            'svd_kperp_hat_x_FAC': (('freq',), [0., 1., 0.]),
            'svd_kperp_hat_y_FAC': (('freq',), [1., 0., -1.]),
            'svd_valid_mask': (('time', 'freq'), quality),
            'svd_anisotropy': (('time', 'freq'), np.full(quality.shape, .8)),
            **{name: (('time',), np.full(len(time), .01)) for name in integration.COI_VARS},
        }, coords=coords, attrs={'sampling_interval_sec': 1.})
        spec[integration.COI_VARS[0]].values[1] = 3.  # A second time fails the pair COI at all frequencies.
        density_cc = electron_mass / (mu_0 * elementary_charge**2 * 20.**2 * 1e6)
        parameter = xr.Dataset({
            name: (('time',), np.full(len(time), value))
            for name, value in {
                'proton_cycl_freq_Hz': 1 / (2 * np.pi), 'ion_mass_kg': proton_mass,
                'temp_ion_eV': 1., 'temp_electron_eV': 1., 'number_density_HFA_cc': density_cc,
            }.items()
        }, coords={'time': time})
        velocity = xr.Dataset({
            name: (('time',), np.full(len(time), value))
            for name, value in {
                'sys_velocity_x': 0., 'sys_velocity_y': 5., 'sys_velocity_z': 12., 'ion_thermal_speed': 10.,
            }.items()
        }, coords={'time': time})

        data, windows = integration.compute(
            [spec], parameter, velocity, start, end, duration_sec=5., step_sec=5., min_anisotropy=.5,
        )
        np.testing.assert_allclose(data.rho_i_m, 10.)
        np.testing.assert_allclose(data.d_e_m, 20.)
        np.testing.assert_allclose(data.iaw_scale_m, 20.)
        np.testing.assert_allclose(data.transit_time_rho_i_sys, 10 / 13)
        np.testing.assert_allclose(data.transit_time_rho_i_perp, 2.)
        np.testing.assert_allclose(data.transit_time_d_e_sys, 20 / 13)
        np.testing.assert_allclose(data.transit_time_iaw_scale_sys, 20 / 13)
        np.testing.assert_allclose(data.transit_time_iaw_scale_perp, 4.)
        assert np.isnan(data.transit_time_rho_i_x_prime.sel(freq=1.)).all()
        np.testing.assert_allclose(data.taylor_period_rho_i_perp.sel(reference_wavenumber=1), 4 * np.pi)
        np.testing.assert_allclose(data.taylor_period_rho_i_perp.sel(reference_wavenumber=3), 4 * np.pi / 3)

        full = windows.isel(window_center=0)
        np.testing.assert_allclose(full.integration_coverage_rho_i_perp, 4 / 5)
        np.testing.assert_allclose(full.integration_coverage_rho_i_x_prime, [2 / 5, 3 / 5, 3 / 5])
        np.testing.assert_allclose(full.integration_distance_rho_i_perp, 2.)
        np.testing.assert_allclose(full.integration_distance_rho_i_x_prime, [1., 0., 1.5])
        cycles = full.integration_cycles_rho_i_x_prime
        np.testing.assert_allclose(cycles.sel(reference_wavenumber=1), np.array([1., 0., 1.5]) / (2 * np.pi))
        np.testing.assert_allclose(cycles.sel(reference_wavenumber=3), 3 * cycles.sel(reference_wavenumber=1))
        np.testing.assert_allclose(full.integration_cycles_iaw_scale_x_prime, cycles / 2)
        np.testing.assert_allclose(full.integration_cycles_d_e_x_prime, cycles / 2)
        np.testing.assert_allclose(full.integration_cycles_rho_i_x_prime_median.sel(reference_wavenumber=1), 1 / (2 * np.pi))
        assert full.integration_n_freq_rho_i.item() == 3
        assert windows.integration_n_freq_rho_i.isel(window_center=1).item() == 0
        assert np.isnan(windows.integration_cycles_rho_i_x_prime.isel(window_center=1)).all()
        assert (windows.integration_coverage_rho_i_x_prime.isel(window_center=1) == 0).all()
        assert windows.window_data_end.values[-1] == end
        assert windows.window_end.values[-1] == start + np.timedelta64(10, 's')

        rebuilt = integration.summarize_windows(data, start, end, duration_sec=3., step_sec=2.)
        assert rebuilt.sizes['window_center'] == 3
        assert rebuilt.attrs['window_duration_sec'] == 3.
        assert rebuilt.attrs['window_step_sec'] == 2.

    def test_nested_windows_split_support_and_keep_unevaluable_rows(self):
        start = np.datetime64('2022-09-01T00:00:00')
        end = start + np.timedelta64(6, 's')
        time = start + np.array([100, 1100, 2100, 3100, 5100], dtype='timedelta64[ms]')
        # The sample at 3.1 s spans the boundary. The missing sample near
        # 4.1 s contributes no support, and the DAW mask rejects the first window.
        data = xr.Dataset({
            'sampling_interval_sec': ('time', np.ones(time.size)),
            **{f'{scale}_m': ('time', np.full(time.size, 10.)) for scale in integration._WINDOW_SCALES},
            'v_sys_perp_ms': ('time', np.full(time.size, 5.)),
            'v_sys_x_prime_ms': (('time', 'freq'), [[2.], [4.], [1.], [3.], [4.]]),
            'daw_scale_candidate_mask': (('time', 'freq'), [[False], [False], [False], [False], [True]]),
        }, coords={'time': time, 'freq': [.25]})
        schedules, combined = integration.compare_durations(data, start, end, (3., 6.))
        short, long = schedules.values()
        assert combined.sizes['assessment_window'] == 3
        np.testing.assert_array_equal(combined.assessment_duration_sec, [3., 3., 6.])
        for selection in integration._SELECTIONS:
            for direction in ('x_prime', 'perp_matched'):
                name = f'rho_i_{direction}{selection}'
                for kind in ('distance', 'cycles', 'coverage'):
                    key = f'integration_{kind}_{name}'
                    np.testing.assert_allclose(
                        short[key].sum('window_center') / (2 if kind == 'coverage' else 1),
                        long[key].isel(window_center=0),
                    )
        field = 'integration_cycles_rho_i_x_prime_daw_scale_median'
        assert short[field].isel(window_center=0).isnull().all()
        assert short.integration_coverage_rho_i_x_prime_daw_scale.isel(window_center=0).item() == 0
        assert short.integration_n_freq_rho_i_x_prime_daw_scale.isel(window_center=0).item() == 0
        selection = combined.sel(duration_sec=3., frequency_selection='DAW-scale candidate bins', spatial_scale='rho_i')
        assert selection.n_evaluable_windows.item() == 1
        assert selection.n_unevaluable_windows.item() == 1

    def test_local_iaw_maximum_and_scale_specific_coverage(self):
        start = np.datetime64('2022-09-01T00:00:00')
        end = start + np.timedelta64(4, 's')
        time = start + np.array([500, 1500, 2500, 3500], dtype='timedelta64[ms]')
        data = xr.Dataset({
            'sampling_interval_sec': ('time', np.ones(4)),
            'rho_i_m': ('time', np.full(4, 10.)),
            'd_e_m': ('time', [20., 5., np.nan, 5.]),
            'v_sys_perp_ms': ('time', np.full(4, 6.)),
            'v_sys_x_prime_ms': (('time', 'freq'), np.full((4, 1), 5.)),
            'daw_scale_candidate_mask': (('time', 'freq'), [[True], [False], [False], [True]]),
        }, coords={'time': time, 'freq': [.25]})
        data['iaw_scale_m'] = np.maximum(data.rho_i_m, data.d_e_m)
        window = integration.summarize_windows(data, start, end, duration_sec=4., step_sec=4.)
        assert window.integration_distance_iaw_scale_x_prime.item() == 1.25
        assert window.integration_distance_iaw_scale_x_prime_daw_scale.item() == .75
        assert window.integration_coverage_rho_i_x_prime.item() == 1.
        assert window.integration_coverage_d_e_x_prime.item() == .75
        assert window.integration_coverage_iaw_scale_x_prime.item() == .75
        for scale in ('rho_i', 'd_e', 'iaw_scale'):
            assert window[f'integration_coverage_{scale}_x_prime_daw_scale'].item() == .5
