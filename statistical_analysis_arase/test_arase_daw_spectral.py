"""Numerical checks for the DAW kinetic-scale regression."""

from dataclasses import replace
from unittest import TestCase

import numpy as np
import pandas as pd
import xarray as xr

from module_handmade import arase_daw_fit as daw
from module_handmade import arase_daw_spectral as spectral
from module_handmade.arase_daw_products import window_statistics


class TestSpectralJacobian(TestCase):
    def test_quadratic_on_uneven_grid_and_one_sided_ends(self):
        k = np.array([[1., 1.3, 2.2, 2.4, 3.8, 5.]])
        f = k[0]**2
        jac, fold, unstable = spectral.frequency_jacobian(f, k, np.ones_like(k, bool))
        np.testing.assert_allclose(jac[0, 1:-1], 2*k[0, 1:-1])
        np.testing.assert_allclose(jac[0, [0, -1]], [2.3, 8.8])
        np.testing.assert_allclose(np.trapezoid(jac[0], k[0]), f[-1]-f[0], rtol=.03)
        self.assertFalse(fold.any() or unstable.any())

    def test_gaps_folds_duplicates_and_isolated_points(self):
        k = np.array([[1., 2., 3., 4., 5., 4., 4., 5., 6., 7.],
                      [1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]])
        used = np.ones_like(k, bool)
        used[0, [2, 8]] = False
        jac, fold, unstable = spectral.frequency_jacobian(np.arange(1., 11.), k, used)
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(jac[0])), [0, 1, 3, 7])
        np.testing.assert_array_equal(np.flatnonzero(fold[0]), [4, 5])
        np.testing.assert_array_equal(np.flatnonzero(unstable[0]), [5, 6])
        np.testing.assert_array_equal(jac[1], np.ones(10))


class TestSpectralRegression(TestCase):
    @staticmethod
    def fixture():
        time = pd.date_range('2022-01-01', periods=6, freq='10s')
        k = np.geomspace(1, 15, 36)
        freq = k**2
        k = np.broadcast_to(k, (6, k.size))
        used = np.ones_like(k, bool)
        used[:, 25:28] = False
        used[1, 12] = False
        phases = np.broadcast_to(np.array([0., 60., 61., 119., 120., 180.])[:, None], k.shape)
        spectral_coords = {'time': time, 'freq': freq}
        dims = ('time', 'freq')
        source = xr.Dataset({
            'PSD_Ex_prime': (dims, 2*k**-4), 'PSD_By_prime': (dims, 3*k**-5),
            'Spara_Ex_prime_By_prime': (dims, np.where(phases < 90, 1., -1.)*.01*k**-3),
            'EB_phase_primed': (dims, phases),
        }, coords=spectral_coords)
        residual = np.broadcast_to(np.where(k < 8, .1, .5)[None], (3, *k.shape))
        detail = xr.Dataset({
            'used': (dims, used), 'k_perp_fit': (dims, k), 'corrected_x': (dims, k),
            'corrected_y': (dims, 2*k), 'corrected_z': (dims, 2*k), 'k_perp_rho_e': (dims, k/20),
            'log_residual': (('model', *dims), residual), 'rho_i_m': ('time', np.ones(6)),
            'd_e_m': ('time', np.full(6, 2.)), 'time_support_sec': ('time', np.full(6, 10.)),
            'regime_at_time': ('time', [daw.HIGH, daw.LOW, daw.IAW, daw.IAW, daw.HIGH, daw.LOW]),
        }, coords={**spectral_coords, 'model': list(daw.COMPARISONS)}, attrs={'window_start': time[0].isoformat()})
        return detail, [source], xr.Dataset({'B_total_nT': ('time', np.full(6, 100.))})

    def test_power_law_jacobian_selections_components_and_bootstrap(self):
        detail, sources, state = self.fixture()
        config = spectral.SpectralConfig(min_bins=10, bootstrap_n=90)
        result, data = spectral.fit_window(detail, sources, state, 60., config, diagnostics=True)
        self.assertIsNotNone(data)
        rho, de = data['jac'].values()
        np.testing.assert_allclose(rho, 2*de)
        self.assertTrue(np.isnan(rho[:,25:28]).all())
        # The lower side of the fit range is eligible for the derivative.
        self.assertTrue(np.isfinite(rho[0, 0]))
        self.assertLess(data['wave']['rho_i'][0, 0], config.kinetic_min_kaw)
        self.assertLess(data['flux'][-1, 0], 0)
        np.testing.assert_allclose(data['values']['poynting'][0, 0], .1)
        common = dict(regime='daw_all', selection='all_valid', propagation='all', component='electric')
        freq = result.sel(**common, spectrum_type='frequency_psd')
        mapped = result.sel(**common, spectrum_type='wavenumber_psd')
        np.testing.assert_allclose(freq.kappa, 4.)
        np.testing.assert_allclose(freq.X0, [2., 32.])
        np.testing.assert_allclose(mapped.kappa, 3., atol=.05)
        np.testing.assert_allclose(mapped.matched_jacobian_frequency_kappa, 4.)
        np.testing.assert_allclose(freq.kappa_bootstrap_p50, 4.)
        self.assertTrue(bool(freq.bootstrap_success.all()))
        np.testing.assert_array_equal(freq.n_bins.sel(normalization='rho_i'), freq.n_bins.sel(normalization='d_e'))
        bins = result.n_selection_candidates.sel(regime='daw_all', propagation='all')
        self.assertLess(bins.sel(selection='eb_matched'), bins.sel(selection='all_valid'))
        paired = result.component_kappa_paired.sel(
            regime='daw_all', normalization='rho_i', selection='all_valid', propagation='all',
            spectrum_type='frequency_psd', component_pair='magnetic_minus_electric', paired_stat='p50',
        )
        self.assertAlmostEqual(paired.item(), 1.)
        disabled, _ = spectral.fit_window(detail, sources, state, 60., replace(config, bootstrap_enabled=False))
        xr.testing.assert_equal(disabled.kappa, result.kappa)
        self.assertFalse(bool(disabled.bootstrap_success.any()))

    def test_observed_frequency_recovers_power_law_and_paired_coordinate_difference(self):
        detail, sources, state = self.fixture()
        config = spectral.SpectralConfig(min_bins=8, bootstrap_n=90, bootstrap_min_blocks=2)
        fit, _ = spectral.fit_window(detail, sources, state, 60., config)
        self.assertNotIn('normalization', fit.fsc_p.dims)
        for direction in spectral.AXES['propagation']:
            selected = fit.sel(regime='daw_all', propagation=direction, component='electric')
            np.testing.assert_allclose(selected.fsc_p, 2.)
            np.testing.assert_allclose(selected.fsc_A0, 2.)
            native = selected.sel(spectrum_type='frequency_psd')
            for norm in spectral.AXES['normalization']:
                np.testing.assert_array_equal(selected.fsc_n_bins, native.n_bins.sel(normalization=norm))
            coordinate = selected.method_index_difference.sel(slope_comparison='coordinate')
            np.testing.assert_allclose(coordinate, 2.)
            center = selected.method_index_difference_paired.sel(slope_comparison='coordinate', paired_stat='p50')
            np.testing.assert_allclose(center, 2.)
            np.testing.assert_allclose(selected.fsc_eb_index_difference, 0., atol=1e-12)

    def test_standard_plot_choices_follow_fitted_regimes_and_scale_order(self):
        from module_handmade.arase_daw_spectral_plots import plot_choices

        fit = spectral._empty(spectral.SpectralConfig(), 'insufficient_bins')
        fit.fit_success.loc[dict(regime='kaw')] = True
        fit.fit_success.loc[dict(regime='daw_all')] = True
        fit.fsc_fit_success.loc[dict(regime='kaw')] = True
        fit.fsc_fit_success.loc[dict(regime='daw_all')] = True
        self.assertEqual(set(plot_choices(fit)[0]), {
            ('kaw', None, 'fsc'), ('kaw', 'rho_i', 'frequency_psd'), ('kaw', 'rho_i', 'wavenumber_psd'),
        })
        fit.fit_success.loc[dict(regime='iaw')] = True
        fit.fsc_fit_success.loc[dict(regime='iaw')] = True
        fit.iaw_fit_scale_order.loc[dict(iaw_scale_order='de_ge_rhoi')] = True
        selected = plot_choices(fit)[0]
        self.assertIn(('iaw', 'd_e', 'wavenumber_psd'), selected)
        self.assertNotIn(('iaw', 'rho_i', 'wavenumber_psd'), selected)
        self.assertIn(('daw_all', 'rho_i', 'wavenumber_psd'), selected)
        fit.iaw_fit_scale_order.loc[dict(iaw_scale_order='rhoi_gt_de')] = True
        self.assertIn(('iaw', 'rho_i', 'wavenumber_psd'), plot_choices(fit)[0])
        self.assertIn(('kaw', 'd_e', 'wavenumber_psd'), plot_choices(fit, all_combinations=True)[0])

    def test_block_moments_match_explicit_resampling(self):
        rng = np.random.default_rng(88)
        x = rng.normal(size=50)
        y = .5-3*x + rng.normal(scale=.1, size=50)
        block = np.repeat(np.arange(5),10)
        moments, origin = spectral._block_moments(x, y, block, 6)
        picks = np.array([0, 0, 1, 3, 5, 5])
        take = np.concatenate([np.flatnonzero(block == i) for i in picks])
        fast = spectral._linear_fit(np.bincount(picks, minlength=6) @ moments, origin, 3)
        slope, intercept = np.polyfit(x[take], y[take], 1)
        np.testing.assert_allclose(fast[:2], [intercept, -slope], atol=1e-12)

    def test_native_frequency_adjacency_survives_union_of_segment_coordinates(self):
        detail, (source,), state = self.fixture()
        first = source.isel(time=slice(0, 3), freq=slice(None, None, 2))
        second = source.isel(time=slice(3, None), freq=slice(1, None, 2))
        _, _, _, _, jac, _, _ = spectral.prepare_spectra(
            detail, (first, second), state, spectral.SpectralConfig(),
        )
        self.assertTrue(np.isfinite(jac['rho_i'][:3, 2]).all())
        self.assertTrue(np.isnan(jac['rho_i'][:3, 3]).all())
        self.assertTrue(np.isfinite(jac['rho_i'][3:, 3]).all())

    def test_invalid_jacobian_does_not_remove_frequency_psd_bins(self):
        detail, sources, state = self.fixture()
        detail = detail.copy(deep=True)
        for key in ('k_perp_fit', 'corrected_x', 'corrected_y', 'corrected_z', 'k_perp_rho_e'):
            values = detail[key].values.copy()
            values[:, 21] = values[:, 20]
            detail[key].data = values
        result, _ = spectral.fit_window(detail, sources, state, 60.,
                                        spectral.SpectralConfig(bootstrap_enabled=False))
        counts = result.n_bins.sel(regime='daw_all', normalization='rho_i', selection='all_valid',
                                   component='magnetic', propagation='all')
        self.assertGreater(counts.sel(spectrum_type='frequency_psd'), counts.sel(spectrum_type='wavenumber_psd'))
        self.assertGreater(result.jacobian_unstable_fraction, 0)

    def test_non_detection_retained_when_spectral_fitting_is_disabled(self):
        center = pd.Timestamp('2022-01-01T00:00:30')
        consumer = spectral.SpectralWindows(enabled=False)
        reason = xr.Dataset(dict(daw_detected=False, daw_fit_success=False, daw_regime='none',
                                 detection_status='missing_cwt'))
        consumer(center, reason, None, (), None)
        result = consumer.dataset()
        daws = reason.expand_dims(window_center=[center])
        stats = window_statistics(daws, result)
        self.assertEqual(stats.statistics_status.item(), 'daw_unevaluable')
        self.assertTrue(bool(result.kappa.isnull().all()))
