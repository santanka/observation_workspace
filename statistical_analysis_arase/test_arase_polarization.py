"""Numerical tests for the local axial polarization diagnostics."""

from unittest import TestCase

import numpy as np
import xarray as xr

from module_handmade import arase_polarization as pol
from module_handmade.kaw_wavelet_svd import project_magnetic_axes


class TestOrientation(TestCase):
    def test_radial_azimuthal_components_and_axis_reversal(self):
        x = np.array([1., 0., .6, -.6, 0., np.nan])
        y = np.array([0., 1., .8, .8, 0., 1.])
        phi, theta, pk, radial, azimuthal = pol.axial_orientation(x, y)
        np.testing.assert_allclose(phi[:2], [0, 90])
        np.testing.assert_allclose(theta[:2], [0, 90])
        np.testing.assert_allclose(pk[:2], [1, -1])
        np.testing.assert_allclose((3*radial[:4])**2 + (3*azimuthal[:4])**2, 9.)
        self.assertTrue(np.isnan(theta[4:]).all())
        np.testing.assert_allclose(pol.axial_orientation(-x, -y), (phi, theta, pk, radial, azimuthal))

    def test_axial_statistics_distinguish_concentration_and_bimodality(self):
        iso = np.arange(.5, 180, 1.)
        for angles, expected_r, axis in ((iso, 0., np.nan), ([35, 35, 35], 1., 35.),
                                         ([0, 90, 0, 90], 0., np.nan)):
            bins = orientation_fixture(angles)
            result = pol.summarize_window(bins, 4., pol.PolarizationConfig()).sel(
                stage='magnetic_svd', regime='all_plasma', weighting='equal_bin', propagation='all')
            self.assertAlmostEqual(result.R_k.item(), expected_r, places=6)
            if np.isnan(axis):
                self.assertTrue(np.isnan(result.representative_axis_deg))
                self.assertAlmostEqual(result.mean_polarization_index.item(), 0., places=6)
            else:
                self.assertAlmostEqual(result.representative_axis_deg.item(), axis, places=6)
            if len(angles) == 4:
                self.assertEqual((result.phi_fraction > 0).sum(), 2)
            elif len(angles) == 180:
                np.testing.assert_allclose(result.phi_fraction, 1/36)

    def test_time_support_does_not_overweight_dense_frequency_rows(self):
        bins = orientation_fixture([0., 0., 90., 0.], samples=2)
        bins.stage_mask.values[:, 1, 1] = False
        result = pol.summarize_window(bins, 2., pol.PolarizationConfig()).sel(
            stage='magnetic_svd', regime='all_plasma', propagation='all')
        self.assertAlmostEqual(result.mean_polarization_index.sel(weighting='equal_bin').item(), 1/3)
        self.assertAlmostEqual(result.mean_polarization_index.sel(weighting='time').item(), 0.)
        self.assertEqual(result.n_bins.item(), 3)
        self.assertEqual(result.n_times.item(), 2)
        self.assertAlmostEqual(result.time_coverage.item(), 1.)
        empty = pol.summarize_window(xr.Dataset(), 2., pol.PolarizationConfig())
        self.assertTrue(empty.R_k.isnull().all() and empty.time_coverage.isnull().all())


class TestGeometry(TestCase):
    def test_instantaneous_field_formula_matches_existing_svd(self):
        a = np.array([[2., 3.]])
        b = np.array([[1., 5.]])
        cross = np.array([[.2, -.2]])
        tilt = np.deg2rad(30.)
        spin = np.array([[np.cos(tilt), 0., np.sin(tilt)]])
        magnetic = np.array([[.1, 0., np.sqrt(.99)]])
        saved = project_magnetic_axes([a, b], [a, b], cross, cross,
                                      [[cross, cross], [cross, cross]], magnetic, spin)
        x, y = (saved[f'svd_kperp_hat_{axis}_FAC'] for axis in ('x', 'y'))
        q, g = pol.noise_gain(x, y, spin, magnetic)
        np.testing.assert_allclose(q, saved['Q_B'])
        np.testing.assert_allclose(g, saved['G_E2'])
        background = np.array([[0., 0., 1.]])
        q0, g0 = pol.noise_gain(x, y, spin, background)
        np.testing.assert_allclose(g0, 1 + q0*q0)
        self.assertFalse(np.allclose(g, g0))

    def test_virtual_threshold_and_isotropic_selection(self):
        config = pol.PolarizationConfig()
        result = pol.virtual_acceptance([15.], [0.], [1.], 3., config)
        data = result.sel(inclination_cut='all')
        angle = data.virtual_phi.values
        passed = abs(np.cos(np.deg2rad(angle)) / np.tan(np.deg2rad(15.))) <= 3.
        self.assertTrue(passed.any() and (~passed).any())
        np.testing.assert_allclose(data.acceptance, passed)
        np.testing.assert_allclose(data.expected_phi_density, passed / passed.sum())
        self.assertAlmostEqual(data.expected_theta_density.sum().item(), 1.)
        self.assertAlmostEqual(data.expected_polarization_fraction.sum().item(), 1.)
        threshold = np.rad2deg(np.arctan(1/3))
        result = pol.virtual_acceptance([threshold], [37.], [1.], 3., config)
        np.testing.assert_allclose(result.acceptance.sel(inclination_cut='all_orientations_threshold'), 1.)
        np.testing.assert_allclose(result.expected_polarization_fraction.sel(inclination_cut='all'), 1/3)

    def test_archived_geometry_requires_independent_axial_projections(self):
        phi = np.array([[0., 45., 90., 135.], [0., 0., 0., 0.]])
        tilt = np.full(2, 20.)
        psi = 67.5
        cos_angle = abs(np.cos(np.deg2rad(tilt[:, None])) * np.cos(np.deg2rad(phi-psi)))
        inversion = pol.archived_spin_azimuth(phi, np.rad2deg(np.arccos(cos_angle)), tilt)
        self.assertAlmostEqual(inversion[0], psi)
        self.assertTrue(np.isnan(inversion[1]))
        empty = pol.virtual_acceptance([np.nan, 0.], [0., 0.], [1., 2.], 3., pol.PolarizationConfig())
        self.assertTrue(empty.acceptance.isnull().all())


def orientation_fixture(phi, samples=1):
    phi = np.asarray(phi).reshape(samples, -1)
    theta = np.minimum(phi, 180-phi)
    shape = phi.shape
    return xr.Dataset(dict(
        phi_k=(pol.DIMS, phi.astype('float32')), theta_k=(pol.DIMS, theta),
        polarization_index=(pol.DIMS, np.cos(2*np.deg2rad(phi))),
        G_E2=(pol.DIMS, np.ones(shape)), C_V=(pol.DIMS, np.ones(shape)),
        abs_phase=(pol.DIMS, np.zeros(shape)),
        polarization_class_code=(pol.DIMS, np.where(theta <= 30, 0, np.where(theta >= 60, 2, 1))),
        regime_at_time=('time', np.full(samples, pol.daw.LOW)),
        time_support_sec=('time', np.ones(samples)),
        stage_mask=(('stage', *pol.DIMS), np.ones((len(pol.STAGES), *shape), bool)),
    ), coords={'stage': list(pol.STAGES)})


class TestWindowInputs(TestCase):
    def test_magnetic_parent_starts_before_electric_gates(self):
        time = np.array(['2022-01-01T00:00:01'], dtype='datetime64[s]')
        freq = np.array([1., 2., 3.])
        shape = (1, 3)
        variables = {
            'svd_kperp_hat_x_FAC': [[1., 0., np.nan]],
            'svd_kperp_hat_y_FAC': [[0., 1., np.nan]],
            'svd_direction_valid': [[True, True, False]],
            'svd_valid_mask': [[False, True, False]],
            'Q_B': [[4., 0., np.nan]], 'G_E2': [[17., 1., np.nan]],
            'EB_phase_primed': [[0., 180., np.nan]],
        }
        for key in ('svd_anisotropy', 'theta_ks', 'PSD_By_prime', 'PSD_Ex_prime',
                    'EB_coherence_primed', 'Spara_Ex_prime_By_prime'):
            variables[key] = np.ones(shape)
        spectrum = xr.Dataset({name: (pol.DIMS, val) for name, val in variables.items()},
                              coords={'time': time, 'freq': freq})
        for key in pol.COI_VARS:
            spectrum[key] = ('time', [0.1])
        spectrum['theta_spin_0'] = ('time', [15.])
        state = xr.Dataset({
            name: ('time', [value]) for name, value in (
                ('sys_velocity_x', 0.), ('sys_velocity_y', 50.), ('rho_i_m', 100.), ('d_e_m', 12.),
                ('temp_ion_eV', 100.), ('temp_electron_eV', 2.), ('ion_mass_kg', 2e-27),
                ('spin_quality_mask', True), ('regime_at_time', pol.daw.LOW), ('sampling_interval_sec', 2.),
            )
        }, coords={'time': time})
        spin = xr.DataArray([[.9659258263, 0., .2588190451]], dims=('time', 'fac_component'),
                            coords={'time': time, 'fac_component': ['x', 'y', 'z']})
        attrs = {'min_spacecraft_frequency_hz': .1, 'coherence_squared_min': .5}
        config = pol.PolarizationConfig()
        from module_handmade.arase_daw_spectral import SpectralConfig
        detail = xr.Dataset({
            'candidate': (pol.DIMS, [[False, True, False]]),
            'used': (pol.DIMS, [[False, True, False]]),
            'within_taylor_range': (pol.DIMS, [[False, True, False]]),
            'corrected_x': (pol.DIMS, [[np.nan, 4., np.nan]]),
            'corrected_z': (pol.DIMS, [[np.nan, 4., np.nan]]),
            'k_perp_rho_e': (pol.DIMS, [[np.nan, .1, np.nan]]),
            'k_perp_fit': (pol.DIMS, [[np.nan, .04, np.nan]]),
            'log_residual': (('model', *pol.DIMS), [[[np.nan, .1, np.nan]]]),
            'regime_at_time': state.regime_at_time,
        }, coords={'time': time, 'freq': freq, 'model': ['Doppler-corrected DAW']},
           attrs={'daw_taylor_electron_scale_max': 1.})
        bins = pol.window_bins([spectrum], state, attrs, time[0]-np.timedelta64(1, 's'),
                               time[0]+np.timedelta64(1, 's'), config, SpectralConfig(), max_qb=3.,
                               spin_fac=spin, detail=detail)
        np.testing.assert_array_equal(bins.stage_mask.sel(stage='magnetic_svd'), [[True, True, False]])
        np.testing.assert_array_equal(bins.stage_mask.sel(stage='electric_geometry'), [[False, True, False]])
        np.testing.assert_array_equal(bins.stage_mask.sel(stage='kinetic_eb_matched'), detail.used)
        np.testing.assert_allclose(bins.C_V, [[0., 1., np.nan]])
        self.assertTrue(np.isnan(bins.k_perp.values[0, 0]))
        self.assertEqual(bins.theta_k.values[0, 0], 0.)
