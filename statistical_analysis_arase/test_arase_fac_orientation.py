"""Offline checks for DSI FAC orientation angles and the existing plot entry point."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import xarray as xr

from module_handmade import arase_observation_plots as plots
from module_handmade.kaw_wavelet_plots import figure_output


ROOT = Path(__file__).resolve().parents[1]
DEFINITION = 'dsi_fac_minimal_rotation_xi_zeta_0_360_v3'
KEYS = ('theta_deg', 'xi_deg', 'zeta_deg')


def ry(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def matrix_array(values, times=None):
    if times is None:
        times = np.datetime64('2022-04-14T17:12:00', 'ns') + np.arange(len(values)) * np.timedelta64(1, 's')
    return xr.DataArray(values, dims=('time', 'dsi_component', 'fac_component'),
                        coords={'time': times, 'dsi_component': list('xyz'), 'fac_component': list('xyz')})


def axes_from(matrix):
    return [matrix.sel(fac_component=axis, drop=True) for axis in 'xyz']


class TestFacOrientationDSI(TestCase):
    def tearDown(self):
        plt.close('all')

    def test_known_directions_and_ranges(self):
        # Independent axis rotations give theta/xi/zeta with known signs.
        r = np.stack([ry(np.pi / 2), rz(np.pi / 2) @ ry(np.pi / 2),
                      ry(np.pi / 3), rz(-np.pi / 4) @ ry(2 * np.pi / 3)])
        a = plots.make_fac_orientation_angles_dsi(*axes_from(matrix_array(r)))
        np.testing.assert_allclose(a.theta_deg, [0., 0., 30., -30.], atol=1e-12)
        np.testing.assert_allclose(a.xi_deg, [0., 90., 0., 315.], atol=1e-12)
        np.testing.assert_allclose(a.zeta_deg, 0., atol=1e-12)
        self.assertEqual(set(a.data_vars), set(KEYS))
        self.assertEqual(a.attrs['definition_id'], DEFINITION)
        self.assertEqual(a.attrs['coordinate_system'], 'DSI')
        for key in KEYS:
            self.assertEqual(a[key].attrs['units'], 'degree')
        for key in ('xi_deg', 'zeta_deg'):
            self.assertTrue(((a[key] >= 0.) & (a[key] < 360.)).all())

    def test_random_reconstruction_theta_and_gsm_conventions(self):
        rng = np.random.default_rng(20261214)
        r, _ = np.linalg.qr(rng.normal(size=(4096, 3, 3)))
        r[:, :, 2] *= np.linalg.det(r)[:, None]
        axes = axes_from(matrix_array(r))
        a = plots.make_fac_orientation_angles_dsi(*axes)
        report = plots.validate_fac_orientation_reconstruction_dsi(*axes, a, atol=1e-10)
        self.assertEqual(report['n_reconstructed'], len(r))
        self.assertLess(report['max_abs_component_error'], 1e-10)
        self.assertEqual(report['theta_old_max_abs_error_deg'], 0.)
        z = r[:, :, 2]
        theta_old = np.rad2deg(np.arcsin(np.clip((z / np.linalg.norm(z, axis=1)[:, None])[:, 2], -1, 1)))
        np.testing.assert_array_equal(a.theta_deg, theta_old)
        # Same mathematical components must follow exactly the current GSM sign/range convention.
        for filename in ('Arase_Coordinate_plot.ipynb', 'THEMIS_Coordinate_plot.ipynb'):
            n = json.loads((ROOT / 'KAW_observation' / filename).read_text())
            source = next(''.join(c['source']) for c in n['cells']
                          if 'def make_fac_orientation_angles(' in ''.join(c.get('source', [])))
            defs = ast.Module(body=[v for v in ast.parse(source).body if isinstance(v, ast.FunctionDef)], type_ignores=[])
            scope = {'np': np, 'xr': xr}
            exec(compile(defs, filename, 'exec'), scope)
            gsm = scope['make_fac_orientation_angles'](*[v.rename(dsi_component='gsm_component') for v in axes])
            for key in KEYS:
                np.testing.assert_array_equal(a[key].values, gsm[key].values)
            for key in ('basis_valid', 'xi_singular', 'zeta_singular'):
                np.testing.assert_array_equal(a.coords[key].values, gsm.coords[key].values)

    def test_independent_pole_singularities(self):
        r = np.stack([rz(.7), rz(.7) @ np.diag([1., -1., -1.])])
        axes = axes_from(matrix_array(r))
        a = plots.make_fac_orientation_angles_dsi(*axes)
        np.testing.assert_array_equal(a.theta_deg, [90., -90.])
        self.assertAlmostEqual(a.xi_deg.values[0], np.rad2deg(.7))
        self.assertTrue(np.isnan(a.xi_deg.values[1]))
        self.assertTrue(np.isnan(a.zeta_deg.values).all())
        np.testing.assert_array_equal(a.xi_singular, [False, True])
        np.testing.assert_array_equal(a.zeta_singular, [True, True])
        self.assertEqual(plots.validate_fac_orientation_reconstruction_dsi(*axes, a)['n_reconstructed'], 0)

    def test_invalid_bases_and_alignment(self):
        r = np.tile(np.eye(3), (6, 1, 1))
        r[1, 0, 0] = np.nan
        r[2, 1, 1] = np.inf
        r[3, :, 2] = 0.
        r[4, :, 0] = r[4, :, 2]
        r[5, :, 0] *= -1.
        axes = axes_from(matrix_array(r))
        a = plots.make_fac_orientation_angles_dsi(*axes)
        self.assertTrue(a.basis_valid.values[0])
        self.assertFalse(a.basis_valid.values[1:].any())
        self.assertTrue(np.isnan(a.to_array().values[:, 1:]).all())
        ordered = [v.sel(dsi_component=['z', 'x', 'y']) for v in axes]
        xr.testing.assert_identical(a, plots.make_fac_orientation_angles_dsi(*ordered))
        axes[1] = axes[1].assign_coords(time=axes[1].time + np.timedelta64(1, 's'))
        with self.assertRaises(ValueError):
            plots.make_fac_orientation_angles_dsi(*axes)

    def test_six_panel_styles_shared_axes_and_markers(self):
        r = np.stack([rz(v) @ ry(1. + .1 * np.cos(v)) @ rz(.2 * np.cos(v)) for v in np.linspace(0, 1, 121)])
        matrix = matrix_array(r)
        a = plots.make_fac_orientation_angles_dsi(*axes_from(matrix))
        start, end = matrix.time.values[[0, -1]]
        limits = plots.fac_orientation_angle_limits_dsi(a, start, end)
        for style in ('polar', 'cartesian'):
            with self.subTest(style=style):
                fig = plots.make_fac_dsi_figure(matrix, 60, a, style, time_range=(start, end), angle_limits=limits)
                fig.canvas.draw()
                self.assertEqual(len(fig.axes), 6)
                np.testing.assert_allclose(fig.get_size_inches(), [16., 13.3])
                self.assertEqual([ax.texts[0].get_text() for ax in fig.axes], [f'({x})' for x in 'ghijkl'])
                self.assertEqual([ax.get_title() for ax in fig.axes[:3]],
                                 ['DSI (X, Y) plane', 'DSI (X, Z) plane', 'DSI (Y, Z) plane'])
                for ax, key, color in zip(fig.axes[3:], KEYS, ('tab:blue', 'tab:orange', 'tab:purple')):
                    self.assertEqual(ax.lines[0].get_color(), color)
                    np.testing.assert_allclose(ax.get_xlim(), mdates.date2num([start, end]))
                    np.testing.assert_allclose(ax.get_ylim(), limits[key])
                    red = [line for line in ax.lines if line.get_color() == 'red']
                    self.assertEqual(len(red), 1)
                    self.assertEqual(red[0].get_linestyle(), '--')
                    self.assertEqual(red[0].get_xdata()[0], matrix.time.values[60])
                    self.assertTrue(all(t.gridline.get_alpha() == .3 for t in ax.xaxis.get_major_ticks()))
                self.assertFalse(fig.axes[3].get_xticklabels())
                self.assertFalse(fig.axes[4].get_xticklabels())
                self.assertEqual(fig.axes[5].get_xlabel(), 'Time [UTC]')
                self.assertEqual([ax.get_ylabel() for ax in fig.axes[3:]],
                                 [r'$\theta$ [deg]', r'$\xi$ [deg]', r'$\zeta$ [deg]'])
                if style == 'polar':
                    np.testing.assert_allclose(np.rad2deg(fig.axes[0].get_xticks()), np.arange(0, 360, 45))
                    self.assertEqual(len(fig.axes[0].get_xticks(minor=True)), 16)
                plt.close(fig)

    def test_periodic_boundaries_and_time_gaps(self):
        times = np.datetime64('2022-04-14T17:12:00', 'ns') + np.arange(5) * np.timedelta64(1, 's')
        for key in ('xi_deg', 'zeta_deg'):
            _, y = plots.angle_line_with_breaks(times, [358., 359., 1., 2., 3.], wrapped=True)
            self.assertTrue(np.isnan(y).any(), msg=key)
            self.assertFalse((np.abs(np.diff(y)) > 180.).any())
            _, y = plots.angle_line_with_breaks(times, [268., 269., 270., 271., 272.], wrapped=True)
            self.assertTrue(np.isfinite(y).all())
        times[3:] += np.timedelta64(120, 's')
        _, y = plots.angle_line_with_breaks(times, np.zeros(5), wrapped=False)
        self.assertTrue(np.isnan(y).any())
        # The full plot also uses wrapped=True for both axes, not automatic unwrapping.
        matrix = matrix_array(np.stack([ry(np.pi / 2) @ rz(v) for v in np.linspace(-.1, .1, 5)]))
        a = plots.make_fac_orientation_angles_dsi(*axes_from(matrix))
        fig = plots.make_fac_dsi_figure(matrix, 0, a)
        try:
            for ax in fig.axes[4:]:
                y = ax.lines[0].get_ydata()
                self.assertTrue(np.isnan(y).any())
                self.assertFalse((np.abs(np.diff(y)) > 180.).any())
        finally:
            plt.close(fig)

    def test_undefined_angles_still_render(self):
        for sign in (1., -1.):
            matrix = matrix_array(np.stack([rz(v) @ np.diag([1., sign, sign]) for v in np.linspace(0, .5, 5)]))
            a = plots.make_fac_orientation_angles_dsi(*axes_from(matrix))
            limits = plots.fac_orientation_angle_limits_dsi(a, matrix.time.values[0], matrix.time.values[-1])
            self.assertEqual(limits['zeta_deg'], (0., 360.))
            if sign < 0:
                self.assertEqual(limits['xi_deg'], (0., 360.))
            fig = plots.make_fac_dsi_figure(matrix, 2, a, angle_limits=limits)
            fig.canvas.draw()
            self.assertEqual(len(fig.axes), 6)
            self.assertTrue(any('No defined' in text.get_text() for text in fig.axes[-1].texts))
            plt.close(fig)

    def test_stale_angles_and_time_mismatch_are_rejected(self):
        matrix = matrix_array(np.tile(np.eye(3), (3, 1, 1)))
        a = plots.make_fac_orientation_angles_dsi(*axes_from(matrix))
        old = a.copy(deep=True)
        old.attrs['definition_id'] = 'dsi_xy_elevation_azimuth_auto_v2'
        with self.assertRaises(ValueError):
            plots.make_fac_dsi_figure(matrix, 0, old)
        with self.assertRaises(ValueError):
            plots.fac_orientation_angle_limits_dsi(old, matrix.time.values[0], matrix.time.values[-1])
        shifted = a.assign_coords(time=a.time + np.timedelta64(1, 's'))
        with self.assertRaises(ValueError):
            plots.make_fac_dsi_figure(matrix, 0, shifted)
        self.assertFalse(plt.get_fignums())

    def test_midpoint_minute_names_and_common_limits_are_preserved(self):
        r = np.stack([rz(v) @ ry(1.) @ rz(.1 + .1 * np.cos(v)) for v in np.linspace(0, 1, 121)])
        matrix = matrix_array(r)
        start, end = matrix.time.values[[0, -1]]
        records = []

        def capture(fig, directory, filename):
            records.append((filename, [ax.get_ylim() for ax in fig.axes[3:]]))
            plt.close(fig)
            return Path(directory) / filename

        with patch.object(plots, '_save', side_effect=capture), redirect_stdout(StringIO()):
            outputs = plots.save_fac_basis(matrix, start, end, '/tmp', midpoint=True, every_minute=True)
        self.assertEqual(len(outputs), 4)
        names = {p.name for p in outputs}
        self.assertEqual(names, {
            'fac_in_dsi_polar_midpoint_20220414_171300_000UTC.png',
            'fac_in_dsi_polar_minute_20220414_171200_000UTC.png',
            'fac_in_dsi_polar_minute_20220414_171300_000UTC.png',
            'fac_in_dsi_polar_minute_20220414_171400_000UTC.png',
        })
        for _, limits in records[1:]:
            np.testing.assert_array_equal(limits, records[0][1])

    def test_save_display_format_and_overwrite_policy(self):
        matrix = matrix_array(np.tile(ry(1.), (3, 1, 1)))
        start, end = matrix.time.values[[0, -1]]
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            with plt.rc_context({'savefig.format': 'png', 'savefig.dpi': 35}):
                with figure_output(save=True, show=False):
                    paths = plots.save_fac_basis(matrix, start, end, tmp, midpoint=True, every_minute=False)
                    paths[0].write_bytes(b'old figure')
                    again = plots.save_fac_basis(matrix, start, end, tmp, midpoint=True, every_minute=False)
                self.assertEqual(paths, again)
                self.assertTrue(paths[0].read_bytes().startswith(b'\x89PNG'))
            with plt.rc_context({'savefig.format': 'svg'}):
                with figure_output(save=True, show=False):
                    svg = plots.save_fac_basis(matrix, start, end, tmp, midpoint=True, every_minute=False)
                self.assertEqual(svg[0].suffix, '.svg')
                self.assertTrue(svg[0].exists())
            display_only = Path(tmp) / 'display_only'
            with patch('matplotlib.pyplot.show') as show, figure_output(save=False, show=True):
                outputs = plots.save_fac_basis(matrix, start, end, display_only, midpoint=True, every_minute=False)
            self.assertEqual(outputs, [None])
            show.assert_called_once()
            self.assertFalse(display_only.exists())
            self.assertFalse(plt.get_fignums())

    def test_target_notebook_syntax_and_call_contract(self):
        notebook = json.loads((ROOT / 'statistical_analysis_arase/Arase_BE_dispersion_relation_third.ipynb').read_text())
        nbformat.validate(nbformat.from_dict(notebook))
        active_calls = []
        for i, cell in enumerate(notebook['cells']):
            if cell['cell_type'] != 'code':
                continue
            tree = ast.parse(''.join(cell['source']))
            compile(tree, f'notebook:{i}', 'exec')
            active_calls.extend(v for v in ast.walk(tree) if isinstance(v, ast.Call)
                                and isinstance(v.func, ast.Attribute) and v.func.attr == 'save_fac_basis')
        self.assertEqual(len(active_calls), 2)
        self.assertTrue(all(len(v.args) == 4 for v in active_calls))
        self.assertEqual(notebook['metadata']['fac_orientation_definition'], DEFINITION)
