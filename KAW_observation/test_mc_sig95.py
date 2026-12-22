"""Small synthetic regression tests for the original MC smoothing convention."""
import os
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import xarray as xr

from KAW_observation import mc_sig95 as mc
from module_handmade import tdwavelet_themis as tw


class MonteCarloTest(unittest.TestCase):
    def test_coefficients_and_histograms_match_original(self):
        # Include odd lengths, a short last block, and blocks narrower than
        # half the scale window. The spin grid is generated in float32.
        for fs, n, block in [(0.3648, 2594, 32), (8., 126, 7), (128., 513, 32)]:
            with self.subTest(fs=fs):
                dt, s0, dj, j = 1. / fs, 2., 1. / 32, 96
                plan = mc._prepare_mc(tw, dt, n, s0, dj, j)
                self.assertIsNotNone(plan)
                t = np.arange(n, dtype=np.float32) * dt
                data = mc.generate_red_noise(n, seed=3)
                _, _, expected, _, _ = tw.cwt_1d(t, data, dt=dt, s0=s0, dj=dj, J=j)
                np.testing.assert_array_equal(mc._mc_coefficients(data, plan.filters).T, expected)

                args = (3, tw, fs, n, .72, dt, s0, dj, j, block)
                with warnings.catch_warnings():
                    # The original WCO drops the imaginary part after the IFFT.
                    warnings.filterwarnings("ignore", message="Casting complex values to real")
                    reference = mc._mc_worker_to_hist(*args)
                actual = mc._mc_worker_to_hist(*args, plan)
                np.testing.assert_array_equal(actual, reference)
                np.testing.assert_array_equal(actual.sum(axis=1), n - 2 * (n // 4))

    def test_parallel_batches_and_frequency_axis(self):
        settings = dict(tw=tw, fs=0.3648, n_points=481, J=48,
                        g=.72, n_iterations=5, batch_size=4, block_f=32)
        with patch.object(mc, "_prepare_mc", return_value=None), warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Casting complex values to real")
            reference = mc.run_wco_monte_carlo(**settings, n_jobs=1)
        parallel = mc.run_wco_monte_carlo(**settings, n_jobs=4)
        for actual, expected in zip(parallel, reference):
            np.testing.assert_array_equal(actual, expected)

    @patch.dict(os.environ)
    def test_same_length_segments_and_disk_cache(self):
        with TemporaryDirectory() as tmp, patch.object(
            mc, "run_wco_monte_carlo", wraps=mc.run_wco_monte_carlo
        ) as calculate:
            settings = dict(root=Path(__file__).resolve().parents[1],
                            cache_dir=tmp, fs=128., J=48, n_iterations=3, result_cache={})
            first = mc.main(**settings, n_points=257, tag="seg0")
            mc.main(**settings, n_points=265, tag="seg1")
            repeated = mc.main(**settings, n_points=257, tag="seg2")
            self.assertEqual(calculate.call_count, 2)
            self.assertEqual(first.name, "sig95_fs128.0000_seg0_J48.nc")
            self.assertNotEqual(first, repeated)
            original = xr.load_dataset(first)
            self.assertNotIn("method", original.attrs)
            xr.testing.assert_identical(original, xr.load_dataset(repeated))

            settings["result_cache"].clear()
            self.assertEqual(first, mc.main(**settings, n_points=257, tag="seg0"))
            self.assertEqual(calculate.call_count, 2)
            self.assertFalse(settings["result_cache"])
            mc.main(**settings, n_points=257, tag="seg0", overwrite=True)
            mc.main(**settings, n_points=257, tag="seg3", g=.62)
            self.assertEqual(calculate.call_count, 4)
