"""Verify the Phase 1-A estimators on well-defined observations."""

import unittest

import numpy as np

from module_handmade.arase_aw_population import PopulationConfig,fit_rows


class AWPopulation(unittest.TestCase):
    def run_rows(self,*rows,n=10):
        data=np.array(rows,dtype=float)
        return fit_rows(data,np.isfinite(data),n,PopulationConfig())

    def test_symmetric_single_population(self):
        r=self.run_rows(np.r_[np.full(12,3.025),np.linspace(3.005,3.045,13)])
        np.testing.assert_allclose(r['location'][:,0],3.025,atol=1e-12)

    def test_outliers_huber_and_full_rmse(self):
        r=self.run_rows(np.r_[np.full(30,3.),[6.,7.,8.]])
        self.assertGreater(r['location'][0,0]-3.,.3)
        self.assertLess(r['location'][4,0]-3.,.04)
        self.assertTrue((r['full_rmse'][0,0]<=r['full_rmse'][1:,0]).all())
        self.assertEqual(r['fit_count'][2,0],30)

    def test_bimodal_equal_support_has_no_fallback(self):
        r=self.run_rows(np.repeat([3.,4.],20))
        self.assertEqual(r['fit_status'][3,0],4)
        self.assertTrue(np.isnan(r['location'][3,0]))

    def test_distinct_dominant_mode(self):
        r=self.run_rows(np.r_[np.full(25,3.),np.full(12,4.)])
        self.assertEqual(r['fit_status'][3,0],5)
        self.assertAlmostEqual(r['location'][3,0],3.)
        self.assertAlmostEqual(r['location'][0,0],(25*3+12*4)/37)

    def test_missing_and_minimum_counts(self):
        r=self.run_rows(np.r_[np.arange(9),np.nan],np.arange(10))
        self.assertTrue(np.isnan(r['location'][:,0]).all())
        self.assertEqual(r['fit_count'][0,0],9)
        self.assertEqual(r['fit_status'][0,1],5)
        self.assertEqual(r['fit_status'][2,1],2)


if __name__=='__main__':
    unittest.main()
