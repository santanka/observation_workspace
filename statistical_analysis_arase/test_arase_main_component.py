"""Checks for observation-only population masks and loss comparisons."""

from unittest import TestCase

import numpy as np

from module_handmade import arase_daw_fit as daw
from module_handmade import arase_main_component as mc
from module_handmade.arase_kaw_fit import _epsilon_grid, _minimize_epsilon


class TestPopulation(TestCase):
    def _partition(self, y, config=mc.MainComponentConfig(), *, log_wave=None, times=None):
        n = len(y)
        times = np.arange(n) % 60 if times is None else times
        log_wave = np.full(n, .4) if log_wave is None else log_wave
        return mc.populations(log_wave, np.asarray(y), np.full(n, daw.LOW), times, np.arange(60.),
                              np.ones(60), 60., config, 10.)

    def test_population_can_favor_non_theoretical_peak_with_fixed_mask(self):
        rng = np.random.default_rng(312)
        y = np.r_[rng.normal(.7,.055,900), rng.normal(.1,.06,300)]
        masks, population = self._partition(y)
        self.assertEqual(population.peak_status.sel(population_regime='low_beta_kaw').item(),
                         mc.PEAK_STATUS.index('resolved'))
        self.assertGreater(masks[2,:900].sum(), 800)
        self.assertEqual(masks[2,900:].sum(),0)
        self.assertAlmostEqual(masks[1].mean(),.70,places=2)
        self.assertEqual(population.local_peak.sum().item(),2)
        np.testing.assert_array_equal(masks, self._partition(y)[0])

    def test_equal_peaks_and_missing_time_blocks(self):
        y = np.tile([.075,.775], 120)
        masks, pop = self._partition(y)
        self.assertFalse(masks[2].any())
        self.assertEqual(pop.peak_status.sel(population_regime='low_beta_kaw').item(),
                         mc.PEAK_STATUS.index('ambiguous'))
        _, pop = self._partition(y, times=np.arange(len(y))%7)
        self.assertEqual(pop.peak_status.sel(population_regime='low_beta_kaw').item(),
                         mc.PEAK_STATUS.index('insufficient_support'))

    def test_central_ties_retain_actual_selected_fraction(self):
        masks,pop=self._partition(np.full(60,.2))
        self.assertTrue(masks[1].all())
        self.assertEqual(pop.population_fraction.sel(subset='central',population_regime='low_beta_kaw').item(),1.)

    def test_broad_flat_histogram_is_unresolved(self):
        y = np.tile(np.arange(8)*.05+.025, 60)
        masks, population = self._partition(y)
        self.assertEqual(population.peak_status.sel(population_regime='low_beta_kaw').item(),
                         mc.PEAK_STATUS.index('unresolved'))
        self.assertFalse(masks[2].any())


class TestEstimator(TestCase):
    def _sample(self, size=1200):
        rng=np.random.default_rng(327)
        u=rng.uniform(.1,1.,size)
        vthi=np.full(size,1e5)
        k=rng.uniform(2.,7.,size)
        va=np.full(size,1000.)
        regimes=np.full(size,daw.LOW)
        fields=[k*u,u,va,vthi,np.full(size,20.),np.full(size,50.),np.full(size,.1),
                np.full(size,2e4),np.full(size,8e3)]
        return fields,regimes

    def _fit(self, fields, regimes, observed):
        cfg=mc.MainComponentConfig()
        log_wave=np.log10(fields[0]/fields[1])
        masks,_=mc.populations(log_wave,np.log10(observed/fields[2]),regimes,np.arange(len(observed))%60,
                               np.arange(60.),np.ones(60),60.,cfg,10.)
        grid=_epsilon_grid(.1)
        def objective(eps):
            return daw._rms(np.log10(observed)-np.log10(daw._evaluate_bins(fields,regimes,eps)[2]))
        epsilon,curve=_minimize_epsilon(objective,grid)
        before=masks.copy()
        solutions, cur, loss=mc.estimate(fields,regimes,observed,masks,grid,(epsilon,curve,objective(epsilon)),cfg,3)
        np.testing.assert_array_equal(before,masks)
        self.assertEqual(solutions[0],epsilon)
        return solutions

    def test_clean_daw_and_robustness_to_a_small_outlier_population(self):
        fields,regimes=self._sample()
        truth=.015
        observed=daw._evaluate_bins(fields,regimes,truth)[2]
        clean=self._fit(fields,regimes,observed)
        np.testing.assert_allclose(clean,truth,atol=1e-6)
        observed=observed.copy()
        observed[::20]*=10**2
        fitted=self._fit(fields,regimes,observed)
        self.assertLess(abs(fitted[3]-truth),abs(fitted[0]-truth))
        self.assertLess(abs(fitted[2]-truth),abs(fitted[0]-truth))

    def test_final_domain_and_common_intersection(self):
        fields,regimes=self._sample(25)
        regimes[:]=daw.HIGH
        observed=daw._evaluate_bins(fields,regimes,.02)[2]
        options=dict(electron_mass_kg=9.1093837e-31,high_k_min=3.,kinetic_limits=(1.,3.,1.))
        normal=mc._evaluation(.0,fields,regimes,observed,options)
        other=mc._evaluation(.02,fields,regimes,observed,options)
        common=normal['final'] & other['final']
        self.assertTrue(common.any())
        self.assertLess(common.sum(), normal['final'].sum())
        self.assertTrue(np.all(other['x'][common]>=3))
