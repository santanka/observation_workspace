"""Cases for a turnover decision in a fixed conventional wave-number domain."""

from unittest import TestCase

import numpy as np

from module_handmade import arase_turnover as turn
from module_handmade import arase_daw_fit as daw
from module_handmade.arase_kaw_fit import _epsilon_grid


class TestTurnover(TestCase):
    def setUp(self):
        self.config = turn.TurnoverConfig(smoothing_bins=1)

    def check_curve(self, median, status, good=None):
        m=np.asarray(median,float)
        edges=np.arange(len(m)+1)*.1
        result=turn.detect_turnover(m,np.ones(len(m),bool) if good is None else good,edges,.5,self.config)
        self.assertEqual(result[2],status)
        if status!='confirmed':
            self.assertTrue(np.isnan(result[1][2]))
        return result

    def test_monotonic_flat_and_small_fluctuations(self):
        first=self.check_curve([0,.15,.25,.4,.51],'no_turnover')
        self.assertTrue(np.isnan(first[1]).all())
        self.check_curve([0,.15,.25,.40,.40,.40],'no_turnover')
        self.check_curve([0,.3,.28,.26,.29,.28],'no_turnover')

    def test_contiguous_decline_and_cutoff_at_peak_upper_edge(self):
        peak,cuts,_,drop,end,*_=self.check_curve([0,.15,.5,.41,.27,.14],'confirmed')
        np.testing.assert_array_equal(peak,[2,2])
        np.testing.assert_allclose(cuts,10**.3)
        self.assertEqual(end,5)
        self.assertAlmostEqual(drop,.36)

    def test_competing_peaks(self):
        self.check_curve([0,.48,.3,.24,.5,.4,.24],'ambiguous_turnover')
        self.check_curve([0,.5,.37,.26,.49,.3,.15],'ambiguous_turnover')

    def test_insufficient_high_side_and_gap(self):
        self.check_curve([0,.4,.32,.14,.06],'insufficient_support',[1,1,1,0,0])
        result=self.check_curve([0,.5,.43,np.nan,.25,.1],'insufficient_support')
        self.assertTrue(np.isnan(result[-1][3]))

    def test_residual_decrease_does_not_make_an_observed_turnover(self):
        observed=np.array([.15,.3,.4,.53,.69])
        theory=np.array([.12,.42,.72,1.02,1.32])
        self.assertTrue(np.all(np.diff(observed-theory)<0))
        self.check_curve(observed,'no_turnover')

    def test_high_wave_mixed_population_uses_observed_median(self):
        obs=np.repeat([.15,.35,.55,.45,.25],100)
        obs[350:370] = 1.0
        obs[450:469] = 1.3
        t=np.arange(len(obs))%60
        wave=10**np.repeat([.05,.15,.25,.35,.45],100)
        cfg=turn.TurnoverConfig(smoothing_bins=1)
        data,_,_=turn._statistics(np.stack((wave,wave)),obs,obs+.1,np.full(len(obs),daw.LOW),
                                     t,np.ones(60),np.arange(60.),np.ones(len(obs),bool),
                                     [.5,.5,.5],60.,10.,cfg)
        row=data.sel(wave_domain='reference',regime_code='low_beta_kaw')
        self.assertEqual(row.turnover_status.item(),'confirmed')
        self.assertAlmostEqual(row.cutoff_wave.sel(cutoff_rule='sustained').item(),10**.3)

    def test_fixed_cut_masks_and_exact_no_cutoff_reuse(self):
        wave=np.array([1.,2.,3.,np.nan,4.])
        regimes=np.array([0,0,0,0,1])
        valid=np.isfinite(wave)
        keep, high, unavailable=turn.cutoff_mask(np.array([2.,np.nan,np.nan]),regimes,wave,valid)
        np.testing.assert_array_equal(keep,[1,1,0,0,1])
        np.testing.assert_array_equal(high,[0,0,1,0,0])
        np.testing.assert_array_equal(unavailable,[0,0,0,1,0])
        grid=_epsilon_grid(.01)
        baseline=(.005,np.arange(len(grid),dtype=float),.3)
        output=turn._fit_masks([],regimes,np.ones(5),grid,keep[None,:],np.arange(5),3,[baseline])
        self.assertEqual(output[0][0],baseline[0])
        np.testing.assert_array_equal(output[1][0],baseline[1])

    def test_full_parent_denominator_on_restricted_fit(self):
        r=np.zeros((3,10))
        r[2,5:]=.7
        use=np.ones(10,bool)
        run=dict(final=use,solved=use,residual=r,kinetic=use,wave=np.arange(1.,11.))
        cfg=turn.spectral.SpectralConfig()
        row=turn._run_metrics(run,.001,np.arange(10)<5,np.arange(1.,11.),np.full(10,.1),np.arange(10),
                              np.ones(10),np.zeros(10),10.,dict(epsilon_max=.01,min_bins=3,electron_scale_max=1.),None,
                              np.zeros(10,int),cfg)
        self.assertEqual(row.fit_bin_count.item(),5)
        self.assertEqual(row.match_kinetic_fraction_03.item(),.5)
