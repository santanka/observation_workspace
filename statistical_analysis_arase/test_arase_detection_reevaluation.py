import unittest

import numpy as np
import xarray as xr

from module_handmade import arase_detection_reevaluation as reeval
from module_handmade import arase_turnover as turnover


class DetectionEvaluationTests(unittest.TestCase):
    def fixture(self, cutoff=(True,True,False,False)):
        labels=list(turnover.METHODS)
        start=np.datetime64('2022-09-01T22:37:00')
        end=start+np.timedelta64(60,'s')
        row=xr.Dataset(dict(window_id='window',window_start=start,window_end=end,window_duration_sec=60.,
                            reference_epsilon=.002,initial_bin_count=('method',[4]*7),
                            daw_fit_success=('method',[True]*7),epsilon_at_upper_bound=('method',[False]*7)),
                       coords={'method':labels})
        candidate=np.ones((2,2),bool)
        mask=np.tile(candidate,(7,1,1))
        residual=np.tile([[.05,.07],[.7,.9]],(7,1,1))
        bins=xr.Dataset(dict(initial_candidate=(('time','freq'),candidate),
                             cutoff_mask=(('cutoff_rule','time','freq'),np.reshape(cutoff,(1,2,2))),
                             final_evaluation=(('method','time','freq'),mask),
                             detection_kinetic_mask=(('method','time','freq'),mask),
                             fit_mask=(('method','time','freq'),np.zeros_like(mask)),
                             eb_residual=(('method','time','freq'),residual),
                             log_normalized_observed_eb=(('time','freq'),np.full((2,2),.4)),
                             taylor_eb_residual=(('time','freq'),np.full((2,2),.3)),
                             regime_at_time=('time',[0,0]),time_support_sec=('time',[30.,30.])),
                        coords={'method':labels,'cutoff_rule':['sustained']},
                        attrs=dict(window_id='window',window_start=str(start),window_end=str(end),reference_epsilon=.002))
        return row,bins

    def test_restriction_ignores_fitting_population_and_keeps_original_denominators(self):
        row,bins=self.fixture()
        result=reeval.evaluate(row,bins,{})
        r=result.sel(evaluation_domain='restricted')
        self.assertTrue(r.detected.all())
        self.assertFalse(result.detected.sel(evaluation_domain='full').any())
        np.testing.assert_array_equal(r.evaluation_bin_count,[2]*7)
        np.testing.assert_allclose(r.f_match_abs,.5)
        np.testing.assert_allclose(r.f_match_given_kinetic,1.)
        np.testing.assert_allclose(r.f_coverage_nominal,.5)
        np.testing.assert_allclose(r.f_retained*r.f_kinetic*r.f_match_given_kinetic,r.f_match_abs)
        np.testing.assert_allclose(r.log_rmse.sel(theory='AW'), .4)

    def test_no_cutoff_and_undefined_conditional_fraction(self):
        row,bins=self.fixture((True,)*4)
        bins['detection_kinetic_mask']=xr.zeros_like(bins.detection_kinetic_mask)
        result=reeval.evaluate(row,bins,{})
        xr.testing.assert_equal(result.isel(evaluation_domain=0,drop=True),result.isel(evaluation_domain=1,drop=True))
        np.testing.assert_array_equal(result.f_match_abs,0.)
        self.assertTrue(result.f_match_given_kinetic.isnull().all())
        self.assertFalse(result.criterion_pass.sel(criterion='kinetic_match').any())

    def test_invalid_in_each_method_is_separate_from_common_fit_support(self):
        row,bins=self.fixture()
        bins.final_evaluation.values[0,0,1]=False
        result=reeval.evaluate(row,bins,{}).sel(evaluation_domain='restricted')
        self.assertEqual(result.common_count.item(),1)
        self.assertEqual(result.evaluation_bin_count.values[1],2)
        self.assertAlmostEqual(result.common_log_rmse.sel(theory='DAW').values[1],.05)


if __name__=='__main__':
    unittest.main()
