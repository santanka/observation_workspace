"""Boundary and missing-support checks for the epsilon objective replay."""
import unittest

import numpy as np

from module_handmade.arase_epsilon_uncertainty import block_weights, estimates, weighted_percentile


class EpsilonResampling(unittest.TestCase):
    def test_exact_probability(self):
        weights, probability, method = block_weights(6)
        self.assertEqual(method, 'exact_multinomial')
        self.assertEqual(weights.shape, (462, 6))
        np.testing.assert_array_equal(weights.sum(axis=1), 6)
        self.assertAlmostEqual(probability.sum(), 1)
        np.testing.assert_allclose(probability @ weights, np.ones(6))

    def test_missing_solution_penalty_and_empty_draw(self):
        grid = np.array([0., .01, .1])
        counts = np.array([[30.,0.],[29.,0.],[30.,0.]])
        squares = np.array([[30.,0.],[0.,0.],[4.,0.]])
        fits, _, _, loss = estimates(grid,squares,counts,np.array([30,0]),
                                      np.array([[2,0],[1,1],[0,2]]),30)
        np.testing.assert_equal(fits, [.1,.1,np.nan])
        self.assertTrue(np.isinf(loss[:,1]).all())

    def test_flat_and_multiple_minima_use_lowest_trial(self):
        grid = np.array([0., .01, .1])
        counts = np.full((3,2),30.)
        for sums in ([.1,.1,.1],[.1,.2,.1]):
            squares = np.broadcast_to(np.array(sums)[:,None],counts.shape)
            eps, *_ = estimates(grid,squares,counts,np.array([30,30]),np.ones((1,2)),30)
            self.assertEqual(eps.item(), 0.)

    def test_inverse_weighted_cdf(self):
        result = weighted_percentile(np.array([.01,0.,np.nan,.1]),np.array([.2,.2,.5,.1]),
                                     [.05,.4,.41,.8,.9])
        np.testing.assert_equal(result,[0.,0.,.01,.01,.1])
