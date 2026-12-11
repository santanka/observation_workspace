"""Analytic and synthetic limits of the Doppler Jacobian comparison."""

import unittest

import numpy as np

from module_handmade import arase_daw_fit as daw
from module_handmade import arase_daw_spectral as spectral
from module_handmade import arase_jacobian as jacobian


class DopplerJacobianTests(unittest.TestCase):
    def test_phase_derivatives_for_all_existing_regimes(self):
        k = np.geomspace(.0003, .2, 31)
        rho_i, d_e, tau, beta = 30., 10., 1.3, .4
        for regime in daw.MODEL_ORDER:
            step = k * 1e-5
            phase, term = jacobian.phase_derivative_term(regime, k * rho_i, k * d_e, tau, beta)
            hi = daw.phase_and_eb(regime, (k + step) * rho_i, (k + step) * d_e, tau, beta)[0]
            lo = daw.phase_and_eb(regime, (k - step) * rho_i, (k - step) * d_e, tau, beta)[0]
            np.testing.assert_allclose(term, phase + k * (hi - lo) / (2 * step), rtol=1e-9)

    def _solution(self, regime, epsilon, freq, speed):
        rho_i, d_e, tau, beta, v_a = 30e3, 10e3, 1.3, .4, 1600e3
        omega = 2 * np.pi * freq
        x = daw.solve_doppler(regime, omega * rho_i, speed, v_a, tau, beta, d_e / rho_i, epsilon)
        k = x / rho_i
        phase, term = jacobian.phase_derivative_term(regime, x, k * d_e, tau, beta)
        np.testing.assert_allclose(k * (speed + epsilon * v_a * phase) / omega, 1., atol=1e-11, rtol=0)
        return k, (speed + epsilon * v_a * term) / (2 * np.pi)

    def test_constant_direction_and_epsilon_zero_limits(self):
        freq = np.geomspace(.1, 2., 31)
        speed = np.full_like(freq, 11e3)
        support = np.ones((1, freq.size), bool)
        derivative, _ = jacobian.speed_derivative(freq, speed[None], support)
        for regime in daw.MODEL_ORDER:
            for epsilon in (0., .003):
                k, fixed = self._solution(regime, epsilon, freq, speed)
                total = fixed / (1 - k * derivative[0] / (2 * np.pi))
                np.testing.assert_allclose(total, fixed, rtol=1e-13)
                if not epsilon:
                    numerical, _, _ = spectral.frequency_jacobian(freq, k[None], support)
                    np.testing.assert_allclose(total, speed / (2 * np.pi), rtol=1e-13)
                    np.testing.assert_allclose(numerical[0], total, rtol=1e-13)

    def test_numerical_convergence_for_frequency_dependent_projection(self):
        for regime in daw.MODEL_ORDER:
            for epsilon in (0., .003):
                errors = []
                for size in (25, 49, 97):
                    freq = np.geomspace(.3, 3., size)
                    speed = 11e3 + 300 * freq + 90 * freq**2
                    k, fixed = self._solution(regime, epsilon, freq, speed)
                    support = np.ones((1, size), bool)
                    derivative, _ = jacobian.speed_derivative(freq, speed[None], support)
                    np.testing.assert_allclose(derivative[0, 1:-1], (300 + 180 * freq)[1:-1], rtol=1e-12)
                    total = fixed / (1 - k * (300 + 180 * freq) / (2 * np.pi))
                    numerical, _, _ = spectral.frequency_jacobian(freq, k[None], support)
                    errors.append(np.max(np.abs(numerical[0, 1:-1] / total[1:-1] - 1)))
                    if not epsilon:
                        self.assertTrue(np.all(total > fixed))
                self.assertLess(errors[-1], errors[0] / 10)

    def test_fold_and_projection_gaps(self):
        freq = np.arange(1., 9.)
        speed = 100 * freq**2
        support = np.ones((1, freq.size), bool)
        k, _ = self._solution(daw.LOW, 0., freq, speed)
        derivative, _ = jacobian.speed_derivative(freq, speed[None], support)
        np.testing.assert_allclose((k * derivative[0] / (2 * np.pi))[1:-1], 2.)
        numerical, folds, _ = spectral.frequency_jacobian(freq, k[None], support)
        self.assertTrue(folds.all())
        self.assertTrue(np.isnan(numerical).all())

        support[0, 3] = False
        cusp_edges = np.zeros((1, freq.size - 1), bool)
        cusp_edges[0, 5] = True
        derivative, cusp = jacobian.speed_derivative(freq, speed[None], support, cusp_edges)
        self.assertTrue(np.isnan(derivative[0, [3, 5, 6]]).all())
        np.testing.assert_array_equal(np.flatnonzero(cusp), [5, 6])
        self.assertEqual(derivative[0, 2], speed[2] - speed[1])
