"""Check shift enumeration, likelihood moments and finite posterior risks."""
import math
import unittest

import numpy as np
from scipy.integrate import quad

from experiments import wave_cycle as wc, wave_boundary as cert


class Cycle(unittest.TestCase):
    def test_fft_against_indexed_likelihoods(self):
        rng = np.random.default_rng(749)
        for n in (2, 3, 4, 5, 7, 16, 19):
            x, y = rng.choice((-1., 1.), (2, 13, n))
            e, f = rng.normal(size=(2, 13, n))
            a, b = wc.correlations(x, y, e, f)
            beta = .29
            u, v = beta*y+e, beta*x+f
            full = beta*(beta*a+b)
            check = np.empty_like(full)
            left, right = np.zeros(len(x)), np.zeros(len(x))
            for i in range(n):
                label = np.arange(n)+i
                check[:, i] = beta*np.sum(u*y[:, label % n]+x*v[:, label % n], axis=1)
                p = x*np.tanh(beta*v[:, label % n])
                q = y[:, label % n]*np.tanh(beta*u)
                left += np.prod((1+p)*(1+q), axis=1)
                right += np.prod((1-p)*(1-q), axis=1)
            np.testing.assert_allclose(full, check, atol=2e-14)
            np.testing.assert_allclose(wc.posterior(full), (left-right)/(left+right), atol=2e-14)
            np.testing.assert_allclose(wc.posterior(-np.roll(full, 1, axis=1)),
                                       -wc.posterior(check), atol=2e-14)

    def test_stable_high_confidence(self):
        scores = np.array([[9999., -9999.], [-25000., 100.], [5000., -1.]])
        np.testing.assert_array_equal(wc.posterior(scores), [0., -1., 1.])

    def test_moments_by_integrating_conditional_likelihood(self):
        for beta in (.001, .037, .191):
            def integrand(x, power):
                density = math.exp(-.5*(x-beta)**2)/math.sqrt(2*math.pi)
                return density*math.log(2/(1+math.exp(-2*beta*x)))**power
            one, two = [quad(integrand, -12, 12, args=(p,), epsabs=1e-14)[0] for p in (1, 2)]
            np.testing.assert_allclose(wc.moments(beta, 128), [2*one, 2*(two-one*one)], atol=2e-14)

    def test_policy_at_both_endpoints_and_blank(self):
        w = np.array([-1., 0., 1.])
        r = wc.conditional(w, float(cert.TILT), 144)
        for i, v in enumerate((-1, 0, 1)):
            for point, bound in zip(r[:, i], cert.conditional(v), strict=True):
                self.assertLessEqual(float(bound.left()), point)
                self.assertGreaterEqual(float(bound.right()), point)
        expected = wc.evaluate(np.array([.25, .55, .75, .99]), 80)
        tested = wc.evaluate(-np.array([.25, .55, .75, .99]), 144)
        np.testing.assert_allclose(tested, expected, atol=5e-14, rtol=1e-13)

    def test_complete_uniform_sign_bound(self):
        for beta in (.05, .2, .4):
            q = beta**2
            def g(t):
                return (1-t)**(-2)/(1-t*t)
            self.assertAlmostEqual(.5*(g(q)-g(-q)), 2*q/(1-q*q)**3, places=13)
        with self.assertRaises(ValueError):
            wc.conditional(np.array([1.1]), .2, 128)


if __name__ == "__main__":
    unittest.main()
