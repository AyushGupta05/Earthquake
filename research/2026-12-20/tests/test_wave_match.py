"""Independent checks for the same-input probability-of-success example."""
import itertools
import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import chi

from experiments import wave_match as m


class SameInput(unittest.TestCase):
    def test_action_and_losses(self):
        for z in (-9., -1., -.02, 0., .07, 5.):
            x = float(m.action(z))
            l = m.WIDTH

            def objective(q):
                def antiderivative(t):
                    return .5*t*np.abs(t)

                common = (antiderivative(q+l)-antiderivative(q))/l
                high = .5*(np.abs(q-1.)+np.abs(q-1.-l))
                return common+np.exp(z)*high

            self.assertAlmostEqual(objective(x), m.loss(z, False)+np.exp(z)*m.loss(z, True), places=12)
            self.assertLessEqual(objective(x), objective(np.linspace(-l, 1+l, 2001)).min()+1.e-12)

    def test_mixture_reference(self):
        def likelihood(x):
            return .5*(np.exp(-.5*(x-m.B)**2)+np.exp(-.5*(x+m.B)**2))

        x = np.linspace(-10, 10, 101)
        ratio = likelihood(x-m.A)/likelihood(x)
        np.testing.assert_allclose(m.logit(x, True), m.OFFSET+np.log(ratio), atol=1.e-13)
        self.assertTrue((np.diff(m.logit(x, True)) > 0).all())

    def test_joint_success_and_mean(self):
        tab = m.risks()
        base, good, wrong = (tab[name] for name in m.MODES)
        self.assertLess(good["overall_hi"], base["overall_lo"])
        self.assertLess(good["high_hi"], .95*base["high_lo"])
        self.assertLess(wrong["high_hi"], good["high_lo"])
        self.assertGreater(wrong["overall_lo"], base["overall_hi"])
        law = {r["rare_events"]: r for r in m.budgets(tab)}
        self.assertGreater(law[16]["mean_overall_lo"], base["overall_hi"])
        self.assertLess(law[32]["mean_overall_hi"], base["overall_lo"])
        self.assertLess(law[32]["mean_high_hi"], .95*base["high_lo"])
        self.assertGreater(good["overall_lo"]*(1.-m.sharper())+wrong["overall_lo"]*m.sharper(),
                           base["overall_hi"])

    def test_pair_sign_by_all_designs(self):
        self.assertEqual(m.sign_error(0), .5)
        for n in (1, 2, 3, 4):
            err = []
            for z in itertools.product((-1., 1.), repeat=2*n):
                x = np.array(z).reshape((n, 2))
                power = np.square(x[:, 0]-x[:, 1]).sum()
                err.append(ndtr(-m.B*np.sqrt(power/2.)))
            self.assertAlmostEqual(np.mean(err), m.sign_error(n), places=13)
        self.assertLess(m.sign_error(32), m.sharper())

    def test_rank_four_kernel(self):
        # Replace the amplitude channel by a symmetric finite-output channel.
        # Independently integrate all joint states of the two lists at n=2.
        r = .31
        states = np.asarray(list(itertools.product((-1., 1.), repeat=2)))
        def kernel(v):
            z, u = states.T
            part = 1.-v*r*np.outer(z, u)
            return part*part.T
        plus, minus = kernel(1.), kernel(-1.)
        np.testing.assert_allclose(np.linalg.svd(plus/4., compute_uv=False), [1., r, r, r*r])
        def marginal(mat):
            direct = np.einsum("ik,jl->ijkl", mat, mat)
            return (direct+direct.swapaxes(2, 3))/2.
        a, b = marginal(plus), marginal(minus)
        self.assertAlmostEqual(np.mean(a*a), m.permutation_moment(2, r*r), places=13)
        self.assertAlmostEqual(np.mean(a*b), m.permutation_moment(2, -r*r), places=13)

    def test_cycles_and_asymptote(self):
        q = m.correlation()
        self.assertLess(m.uniform_bound(), m.sharper())
        for x in (-q, q, -.73, .73):
            for n in (0, 1, 4, 6):
                self.assertAlmostEqual(m.permutation_moment(n, x), m.enumerate_moment(n, x), places=12)
        for n in m.BUDGETS:
            self.assertGreaterEqual(m.hidden_bound([n//2]*2, q), m.sharper())
        integral = quad(lambda t: chi.pdf(t, 4)*ndtr(-t*math.sqrt(q/(1.-q))), 0., np.inf)[0]
        self.assertAlmostEqual(integral, m.limiting_error(q), places=12)

    def test_invalid_inputs(self):
        for fn, arg in ((m.sign_error, -1), (m.limiting_error, 1.), (m.enumerate_moment, 9)):
            with self.assertRaises(ValueError):
                fn(arg) if fn is not m.enumerate_moment else fn(arg, .1)


if __name__ == "__main__":
    unittest.main()
