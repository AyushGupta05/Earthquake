import itertools
import math
import unittest

import numpy as np
from scipy.integrate import quad

from experiments import fast_switch as switch
from experiments import resolvent, fast_checks


def independent(x, t):
    b = math.exp(t)

    def h(u):
        z = math.prod(1.-u+u*f for f in x)
        return z/b if z <= b else 1.+math.log(z/b)
    return quad(h, 0., 1., limit=200, epsabs=1.e-12, epsrel=1.e-12,
                points=np.linspace(0., 1., 50))[0]


class ModifiedSwitch(unittest.TestCase):
    def test_integral_against_adaptive_reference(self):
        rng = np.random.default_rng(190)
        for t in (0., .1, 1., 3., 6.):
            for x in ([], [0.], [2.], [1.]*10, [12., 0.],
                      [2., 2., 1.e-9], [40., .05, .5, 1.4], [0., *[8.]*15],
                      np.exp(rng.uniform(-2., 2., 69))):
                v, c = np.unique(x, return_counts=True)
                value = switch.integral(v, c, t)
                self.assertAlmostEqual(value, independent(x, t), delta=5.e-10)
            self.assertAlmostEqual(switch.integral([2., 0.], [2, 3], t),
                                   independent([2., 2., 0., 0., 0.], t), places=11)

    def test_crossing_closer_than_spacing(self):
        t = switch.parameters(32, .01)[2]
        for i in (29, 30):
            z = switch.integral([32., 0.], [i, 31-i], t)
            expected = independent([32.]*i+[0.]*(31-i), t)
            self.assertAlmostEqual(z, expected, delta=1.e-8)

    def test_threshold_and_equality(self):
        for k in (1, 3, 11, 32, 127):
            xi, gamma, t = switch.parameters(k+1, .25, .01)
            self.assertAlmostEqual(xi+gamma, .25)
            old = resolvent.level(k, .25)
            self.assertLess(t-old, -2.*math.log(.99))
            p = math.exp(-t/k)
            for s in (0, k//2, k):
                v = switch.integral([1./p, 0.], [s, k-s], t)
                exact = sum(math.comb(s, j)/(p**j*math.comb(k, j)) for j in range(s+1))/(k+1)
                self.assertAlmostEqual(v*math.exp(t), exact, places=10)
            self.assertAlmostEqual(v*gamma*math.exp(t), 1., places=11)
            spread = np.linspace(-2., 2., k) if k > 1 else np.zeros(1)
            bank = np.exp(spread+t/k)
            wt = switch.response(np.r_[bank, 0.], gamma, t)[1]
            self.assertAlmostEqual(wt[-1], 1., places=11)

    def test_stability(self):
        rng = np.random.default_rng(191)
        for _ in range(30):
            t = rng.uniform(.01, 8.)
            x = np.exp(rng.uniform(-20., 20., 6))
            c = rng.integers(1, 9, size=len(x))
            v, single = switch.deleted(x, c, t)
            r = single/v
            cost = c@((1.-r)**2/(2.*np.maximum(1., r)))
            self.assertLessEqual(cost, 1.+max(1., t)+1.e-10)

    def test_checks(self):
        a = next(fast_checks.dropout())
        self.assertGreater(a["inflation"], 1.)
        for item in (next(fast_checks.stability()), next(fast_checks.vectors()),
                     next(fast_checks.sparse())):
            self.assertTrue(np.isfinite([v for v in item.values()
                                         if not isinstance(v, str)]).all())
        w = fast_checks.cancellation(4, 12)
        self.assertLess(w["softened"], w["raw"])
        self.assertLess(abs(w["raw_plus"]-.5), .15)

    def test_covariance_and_bias(self):
        p = np.array([.2, .75, .36, .5])
        directions = np.array([[1., 1.], [1., 0.], [0., 1.], [1., -1.]])
        support = np.array(list(itertools.product((0., 1.), repeat=len(p))))
        mass = np.prod(np.where(support, p, 1.-p), axis=1)
        answer, data = [], []
        for bits in support:
            z = (bits-p)[:, None]*directions
            x = np.column_stack([bits/p, (1.-bits)/(1.-p), .8*bits/p])
            a, w, limit = switch.estimate(z, 0.*z, 2., x, eta=.25, prior=[.6, .3, .1])
            self.assertTrue(((w >= 0.) & (w <= 1.)).all())
            self.assertLessEqual(np.linalg.norm(a-z.mean(0)), limit)
            answer.append(a)
            data.append(z.mean(0))
        np.testing.assert_allclose(mass@np.array(answer), 0., atol=1.e-13)

        def cov(values):
            return np.einsum("s,si,sj->ij", mass, values, values)
        self.assertGreaterEqual(np.linalg.eigvalsh(.25*cov(data)-cov(answer))[0], -1.e-13)

    def test_all_failure_recovery_and_omission(self):
        n = 512
        xi, gamma, t = switch.parameters(n, .25)
        p = math.exp(-t/(n-1))
        y, h = np.zeros((n, 1)), np.full((n, 1), p)
        x = y/p
        a, w, limit = switch.estimate(y, h, 1., x)
        np.testing.assert_allclose(a, 0., atol=1.e-13)
        self.assertLess(limit, 2.)
        self.assertAlmostEqual(switch.response(x[:, 0], gamma, t)[0], gamma/(n+1))
        self.assertGreater(switch.guard(511.*p, 511.*p*p, xi), .99)
        x[0] = 10.
        y[0] = 1.
        self.assertAlmostEqual(w[0], switch.estimate(y, h, 1., x)[1][0])
        for bad in (np.ones((n, 0)), np.zeros((n-1, 1)), -np.ones((n, 1))):
            with self.assertRaises(ValueError):
                switch.estimate(y, h, 1., bad)
        for v, c in (([-1.], [2]), ([1., 1.], [2]), ([1.], [1.5]), ([1.], [1_000_000])):
            with self.assertRaises(ValueError):
                switch.integral(v, c, 1.)
