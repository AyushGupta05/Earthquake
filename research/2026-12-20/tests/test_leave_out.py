import itertools
import unittest

import numpy as np
from scipy.optimize import brentq

from experiments import leave_out as lo
from experiments import leave_checks as proofs


class LeaveOut(unittest.TestCase):
    def test_reference_and_self_exclusion(self):
        rng = np.random.default_rng(177)
        for n in (1, 2, 19):
            y = rng.uniform(-.5, .5, (n, 3))
            h = rng.uniform(-.4, .4, (n, 3))
            bound = np.ones(n)
            factors = rng.uniform(.1, 2., (n, 8))
            factors[0, 0] = 0.
            log_e = lo.log_products(factors)
            reports, stats = lo.estimate(y, h, bound, [1., 2.], log_e)
            shares = lo.coefficients(y, h, bound, [1., 2.], log_e)
            b = max(1.+np.linalg.norm(x) for x in h)
            estimate = h.sum(0)
            for i in range(n):
                use = np.arange(n) != i
                remaining = (y[use]-h[use])/b
                movement = np.linalg.norm(remaining.sum(0))
                w = min(1., np.sqrt(.125)*movement/np.sqrt(np.sum(remaining**2)+17./8.))
                others = np.prod(factors[use], axis=0)
                self.assertAlmostEqual(shares["main"][i], w)
                np.testing.assert_allclose(np.exp(log_e[i]), others, atol=1.e-13)
                for key, alpha in lo.ALPHAS.items():
                    v = np.mean(others**(2.*alpha))*.25/lo.price(alpha)
                    self.assertAlmostEqual(shares[key][i], min(1., np.sqrt(v)))
                estimate += w*(y[i]-h[i])
                yy, ff = y.copy(), factors.copy()
                yy[i] *= -1.
                ff[i] = np.arange(8)
                new = lo.coefficients(yy, h, bound, [1., 2.], lo.log_products(ff))
                for key in set(shares)-{"current"}:
                    self.assertEqual(shares[key][i], new[key][i])
            np.testing.assert_allclose(reports["main"], estimate, atol=1.e-12)
            self.assertLessEqual(stats["movement"], stats["limit"])

    def test_large_log_products_and_invalid_arguments(self):
        factors = np.full((1024, 2), 10.)
        factors[:, 0] = 0.
        a = lo.evidence(lo.log_products(factors))
        self.assertTrue((a == 1.).all())
        a = lo.evidence(np.full((4, 2), -np.inf))
        self.assertFalse(a.any())
        with self.assertRaises(ValueError):
            lo.log_products([[-1.]])
        with self.assertRaises(ValueError):
            lo.price(.5)
        with self.assertRaises(ValueError):
            lo.radius(-1., .5)
        with self.assertRaises(ValueError):
            lo.coefficients(np.ones((4, 2)), np.zeros((4, 2)), np.ones(4),
                            [1., 1.], np.ones((4, 1)))
        zeros = np.zeros((4, 2))
        result, stats = lo.estimate(zeros, zeros, np.zeros(4), [0., 0.], zeros)
        self.assertEqual(stats["limit"], 0.)
        self.assertFalse(np.array(list(result.values())).any())

    def test_upper_root_and_bad_models(self):
        s = np.r_[0., .1, 1., 2., 5., 100., 5000., 1.e6, 1.e11]
        for eta in (1.e-60, .125, 1.):
            u, r = lo.radius(s, eta)
            h = np.log(2048.)-np.log(eta)
            def f(t):
                return t-np.sqrt(2.*t*(h+2.*np.log1p(t)))
            target = [brentq(lambda x:f(x)-v, 2.*h, 10.*(v+h+12.)) for v in s]
            np.testing.assert_allclose(u, target, rtol=5.e-12)
            self.assertTrue((np.diff(r) > 0.).all())
        y = np.ones((300, 1))
        h = y.copy()
        h[::2] *= -1.
        stats = lo.coefficients(y*0., h, np.ones(len(y)), [1., 1.], y)
        self.assertTrue((stats["guard"] == 1.).all())
        self.assertTrue((stats["main"] < .1).all())

    def test_rational_bound_and_sharp_constants(self):
        rows = list(proofs.certificate())
        self.assertTrue(all(item["coefficient"] > 0 for item in rows))
        self.assertEqual(len(rows), 34)
        a, d = proofs.poisson_price(8192, lo.RIDGE)
        self.assertAlmostEqual((a-1.)*8192, -.125, delta=.004)
        self.assertAlmostEqual((d-1.)*8192, .125, delta=.004)
        a, d, ratio = proofs.binary_price(20000, 32, 2.)
        self.assertGreater(a+d, 2.)
        self.assertAlmostEqual(a+d, ratio, places=10)
        for row in proofs.product_limit():
            if row["n"] == 4096 and row["power"] < .5:
                self.assertAlmostEqual(row["energy"], row["predicted"], delta=.01)

    def test_null_energy_and_off_diagonal_cost(self):
        z = [r for r in proofs.exact_shares() if r["shift"] == 0.]
        self.assertTrue(all(r["bias"] < 1.e-11 for r in z if r["covered"]))
        self.assertAlmostEqual(next(r["bias"] for r in z if r["method"] == "current"),
                               .008015343488831, places=11)
        # Four possible outcomes. Each share has second moment 1/2.
        signs = np.array(list(itertools.product([-1., 1.], repeat=2)))
        share = (signs[:, ::-1] > 0.).astype(float)
        ratio = np.var((signs*share).sum(1))/np.var(signs.sum(1))
        self.assertEqual(ratio, .75)
        self.assertGreater(ratio, np.mean(share**2))
        self.assertEqual(len(list(proofs.examples())), 128)
