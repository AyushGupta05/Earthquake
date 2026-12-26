import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from experiments.dominance import Dominance
from experiments.guard_audit import cvar_band
from experiments.guarded import act, apply, RESERVE, solve
from experiments.pricing import guarded_cap, choose, price
from experiments.projection import UniformBins
from experiments.stoploss import error_band, relative_stop, maximum, density_jumps


class StopLossTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(319)
        self.p = self.rng.random((13, 24))
        self.p[self.p < .15] = 0.
        r = self.rng.uniform(-.8, 6., len(self.p))
        self.rule = Dominance(UniformBins(self.p, lower=-.5, width=.25), r, 4.8, 1.41)
        self.a = np.minimum(r+self.rng.uniform(0., 1.8, len(r)), self.rule.cap)
        self.w = self.rng.uniform(.2, 2., len(r))

    def test_continuous_stop_loss_against_integration(self):
        r = self.rule
        np.testing.assert_allclose(relative_stop(r, self.a, 0.), r.costs(self.a)[0], atol=2e-14)
        step = 1.e-4
        grid = np.arange(-.5+step*.5, 5.5, step)
        for i in [0, 4, 10]:
            p = np.repeat(r.F.p[i], 2500)/2500
            q = p*np.where(grid < r.switch[i], r.rho[i], 1/r.rho[i])
            for z in [0., .37, 1.8, 4.]:
                u = np.maximum(abs(self.a[i]-grid)-z, 0)-np.maximum(abs(r.r[i]-grid)-z, 0)
                self.assertAlmostEqual(relative_stop(r, self.a, z)[i], np.sum(q*u), delta=7.e-5)

    def test_knot_scan_against_independent_grid_and_maximizer(self):
        for lo, hi in [(0., 6.), (.89, 2.1), (.31, .51)]:
            mx = maximum(self.rule, self.a, self.w, lo, hi)
            def val(v):
                return np.average(relative_stop(self.rule, self.a, v), weights=self.w)
            z = np.linspace(lo, hi, 243)
            values = np.array([val(u) for u in z])
            j = int(values.argmax())
            res = minimize_scalar(lambda x: -val(x), bounds=(z[max(0,j-1)], z[min(j+1,len(z)-1)]),
                                  method="bounded", options={"xatol":1.e-12})
            self.assertAlmostEqual(mx.value, val(mx.where), delta=3.e-13)
            self.assertGreaterEqual(mx.value+2.e-13, max(values[j], -res.fun))
            self.assertLess(mx.endpoint_error, 1.e-12)

    def test_exact_boundary_switch_and_empty_bins(self):
        f = UniformBins([[1,0,2], [2,1,0]], lower=0, width=1)
        r = Dominance(f, [1., .5], 3., 2.)
        k, jump = density_jumps(r)
        for t in [.02, .3, .56, 1.2, 2.5, 3.2]:
            d = (r.cdf(t+.00001)-r.cdf(t-.00001))/.00002
            np.testing.assert_allclose((jump*(k<t)).sum(1), d, atol=1.e-9)
        self.assertEqual(maximum(r, r.r, [1, 1], .4, 2.).value, 0.)
        with self.assertRaises(ValueError):
            maximum(r, r.r-.1, [1, 1], .4, 2.)

    def test_band_uniform_closed_form_and_density_bounds(self):
        for rho in (1., 1.5, 8.):
            r = Dominance(UniformBins([[1]], lower=0., width=2.), 1., 2., rho)
            a, b = error_band(r, [1.], .8, .97)
            self.assertAlmostEqual(a, max(.8/rho, 1-rho*.2))
            self.assertAlmostEqual(b, min(.97*rho, 1-.03/rho))

    def test_priced_stationarity(self):
        r = self.rule
        knots, lm, price0 = [.5, .71], [.17, 2., 3.], 3.
        x = act(r, price0, knots, lm)
        def cost(y):
            c, h = r.costs(y)
            return ((1+lm[0])*c+price0*h+sum(v*relative_stop(r, y, k)
                                               for v, k in zip(lm[1:], knots))
                    +sum(lm)*RESERVE*(y-r.r))
        v = cost(x)
        cap = np.minimum(r.cap, guarded_cap(r.r))
        for z in np.linspace(0, 1, 30):
            t = np.minimum(cap, r.r+z*(cap-r.r))
            self.assertTrue((v <= cost(t)+1.e-10).all())

    def test_exchange_small_case(self):
        # Long left tail for a few upward moves makes the extra constraint bind.
        p = np.array([[.025, 0, 0, 0, .4, .5, .075], [.0, .21, .02, .5, .27, 0, 0]])
        rule = Dominance(UniformBins(p, 0, 1), [4.7, 2.3], 6., 1.1)
        w = np.array([1., 1.])
        k, _, _ = price(rule, w, .25)
        target = choose(rule, k)
        band = error_band(rule, w)
        self.assertGreater(maximum(rule, target, w, *band).value, 0)
        sol = solve(rule, w, k)
        x = apply(rule, sol)
        self.assertTrue((x>=rule.r).all() and (x<=rule.cap).all())
        self.assertLessEqual(maximum(rule, x, w, *band).value, 1.e-12)
        self.assertLessEqual(np.average(rule.costs(x)[0], weights=w), 1.e-12)
        self.assertGreater(len(sol.knots), 0)

    def test_fractional_tail_exact_metric(self):
        a = np.array([3, 11, 4, 0., 2, 7])
        b = np.array([4, 9, 7, 6., 2, 1])
        res = cvar_band(a, b, .5, .75)
        self.assertAlmostEqual(res["d_CVaR95_exact"], 0.)
        self.assertAlmostEqual(res["d_CVaR99_exact"], 2/1.5)
        self.assertAlmostEqual(res["worst_d_CVaR"], 2/1.5)
        self.assertAlmostEqual(res["alpha_at_worst"], .75)


if __name__ == "__main__":
    unittest.main()
