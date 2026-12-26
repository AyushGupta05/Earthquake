"""Independent checks of the restricted training-views theory."""
import itertools
from math import comb, exp, sinh, sqrt
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr
from scipy.stats import binom, multivariate_normal

from experiments import wave_theory as pop
from experiments import wave_theory_checks as checks
from experiments import wave_theory_design as design
from experiments import wave_theory_extension as ext
from experiments import wave_theory_local as local
from experiments import wave_theory_sim as sim


def uniform_risk(action, lower):
    u = action-lower
    return (u*abs(u)-(u-pop.WIDTH)*abs(u-pop.WIDTH))/(2.*pop.WIDTH)


class PopulationTests(unittest.TestCase):
    def test_median_minimizes_conditional_absolute_error(self):
        grid = np.linspace(-.1, 1.1, 1_001)
        for z in (-30., -2., -.1, 0., .01, .4, 8., 50.):
            def objective(action):
                return uniform_risk(action, -.1) + exp(z)*uniform_risk(action, 1.)

            self.assertLessEqual(objective(pop.median(z)), np.min(objective(grid))*(1.+1.e-12))

    def test_integral_against_direct_absolute_loss(self):
        for shift, scale in ((-9., 2.5), (.2, 1.), (3., 4.)):
            def integrand(t):
                action = float(pop.median(shift+scale*t))
                return uniform_risk(action, -.1)*exp(-t*t/2.)/sqrt(2.*np.pi)

            direct = quad(integrand, -13., 13., points=[-shift/scale], epsabs=1.e-13)[0]
            self.assertAlmostEqual(pop.common_loss(shift, scale), direct, places=11)

    def test_reflection_and_mixture_bracket(self):
        z = pop.log_odds(.01)
        for key in ("high", "common"):
            self.assertAlmostEqual(getattr(pop.REFERENCE, key),
                                   getattr(pop.symmetric(z, 0.), key), places=12)
            approx = getattr(pop.symmetric(z, .35), key)
            bounds = [getattr(item, key) for item in pop.symmetric_bounds(z, .35, 4_096)]
            self.assertLess(bounds[0], approx)
            self.assertLess(approx, bounds[1])
        pos = pop.known(z, .35)
        neg = pop.known(z, .35, reversed_sign=True)
        self.assertEqual(pos.common, neg.common)
        self.assertLess(pos.high, neg.high)

    def test_tiny_prior_bracket(self):
        for mixed in (False, True):
            row = pop.frontier(.35, 1.e-30, .05, mixed)
            self.assertAlmostEqual(row["optimum_high"], row["high_cap"], places=10)
            self.assertEqual(row["decision"], "impossible")

    def test_focal_dual_and_primal(self):
        known, mixed = (pop.frontier(.35, .01, .05, flag) for flag in (False, True))
        self.assertLess(known["upper_change"], -5.e-5)
        self.assertGreater(known["high_slack_lower"], 0.)
        self.assertGreater(mixed["dual_change_lower"], 5.e-5)
        for row in (known, mixed):
            optimum = row["minimum_mae"]-row["reference_mae"]
            self.assertLessEqual(row["dual_change_lower"], optimum)
            self.assertLessEqual(optimum, row["upper_change"])

    def test_floor_and_inputs(self):
        with self.assertRaises(ValueError):
            pop.frontier(1., .01, .999, False)
        with self.assertRaises(ValueError):
            pop.log_odds(1.)
        with self.assertRaises(ValueError):
            pop.symmetric_bounds(0., 3.)


class AllocationTests(unittest.TestCase):
    def test_information_formula(self):
        for law in [*design.LAWS.values(), design.Variance(0., .98, .02)]:
            for n in range(1, 12):
                for k in range(n+1):
                    d = np.where(np.arange(n) < k, 1., -1.)
                    sigma = (law.tau2*np.outer(d, d)+law.nu2*np.ones((n, n))
                             + np.eye(n)*law.sigma2)
                    solved = np.linalg.solve(sigma, d)
                    self.assertAlmostEqual(np.sum(d*solved), law.weight(n, k), places=9)
            self.assertAlmostEqual(law.weight(2, 1), law.pair)

    def test_craig_against_every_flag_pattern(self):
        w = np.array([.7, 1.2, 1.9, 2.1])
        for p in (.001, .05, .5, .95):
            direct = 0.
            for h in itertools.product((0, 1), repeat=len(w)):
                probability = p**sum(h)*(1.-p)**(len(w)-sum(h))
                direct += probability*ndtr(-.35*sqrt(sum(w*h)))
            self.assertAlmostEqual(direct, design.craig(.35, p, w), places=12)

    def test_design_reduction_and_crossing(self):
        for law in design.LAWS.values():
            for n in (2, 4, 6, 8):
                item = design.allocation(law, .35, .01, n)
                self.assertGreater(item["enumerated"], 0)
            mu = design.crossing(.01, law.pair)
            if law.pair > 2.:
                one, two = design.exponents(mu, .01, law.pair)
                self.assertAlmostEqual(one, two, places=13)
                self.assertEqual(np.argmin(design.search(.35, .01, 128, law.pair)), 64)
            else:
                self.assertEqual(mu, 0.)
                self.assertEqual(np.argmin(design.search(.35, .01, 128, law.pair)), 0)

    def test_finite_mixture_can_be_optimal(self):
        # At this separate algebra check, the two endpoint allocations tie.
        # Strict convexity makes one pair and two singles strictly better.
        def gap(signal):
            e = design.search(signal, .01, 4, 4.)
            return e[0]-e[-1]

        signal = brentq(gap, .01, 1.5)
        e = [design.summation(signal, .01, 4-2*k, k, 4.) for k in range(3)]
        self.assertAlmostEqual(e[0], e[2], places=12)
        self.assertLess(e[1], min(e[0], e[2]))

    def test_invalid_covariance_and_count(self):
        with self.assertRaises(ValueError):
            design.Variance(.5, .5, 0.)
        with self.assertRaises(ValueError):
            design.LAWS["removable"].weight(2, 3)


class CorrespondenceTests(unittest.TestCase):
    def test_hidden_likelihood_including_all_permutations(self):
        rng = np.random.default_rng(19)
        for law, balanced in itertools.product(design.LAWS.values(), (True, False)):
            x, true, shuffled = sim.grouped_data(law, balanced, 25, rng)
            item = sim.group_scores(law, balanced, x, true, shuffled)
            orientations = np.array([1, 1, -1 if balanced else 1, -1])
            logs = []
            for j in range(2 if balanced else 3):
                same = np.isin(np.arange(4), [j, 3])
                sigma = law.covariance(orientations)
                sigma *= (same[:, None] == same)*np.outer(orientations, orientations)
                logs.append([multivariate_normal.logpdf(x.T, np.full(4, sign*sim.MU), sigma)
                             for sign in (1, -1)])
            logs = np.array(logs)
            positive, negative = logsumexp(logs, axis=0)
            np.testing.assert_allclose(item["hidden"], positive-negative, atol=2.e-13)
            lp, lm = logs[true, :, np.arange(x.shape[1])].T
            np.testing.assert_allclose(2.*sim.MU*item["oracle"], lp-lm, atol=2.e-13)

    def test_centering_can_hurt_and_help(self):
        for name, expected in (("removable", -1), ("irreducible", 1)):
            law = design.LAWS[name]
            scores = design.grouping_rates(law, .35, 2, False)
            self.assertEqual(np.sign(scores["centered"]-scores["shuffled_centered"]), expected)
            self.assertLess(scores["oracle"], min(scores[k] for k in scores if k != "oracle"))
            self.assertEqual(len(set(design.grouping_rates(law, .35, 2, True).values())), 1)

    def test_peer_slopes_and_failure(self):
        rows = list(checks.peer_rows())
        states = {k: [item for item in rows if item["law"] == k] for k in
                  ("iid", "split_iid", "degenerate", "opposing", "reversal")}
        for label, values in states.items():
            x = [v["bias"] for v in values]
            slope = np.diff([v["signed"] for v in values])/np.diff(x)
            if label == "opposing":
                self.assertIn(0., slope)
            elif label == "reversal":
                np.testing.assert_array_equal(slope, 1.)
            else:
                self.assertTrue(((slope >= -1.-1.e-12) & (slope <= -.5+1.e-12)).all())
                self.assertLessEqual(np.max(abs(1.+4.*slope/3.)), 1./3.+1.e-12)


class LabelAccessTests(unittest.TestCase):
    def test_affinity_asymptotics(self):
        for law in design.LAWS.values():
            limit = exp(pop.BASE**2)*sinh(sim.MU**2*law.pair)/2.
            for posterior in (False, True):
                value = ext.affinity_deficit(law, 2, 1., 800, quadratic=True, posterior=posterior)
                self.assertAlmostEqual(value/limit, 1., places=11)
            limit = 1.-exp(-sim.MU**2/(2.*law.tau2))
            low, boundary, high = (ext.affinity_deficit(law, n, 0., 800) for n in (128, 256, 384))
            self.assertLess(low, 1.e-30)
            self.assertLess(abs(boundary/limit-.5), .01)
            self.assertLess(abs(high/limit-1.), .01)

    def test_log_risk_selects_design_below_float_range(self):
        p = 1.-2.**-53
        rate = design.exponents(design.crossing(p, 2.1), p, 2.1)
        self.assertAlmostEqual(*rate, places=11)
        r = design.allocation(design.LAWS["removable"], 1.5, p, 2048)
        self.assertEqual(r["pairs"], 1024)
        self.assertLess(r["log_optimum_error"], -4000.)
        self.assertLess(r["max_log_discrepancy"], 1.e-7)

    def test_extreme_correlations_and_prevalence(self):
        item = ext.bounded_optimum(design.LAWS["removable"], .005)
        self.assertGreater(item["log_information_per_record"], 1200.)
        self.assertIsNone(item["information_per_record"])
        self.assertLessEqual(item["log_remaining_upper"], item["log_information_per_record"])
        for p, strength in ((1.-2.**-53, 4.), (.01, np.nextafter(2., 3.))):
            mu = design.crossing(p, strength)
            self.assertGreater(mu, 0.)
            x = mu**2/2.
            ratio = -np.expm1(-(strength-2.)*x)/((1.-p)*np.expm1(x)**2)
            self.assertAlmostEqual(ratio, 1., places=12)

    def test_bound_for_arbitrary_size(self):
        for law in design.LAWS.values():
            item = ext.bounded_optimum(law, 1.)
            self.assertLessEqual(item["remaining_upper"], item["information_per_record"])
            for n in range(1, 31):
                for k in range(n+1):
                    val = exp(pop.BASE**2)*sinh(sim.MU**2*law.weight(n, k))/n
                    self.assertLessEqual(val, item["information_per_record"]+1.e-12)

    def test_shuffled_pool_overlap_and_count_bounds(self):
        # Uniform placements of r marked records among m. The overlap is
        # hypergeometric. Bound its generating function without replacement.
        for m in range(1, 14):
            for r in range(1, m+1):
                for c in (1.01, 1.4, 2.):
                    gf = sum(comb(r, j)*comb(m-r, r-j)*c**j for j in range(r+1))/comb(m, r)
                    self.assertLessEqual(gf, (1.+(c-1.)*r/m)**r+1.e-10)
                j = np.arange(m-r+1)
                for alpha in (.1, .9):
                    reciprocal = np.sum(binom.pmf(j, m-r, alpha)/(r+j))
                    self.assertLessEqual(reciprocal, 1./(m*alpha)+1.e-12)


class DirectionTests(unittest.TestCase):
    def test_local_gain_and_kl_check(self):
        result = local.kl_check()
        self.assertGreater(result["deficit_lower"], .00004)
        self.assertLess(local.slope(), result["slope_bound"])
        rows = local.local_rows()
        for mixed, tolerance in ((True, .0001), (False, .02)):
            values = [x for x in rows if x["mixed"] == mixed]
            self.assertEqual(len(values), 3)
            self.assertLess(abs(values[-1]["gain_over_leading"]-1.), tolerance)

    def test_noncentral_t_and_mixture(self):
        rows = list(local.cap_rows())
        self.assertEqual(len(rows), 9)
        for d in (2, 8, 64):
            values = [x["direct"] for x in rows if x["dimension"] == d]
            self.assertTrue((np.diff(values) > 0.).all())
            # Uniform over signed coordinate vectors. The direction inner
            # product is +/-1 with probability 1/(2d) each, else zero.
            mu = .025
            chi2 = 2.*sinh(mu**2/2.)**2/d
            self.assertAlmostEqual(chi2/(mu**4/(2.*d)), 1., places=7)


if __name__ == "__main__":
    unittest.main()
