"""Independent small examples of the finite binary and linked-sample calculations."""

from fractions import Fraction as F
import itertools as it
import math
import unittest

import numpy as np
from scipy.optimize import linprog

import audit
import enclose
from audit import risk


def two_sign_channel(z, w):
    # Paired symmetric outcomes with prior mass w_j / 2 at each sign of z_j.
    mass = np.tile(w, 2) / 2
    bias = np.r_[z, -z]
    return np.stack((mass*(1+bias), mass*(1-bias)))


def simulation_lp(source, target):
    # Solve for the kernel K itself. One nonnegative slack vector per
    # parameter bounds the coordinatewise positive part, whose sum is TV.
    n, k = source.shape[1], target.shape[1]
    dim = n*k + 2*k + 1
    obj = np.zeros(dim)
    obj[-1] = 1
    eq = np.zeros((n, dim))
    eq[:, :n*k] = np.kron(np.eye(n), np.ones((1, k)))
    constraints, rhs = [], []
    for sign in (0, 1):
        for j in range(k):
            line = np.zeros(dim)
            line[j:n*k:k] = source[sign]
            line[n*k+sign*k+j] = -1
            constraints.append(line)
            rhs.append(target[sign, j])
        line = np.zeros(dim)
        line[n*k+sign*k:n*k+(sign+1)*k] = 1
        line[-1] = -1
        constraints.append(line)
        rhs.append(0)
    fit = linprog(obj, A_ub=constraints, b_ub=rhs,
                  A_eq=eq, b_eq=np.ones(n), bounds=(0, None), method="highs")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.fun


class AuditTests(unittest.TestCase):
    def test_deficiency_via_kernels(self):
        rng = np.random.default_rng(2419)
        laws = [(np.array([0.]), np.ones(1)),
                (np.array([1.]), np.ones(1)),
                (np.array([0., 1.]), np.array([.4, .6])),
                (np.array([.6]), np.ones(1))]
        for length in (2, 3, 4):
            laws.append((rng.random(length), rng.dirichlet(np.ones(length))))
        for source, target in it.product(laws, repeat=2):
            direct = simulation_lp(two_sign_channel(*source), two_sign_channel(*target))
            transform, _ = audit.deficit(audit.Law(*source), audit.Law(*target))
            self.assertAlmostEqual(direct, transform, places=9)

    def test_binomial_bounds(self):
        for n in range(13):
            for r in [F(0), F(1, 10), F(2, 3), F(999, 1000)]:
                counts = enclose.binomial(n, r)
                p, q = (1+r)/2, (1-r)/2
                tv = sum(abs(F(c, sum(counts))-math.comb(n, k)*p**k*q**(n-k))
                         for k, c in enumerate(counts))/2
                self.assertLessEqual(tv, F(n*(n+1), enclose.BINS))

    def test_sandwich(self):
        for point, m in it.product(enclose.SETTINGS, enclose.SIZES):
            D, a, lo, weak = enclose.specifications(point, m, "weak")
            strong = enclose.specifications(point, m, "strong")[-1]
            self.assertLessEqual(16*m*lo*lo, 1)
            self.assertGreater(16*m*(lo+F(1, enclose.SCALE))**2, 1)
            self.assertEqual(weak, lo)
            self.assertLess(strong, 1)
            for y, b, s in it.product([-1, 1], repeat=3):
                freq = (1-a*lo*y)/2
                corr = lo/(1-a*lo*y)
                self.assertGreaterEqual(strong, corr)
                projected = sum((1+h*s*strong)/2 * (1+b*h*corr/strong)/2
                                for h in [-1, 1])
                self.assertEqual(freq*projected, (1-a*lo*y+b*s*lo)/4)

    def test_weighted_cost_and_integrated_slopes(self):
        z = np.linspace(0, 1, 41)
        for point, m in it.product(enclose.SETTINGS, (31, 2039)):
            D, a = enclose.SETTINGS[point]
            p = risk.Problem(float(D), float(a), .25/math.sqrt(m))
            for t in np.linspace(0, 1, 21):
                costs = audit.costs(z, p, t)
                slopes = np.diff(costs) * (len(z)-1)
                self.assertLessEqual(max(slopes), 1e-10)
                self.assertGreaterEqual(min(slopes), -.4500000001)
                self.assertLessEqual(np.diff(slopes).max(), 1e-9)
                for j in (0, 1, 14, 26, 40):
                    f = risk.Frontier(p, z[j:j+1], np.ones(1))
                    self.assertAlmostEqual(costs[j], f.value(t), places=10)

    def test_e_product_with_null(self):
        # For a fixed scalar test the null has E[value] <= 0.
        # Enumerate every iid triple, including endpoint outcomes.
        values = [F(-3, 10), F(1, 10)]
        weights = [F(1, 4), F(3, 4)]
        for step in range(1, 20):
            bet = F(step, 20)/abs(min(values))
            expect = sum(math.prod(weights[j]*(1+bet*values[j]) for j in outcome)
                         for outcome in it.product((0, 1), repeat=3))
            self.assertEqual(expect, 1)

    def test_sign_certificates_against_float_duals(self):
        for point, design in it.product(enclose.SETTINGS, enclose.MASKS):
            m = 31
            cert = enclose.certify(point, m, design)
            D, a = enclose.SETTINGS[point]
            p = risk.Problem(float(D), float(a), .25/math.sqrt(m))
            for which in ("weak", "strong"):
                channel = audit.channel(point, m, design, which)
                lo, hi, _, _ = risk.Frontier(p, channel.z, channel.w).solve(tol=2e-12)
                self.assertLess(float(cert["lower"]), hi+2e-11)
                self.assertGreater(float(cert["upper"]), lo-2e-11)


if __name__ == "__main__":
    unittest.main()
