from dataclasses import replace
from fractions import Fraction as F
import unittest

import numpy as np

from experiments import constrained_exact as exact, constrained_regret as cr
from experiments import constrained_exact_check as verify


class RationalDecisionTests(unittest.TestCase):
    def test_export_is_conservative(self):
        for bound in (F(0), F(1, 10), F(1, 3), F(1, 2**1090), F(1, 2**1074), F(5, 7)):
            display = verify.lower_display(bound)
            self.assertLessEqual(F(display), bound)
            self.assertLessEqual(F("%.17g" % display), bound)
        with self.assertRaises(ValueError):
            verify.lower_display(F(-1, 7))

    def setUp(self):
        self.table = exact.Table([1], [-1, 1], [["9/10", "1/10"]])

    def test_root_bounds(self):
        for r in [F(0), F(1, 3), F(3, 5), F(2)**4096, F(2)**-4096]:
            self.assertEqual(exact.root_upper(r*r), r)
        for r in [F(2), F(9, 7), F(1, 10**450+7), F(2**513)]:
            x = exact.root_upper(r)
            self.assertGreaterEqual(x*x, r)
            self.assertLessEqual(x*x, r*(1+F(1, 2**80))**2)
        with self.assertRaises(ValueError):
            exact.root_upper(-1)

    def test_fractional_segment_and_dual(self):
        result = exact.minimize(self.table, "9/10")
        self.assertEqual(result, exact.Optimum((F(-1, 8),), F(9, 10), F(9, 80), F(1, 8)))
        for wrong in [replace(result, price=F(0)), replace(result, ordinary=F(1)),
                      replace(result, action=(F(0),)), replace(result, price=F(-1))]:
            with self.assertRaises(ArithmeticError):
                exact.validate(self.table, "9/10", [1], wrong)
        self.assertIsNone(exact.minimize(self.table, "1/10"))
        self.assertEqual(exact.minimize(self.table, 2).action, (1,))
        self.assertEqual(exact.minimize(self.table, 2, ["1/3"]).action, (F(1, 3),))

    def test_very_small_cost(self):
        eps = F(1, 10**90)
        q = exact.Table([1], [-1, 1], [[F(1, 2)+eps, F(1, 2)-eps]])
        self.assertIsNone(exact.minimize(q, 1-3*eps))
        self.assertEqual(exact.minimize(q, 1-eps).action, (F(-1, 2),))
        self.assertEqual(exact.minimize(q, 1+eps).action, (F(1, 2),))

    def test_tie_cutoff_and_empty_rows(self):
        q = exact.Table(["1/2", "1/2", 0], [-1, 0, 1],
                        [["1/2", 0, "1/2"], ["1/2", "1/2", 0], [1, 0, 0]])
        fit = exact.minimize(q, "3/4")
        self.assertEqual(fit.action[:2], (1, 0))
        self.assertEqual(fit.high, 0)
        empty = exact.Table([1], [-1], [[1]])
        self.assertEqual(exact.minimize(empty, 0).ordinary, 0)
        self.assertEqual(exact.certify(empty, [0], "1/10000").lower, 0)
        self.assertIsNone(exact.certify(empty, [-1], "1/10000").proposal)

    def test_certified_interval(self):
        p = F(1, 32)
        for z in (F(1, 10**4), F(1, 10**8), F(1, 10**20), F(1, 10**92)):
            def law(row):
                return exact.Table([p, p/2, 1-3*p/2], [-1, -z/2, 0, 1],
                                   [[0, 0, 0, 1], row, [1, 0, 0, 0]])
            q, other = law([0, 1, 0, 0]), law([0, 0, 1, 0])
            old = [0, 0, 0]
            answer = exact.certify(q, old, z, 3*p/2)
            for world, pi in ((q, p), (other, 3*p/2)):
                a, h = world.risks(answer.issued)
                original, high = world.risks(old)
                self.assertLessEqual(a, original)
                self.assertLessEqual(pi*answer.lower, high-h)
            self.assertEqual(answer.lower > 0, z < F(1, 10**4))
            self.assertEqual(answer.lower*3*p/2, exact.certify(q, old, z).lower)

    def test_different_guarantees_at_exact_tie(self):
        p, z = F(1, 32), F(1, 10000)
        b = (0, 0, 0)
        q = exact.Table([p, p/2, 1-3*p/2], [-1, -z/2, 0, 1],
                        [[0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 0, 0]])
        result = exact.certify(q, b, z, 3*p/2)
        self.assertEqual(result.lower, 0)
        a = (1, -z/2, 0)
        other = exact.Optimum(a, *q.risks(a), F(0))
        exact.validate(q, result.cap, [1, "1/5", 1], other)
        self.assertEqual(other.high, result.proposal.high)
        self.assertGreater(q.risks(b)[1]-other.high, sum(exact._penalty(q, b, a, z)))

    def test_independent_divergence(self):
        example = verify.baseline.interval(1/32, 1.e-4, .5)
        q, other = example.forecast, example.truth[1]
        d = verify.divergence(verify.convert(other), verify.convert(q))
        self.assertAlmostEqual(float(d), cr.divergence(other, q)["distance"], places=17)
        self.assertEqual(verify.divergence(verify.convert(q), verify.convert(q)), 0)
        with self.assertRaises(ValueError):
            verify.divergence(verify.convert(q), self.table)

    def test_invalid_inputs(self):
        for x, y, rows in (([1], [1], [[0]]), ([], [0], []), ([1], [1, 1], [[1, 0]]),
                           ([1], [0], [[1, 0]]), ([1], [2], [[1]]), ([1], [0], []),
                           ([1], [0, 1], [[2, -1]]), ([1], [-2], [[1]])):
            with self.assertRaises(ValueError):
                exact.Table(x, y, rows)
        for bad in (1., True, np.float64(1.)):
            with self.assertRaises(TypeError):
                exact.minimize(self.table, bad)
        for b, z, upper in (([1], 0, 1), ([2], 1, 1), ([], 1, 1), ([1], 1, 0), ([0], 1, 2)):
            with self.assertRaises(ValueError):
                exact.certify(self.table, b, z, upper)
        for limits in ([-1], [], [2]):
            with self.assertRaises(ValueError):
                exact.minimize(self.table, 2, limits)

    def test_against_linear_program(self):
        rng = np.random.default_rng(20261223)
        for _ in range(72):
            n = int(rng.integers(1, 7))
            x = [F(1, n)]*n
            y = [F(i, 4) for i in range(-4, 5)]
            rows = [[F(int(v), 32) for v in rng.multinomial(32, [1/9]*9)] for _ in x]
            table = exact.Table(x, y, rows)
            limit = [F(int(v), 8) for v in rng.integers(0, 9, size=n)]
            cap = F(int(rng.integers(2, 15)), 16)
            result = exact.minimize(table, cap, limit)
            law = cr.Law(*(np.asarray(col, dtype=float) for col in (x, y, rows)))
            baseline = np.zeros(n)
            delta = float(cap)-law.costs(baseline)[0].sum()
            linear = cr.linear([law], baseline, [delta], [0.], np.asarray(limit, float))
            self.assertEqual(linear is None, result is None)
            if result is not None:
                self.assertAlmostEqual(float(result.high), linear[1]*(law.prevalence() or 1.), places=10)
