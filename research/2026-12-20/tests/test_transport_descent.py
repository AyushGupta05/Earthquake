import unittest

import numpy as np
from scipy.linalg import block_diag

from experiments.descent_checks import check, example
from experiments.transport_descent import Block, Design, Directions, Program, critical
from experiments.transport_fit import Frontier, Risk


ONE = Design(("mix",), False, False)


def task(p, x, y, ev, t=4.):
    return Block(np.asarray(p, float), np.atleast_2d(x).T.astype(float), np.asarray(y, float),
                 np.asarray(ev), np.ones(len(ev)), t)


class TestDescent(unittest.TestCase):
    def test_weak_equality(self):
        # A tie on a low event spends the whole improvement from the high event.
        b = task([1., 4.], [-1., 1.], [1., 5.], [3, 7])
        q = Program(Directions([b], 0.), ONE).solve()
        self.assertEqual(q.all_slope, 0.)
        self.assertEqual(q.gain, 1.)
        self.assertEqual(q.upper, 1.)
        self.assertEqual(q.status(), "positive")
        np.testing.assert_array_equal(q.direction, [1.])

    def test_effect_of_membership(self):
        b = task([2., 3., 7.], [1., -1., -1.], [3., 3., 5.], [1, 1, 2])
        q = critical(b, ONE)
        self.assertTrue(q["exact_index"])
        self.assertEqual((q["left"], q["right"]), (1., 1.))
        self.assertTrue(q["right_open"])
        self.assertAlmostEqual(q["positive_gain"], 1./3.)
        self.assertEqual(q["upper_bound"], 0.)

    def test_change_at_forecast(self):
        b = task([4.], [1.], [5.], [1])
        q = critical(b, ONE)
        self.assertFalse(q["right_open"])
        self.assertEqual(q["right"], 1.)
        self.assertEqual(q["index"], 2)
        c = task([4.], [1.], [4.], [1])
        self.assertEqual(critical(c, ONE)["index"], 0)

    def test_shared_improvement(self):
        b = task([4.5, 5.5, 2.], [1., -1., .25], [5.]*3, [1]*3)
        shared = Program(Directions([b], 1.), ONE).solve()
        sep = Program(Directions([b], 1., separate=True), ONE).solve()
        self.assertAlmostEqual(shared.gain, .25/3.)
        self.assertEqual(sep.status(), "bounded")
        self.assertEqual(sep.upper, 0.)

    def test_sign_ties(self):
        b = task([5., 5.], [1., -1.], [5., 5.], [1, 1])
        for r in [0., 1.]:
            np.testing.assert_allclose(Directions([b], r).evaluate([1.]).values, [1., 1.])

    def test_steep(self):
        # A low-label cost almost exactly cancels the high contribution.
        # Paying for one unit at 1e-5 requires a large dual multiplier.
        b = Block(np.array([2., 3.]), np.array([[1.00001, -2.e-6], [1., 0.]]),
                  np.array([1., 5.]), np.array([1, 2]), np.ones(2), 4.)
        q = Program(Directions([b], 0.), Design(("mix", "high"), False, False)).solve()
        self.assertAlmostEqual(q.gain, 1./6.)
        self.assertAlmostEqual(q.upper, 1./6.)
        self.assertGreater(q.multiplier, 1.e5)

    def test_foldwise(self):
        a = task([1., 3., 5.], [1., -1., 1.], [1., 3., 4.], [1, 2, 3])
        b = task([4., 5.], [1., -2.], [5., 5.], [4, 4])
        c = Block(np.r_[a.pool, b.pool], block_diag(a.x, b.x), np.r_[a.y, b.y],
                  np.r_[a.event, b.event], np.ones(5), 4.)
        for sep in (False, True):
            for r in (0., .5, 1., 1.5):
                grouped = Directions([a, b], r, separate=sep)
                for v in [[1., 1.], [-1., 1.], [1., -.5]]:
                    f = grouped.evaluate(v)
                    g = Directions([c], r, separate=sep).evaluate(v)
                    np.testing.assert_allclose(f.values, g.values)
                q = Program(grouped, ONE).solve()
                self.assertLessEqual(q.gain, q.upper+1.e-9)
                self.assertLess(q.upper-q.gain, 1.01e-7)

    def test_compare_finite(self):
        rng = np.random.default_rng(2026)
        for k in range(24):
            b, spec = example(rng, k)
            r = [0., .25, .5][k%3]
            d = Program(Directions([b], r), spec).solve()
            finite = Risk(b.pool, b.x, b.y, b.event, b.w, b.t, r, "shared")
            _, opt = Frontier(finite, spec).solve()
            self.assertLessEqual(-opt.values[1], d.upper+1.e-8)
            self.assertGreaterEqual(d.active_high, 1)
            self.assertLessEqual(d.active, spec.dim+1)

    def test_enumeration(self):
        rng = np.random.default_rng(412)
        for i in [2, 4, 6, 8, 12, 13, 15]:
            check(rng, i, bool(i%2))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            task([1., 2.], [1., 2.], [1., 2.], [0, 0])
        b = task([1.], [1.], [5.], [1])
        for r in (-1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                Directions([b], r)
        with self.assertRaises(ValueError):
            Directions([b, b], 0.)
        with self.assertRaises(ValueError):
            Directions([b], 0.).evaluate([1., 2.])
        with self.assertRaises(ValueError):
            Program(Directions([b], 0.))
        with self.assertRaises(ValueError):
            Directions([task([1.], [1.], [2.], [1])], 0.)
