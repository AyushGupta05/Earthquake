"""Independent row-wise LP and exact small examples for correction ceilings."""
from fractions import Fraction as Q
import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.correction_frontier import loss, paths, solve


def lp(y, b, a, high, cap, two, reverse):
    """One epigraph per observation, no knots or dual solving from the study."""
    n = len(y)
    x = a - b
    step = np.column_stack((x.clip(min=0), x.clip(max=0))) if two else x[:, None]
    k = step.shape[1]
    all_rows = np.ones(n)
    budget, objective = (high, all_rows) if reverse else (all_rows, high)
    return linprog(np.r_[np.zeros(k), objective],
                   A_ub=np.vstack((np.c_[step, -np.eye(n)],
                                   np.c_[-step, -np.eye(n)],
                                   np.r_[np.zeros(k), budget])),
                   b_ub=np.r_[y - b, b - y, float(cap)],
                   bounds=[(0, 1)] * k + [(0, None)] * n, method="highs")


def direct(y, b, a, high, actions):
    total = rare = Q()
    for yi, bi, ai, r in zip(y, b, a, high, strict=True):
        t = actions[0 if len(actions) == 1 or ai >= bi else 1]
        err = abs(Q(float(yi)) - Q(float(bi)) - t * (Q(float(ai)) - Q(float(bi))))
        total += err
        if r:
            rare += err
    return total, rare


class FrontierTest(unittest.TestCase):
    def test_prices_and_flat_path(self):
        y = np.array([1., 0., 0., -1.])
        b = np.zeros(4)
        a = np.array([1., 1., 1., -1.])
        common, split = paths(y, b, a, y >= 1.)
        # Moving down on the fourth record exactly finances the upward step.
        self.assertEqual(solve(split, 2).actions, (Q(1), Q(1)))
        self.assertEqual(solve((common,), 2).high, 0)
        sol = solve(split, Q(4, 3))
        self.assertEqual((sol.actions, sol.overall, sol.high, sol.multiplier),
                         ((Q(1, 3), Q(1)), Q(4, 3), Q(2, 3), Q(1)))
        self.assertEqual(solve(split, Q(2, 3), reverse=True).overall, Q(4, 3))
        self.assertIsNone(solve(split, Q(9, 10)))
        self.assertIsNone(solve(split, -1, reverse=True))

    def test_no_movement_and_empty_side(self):
        x = np.array([0., 2.])
        b = np.array([0., 1.])
        _, split = paths(x, b, b, x > 0)
        self.assertEqual(solve(split, 1).actions, (0, 0))
        self.assertIsNone(solve(split, 0))
        self.assertIsNone(solve(split, Q(19, 20), reverse=True))
        c, s = paths(x, b, b + 1, x > 0)
        self.assertEqual(solve(s, 1).actions, (1, 0))
        self.assertEqual(solve([c], 1).high, 0)

    def test_split_is_strictly_more_expressive(self):
        y = np.array([1., 0., 0.])
        a = np.array([1., -1., -1.])
        c, s = paths(y, np.zeros(3), a, y > 0)
        self.assertEqual(solve((c,), 1).high, 1)
        self.assertEqual(solve(s, 1).high, 0)
        self.assertEqual(solve((c,), Q(1, 4), reverse=True).overall, Q(7, 4))

    def test_extreme_dyadics_and_very_close_crossings(self):
        small = np.nextafter(0., 1.)
        n = np.nextafter(1., 0.)
        y = np.array([1., 1., 1., 0., n, n])
        b = np.array([small, 0., -small, 0., 0., small])
        a = np.array([2., 2., 2., 0., 1., 1.])
        c, split = paths(y, b, a, y > 0)
        self.assertEqual(len(c.knots), 7)
        for t in c.knots:
            self.assertEqual(c.value(t), direct(y, b, a, y > 0, (t,)))
            self.assertEqual(c.value(t), split[0].value(t))
        self.assertEqual(loss(y, b), c.value(0)[0])
        self.assertEqual(loss([1.], [small]), Q(1) - Q(small))
        self.assertIsNone(solve(split, c.value(c.knots[c.minima(0)[0]])[0] - Q(small)))

    def test_tied_prices_minimize_earlier_coordinate(self):
        y = np.array([1., 0., 0., -1., 0., 0.])
        b = np.zeros(6)
        a = np.array([1., 1., 1., -1., -1., -1.])
        _, split = paths(y, b, a, y != 0)
        self.assertEqual(solve(split, 3).actions, (0, 1))
        # Reversing the optimization reverses the efficient chains.
        self.assertEqual(solve(split, 1, reverse=True).actions, (0, 1))

    def test_rejections(self):
        for y, b, a, high in [([], [], [], []), ([1.], [np.nan], [0.], [True]),
                              ([1.], [2.], [0.], [False]), ([1.], [0.], [], [True]),
                              ([1.], [2.], [0.], [1])]:
            with self.assertRaises(ValueError):
                paths(y, b, a, high)
        with self.assertRaises(ValueError):
            solve([], 0)
        with self.assertRaises(ValueError):
            loss([0.], [np.inf])

    def test_independent_epigraph(self):
        rng = np.random.default_rng(217)
        for _ in range(50):
            n = int(rng.integers(3, 23))
            y, b, a = rng.integers(-8, 9, size=(3, n)) / 4
            rare = rng.random(n) < 0.25
            rare[0] = True
            c, split = paths(y, b, a, rare)
            for two, cc in [(False, (c,)), (True, split)]:
                for rev in (False, True):
                    budget = y[rare] if rev else y
                    base = b[rare] if rev else b
                    cap = loss(budget, base) * Q(int(rng.integers(4, 13)), 10)
                    sol = solve(cc, cap, reverse=rev)
                    check = lp(y, b, a, rare, cap, two, rev)
                    if sol is None:
                        self.assertEqual(check.status, 2)
                        continue
                    self.assertTrue(check.success)
                    self.assertAlmostEqual(check.fun, float(sol.overall if rev else sol.high), 8)
                    self.assertEqual((sol.overall, sol.high), direct(y, b, a, rare, sol.actions))
                    self.assertLessEqual(sol.high if rev else sol.overall, cap)
