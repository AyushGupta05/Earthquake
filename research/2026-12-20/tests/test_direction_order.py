"""Independent checks of the hindsight cost and order calculations."""
from fractions import Fraction as Q
import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.direction_floor import Market
from experiments.direction_order import assignment, cell, solve, violation, TREE


def dense(groups, cap):
    """One absolute-error epigraph per observation, no sorted slopes."""
    k = len(groups)
    n = k + sum(len(z) for z, _ in groups)
    objective, budget = np.zeros(n), np.zeros(n)
    rows, rhs = [], []
    col = k
    for i, (z, w) in enumerate(groups):
        for value, mass in zip(z, w, strict=True):
            if value == 1:
                objective[i] -= mass
            budget[col] = mass
            cap += mass*value
            for sign in (1, -1):
                row = np.zeros(n)
                row[i], row[col] = sign, -1
                rows.append(row)
                rhs.append(sign*value)
            col += 1
    res = linprog(objective, A_ub=rows+[budget], b_ub=rhs+[cap],
                  bounds=(0, 1), method="highs")
    if res.status == 2:
        return None
    if not res.success:
        raise ArithmeticError(res.message)
    return -res.fun


class OrderTest(unittest.TestCase):
    def test_empty_and_tied(self):
        self.assertIsNone(solve([], -1))
        self.assertEqual(solve([], 0).gain, 0)
        tie = Market([0., 1.], [1., 1.])
        self.assertEqual(solve([tie], 0).gain, 1)
        costly = Market([0., 1.], [2., 1.])
        self.assertEqual(solve([costly, costly], 1).gain, 1)
        self.assertIsNone(solve([costly], Q(-1, 10**30)))

    def test_control_without_high_mass_can_pay_for_another(self):
        a = Market([0., 1.], [4., 1.])
        b = Market([.25], [2.])
        answer = solve([a, b], 0)
        self.assertEqual(answer.gain, Q(1, 6))
        self.assertEqual(answer.cost, 0)
        self.assertEqual(solve([a, b], Q(-1, 2)).gain, 0)

    def test_reference_lp(self):
        rng = np.random.default_rng(945)
        for _ in range(100):
            groups = []
            for _ in range(int(rng.integers(1, 5))):
                n = int(rng.integers(1, 7))
                groups.append((rng.choice([0., .25, .5, .75, 1., 1.], n),
                               rng.integers(1, 8, size=n)/4))
            bands = [Market(z, w) for z, w in groups]
            cap = int(rng.integers(-12, 4))/8
            answer = solve(bands, cap)
            other = dense(groups, cap)
            self.assertEqual(answer is None, other is None)
            if answer is not None:
                self.assertLessEqual(answer.cost, cap)
                self.assertAlmostEqual(float(answer.gain), other, places=8)

    def test_order_at_all_knots(self):
        rng = np.random.default_rng(391)
        for _ in range(50):
            one = Market(rng.choice([0., .1, .25, 1.], 6), rng.uniform(.1, 3., 6))
            y, b = rng.normal(size=7), -rng.random(7)
            two = Market(np.clip((y-b)/(1-b), 0, 1), 1-b, original=(y, b, 1.))
            for x, z in ((one, two), (two, one)):
                direct = max(x._price(t)-z._price(t) for t in x._x+z._x)
                self.assertEqual(violation(x, z), direct)

    def test_edges(self):
        b = np.array([0., 0., 0., 0., 0., 0., 1., 3.])
        a = np.array([-.1, .25, .5, .75, 1., 1.2, 1., 0.])
        np.testing.assert_array_equal(assignment(b, a, 1., 4), [0, 1, 2, 3, 3, 3, -1, -1])
        with self.assertRaises(ValueError):
            assignment(b, a, 1., 3)

    def test_inactive_rows_reference_and_missing_top(self):
        y = np.array([2., -1., 1., 2.])
        g = np.array([0, 1, 0, 2])
        b = np.array([0., 0., 0., 4.])
        p = {TREE: b, "mix": y, "pool": b, "P274": b}
        with self.assertRaises(ValueError):
            list(cell("old", "test", 1, y, g, 1., p))
        p["mix"] = np.array([2., -1., 1., 2.5])
        rows = list(cell("old", "test", 1, y, g, 1., p))
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row["order"], "unknown")
            self.assertEqual(row["top_high_blocks"], 0)
            self.assertEqual(row["feasible"], row["reference"] == "tree")
            self.assertEqual(row["positive"], row["feasible"] and row["scope"] == "all")
            if row["positive"]:
                self.assertAlmostEqual(row["best_high_pct"], 40.)

    def test_moving_in_top_band_can_cost_more(self):
        y = np.array([0., 0., 1., 1., 1.])
        b = np.zeros_like(y)
        p = {TREE: b, "mix": b, "pool": b, "P274": np.array([.9, .9, .9, .3, .3])}
        rows = list(cell("old", "test", 1, y, np.arange(5), 1., p))
        for row in rows:
            self.assertEqual(row["order"], "violated")
            self.assertEqual(row["top_high_blocks"], 1)
            self.assertEqual(row["five"], row["scope"] == "all")
            self.assertEqual(row["best_high_pct"], 100. if row["scope"] == "all" else 0.)
