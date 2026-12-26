"""Generated sequence sums only. Check against all binary choices on small panels."""
from fractions import Fraction
from itertools import combinations, product
from random import Random
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from experiments import wave_favorable as w


def det(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum((-1)**j*x*det([r[:j]+r[j+1:] for r in rows[1:]])
               for j, x in enumerate(rows[0]) if x)


def exhausted(data):
    """Enumerate all patterns and rays of the orthant split by the sequence planes."""
    d = len(data[0])
    total = tuple(map(sum, zip(*data)))
    if max(total) <= 0:
        return Fraction(1)
    normals = data+[tuple(int(i == j) for j in range(d)) for i in range(d)]
    ans = Fraction(1)
    for rays in combinations(normals, d-1):
        prices = [(-1)**i*det([r[:i]+r[i+1:] for r in rays]) for i in range(d)]
        if max(prices) <= 0:
            prices = [-x for x in prices]
        if min(prices) < 0:
            continue
        parts = [sum(x*y for x, y in zip(row, prices)) for row in data]
        if sum(parts) <= 0:
            continue
        best = min(sum(c*y for c, y in zip(pattern, parts))
                   for pattern in product([0, 1], repeat=len(data)))
        if not best:
            return None
        ans = max(ans, 1+Fraction(sum(parts), -best))
    return ans


class FavorableTests(TestCase):
    def test_exact_ratio_boundary_and_nearly_equal(self):
        self.assertEqual(w.minimum_ratio([(0, 0), (-1, 0)]), 1)
        self.assertEqual(w.minimum_ratio([(5, 5), (-4, -4)]), Fraction(5, 4))
        self.assertIsNone(w.minimum_ratio([(1, 0), (0, 1)]))
        n = 2**130
        out = w.summarize([(5*n, 5*n, 5*n+1, -1), (-4*n, -4*n, -4*n, 0)])
        self.assertEqual(out["high_possible_125"], 1)
        self.assertEqual(out["both_minimum"], 1.25)  # rounding alone gets this wrong
        self.assertEqual(out["both_possible_125"], 0)
        self.assertEqual(w.summarize([(0, 0, 0, 0)])["both_minimum"], 1)

    def test_weights_must_be_common(self):
        # First requires w2/w1 >= 2, second requires w2/w1 <= 1.5.
        self.assertIsNone(w.minimum_ratio([(2, -3), (-1, 2)]))
        self.assertEqual(w.minimum_ratio([(3, -4), (-1, 1)]), 3)
        self.assertEqual(w.minimum_ratio([(1, 3, 2, 1), (2, -4, -1, -2), (-2, 0, -2, -3)]),
                         Fraction(3, 2))
        out = w.summarize([(1, 1, -3, 0), (-1, -1, 4, 0)])
        self.assertEqual((out["high_minimum"], out["both_minimum"]), (1, "inf"))

    def test_all_patterns(self):
        rng = Random(25234)
        for cases in (2, 4):
            for _ in range(70):
                data = [tuple(rng.randrange(-3, 4) for j in range(cases))
                        for i in range(rng.randrange(1, 7))]
                self.assertEqual(w.minimum_ratio(data), exhausted(data), data)
                self.assertEqual(w.minimum_ratio(data), w.minimum_ratio(data[::-1]))

    def test_loss_vectors_and_draws(self):
        g = SimpleNamespace(high_size=np.array([0, 1, 2]))
        def loss(full, high):
            return SimpleNamespace(full=np.array(full, dtype=object), high=np.array(high, dtype=object))
        a, left, right = (loss([2, 50, 98], [49, 98]), loss([3, 50, 100], [50, 100]),
                          loss([3, 54, 101], [50, 101]))
        data = w.contributions(g, a, left, right)
        self.assertEqual(data, [(0, 0, -1, -1), (0, 0, 0, -4), (0, -49, -2, -3)])
        self.assertEqual(w.summarize(data)["both_minimum"], 1.)
        x = dict(empty_draws=1, boot_protected_2pct=3/1999)
        y = dict(empty_draws=1, boot_protected_2pct=9/1999)
        self.assertEqual(w.marginal_counts([x, y], 2000),
                         dict(ordinary_count=3, shuffled_count=9, intersection_upper=3, nonempty=1999))
        with self.assertRaises(ValueError):
            w.marginal_counts([x, dict(y, boot_protected_2pct=0.5)], 2000)
        with self.assertRaises(ValueError):
            w.marginal_counts([x, dict(y, empty_draws=0)], 2000)
        with self.assertRaises(ArithmeticError):
            w.contributions(g, a, left, loss([0]*3, [0, 0]))

    def test_fail_closed(self):
        for data in ([], [(0,)], [(0, 1), (2,)], [(0., 0)]):
            with self.assertRaises(ValueError):
                w.minimum_ratio(data)
        with mock.patch.object(w, "_pattern", return_value=(0, 0, 1)):
            with self.assertRaises(ArithmeticError):
                w.minimum_ratio([(2, 2), (-1, -1)])
        with mock.patch.object(w.public, "verify", side_effect=ValueError("changed release")):
            with self.assertRaisesRegex(ValueError, "changed release"):
                w.run(seal_a="1"*64, aggregate_a="2"*64)
