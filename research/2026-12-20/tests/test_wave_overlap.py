"""Small exhaustive certificates for the negative control's support limits."""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import wave_overlap as overlap, wave_design as wd


def partitions(n, start=1):
    if not n:
        yield ()
    for m in range(start, n+1):
        for rest in partitions(n-m, m):
            yield (m, *rest)


class TestOverlap(unittest.TestCase):
    def test_every_table_through_seven_observations(self):
        # Enumerate assignments preserving each margin. This includes tables
        # violating station restrictions, as the conservative proof requires.
        for n in range(1, 8):
            for margins in partitions(n):
                flat = tuple(i for i, m in enumerate(margins) for _ in range(m))
                for order in (2, 3):
                    forced = overlap.forced(np.array(margins), order)
                    best = sum(comb(m, order) for m in margins)
                    for perm in set(permutations(flat)):
                        cells = list(zip(flat, perm))
                        q = sum(comb(cells.count(x), order) for x in set(cells))
                        best = min(best, q)
                    self.assertLessEqual(forced, best)
                    if min(margins) == max(margins):
                        self.assertEqual(forced, best)

    def test_exhaustive_small_equal_margins_and_rectangles(self):
        for order, g, m in product((2, 3), range(1, 12), range(1, 35)):
            q, r = divmod(m, g)
            expected = g*((g-r)*comb(q, order) + r*comb(q+1, order))
            self.assertEqual(overlap.forced(np.full(g, m), order), expected)
        self.assertEqual(overlap.forced(np.array([3, 1]), 2), 1)
        with self.assertRaises(ValueError):
            overlap.forced(np.array([3., 1.]), 2)

    def test_mass_by_explicit_subsets(self):
        sizes = np.array([3, 6, 5, 3, 4])
        event = np.repeat(np.arange(len(sizes)), sizes)
        rows = np.arange(len(event))
        y = np.full(len(rows), 5.)
        y[:4] = 4.
        data = SimpleNamespace(event=event, station=rows, y=y, threshold=5.)
        for k in (2, 3):
            g = wd.groups(data, rows, 3, 955)
            x = overlap.exposure(g, data, k)
            w = []
            for a in (g.rows, g.permuted):
                weights = {}
                for i, m in enumerate(sizes):
                    high = [r for r in a[g.group == i] if y[r] >= 5.]
                    for s in combinations(high, k):
                        value = int(m)**2 if k == 2 else comb(int(m), 3)
                        weights[tuple(sorted(s))] = Fraction(1, len(sizes)*value)
                w.append(weights)
            keys = set(w[0]) | set(w[1])
            tv = sum(abs(w[0].get(s, 0)-w[1].get(s, 0)) for s in keys)/2
            self.assertEqual(x["moved_weight"], tv)
            self.assertEqual(x["high_weight"], sum(w[0].values()))
            self.assertLessEqual(tv, x["max_moved_weight"])
            self.assertLessEqual(x["forced"], len(set(w[0]) & set(w[1])))

    def test_isolated_groups_and_empty_exposure(self):
        data = SimpleNamespace(event=np.repeat(np.arange(4), 3),
                               station=np.arange(12), y=np.repeat(np.arange(4)+5., 3),
                               threshold=5.)
        g = wd.groups(data, np.arange(12), 3, 113)
        for k in (2, 3):
            a = overlap.exposure(g, data, k)
            self.assertEqual(a["forced"], a["tuples"])
            self.assertEqual(a["moved_weight"], 0)
            self.assertEqual(a["max_moved_weight"], 0)
            empty = wd.groups(data, np.arange(0, 12, 3), 3, 113)
            self.assertEqual(overlap.exposure(empty, data, k)["all_weight"], 0)


if __name__ == "__main__":
    unittest.main()
