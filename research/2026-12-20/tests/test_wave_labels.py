"""Enumerate training pairs directly to check the label-collision audit."""
from itertools import combinations
import unittest

import numpy as np

from experiments.wave_labels import profile


class Labels(unittest.TestCase):
    def test_direct_pairs(self):
        rng = np.random.default_rng(151)
        for n in range(31):
            ev, st = np.divmod(rng.choice(28*6, n, replace=False), 6)
            y = rng.choice([-.7, -.5, -.1, 5., 5.1, 5.5, 6., 6.1], n)
            for targets in (y, np.arange(n)/10., np.round(ev/10., 1)):
                report = profile(targets, st, ev)
                pp = {(i, j) for i, j in combinations(range(n), 2) if st[i] != st[j]}
                true = {(i, j) for i, j in pp if ev[i] == ev[j]}
                exact = {(i, j) for i, j in pp if targets[i] == targets[j]}
                band = {(i, j) for i, j in pp if targets[i]//.5 == targets[j]//.5}
                solo = {(i, j) for i, j in exact if len(set(ev[targets == targets[i]])) == 1}
                for k, pairs in (("true_pairs", true), ("exact_pairs", exact), ("band_pairs", band),
                                 ("exact_correct", exact & true), ("band_correct", band & true),
                                 ("unshared_pairs", solo)):
                    self.assertEqual(report[k], len(pairs))

    def test_large_identifiers(self):
        big = np.array([2**53, 2**53+1], dtype=np.uint64)
        small = np.array([1, 2], dtype=np.int64)
        for st, ev in ((big, small), (small, big)):
            r = profile([5., 5.], st, ev)
            self.assertEqual(r["events"], 2)
            self.assertEqual(r["exact_pairs"], 1)
            self.assertEqual(r["unshared_pairs"], 0)

    def test_station_and_event(self):
        row = profile([5., 5., 5., 5.], [1, 2, 1, 2], [23, 23, 56, 56])
        self.assertEqual(row["true_pairs"], 2)
        self.assertEqual(row["exact_pairs"], 4)
        self.assertEqual(row["unshared_pairs"], 0)
        with self.assertRaises(ValueError):
            profile([5., 5.], [2, 2], [23, 23])
        with self.assertRaises(ValueError):
            profile([5., np.nan], [1, 2], [23, 23])


if __name__ == "__main__":
    unittest.main()
