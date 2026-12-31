"""Checks of the plain-meaning agreement flag."""
from itertools import product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from few import agreement_file, agreement_vote
from flagged import FlaggedFile


class Agreement(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(703)

    def test_every_small_transcript(self):
        # The first three entries are certain. Two can swap or disappear.
        choices = [(2, 0, 1, i, j) for i, j in product([-1, 3, 4], repeat=2)
                   if i < 0 or i != j]
        for t in range(1, 5):
            for rows in product(choices, repeat=t):
                f = agreement_file(range(5), range(5), rows, self.rng)
                n = f.count
                actual = {(x, y): bool(b) for x, y, b in
                          zip(f.left[:n], f.right[:n], f.secondary)}
                want = {}
                for x in range(5):
                    for y in range(5):
                        hits = sum(row[x] == y for row in rows)
                        if ((t <= 2 and rows[0][x] == y) or
                                (t >= 3 and hits >= t-1)):
                            want[x, y] = hits != t
                self.assertEqual(actual, want)
                self.assertEqual(n, len(want))
                self.assertEqual(sorted(f.left), list(range(5)))
                self.assertEqual(sorted(f.right), list(range(5)))

    def test_public_weight(self):
        f = FlaggedFile(4, np.ones(4), np.array([1, -1, 1, 1]),
                        np.array([False, False, True, True]))
        for t in [2, 3, 4, 5, 6, 10, 10**50]:
            h = max(t, 5)
            for ticket in [0, h+1, h+2, 2*h-1]:
                with patch('mismatch._below', return_value=ticket) as rand:
                    got = agreement_vote(f, t, self.rng)
                self.assertEqual(got, 1 if ticket < h+2 else -1)
                rand.assert_called_once_with(self.rng, 2*h)

    def test_large_example_only_checks_execution(self):
        # No Monte Carlo risk estimate. Verify the file and unanimity baseline.
        m = 10000
        rows = np.tile(np.arange(m), (3, 1))
        rows[1, m//2:] = np.roll(rows[1, m//2:], 1)
        rows[2, m//2:] = np.roll(rows[2, m//2:], 2)
        for t, n, k in [(1, m, 0), (2, m, m//2), (3, m//2, 0)]:
            f = agreement_file(np.ones(m), -np.ones(m), rows[:t], self.rng)
            self.assertEqual((f.count, f.secondary.sum()), (n, k))
            self.assertEqual(agreement_vote(f, t, self.rng), -1)

    def test_invalid(self):
        for s in ([[0, 1], [1, 0]], [[0, 0]], [[-1, -1]]):
            with self.assertRaises(ValueError):
                agreement_file([1, 1], [1, -1], s, self.rng)
        f = FlaggedFile(2, np.ones(2), np.ones(2), np.array([True, False]))
        for t in [0, True, 1]:
            with self.assertRaises(ValueError):
                agreement_vote(f, t, self.rng)
