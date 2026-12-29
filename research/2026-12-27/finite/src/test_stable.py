"""Small complete comparisons for the robust selection rules."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from stable import (_cut, _scale, stable_file, consensus_file, stable_choice,
                    quota_file, clipped_quota_file)


def _compare(samples, D, B):
    """Optimize directly over every subset of strict majority links."""
    t, m = samples.shape
    edges = tuple(frozenset((i, int(j)) for i, j in enumerate(row) if j >= 0)
                  for row in samples)
    support = Counter(e for M in edges for e in M)
    E = [e for e, n in support.items() if 2*n > t]

    def cost(J):
        return t*(len(E)-len(J))+B*sum(min(m, D*len(J-M)) for M in edges)

    candidate = _cut(samples, D, B)
    if len(candidate) != len(set(candidate)) or not set(candidate) <= set(E):
        raise AssertionError("infeasible cut")
    optimum = min(cost({e for e, z in zip(E, keep) if z})
                  for keep in product((0, 1), repeat=len(E)))
    return cost(set(candidate)), optimum


class RobustSelection(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1561)

    def test_every_three_draw_history_at_three_rows(self):
        assignments = [p for p in product(range(-1, 3), repeat=3)
                       if len(set(p)-{-1}) == 3-p.count(-1)]
        self.assertEqual(len(assignments), 34)
        for j, S in enumerate(combinations_with_replacement(assignments, 3)):
            actual, want = _compare(np.array(S), 1+j % 3, 1+(j//3) % 4)
            self.assertEqual(actual, want)
        self.assertEqual(j+1, 7140)

    def test_heterogeneous_costs_and_coincident_absences(self):
        for m, t in [(5, 9), (7, 13), (8, 18)]:
            for _ in range(20):
                samples = np.tile(np.arange(m), (t, 1))
                for row in samples:
                    a, b = self.rng.choice(m, size=2, replace=False)
                    row[a], row[b] = row[b], row[a]
                samples[self.rng.random(samples.shape) < .07] = -1
                for D, B in [(1, 2), (4, 1), (3, 5), (2, 3)]:
                    actual, want = _compare(samples, D, B)
                    self.assertEqual(actual, want)

    def test_fixed_quota_frequency_and_clipping(self):
        for m in range(2, 5):
            x = np.arange(m)
            k = (m+1)//2
            pool = [p for p in product(range(-1, m), repeat=m)
                    if len(set(p)-{-1}) == m-p.count(-1)]
            feasible = np.array([p for p in pool if p.count(-1) == m-k])
            for t in (1, 2, 3, 9):
                for _ in range(16):
                    S = np.array([pool[i] for i in self.rng.integers(len(pool), size=t)])
                    miss = ((feasible[:, None] >= 0) &
                            (feasible[:, None] != S)).sum(axis=2)
                    for fn, D in [(quota_file, 1), (clipped_quota_file, _scale(m, 1))]:
                        file = fn(x, x, S, self.rng)
                        self.assertEqual(file.count, k)
                        J = np.full(m, -1)
                        J[file.left[:k]] = file.right[:k]
                        match, = np.flatnonzero((feasible == J).all(axis=1))
                        loss = np.minimum(m, D*miss).sum(axis=1)
                        factor = 2 if fn is quota_file else 1
                        self.assertLessEqual(loss[match], factor*loss.min())

    def test_same_counts_different_selected_size(self):
        # Each diagonal appears in 9 out of 10 assignments. Grouping all
        # absences in a single failed call costs less than distributing them.
        m = 100
        x = np.arange(m)
        concentrated = np.tile(x, (10, 1))
        concentrated[-1] = -1
        spread = np.tile(x, (10, 1))
        for i in range(10):
            spread[i, i*10:i*10+10] = -1
        for sample, size in [(concentrated, m), (spread, 0)]:
            file = stable_file(x, 2*x+1, sample, self.rng, penalty=2)
            self.assertEqual(file.count, size)
            np.testing.assert_array_equal(file.right[:size], 2*file.left[:size]+1)
            self.assertEqual(consensus_file(x, x, sample, self.rng).count, 0)
            for coin in (0, 1):
                f = stable_file(x, np.where(x % 2, 1, -1), sample, self.rng, penalty=2)
                p = np.where(f.left % 2, 1, -1)
                with patch("stable._below", return_value=coin):
                    self.assertEqual(stable_choice(f, p, -p, self.rng),
                                     1 if size else 2*coin-1)

    def test_malformed_and_empty_releases(self):
        x = np.arange(6)
        for D in (True, -2, np.nan, 2, Q(4, 3)):
            with self.assertRaises(ValueError):
                stable_file(x, x, [x], self.rng, penalty=1, max_unrelated=D)
        for B in (True, -1, 0, 1.5):
            with self.assertRaises(ValueError):
                stable_file(x, x, [x], self.rng, penalty=B)
        for s in ([x*0], [[-2]*6], [[6]*6], [[0, 1, 2]]):
            with self.assertRaises(ValueError):
                consensus_file(x, x, s, self.rng)
        f = stable_file(x, x, [[-1]*6], self.rng, penalty=2)
        self.assertEqual(f.count, 0)
        with self.assertRaises(ValueError):
            stable_choice(f, x, x, self.rng)

    def test_exact_ceiling(self):
        for m, b, D in [(10**6, Q(1, 1000), 2), (10**6+1, Q(1, 1000), 3),
                        (10**6, 1, 1001), (10**6, 0, 1), (17, Q(1, 2), 4)]:
            self.assertEqual(_scale(m, b), D)
