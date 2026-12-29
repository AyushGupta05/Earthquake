"""Deterministic approximate-sampler checks."""
from fractions import Fraction as Q
from itertools import product
from math import isqrt
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import mismatch as rule
from flagged import FlaggedFile


class SamplerError(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1208)

    def test_strict_majority_and_fixed_deficit(self):
        choices = [r for r in product((-1, 0, 1), repeat=2)
                   if r[0] < 0 or r[0] != r[1]]
        for group in product(choices, repeat=3):
            s = np.array(group)
            freq = {(i, j): sum(x[i] == j for x in group)
                    for i in range(2) for j in range(2)}
            self.assertEqual(rule._majorities(s),
                             [(i, j, n) for (i, j), n in freq.items() if n >= 2])
            fixed = rule._selection(s, 'fixed', None)
            self.assertEqual(len(fixed), 1)
            i, j, _ = fixed[0]
            self.assertLessEqual(3-freq[i, j], 2*(3-max(freq.values())))

    def test_plain(self):
        s = np.tile(np.arange(5), (8, 1))
        for i in range(5):
            s[8-i:, i] = -1
        for name, n in (('fixed', 3), ('small', 2),
                        ('subcritical', 3), ('boundary', 4)):
            f = rule.plain_file(np.ones(5), -np.ones(5), s, self.rng, rule=name)
            self.assertEqual(f.count, n)
            self.assertEqual(rule.plain_vote(f, self.rng), -1)
        s[:] = -1
        f = rule.plain_file(range(5), range(5), s, self.rng, rule='fixed')
        self.assertEqual(f.count, 3)
        self.assertEqual(sorted(f.left), list(range(5)))
        self.assertEqual(sorted(f.right), list(range(5)))

    def test_boundary_tickets_counts_and_order(self):
        t, m = 1024, 31
        s = np.tile(np.roll(np.arange(m), 4), (t, 1))
        s[550:, :] = -1
        for ticket, half in product(range(32), range(2)):
            with patch('mismatch._below', side_effect=[ticket, half]):
                f = rule.boundary_file(range(m), range(m), s, self.rng)
            self.assertEqual(f.count, m)
            for x, y in zip(f.left, f.right):
                self.assertEqual(y, (x-4) % m)
            level = next((i for i in range(5) if ticket & (1 << i)), None)
            choices = list(range(15)) if half == 0 else list(range(15, 31))
            if level is None or level >= 3:
                expected = []
            else:
                keep = max([i for i in range(1, len(choices)+1)
                            if i % 5 == level]+[0])
                expected = choices[:keep]
            self.assertEqual(sorted(f.left[f.secondary]), expected)
            signs = FlaggedFile(m, np.ones(m), np.ones(m), f.secondary)
            self.assertEqual(rule.boundary_vote(signs, t, self.rng), 1)

    def test_joint_absences(self):
        # Six selected of ten. Five are absent together, the last separately.
        s = np.tile(np.arange(10), (100, 1))
        s[:, 6:] = -1
        s[:25, :5] = -1
        s[25:50, 5] = -1
        chosen = rule._majorities(s)
        tau = Q(13, 50)
        self.assertEqual(rule._joint_targets(chosen, s, tau), {0, 5})
        f = rule.joint_file(range(10), range(10), s, self.rng)
        self.assertEqual(set(f.left[:6][f.secondary]), {0, 5})
        self.assertEqual(set(f.right[6:]), set(range(6, 10)))
        self.assertEqual(rule._joint_targets(chosen[:4], s, tau), set())
        self.assertEqual(rule._joint_targets(chosen[:5], s, tau), set())
        # A maximal matching on all six with two incompatible blocks.
        s[:25, 3:6] = [3, 4, 5]
        s[25:50, 3:6] = -1
        chosen = rule._majorities(s)
        self.assertEqual(rule._joint_targets(chosen, s[:, :6], tau), set(range(6)))
        self.assertEqual(rule._joint_targets(chosen, s, tau), set())
        # An isolated vertex fills the spare allowance.
        s = np.tile(np.arange(8), (100, 1))
        s[:, 6:] = -1
        s[:20, 0] = s[10:30, 1] = s[10:21, 2] = -1
        chosen = rule._majorities(s)
        self.assertEqual(rule._joint_targets(chosen, s, tau), {0, 1, 2})
        self.assertEqual(rule._joint_targets(chosen, s, Q(3, 10)), set())
        for cutoff in (True, -1, Q(1, 2), 2):
            with self.assertRaises(ValueError):
                rule.joint_file(range(8), range(8), s, self.rng, cutoff=cutoff)

    def test_joint_decoder(self):
        from decimal import Decimal
        two = Decimal(2).sqrt()
        for a, b in product(range(-21, 22), repeat=2):
            v = a+two*b
            self.assertEqual(rule._surd_sign(a, b), int(v > 0)-int(v < 0))
        for count in range(7):
            n = 6
            for x in range(0, n-count+1):
                for y in range(0, count+1):
                    plain, flagged = 2*x-(n-count), 2*y-count
                    v = [1]*y+[-1]*(count-y)+[1]*x+[-1]*(n-count-x)
                    f = FlaggedFile(n, np.ones(n), np.array(v), np.arange(n) < count)
                    score = plain+flagged/two
                    if count > n//2:
                        score = two*plain+flagged
                    p = (1+score)/2
                    for ticket in (0, 34, 127, 128, 165, 255):
                        # One byte can leave the comparison undecided.
                        if ticket < 256*p < ticket+1:
                            continue
                        with patch('mismatch._below', side_effect=[ticket]):
                            self.assertEqual(rule.joint_vote(f, self.rng),
                                             1 if ticket < 256*p else -1)
        with patch("mismatch._below", side_effect=[90, 0]):
            self.assertEqual(rule._surd_vote(0, 1, self.rng), 1)
        with patch("mismatch._below", side_effect=[90, 255]):
            self.assertEqual(rule._surd_vote(0, 1, self.rng), -1)

    def test_vote_jitter(self):
        flag = np.array([True, False])
        f = FlaggedFile(2, np.array([1, 1]), np.array([1, -1]), flag)
        for t in (256, 10**18):
            d = min(Q(1, 2), Q(2048, isqrt(t)))
            cut = d.denominator-d.numerator
            for draw in (cut-1, cut):
                with patch("mismatch._below", return_value=draw) as rand:
                    vote = rule.boundary_vote(f, t, self.rng)
                rand.assert_called_once_with(self.rng, 2*d.denominator)
                self.assertEqual(vote, 1 if draw < cut else -1)

    def test_invalid(self):
        bad = FlaggedFile(2, np.ones(2), np.ones(2), np.array([True, True]))
        with self.assertRaises(ValueError):
            rule.boundary_vote(bad, 8, self.rng)
        for x in (0, True, Q(1, 5), Q(2, 1)):
            with self.assertRaises(ValueError):
                rule.boundary_file([1, 1], [1, -1], [[0, 1]], self.rng, radius=x)
        with self.assertRaises(ValueError):
            rule.joint_file([1, 1], [1, -1], [[0, 0]], self.rng)
        bad_count = FlaggedFile(2, np.ones(2), np.ones(2), np.array([True, False]))
        with self.assertRaises(ValueError):
            rule.boundary_vote(bad_count, 4, self.rng)
        for m in (2, 3, 4):
            n = (m+1)//2
            bad = FlaggedFile(n, np.ones(m), np.ones(m), np.arange(n) < 1)
            with self.assertRaises(ValueError):
                rule.joint_vote(bad, self.rng)
