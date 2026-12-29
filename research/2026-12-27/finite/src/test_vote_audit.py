"""Exact arithmetic, script paths and small independent simulation checks."""
from fractions import Fraction as Q
from itertools import product
from math import comb
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from few import (ThreeSymbols, complete_three, literal_file, literal_vote,
                 unpack_three)
from vote_audit import (_categories, _endpoint, _simulate, audit_vote,
                        audit_repeats, binomial_tail)


class Checks(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(398512)

    def test_exact_tail(self):
        for n in range(12):
            for p in (Q(1, 2), Q(3, 7), Q(17, 25)):
                cdf = Q()
                for k in range(n+1):
                    cdf += comb(n, k)*p**k*(1-p)**(n-k)
                    self.assertEqual(cdf, binomial_tail(n, k, p))

    def test_extremal_population(self):
        for m, eta in ((2, Q(7, 10)), (4, Q(1, 2)), (100, Q(1, 10))):
            for u in (Q(0), Q(1, 100), Q(1)):
                joint, right = _endpoint(m, eta, u)
                a, b, g = (Q(sum(v*f(x, y) for v, (x, y) in zip(joint,
                               product((-1, 1), repeat=2))), sum(joint))
                           for f in (lambda x, y: x, lambda x, y: y, lambda x, y: x*y))
                self.assertEqual(b, Q(right[1]-right[0], sum(right)))
                self.assertEqual(a*b, -min(u, ((1-eta)/2)**2))
                self.assertEqual(g, eta)

    def test_joint_and_unpaired_endpoint_routing(self):
        truth = np.array([2, -1, 1, -1])
        with patch("vote_audit._categories", side_effect=[
                np.array([2, 3, 1, 0]), np.array([1, 0])]) as draw:
            x, y = _simulate(truth, _endpoint(4, Q(1, 4), 1), self.rng)
        self.assertEqual(draw.call_count, 2)
        np.testing.assert_array_equal(x, [1, 1, -1, -1])
        np.testing.assert_array_equal(y, [1, 1, -1, -1])
        self.assertTrue((_categories(self.rng, (0, 3, 0), 100) == 1).all())
        self.assertTrue((_categories(self.rng, (0, 1 << 70, 0), 100) == 1).all())

    def test_exact_vote_trials_with_fixed_signs(self):
        J = [1, -1, 2]
        values = (np.array([1, 1, -1]), np.ones(3, dtype=int))
        for w in (0, 4):
            for h in (0, 1, 5):
                with patch("vote_audit._simulate", return_value=values), \
                        patch("vote_audit._below", side_effect=range(2*max(h, 1))):
                    n = 2*max(h, 1)
                    r = audit_vote(J, [J]*n, Q(1, 4), self.rng,
                                   weights=[1, 0, w], jitter=h)
                    k = max(0, min(2*h, h-1+w)) if h else 2*int(w > 1)
                    self.assertEqual(r, (n, k, binomial_tail(n, k, Q(1, 4))))
        r = audit_vote(J, iter([J]*10), Q(1, 5), self.rng)
        self.assertEqual(r.draws, 10)
        self.assertTrue(0 < r.p_value <= 1)

    def test_repeats(self):
        x = np.arange(10**6)
        y = x.copy()
        y[1] = -1
        self.assertEqual(audit_repeats(x, iter((x, x, y))),
                         (3, 1, binomial_tail(3, 1, Q(913, 8413))))
        with self.assertRaises(ValueError):
            audit_repeats(y, (x,))
        with self.assertRaises(ValueError):
            audit_repeats([0, 1], ([0, 1],))

    def test_bad_inputs(self):
        J = [0, 1, 2]
        for draws in ((), ([0, 1],), ([1, 1, 0],), ([0, -2, 1],)):
            with self.assertRaises(ValueError):
                audit_vote(J, draws, Q(1, 4), self.rng)
        for kwargs in (dict(weights=[1]), dict(weights=[1, 0, -1]),
                       dict(max_unrelated=True), dict(jitter=-2), dict(target=0)):
            with self.assertRaises(ValueError):
                audit_vote(J, [J], Q(1, 4), self.rng, **kwargs)
        for eta in (0, .01, Q(-1, 4), Q(2, 3)):
            with self.assertRaises(ValueError):
                audit_vote(J, [J], eta, self.rng)

    def test_unaltered_first_file(self):
        x = np.arange(6)
        a = [0, 1, 2, 3, 5, -1]
        b = [0, 1, 2, 4, -1, 5]
        for t in (2, 3, 4, 9):
            f = literal_file(x, x+6, [a]+[b]*(t-1), self.rng)
            self.assertEqual(f.count, 5)
            np.testing.assert_array_equal(f.secondary, f.left[:5] >= 3)
            for i, j in zip(f.left[:5], f.right[:5]):
                self.assertEqual(j, a[i]+6)
            y = np.array([1, 1, -1, -1, -1, -1])
            f = literal_file(x*0+1, y, [a]+[b]*(t-1), self.rng)
            w = Q(1, 5) if t < 4 else Q(32, t*2**t)
            with patch("few._vote", return_value=1) as vote:
                self.assertEqual(literal_vote(f, t, self.rng), 1)
                self.assertEqual(vote.call_args.args[1], 1-w)
        with self.assertRaises(ValueError):
            literal_file(x, x, [a], self.rng)
        with self.assertRaises(ValueError):
            literal_file(x, x, [a, [-1]*6], self.rng)

    def test_binary_fills_and_three_symbol_round_trip(self):
        x = np.arange(8)
        a = [0, 1, 2, 3, -1, -1, 5, -1]
        b = [0, 1, 2, 3, 6, 4, 7, 5]
        full = literal_file(x, x, [a, b], self.rng, complete=True)
        self.assertEqual(full.count, 8)
        self.assertEqual(sorted(full.right), list(x))
        for i, j, v in zip(full.left, full.right, full.secondary):
            self.assertEqual(v, i >= 4)
            if a[i] >= 0:
                self.assertEqual(j, a[i])
        for rows in ((a, b), (a, a), (b, b)):
            first = literal_file(x, x, rows, self.rng)
            packed = complete_three(first, self.rng)
            decoded = unpack_three(packed)
            self.assertEqual((packed.symbol == 2).sum(), 8-first.count)
            self.assertEqual(decoded.count, first.count)
            self.assertEqual(sorted(decoded.left), list(x))
            self.assertEqual(sorted(decoded.right), list(x))
            for i, j, flag in zip(decoded.left, decoded.right, decoded.secondary):
                self.assertEqual(rows[0][i], j)
                self.assertEqual(flag, rows[1][i] != j)
        with self.assertRaises(ValueError):
            unpack_three(ThreeSymbols(x, x, np.full(len(x), 3)))
        with self.assertRaises(ValueError):
            unpack_three(ThreeSymbols(x, x, np.zeros(len(x))))
