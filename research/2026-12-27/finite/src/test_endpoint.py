"""Integer and probability checks of the joint-TV endpoint construction."""
from fractions import Fraction as Q
from math import erfc, exp, pi, sqrt
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import endpoint as rule
from flagged import FlaggedFile


class Endpoint(TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7321)

    def test_calibration(self):
        for c in [1, Q(3, 4), Q(1, 8), 0.625]:
            p = rule.settings(101, c)
            a = erfc(float(c)/2**1.5)-erfc(float(c)/sqrt(2))
            b = erfc(float(c)/2)-erfc(float(c)/sqrt(2))
            q = 1-b/(2*a)
            gain = 4*a*sqrt(2*pi)/(2*(1-q)*float(c)*exp(-float(c)**2/8))
            self.assertAlmostEqual(float(p.q), q, places=14)
            self.assertAlmostEqual(float(p.gain*p.beta), gain, places=12)
            self.assertLess(p.gain*16*p.xi, Q(1, 4))
            self.assertEqual(p.top, 0)
        p = rule.settings(4, 1)
        self.assertTrue(Q(27052832585648, 10**14) < 1-p.q <
                        Q(27052832585650, 10**14))

    def test_levels_and_moments_on_counts(self):
        for t in (2*10**60+1, 10**100):
            p = rule.settings(t, 1)
            self.assertGreater(p.top, 0)
            levels = [rule._level(p, j) for j in range(p.top+1)]
            cap = p.sigma*(1 << p.top)
            self.assertTrue(2*p.xi <= cap < 4*p.xi)
            self.assertEqual(sum(b for _, b, _, _ in levels), cap)
            self.assertEqual(sum(r for _, _, r, _ in levels),
                             1-Q(1, 1 << (p.top+1)))
            for i, (start, b, r, d) in enumerate(levels):
                self.assertTrue(0 < d <= Q(1, 4))
                self.assertEqual(start, sum(z[1] for z in levels[:i]))
                self.assertEqual(r*d, b*p.gain)
            for v in (0, p.sigma/2, p.sigma, 5*p.sigma, cap*2, cap*Q(3, 5)):
                first = second = 0
                for start, b, r, d in levels:
                    prob = min(1, max(0, (v-start)/b))
                    first += prob*r*d
                    second += prob*r*d*d
                self.assertEqual(first, p.gain*min(v, cap))
                self.assertLessEqual(second, 16*p.gain**2*p.xi*v)
                self.assertLessEqual(second, 16*p.gain**2*(
                    p.sigma*v+v**3/p.sigma))

    def test_integer_tickets(self):
        p = rule.settings(2*10**54, 1)
        tickets = 1 << (p.top+2)
        with patch('endpoint._below', side_effect=range(tickets)):
            levels = [rule._choose(p, self.rng) for _ in range(tickets)]
        self.assertEqual(levels.count(None), 2)
        for j in range(p.top+1):
            self.assertEqual(levels.count(j), tickets*rule._level(p, j)[2])

    def test_disjoint_counts(self):
        for distance in range(24):
            lost = 8 << (distance//2)
            for n in list(range(200))+[lost-1, lost, 100*lost+3, 10**100]:
                k = rule._keep(n, distance)
                self.assertTrue(0 <= k <= n < k+lost)
                if k:
                    self.assertEqual(rule._read(k), distance)
                    self.assertFalse(k % 2)
            for n in range(0, 100, 2):
                self.assertEqual(rule._keep(n, distance), max([0]+[
                    i for i in range(2, n+1, 2) if rule._read(i) == distance]))

    def test_encoded_jitter_both_widths(self):
        t = 2*10**60
        p = rule.settings(t, 1)
        # Among n=12, 2 and 10 encode the top level. 4 is two below it.
        for k in (2, 4, 6, 8, 10):
            d = rule._level(p, p.top-rule._read(k))[-1]
            width = d.denominator-(d.numerator if k > 6 else 0)
            # Give flagged pairs excess +2 and unflagged pairs excess -2.
            y = ([1]*(k//2+1)+[-1]*(k//2-1)+
                 [1]*(5-k//2)+[-1]*(7-k//2))
            f = FlaggedFile(12, np.ones(12), np.array(y), np.arange(12) < k)
            cut = width-2*d.numerator
            for ticket, expected in [(cut-1, 1), (cut, -1)]:
                with patch('endpoint._below', return_value=ticket) as rand:
                    self.assertEqual(rule.endpoint_vote(f, t, self.rng), expected)
                rand.assert_called_once_with(self.rng, 2*width)

    def test_end_to_end(self):
        # The two halves have disjoint 20% absences in the pilot.
        m = 12
        s = np.tile(np.arange(m), (100, 1))
        s[:10, :6] = -1
        s[10:20, 6:] = -1
        s[50:] = -1
        f = rule.endpoint_file(range(m), range(m), s, self.rng)
        self.assertEqual(f.count, m)
        self.assertEqual(sorted(f.left[f.secondary]), list(range(11)))
        self.assertTrue(np.array_equal(f.left, f.right))
        self.assertEqual(rule.endpoint_vote(FlaggedFile(
            m, np.ones(m), -np.ones(m), f.secondary), 100, self.rng), -1)
        # An artificial active grid tests the second branch on small arrays.
        p = rule.Settings(Q(73, 100), Q(1), Q(1, 100), Q(1, 10), Q(1, 50), 2)
        with patch('endpoint.settings', return_value=p):
            for choice, k in [(2, 10), (1, 6), (0, 4), (None, 0)]:
                with patch('endpoint._choose', return_value=choice):
                    f = rule.endpoint_file(range(m), range(m), s, self.rng)
                self.assertEqual(sorted(f.left[f.secondary]), list(range(k)))
                self.assertTrue(np.array_equal(f.left, f.right))
                signs = FlaggedFile(m, np.ones(m), np.ones(m), f.secondary)
                self.assertEqual(rule.endpoint_vote(signs, 100, self.rng), 1)
            with patch('endpoint._coin', return_value=False) as coin:
                rule._tilt(p, 2, [(1, 67), (2, 65), (3, 73)], 100, self.rng)
            self.assertEqual([c.args[0] for c in coin.call_args_list],
                             [Q(1, 2), 1, 0])

    def test_validation(self):
        for t, c in [(3, 1), (4, 0), (4, 1.01), (5, True), (5, np.bool_(1))]:
            with self.assertRaises(ValueError):
                rule.settings(t, c)
        for n in (0, 3):
            with self.assertRaises(ValueError):
                rule._read(n)
        for n, k, t in [(4, 2, 100), (6, 2, 10**60), (8, 4, 2*10**52)]:
            f = FlaggedFile(n, np.ones(8), np.ones(8), np.arange(n) < k)
            with self.assertRaises(ValueError):
                rule.endpoint_vote(f, t, self.rng)
