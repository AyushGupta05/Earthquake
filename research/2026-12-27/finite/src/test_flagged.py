"""Deterministic checks for matching with one binary field per pair."""
from fractions import Fraction as Q
from math import comb
from unittest.mock import patch
import unittest

import numpy as np

import flagged as f


class Flags(unittest.TestCase):
    def test_shortfall_release(self):
        rng = np.random.default_rng(443)
        for t in (4, 8, 15, 16, 17, 32):
            s = np.tile(np.arange(10), (t, 1))
            cutoff = (7*t+15)//16
            s[cutoff:, 5:] = [6, 5, -1, -1, -1]
            s[cutoff-1, 7] = -1
            for i in range(t):
                for cap in (0, 1, 2, 3, 4, 10):
                    with patch("flagged._below", return_value=i):
                        out = f.shortfall_file(range(10), range(10), s, rng, cap=cap)
                    pairs = sorted(zip(out.left[:out.count], out.right[:out.count],
                                       out.secondary))
                    want = [(j, s[i, j], j >= 5) for j in range(10)
                            if s[i, j] >= 0 and sum(s[:, j] == s[i, j])*16 >= 7*t]
                    self.assertEqual(pairs, want[:5+cap])
                    self.assertEqual(sorted(out.left), list(range(10)))
                    self.assertEqual(sorted(out.right), list(range(10)))

    def test_shortfall_vote(self):
        rng = np.random.default_rng(994)
        f0 = f.FlaggedFile(5, np.ones(8), np.array([-1, 1, 1, -1, 1, -1, -1, -1]),
                           np.array([False]*4+[True]))
        for ticket in (0, 127, 128, 129, 255):
            with patch("flagged._below", return_value=ticket):
                self.assertEqual(f.shortfall_vote(f0, rng), 1 if ticket < 129 else -1)
        for bad in ([True]*5, [False]*6, [0]*5):
            with self.assertRaises(ValueError):
                f.shortfall_vote(f.FlaggedFile(5, f0.left, f0.right, bad), rng)
        with self.assertRaises(ValueError):
            f.shortfall_file([1, 1], [1, 1], [[-1, -1]], rng)

    def test_near_candidates(self):
        # The first draw is a full rotation. Its last row conflicts with
        # the leading primary column, and row zero is itself primary.
        s = np.array([[1, 2, 3, 4, 0]] + [[0, 2, 3, -1, -1]]*7)
        columns, hits = f._near_candidates(s)
        np.testing.assert_array_equal(columns, [0, 2, 3, -1, -1])
        np.testing.assert_array_equal(hits, [0, 0, 0, 1, 0])
        for t in (8, 9, 31, 63, 64, 67, 128):
            for count in (t//8-1, t//8, t//8+1):
                s = np.array([[1, 0]]*count+[[0, -1]]*(t-count))
                columns, hits = f._near_candidates(s)
                eligible = count <= t//8
                np.testing.assert_array_equal(columns, [0 if eligible else -1, -1])
                np.testing.assert_array_equal(hits, [0, 0] if eligible else [count]*2)

    def test_near_routing(self):
        rng = np.random.default_rng(34)
        for t in (64, 65, 96):
            r = t-t//8
            m, k = 4*t, 2*t
            for j in (1, r-2, r-1):
                s = np.tile(np.arange(m), (t, 1))
                s[0, :k] = -1
                s[j:, k:] = -1
                with patch("flagged._level", return_value=j):
                    out = f.near_file(range(m), range(m), s, rng)
                b = int(out.secondary.sum())
                self.assertEqual((out.count-b, b % t), (k, j))
                self.assertTrue(all(out.left[:out.count] == out.right[:out.count]))
                np.testing.assert_array_equal(out.secondary, out.left[:out.count] >= k)
                file = f.FlaggedFile(out.count, np.ones(m), np.ones(m), out.secondary)
                self.assertEqual(f.near_vote(file, t, rng), 1)
        empty = f.near_file([1, -1], [-1, 1], [[-1, -1]]*8, rng)
        self.assertEqual(empty.count, 0)
        for ticket, expected in ((0, 1), (2*384*8*2**3-1, -1)):
            with patch("flagged._below", return_value=ticket):
                self.assertEqual(f.near_vote(empty, 8, rng), expected)

    def test_near_cancellation(self):
        for t in (64, 65, 76, 96, 127, 128, 192, 256):
            h = 384*t*10**60
            r = t-t//8
            for j in range(1, t):
                def mass(i):
                    return (Q(comb(t, i)) if i >= r
                            else Q(comb(t-1, i-1), 2**(r-i)))
                def weight(i):
                    return Q(1) if i >= r else Q(f._near_weight(t, i, h), h)
                ratio = mass(j+1)/mass(j)
                if j < r:
                    self.assertTrue(0 <= ratio*weight(j+1)**2-weight(j) < Q(1, h))
                    self.assertLessEqual(weight(j), Q(2, 5))
                else:
                    self.assertLessEqual(ratio, Q(1, 2))
                coeff = weight(j)**2-Q(3, 2)*weight(j)+ratio*weight(j+1)**2
                self.assertLessEqual(coeff, Q(1, h))

    def test_levels_and_trimming(self):
        for t in range(8, 13):
            histogram = [0]*t
            for ticket in range(2**(t-1)):
                with patch("flagged._below", return_value=ticket):
                    histogram[f._level(t, 0, None)] += 1
            self.assertEqual(histogram, [1]+[2**j for j in range(t-1)])
            for j in range(1, t):
                for n in range(4*t+1):
                    actual = f._trim(n, t, j)
                    self.assertTrue(0 <= actual <= n < actual+t)
                    self.assertTrue((actual == 0 and n < t) or actual % t == j)

    def test_caps_and_coefficients(self):
        for m, cap, t in ((16, 8, 8), (33, 16, 23), (200, 50, 21),
                          (4096, 128, 27), (10**6, 200, 50)):
            d = f._jump(m, t, cap)
            self.assertLess(d, t)
            if cap < m//2:
                self.assertTrue(cap*comb(t-1, d) >= 64*m*t*t)
                for i in range(1, d):
                    self.assertLess(cap*comb(t-1, i), 64*m*t*t)
            else:
                self.assertEqual(d, 0)
            r = t-d if d else t-1
            h = 384*t*m**3
            w = {j: Q(f._weight(t, d, j, h), h) for j in range(1, r+1)}
            if d:
                self.assertEqual(w[r], Q(1, 16*t))
                D = {j: Q(cap*comb(t-1, j-1), m*r) for j in w}
                a, z = Q(1, 4), 8
                self.assertGreaterEqual(D[r]*w[r]*(a-w[r]), Q(1, 2))
            else:
                self.assertEqual(w[r], Q(2*h//(t-1), h))
                D = {j: Q(comb(t-1, j-1), 2**(t-j)) for j in w}
                w[t] = D[t] = 1
                a, z = Q(3, 2), 1
            for j in range(1, max(w)):
                step = z*D[j+1]*w[j+1]**2 / D[j]
                self.assertTrue(0 <= step-w[j] < Q(1, h))
                self.assertLessEqual(w[j]+Q(1, z), a)
            for p in (Q(0), Q(1, t), Q(1, 4), Q(49, 100), Q(1, 2),
                      Q(2, 3), Q(99, 100), Q(1)):
                cost = sum(D[j]*p**j*(1-p)**(t-j)*v*(v-a*p)
                           for j, v in w.items())
                if d:
                    cost += max(0, Q(1, 2)-p)*p**t
                self.assertLessEqual(cost, D[1]*p*w[1]**2+p*p/(z*h))

    def test_private_routing_and_vote(self):
        for t, m, cap in ((8, 38, None), (9, 39, 19), (21, 480, 120),
                          (28, 512, 128)):
            k = (m+1)//2
            d = f._jump(m, t, m if cap is None else cap)
            for j in range(1, min(t, t-d+1)):
                private = np.random.default_rng(37)
                draws = np.tile(np.arange(m), (t, 1))
                draws[j:, k:] = -1
                draws[:, -1] = -1
                with patch("flagged._level", return_value=j):
                    out = f.flagged_file(range(m), range(m), draws, private, cap=cap)
                self.assertEqual(set(vars(out)), {"count", "left", "right", "secondary"})
                self.assertEqual(sorted(out.left), list(range(m)))
                self.assertEqual(sorted(out.right), list(range(m)))
                n = out.count
                np.testing.assert_array_equal(out.left[:n], out.right[:n])
                np.testing.assert_array_equal(out.secondary, out.left[:n] >= k)
                self.assertNotIn(m-1, out.left[:n])
                self.assertTrue(0 < n-k <= (cap if cap is not None else m))
                self.assertEqual((n-k) % t, j)
                # Alternating unit products with an exact tie, or one net
                # positive. Leave every secondary product negative.
                pos = np.where(np.arange(m) < (k+1)//2, 1, -1)
                sign = f.FlaggedFile(n, pos[out.left], np.ones(m), out.secondary)
                h = 384*t*m**3
                cutoff = (1+k%2)*h-(n-k)*f._weight(t, d, j, h)
                for ticket in {max(0, min(v, 2*h-1)) for v in (cutoff-1, cutoff)}:
                    with patch("flagged._below", return_value=ticket) as bits:
                        pred = f.flagged_vote(sign, t, np.random.default_rng(8), cap=cap)
                        bits.assert_called_once()
                        self.assertEqual(bits.call_args.args[1], 2*h)
                        self.assertEqual(pred, 1 if ticket < cutoff else -1)

    def test_fallback_and_invalid_release(self):
        rng = np.random.default_rng(1)
        for m, t, cap, primary in ((8, 8, 4, 4), (71, 27, 1, 36), (16, 8, 8, 8)):
            code = np.array([False]*primary + [True])
            file = f.FlaggedFile(primary+1, np.ones(m), np.ones(m), code)
            if m == 16:
                self.assertEqual(f.flagged_vote(file, t, rng, cap=cap), 1)
            else:
                with self.assertRaises(ValueError):
                    f.flagged_vote(file, t, rng, cap=cap)
        for m, cap, t in ((2, None, 1), (4, 0, 9), (8, 1, 10)):
            x = np.ones(m, dtype=int)
            out = f.flagged_file(x, x, [range(m)]*t, rng, cap=cap)
            self.assertFalse(out.secondary.any())
            self.assertEqual(f.flagged_vote(out, t, rng, cap=cap), 1)
        x = np.ones(4)
        for v in (-1, True, 1.5, 7, np.timedelta64(3, "D")):
            with self.assertRaises(ValueError):
                f.flagged_file(x, x, [range(4)], rng, cap=v)
        with self.assertRaises(ValueError):
            f.flagged_file(x, x, [range(4), [1, 2, 3, 0]], rng)
        for code in ([False]*2, [1]*3, [False, False, True], [True]*3):
            with self.assertRaises(ValueError):
                f.flagged_vote(f.FlaggedFile(3, x, x, code), 4, rng)


if __name__ == "__main__":
    unittest.main()
