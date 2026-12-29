import unittest
from fractions import Fraction as F
from itertools import product
import numpy as np
from directional import File, best, convert, cost, partial, transport


class Directional(unittest.TestCase):
    def test_anchor(self):
        t = F(5, 9)
        self.assertEqual((t-F(1, 2))**2 + (t-1)**2/8, F(1, 36))
        self.assertGreater(F(1, 32), F(1, 36))
        # All breakpoints and endpoints of the piecewise linear ternary TV.
        for u in [F(0), F(1, 3), t, F(2, 3), F(1)]:
            tv = sum(w*abs(u*(1+g/2)-(1+g)/2)
                     for w, g in [(F(1, 3), F(1)), (F(2, 3), F(-1, 2))])
            self.assertEqual(tv, (abs(u-F(2, 3))+abs(u-F(1, 3)))/2)
            self.assertGreaterEqual(tv, F(1, 6))

    def test_all_prefixes(self):
        rng = np.random.default_rng(27)
        for m in range(1, 7):
            z = np.arange(m)
            for n, k in product(range(m+1), repeat=2):
                p = np.diag((z < n).astype(float))
                self.assertAlmostEqual(best(p, k)[0], cost(m, n, k))
                out = convert(File(n, z, z), k, rng)
                self.assertEqual(set(vars(out)), {'count', 'left', 'right'})
                self.assertEqual(out.count, k)
                for side in (out.left, out.right):
                    np.testing.assert_array_equal(sorted(side), z)
                a, b = out.left, out.right
                x = k-sum(i == j and i < n for i, j in zip(a[:k], b[:k]))
                y = len(set(a[k:]) & set(b[k:]) & set(range(n)))
                self.assertAlmostEqual(x/np.sqrt(k or 1)+y/(m-k or 1), cost(m, n, k))

    def test_partial(self):
        p = [[0, .75], [.25, 0]]
        self.assertEqual(best(p, 1)[0], .5)
        f = partial([1, 2], [3, 4], p, 1, np.random.default_rng(3))
        self.assertEqual((f.left[0], f.right[0]), (1, 4))
        self.assertEqual(best(np.zeros((2, 2)), 1), (1., (0,), (0,)))
        self.assertEqual(best([[1-2**-50]], 1)[0], 2**-50)
        with self.assertRaises(ValueError):
            best([[1, 1], [0, 0]], 1)

    def test_joint(self):
        x, y = [[0, 0], [4, 4], [1, 1]], [[0, 4], [4, 0]]
        p, q = [.5, .5, 0], [.5, .5]
        value, plan = transport(4, x, p, y, q)
        self.assertEqual(value, 1.5)
        np.testing.assert_allclose(plan.sum(1), p)
        np.testing.assert_allclose(plan.sum(0), q)
        self.assertEqual(transport(4, [[4]], [1], [[0]], [1])[0], 1)
        self.assertEqual(transport(4, [[0]], [1], [[4]], [1])[0], 2)

    def test_numpy_scalars(self):
        m, k = 21, np.uint8(5)
        v = np.arange(m)
        for n in (6, 15):
            file = convert(File(n, v, v), k, np.random.default_rng(5))
            np.testing.assert_array_equal(file.left[:5], file.right[:5])
        self.assertEqual(cost(300, 20, np.uint8(2)), 18/298)
        for bad in (True, np.timedelta64(2, 'D')):
            with self.assertRaises(ValueError):
                cost(3, 2, bad)
        with self.assertRaises(ValueError):
            best([[.5000000000001]*2, [0., 0.]], 1)
        with self.assertRaises(ArithmeticError):
            best([[5e-324]], 0)
