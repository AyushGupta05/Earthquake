import itertools
import unittest

import numpy as np
import pandas as pd

from experiments.sequence_radius import fractions, limits, radii, verify


class TestRadius(unittest.TestCase):
    def test_vertices(self):
        rng = np.random.default_rng(1987)
        for n in range(1, 8):
            weights = np.array(list(itertools.product([1., 1.25], repeat=n)))
            for _ in range(64):
                v = rng.integers(-8, 9, size=n)
                z = np.max(np.einsum("ij,j->i", weights, v))
                for strict in (False, True):
                    a = limits(v, strict)
                    self.assertEqual(a["protected"], (z < 0. if strict else z <= 0.))
                    if a["harm"]:
                        self.assertAlmostEqual(a["harm"]*a["radius"], a["benefit"])

    def test_boundary(self):
        self.assertEqual(limits([0, 0], True)["radius"], 0.)
        self.assertEqual(limits([0])["radius"], np.inf)
        self.assertEqual(limits([-1., 0.], True)["radius"], np.inf)
        self.assertFalse(limits([4., -5.], True)["protected"])
        self.assertTrue(limits([4., -5.])["protected"])
        self.assertFalse(limits([4., -3.])["protected"])
        for values in ([], [np.nan], [[1., 2.]]):
            with self.assertRaises(ValueError):
                limits(values)
        with self.assertRaises(ValueError):
            limits([-1., 1.], ratio=.9)

    def test_condition_before_weighting(self):
        d = np.array([-2., 1., 3., 1., -3.])
        g = np.array([5, 5, 8, 5, 30])
        hi = np.arange(5) < 3
        a = {(z["population"], z["weight"]):z for z in radii(d, hi, g)}
        self.assertEqual(len(a), 6)
        self.assertAlmostEqual(a["high", "sequence"]["radius"], 1./6)
        self.assertAlmostEqual(a["high", "record"]["radius"], 1./3)
        self.assertAlmostEqual(a["all", "record"]["radius"], 1.)
        self.assertAlmostEqual(a["low", "sequence"]["radius"], 3.)
        with self.assertRaises(ValueError):
            list(radii(d, hi & False, g))

    def test_preserve_exact_endpoints(self):
        y = np.array([1., 2.])
        x = np.array([1., 1.3])
        p = {"mix": x.copy(), "pool": np.array([1.e3, 0.])}
        z = pd.DataFrame(fractions(x, p, y, y > 1.))
        z = z.assign(catalogue="a", scale="s", seconds=3, method="abc")
        self.assertFalse(z.query("fraction==0 and reference=='pool'").point_pass.item())
        self.assertFalse(z.query("fraction==1 and reference=='mix'").point_pass.item())
        c = z[z.fraction == 1.].copy()
        verify(z, c)
        with self.assertRaises(ValueError):
            verify(z, c.iloc[:1])
        c["d_tail"] += .01
        with self.assertRaises(AssertionError):
            verify(z, c)


if __name__ == "__main__":
    unittest.main()
