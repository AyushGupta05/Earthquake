"""Independent small-case checks. Never use the production random streams."""

import itertools
import math
import unittest

import numpy as np

import links as L


def support(m, design):
    return np.array([
        (u, v, (u + v) % m, (u + 2 * v) % m)
        if design == "Global" else (u, u, v, v)
        for v in range(m) for u in range(m)
    ])


def direct(left, right, x, v, a, support_rows):
    """Direct product of actual conditional probabilities, no Fourier transform."""
    m = x.shape[-1]
    r = math.sqrt(math.log(m) / m)
    e = 0.5 / math.sqrt(4 * m)
    plus, minus = [], []
    for row in support_rows:
        idx = (np.arange(m) + row[:, None]) % m
        shifted_b = np.take_along_axis(right, idx, axis=1)
        shifted_v = np.take_along_axis(v, idx, axis=1)
        h = np.prod(1 + r * left * shifted_b)
        plus.append(h * np.prod(1 + e * (x - a) * shifted_v))
        minus.append(h * np.prod(1 + e * (-x - a) * shifted_v))
    p, q = math.fsum(plus), math.fsum(minus)
    return (p - q) / (p + q)


class TestLinks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = L.Native()

    def test_laws(self):
        for m in [3, 5, 9, 31]:
            for design in L.DESIGNS:
                law = support(m, design)
                self.assertEqual(len(set(map(tuple, law))), m*m)
                for mask in L.MASKS:
                    r = L.rank(mask, design)
                    self.assertEqual(len(set(map(tuple, law[:, mask]))), m**r)
                for row in law.T:
                    np.testing.assert_array_equal(np.bincount(row), m)
                np.testing.assert_array_equal(law, L.true_shifts(law[:, (0, 1 if design == "Global" else 2)], m, design))

    def test_probabilities(self):
        rng = np.random.default_rng(91005)
        for m, a in itertools.product((3, 5, 9, 17), [0.24, 0.70]):
            n = 8
            data = rng.choice([-1, 1], (4, n, 4, m))
            left, right, x, v = data
            anchor = L.cyclic_dots(left, right)
            task = L.cyclic_dots(x, v)
            sx = x.sum(axis=2)
            expected = np.stack([(x * np.roll(v, -s, axis=2)).sum(2) for s in range(m)], axis=2)
            np.testing.assert_array_equal(expected, task)
            means = L.posterior(anchor, task, sx, a, self.lib)
            np.testing.assert_allclose(means, -L.posterior(anchor, -task, -sx, a, self.lib), atol=1e-13)
            for k, design in enumerate(L.NAMES):
                if design == "None":
                    np.testing.assert_array_equal(means[:, k], 0)
                    continue
                law = support(m, design) if design != "Full" else np.zeros((1, 4), int)
                truth = [direct(*data[:, j], a, law) for j in range(n)]
                np.testing.assert_allclose(truth, means[:, k], atol=2e-13, rtol=0)
                shifts = law[rng.integers(len(law), size=n)]
                translated = L.posterior(L.translate(anchor, shifts), L.translate(task, shifts), sx, a, self.lib)
                np.testing.assert_allclose(means[:, k], translated[:, k], atol=2e-13, rtol=0)

    def test_sums_maxima(self):
        rng = np.random.default_rng(91006)
        for m in (3, 11, 33, 127):
            law = support(m, "Global")
            scores = rng.integers(-m, m + 1, (11, 4, m), dtype=np.int32)
            z = self.lib.maxima(scores)
            values = np.exp(scores / m)
            total = self.lib.totals(values)
            for j, row in enumerate(scores):
                arr = row[np.arange(4), law]
                products = np.prod(values[j][np.arange(4), law], axis=1)
                self.assertAlmostEqual(float(total[j]) / math.fsum(products), 1, places=12)
                full = arr.sum(1)
                triple = full - arr.min(1)
                np.testing.assert_array_equal(
                    z[j], [triple.max(), full.max(), triple.argmax(), full.argmax(),
                           arr[triple.argmax()].argmin()])

    def test_partial_alignment(self):
        rng = np.random.default_rng(91007)
        for m, design in itertools.product([3, 5, 9, 17], L.DESIGNS):
            law = support(m, design)
            n = 24
            x = rng.integers(-m, m + 1, (n, 4, m), dtype=np.int32)
            pen = math.log(m)**0.25
            if design == "Global":
                chosen, shifts = L.estimate_global(x, pen, self.lib)
            else:
                chosen, shifts = L.estimate_split(x, pen)
            rho = math.sqrt(math.log(m) / m)
            anchor = ((m + x) / 2 * math.log(1 + rho) + (m - x) / 2 * math.log(1 - rho)) - pen
            for j in range(n):
                brute = []
                for mask in L.MASKS:
                    terms = anchor[j][np.arange(4), law][:, mask].sum(axis=1)
                    brute.append(terms.max() - math.log(len(set(map(tuple, law[:, mask])))))
                mask = chosen[j]
                matches = (law[:, mask] == shifts[j, mask]).all(axis=1)
                val = anchor[j][np.arange(4), shifts[j]][mask].sum() + math.log(matches.mean())
                self.assertAlmostEqual(val, max(brute), places=11)

    def test_reject_even(self):
        with self.assertRaises(ValueError):
            with_rng = np.random.default_rng(91008)
            L.generate(with_rng, 2, 8, 0.5)


if __name__ == "__main__":
    unittest.main()
