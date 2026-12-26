from fractions import Fraction
import unittest

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from experiments import decision_forests as f


class Forests(unittest.TestCase):
    def test_leaf_weights_exact(self):
        rng = np.random.default_rng(520)
        y = rng.integers(0, 17, size=47).astype(float)
        x = rng.integers(4, 10, size=(len(y), 7))
        z = x[:13].copy()
        z[0] = x[1]
        def answer(row):
            counts = (x == row).sum(axis=0)
            ix = np.argsort(y)
            total = Fraction()
            for i in ix:
                total += sum(Fraction(1, int(c)) for c, same in
                             zip(counts, x[i] == row, strict=True) if same)
                if 2*total >= len(counts):
                    return y[i]
        oracle = [answer(r) for r in z]
        np.testing.assert_array_equal(f.weighted_median(x, z, y, 5), oracle)
        np.testing.assert_array_equal(f.weighted_median(x, z[:1], y, 1), oracle[:1])
        # Six equal weights, so exactly half the probability ends at response 2.
        a = np.zeros((6, 11), int)
        np.testing.assert_array_equal(f.weighted_median(a, a[:1], np.arange(6)), [2])
        with self.assertRaises(ValueError):
            f.weighted_median(a, a[:1]+1, np.arange(6))

    def test_legacy_hist_and_leaf_median(self):
        rng = np.random.default_rng(75)
        x, y = rng.normal(size=(222, 4)).astype("f4"), rng.normal(size=222)
        z = rng.normal(size=(10, 4)).astype("f4")
        prob, point = f.banks(x, y, z)
        forest = RandomForestRegressor(n_estimators=64, random_state=f.SEED,
                                       max_features=.75, min_samples_leaf=5, n_jobs=1).fit(x, y)
        train, test = forest.apply(x), forest.apply(z)
        np.testing.assert_array_equal(point, f.weighted_median(train, test, y))
        label = np.rint((y-y.min())*100/np.ptp(y)).astype(int)
        for k, q in enumerate(test):
            same = train == q
            weights = np.mean(same/same.sum(axis=0), axis=1)
            mass = np.bincount(label, weights, minlength=101)
            np.testing.assert_allclose(mass, prob[1][k], atol=1.e-8)
        np.testing.assert_allclose(prob[0], np.mean(prob[1:], axis=0), atol=1.e-7)

    def test_shift(self):
        for cutoff in [100., 100.1, 118., 299., 300.]:
            a = np.array([100., 300., 99., 321., cutoff])
            scale = f.Scale.from_fit(a[:2], cutoff)
            u = scale.units(a)
            v = scale.shift(u)
            np.testing.assert_allclose(a, scale.restore(v))
            np.testing.assert_array_equal(v >= scale.shifted, a >= cutoff)
            np.testing.assert_array_equal(np.clip(v, -1., 9.) >= scale.shifted, a >= cutoff)
        scale = f.Scale.from_fit(np.array([0., 10.]), 4.5)
        p = np.zeros((5, 101))
        p[:, 45] = 1.
        z = f.features([p]*6, scale)
        self.assertEqual(z.shape, (5, 36))
        np.testing.assert_allclose(z[0, :6], [3.5, 3.475, 3.525, 3.5, 1., .5])
