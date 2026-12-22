import unittest
from unittest.mock import patch

import numpy as np

from experiments import mean_intervals as iv


def oracle(anchor, t, labels, p):
    """Enumerate each weighted regression optimum for a finite conditional law."""
    x, _ = iv.grid(anchor, t)
    z = labels-anchor[:, None]
    est = {k:np.zeros((len(anchor), x.shape[1]-1)) for k in ("means", "probability")}
    for j in range(x.shape[1]-1):
        lo, hi = (np.broadcast_to(x[:, i:i+1], labels.shape).ravel() for i in (j, j+1))
        raw = iv.training_targets(z.ravel(), lo, hi)
        v, weight, y = (a.reshape(p.shape) for a in raw)
        est["means"][:, j] = np.average(y, axis=1, weights=p*weight)
        est["probability"][:, j] = (v*p).sum(axis=1)
    high = labels >= t
    est["inclusive"] = (p*high).sum(axis=1)
    base = {"anchor":anchor, "squared":np.sum(p*labels, axis=1)}
    for name, event in (("up4", high), ("down4", ~high)):
        base[name] = np.average(labels, axis=1, weights=p*(1.+3.*event))
    return base, est


class TestMeanIntervals(unittest.TestCase):
    def test_exact_continuous(self):
        rng = np.random.default_rng(84)
        t = 5.
        anchor = np.r_[t-iv.OFFSETS[1:-1], rng.uniform(0., 8., 25)]
        labels = rng.uniform(-1., 9., (len(anchor), 10))
        labels[:, 0] = t
        p = rng.dirichlet(np.ones(10), len(anchor))
        curves = iv.curves(*oracle(anchor, t, labels, p), t)
        for mode, curve in curves.items():
            u = curve.x+anchor[:, None]
            dist = abs(labels[:, None, :]-u[:, :, None])
            a = np.sum(dist*p[:, None, :], axis=2)
            h = np.sum(dist*(p*(labels >= t))[:, None, :], axis=2)
            if mode != "forward":
                np.testing.assert_allclose(curve.losses(), (a, h), rtol=0., atol=3.e-11)
            menu = curve.menu()
            for j, ratio in enumerate(iv.RATIO):
                cost = a+(ratio-1.)*h
                direct = (abs(menu[:, j:j+1]-labels)*p*
                          np.where(labels >= t, ratio, 1.)).sum(axis=1)
                if mode != "forward":
                    np.testing.assert_allclose(direct, cost.min(axis=1), atol=1.e-9, rtol=0.)

    def test_singular_reverse(self):
        a = np.array([4., 4.5, 5.])
        y = np.broadcast_to([4., 5., 6.], (len(a), 3))
        p = np.broadcast_to([.6, .25, .15], y.shape)
        curves = iv.curves(*oracle(a, 5., y, p), 5.)
        np.testing.assert_allclose(curves["inverse"].high, .4, atol=1.e-11)
        np.testing.assert_allclose(curves["forward"].high, .5)
        np.testing.assert_allclose(curves["inverse"].menu()[:, 2], 5.)

    def test_degenerate(self):
        anchor = np.array([4., 5., 6.])
        y = np.array([[5.], [5.], [5.]])
        for curve in iv.curves(*oracle(anchor, 5., y, np.ones_like(y)), 5.).values():
            np.testing.assert_allclose(curve.menu(), 5.)

    def test_training_targets(self):
        z = np.array([-1., 0., .1, .25, 1., 1.1])
        lo, hi = np.zeros(6), np.ones(6)
        v, w, y = iv.training_targets(z, lo, hi)
        np.testing.assert_allclose(v, [0., 0., .1, .25, 1., 1.])
        np.testing.assert_allclose(w*(y-lo), z-lo+3.*np.maximum(z-lo, 0.))
        np.testing.assert_allclose(w*(y-hi), z-hi+3.*np.maximum(z-hi, 0.))
        v, w, y = iv.training_targets(z, hi, hi)
        np.testing.assert_allclose(v, [0., 0., 0., 0., 1., 1.])
        np.testing.assert_allclose(y, z)
        with self.assertRaises(ValueError):
            iv.training_targets(z, hi, lo)

    def test_split(self):
        rng = np.random.default_rng(87)
        a = rng.uniform(2., 7., 40)
        x = rng.normal(size=(len(a), 5))
        group = np.repeat(np.arange(10), 4)
        def fake(train, held, y, weight, split):
            np.testing.assert_array_equal(train, x[:32])
            np.testing.assert_array_equal(held, x[32:])
            np.testing.assert_array_equal(split, iv.block_split(group[:32]))
            self.assertTrue(weight.min() > 0.)
            return np.zeros(len(train)), np.ones(len(held))
        with patch.object(iv.ms, "cross", side_effect=fake) as fitted:
            est = iv.estimate((a[:32], x[:32]), (a[32:], x[32:]), a[:32]+.2,
                              np.ones(32), group[:32], 5.)
            self.assertEqual(fitted.call_count, 51)
            for v in est.values():
                np.testing.assert_array_equal(v[:32], 0.)
                np.testing.assert_array_equal(v[32:], 1.)
