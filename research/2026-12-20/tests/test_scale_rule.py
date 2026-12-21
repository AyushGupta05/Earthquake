import itertools
import json
import unittest

import numpy as np

from experiments.scale_rule import Scale, fit


def direct(profile, r, u):
    """Independent threshold search with the tie convention of (1)."""
    lo, hi = r.copy(), u.copy()
    for _ in range(58):
        z = (lo+hi)*.5
        cross = (r+(u-r)*profile.fraction(z) >= z)
        lo = np.where(cross, z, lo)
        hi = np.where(cross, hi, z)
    return lo


def costs(profile, r, u, y, w):
    f = profile.predict(r, u)
    values = []
    for l, h in zip(profile.knots[:-1], profile.knots[1:]):
        a, b, v = [np.clip(z, l, h) for z in (r, f, y)]
        delta = abs(b-v)-abs(a-v)
        eps = profile.contamination
        values.append(np.sum(w*((1.-eps)*delta+eps*(b-a))))
    return np.array(values)


def oracle(r, u, y, w, t, d, k, eps):
    """Brute force all possible kinks, reconstruct every zero independently."""
    ans = []
    s = (1.-1./k)/d
    limit = 1.
    for l, h in zip(t[:-1], t[1:]):
        start, end = -s*(h-l), limit
        corners = [start, end]
        for a, b, v in zip(r, u, y):
            if b <= a:
                continue
            for z in (a, b, v, l, h):
                p = (z-a)/(b-a)-s*(z-l)
                if start < p < end:
                    corners.append(p)
        offsets = np.unique(corners)
        old = np.clip(r, l, h)
        label = np.clip(y, l, h)
        point = (r+(u-r)*(offsets[:, None]-s*l))/(1.-s*(u-r))
        new = np.clip(np.clip(point, r, u), l, h)
        loss = np.sum(w*((1.-eps)*(abs(new-label)-abs(old-label))+eps*(new-old)), axis=1)
        options = list(offsets[loss <= 1.e-11])
        for a, b, va, vb in zip(offsets[:-1], offsets[1:], loss[:-1], loss[1:]):
            if va < -1.e-11 and vb > 1.e-11:
                options.append(a+(b-a)*(-va)/(vb-va))
        ans.append(max(options))
        limit = np.clip(ans[-1]+s*(h-l), 0., 1.)
    return np.array(ans)


class TestScale(unittest.TestCase):
    def test_gap_and_drops(self):
        r = np.array([1., 0., 0.])
        u = np.array([1.2, 2., 2.])
        p, _ = fit(r, u, [1., 2., 2.], np.ones(3), [0., 1., 2.], 2., 1., 0.)
        np.testing.assert_array_equal(p.offsets, [1., 1.])
        bad = Scale([0., 1., 2.], [1., .25], 2., 1., 0.)
        self.assertGreater(costs(bad, r, u, r+np.array([0., 2., 2.]), np.ones(3))[1], 0.)
        q = Scale([0., 1., 2.], [1., 0.], 2., 1., 0.)
        np.testing.assert_array_equal(q.predict(r, u), [1., 1., 1.])
        self.assertEqual(q.fraction(1.), 1.)
        self.assertEqual(q.fraction(np.nextafter(1., 2.)), 0.)
        self.assertEqual(q.fraction(-1.), 1.)
        self.assertEqual(q.fraction(3.), 0.)

    def test_oracle_and_prediction(self):
        g = np.random.default_rng(9247)
        for d, k, eps in itertools.product((.2, 1., 2.), (1., 2., 5.), (0., .1, .4)):
            for n in (1, 7, 24, 83):
                t = np.array([0., .125, .75, 1., 1.9, 2.])
                r = g.uniform(.01, 1.99, n)
                u = np.minimum(r+g.uniform(0., d, n), t[-1])
                y = r+g.normal(.05, .4, n)
                w = g.uniform(.1, 1., n)
                p, logs = fit(r, u, y, w, t, d, k, eps)
                wanted = oracle(r, u, y, w, t, d, k, eps)
                np.testing.assert_allclose(p.offsets, wanted, atol=1.e-9, rtol=0.)
                np.testing.assert_allclose(costs(p, r, u, y, w), [z["worst"] for z in logs],
                                           atol=1.e-11)
                q = Scale.restore(json.loads(json.dumps(p.export())))
                a = g.uniform(0., 2., 70)
                b = np.minimum(a+g.uniform(0., d, 70), 2.)
                np.testing.assert_allclose(q.predict(a, b), direct(p, a, b), rtol=0., atol=2.e-14)
                np.testing.assert_allclose(q.predict(a[:1], b[:1]), q.predict(a, b)[:1])
                alt = fit(r[::-1], u[::-1], y[::-1], w[::-1], t, d, k, eps)[0]
                np.testing.assert_allclose(alt.offsets, p.offsets, atol=1.e-10, rtol=0.)

    def test_maximal_small_grid(self):
        t = np.arange(4.)
        g = np.random.default_rng(849)
        for _ in range(8):
            r = g.integers(0, 11, 45)*.25
            u = np.minimum(r+g.integers(0, 5, len(r))*.25, 3.)
            y = g.integers(0, 13, len(r))*.25
            w = g.integers(1, 6, len(r))
            p, _ = fit(r, u, y, w, t, 1., 2., .1)
            for b in itertools.product((-.5, 0., .5, 1.), repeat=3):
                if np.any(np.diff(b) > .5):
                    continue
                q = Scale(t, b, 1., 2., .1)
                if max(costs(q, r, u, y, w)) < 1.e-11:
                    self.assertTrue((q.offsets <= p.offsets+1.e-11).all())

    def test_prices_contamination_and_lipschitz(self):
        g = np.random.default_rng(128)
        r = g.uniform(0., 3., 500)
        u = np.minimum(r+g.uniform(0., 1., len(r)), 3.)
        t = np.arange(7)*.5
        y, w = np.clip(r+g.normal(.25, .35, len(r)), 0., 3.), g.uniform(.1, 1., len(r))
        p, _ = fit(r, u, y, w, t, 1., 2., .2)
        f = p.predict(r, u)
        self.assertTrue(np.any(f > r))
        self.assertTrue((costs(p, r, u, y, w) < 1.e-10).all())
        for _ in range(20):
            amounts = np.cumsum(g.uniform(0., 1., len(t)))
            scale = np.cumsum(g.uniform(0., 1., len(t)))

            def loss(labels):
                a, b, v = (np.interp(z, t, scale) for z in (r, f, labels))
                price = amounts[np.searchsorted(t, labels, side="right")-1]
                return price*(abs(b-v)-abs(a-v))

            replacement = g.uniform(0., 3., len(w))
            rate = g.uniform(0., .2, len(w))
            self.assertLessEqual(np.sum(w*((1.-rate)*loss(y)+rate*loss(replacement))), 1.e-9)
            a = g.uniform(0., 3., len(r))
            b = np.minimum(a+g.uniform(0., 1., len(r)), 3.)
            limit = 2.*np.maximum(abs(a-r), abs(b-u))
            self.assertTrue((abs(p.predict(a, b)-f) <= limit+1.e-12).all())

    def test_validation(self):
        for b in ((-1., 1.), (.2, .9), (.5, 1.1), (.1, np.nan), (.4,)):
            with self.assertRaises(ValueError):
                Scale([0., 1., 2.], b, 1., 2., .1)
        for c in ((0., 2., .1), (1., .5, .1), (1., 2., .5)):
            with self.assertRaises(ValueError):
                Scale([0., 1.], [.25], *c)
        p = Scale([0., 2.], [.25], 1., 2., .1)
        for a, b in (([0.], [2.]), ([-1.], [0.]), ([1.], [0.]), ([np.nan], [1.])):
            with self.assertRaises(ValueError):
                p.predict(a, b)
        with self.assertRaises(ValueError):
            fit([0.], [1.], [1.], [-.1], [0., 1.], 1.)
        v = np.array([.25, .75])
        same, _ = fit(v, v, v, [0., 1.], [0., .5, 1.], 1.)
        np.testing.assert_array_equal(same.predict(v, v), v)
