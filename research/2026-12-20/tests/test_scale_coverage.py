import itertools
import unittest

import numpy as np
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.scale_coverage import train
from experiments.scale_rule import fit


def weights(size):
    size = np.array(size, float)
    levels, ids = np.unique(size, return_inverse=True)
    edges = [(lo/hi, 1.) for lo, hi in zip(levels[:-1], levels[1:])]
    return np.stack([np.cumprod([1., *ratios])[ids] for ratios in itertools.product(*edges)])


def brute(r, u, y, w, n, knots, d, k, eps):
    """Optimize segment by segment with independent vertex constraints."""
    total = weights(n)*w
    s = (1.-1./k)/d
    limit = 1.
    answer = []
    for l, h in zip(knots[:-1], knots[1:]):
        begin = -s*(h-l)
        corners = {begin, limit}
        for a, b, v in zip(r, u, y):
            if b > a:
                for level in (a, b, v, l, h):
                    value = (level-a)/(b-a)-s*(level-l)
                    if begin < value < limit:
                        corners.add(value)
        knots_local = np.array(sorted(corners))
        f = (r+(u-r)*(knots_local[:, None]-s*l))/(1.-s*(u-r))
        point = np.clip(np.clip(f, r, u), l, h)
        old, z = np.clip(r, l, h), np.clip(y, l, h)
        loss = (1.-eps)*(abs(point-z)-abs(old-z))+eps*(point-old)
        risk = np.einsum("ij,kj->ik", loss, total)
        high = begin
        for j in range(len(knots_local)-1, 0, -1):
            left, right = knots_local[j-1:j+1]
            before, after = risk[j-1:j+1]
            scale = max(abs(before).max(), abs(after).max(), 1.e-6)
            lp = linprog([-1.], A_ub=((after-before)/scale)[:, None],
                         b_ub=-before/scale, bounds=[(0., 1.)], method="highs",
                         options=dict(primal_feasibility_tolerance=1.e-9))
            if lp.success:
                high = left+(right-left)*lp.x[0]
                break
            if lp.status != 2:
                raise ArithmeticError(lp.message)
        answer.append(high)
        limit = np.clip(high+s*(h-l), 0., 1.)
    return np.array(answer)


class TestCoverage(unittest.TestCase):
    def test_both_endpoints_insufficient(self):
        data = ([0.]*3, [1.]*3, [1., 0., 1.], [2., 5., 3.], [1, 2, 4], [0., 1.])
        opts = dict(contamination=0., lipschitz=1.)
        ends, _ = train(*data, kind="endpoints", **opts)
        all_profiles, logs = train(*data, **opts)
        self.assertEqual(ends.offsets[0], 1.)
        self.assertEqual(all_profiles.offsets[0], 0.)
        self.assertEqual(logs[0]["queries"], 2)

    def test_disconnected(self):
        r = np.array([1., 0., 0.])
        u = np.array([1.2, 2., 2.])
        rule, logs = train(r, u, [1., 2., 2.], [1., 1., 1.], [1, 2, 4], [0., 1., 2., 4.],
                           2., 1., 0.)
        self.assertEqual(logs[-1]["queries"], 0)
        np.testing.assert_array_equal(rule.offsets, np.ones(3))

    def test_against_lp(self):
        g = np.random.default_rng(970)
        with threadpool_limits(1):
            for j in range(55):
                n = g.integers(2, 15)
                r = g.uniform(0., 1.9, n)
                u = np.minimum(r+g.uniform(0., 1., n), 2.)
                y = r+g.normal(.15, .4, n)
                w = g.uniform(.1, 3., n)
                size = g.choice([1, 5, 30, 99, 108], n)
                t = np.array([0., .125, .5, 1.125, 2.])
                k = (1., 2., 4.)[j % 3]
                eps = (.0, .08, .2)[(j//3) % 3]
                args = r, u, y, w, size, t, 1., k, eps
                a, _ = train(*args)
                b, _ = train(*args, kind="endpoints")
                c, _ = train(*args, kind="row")
                reference = fit(r, u, y, w, t, 1., k, eps)[0]
                np.testing.assert_allclose(a.offsets, brute(*args), atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(c.offsets, reference.offsets, atol=1.e-11)
                self.assertTrue(np.all(a.offsets <= b.offsets+1.e-11))
                self.assertTrue(np.all(b.offsets <= c.offsets+1.e-11))

    def test_reject_bad_counts(self):
        for size in ([0, 1], [.5, 2.], [1., np.nan], [1.]):
            with self.assertRaises(ValueError):
                train([0., 0.], [.2, 1.], [.1, .5], [1., 1.], size, [0., 1.])
