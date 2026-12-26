"""Matched thinning, pair construction and analytic peer-target checks."""
import itertools
import unittest
from types import SimpleNamespace

import numpy as np

from experiments import wave_design as wd, wave_pairs as wp
from experiments import wave_store as ws, wave_heads as wh


class TestDesign(unittest.TestCase):
    def test_nested_and_record_budget(self):
        seq = np.repeat(np.arange(11), 9)
        high = (seq < 8) & (np.arange(len(seq)) % 3 != 0)
        full, half, quarter = (wd.thin(seq, high, q, 7) for q in (1, 2, 4))
        self.assertTrue(full.all() and (quarter <= half).all() and (seq[~half] < 8).all())
        for keep, n in zip((full, half, quarter), (8, 4, 2)):
            self.assertEqual(len(np.unique(seq[high & keep])), n)
            self.assertFalse(len(np.intersect1d(seq[keep], seq[~keep])))
        match = wd.match_records(seq, high, quarter, 8)
        self.assertEqual(match.sum(), quarter.sum())
        self.assertEqual(high[match].sum(), high[quarter].sum())
        self.assertEqual(len(np.unique(seq[high & match])), 8)
        self.assertTrue(wd.thin(seq, ~np.ones(len(seq), bool), 4, 3).all())
        np.testing.assert_array_equal(match, wd.match_records(seq, high, quarter, 8))

    def test_parts(self):
        seq = np.repeat(np.arange(10), [15, 5, 7, 3, 21, 18, 6, 9, 17, 3])
        part = wd.parts(seq, 34)
        for k in range(3):
            self.assertTrue((part == k).any())
            self.assertEqual(len(np.intersect1d(seq[part == k], seq[part != k])), 0)
        with self.assertRaises(ValueError):
            wd.parts(seq[:18], 3)

    def test_groups(self):
        event = np.repeat(np.arange(125), 7)
        station = np.tile([4, 5, 4, 0, 2, 3, 1], 125)
        y = np.repeat(np.arange(125) % 4 + 3., 7)
        data = SimpleNamespace(y=y, threshold=5, event=event, station=station)
        other = wd.groups(data, np.arange(len(y))[::-1], 2, 758)
        self.assertEqual(len(other.counts), 125)
        np.testing.assert_array_equal(other.counts, 6)
        self.assertFalse((other.rows % 7 == 2).any())
        np.testing.assert_array_equal(y[other.rows], y[other.permuted])
        np.testing.assert_array_equal(np.sort(other.rows), np.sort(other.permuted))
        self.assertEqual(len(np.unique(np.stack((other.group, station[other.permuted]), 1), axis=0)), 750)
        self.assertAlmostEqual(other.weight.sum(), len(other.rows))
        a = other.audit(event)
        self.assertEqual(a["pairs"], 125*15)
        self.assertLess(a["survived"]/a["pairs"], .2)
        sparse = wd.groups(data, np.arange(0, len(y), 7), 3, 758)
        self.assertEqual(len(sparse.rows), 0)
        self.assertEqual(sparse.audit(event)["pairs"], 0)

    def test_interval_brute_force(self):
        rng = np.random.default_rng(8522)
        counts = np.arange(3, 14)
        for shift in (0., 1.e8):
            blocks = [rng.integers(-5, 9, size=m)+shift for m in counts]
            expected = []
            for v in blocks:
                for i, x in enumerate(v):
                    peers = np.delete(v, i)
                    pairs = list(itertools.combinations(peers, 2))
                    left = np.mean([max(0., min(z)-x) for z in pairs])
                    right = np.mean([max(0., x-max(z)) for z in pairs])
                    expected.append([left, right])
                    crps = np.mean(np.abs(x-peers)) - .5*np.mean([abs(j-k) for j,k in pairs])
                    self.assertAlmostEqual(left+right, crps)
            actual = wp.interval(np.concatenate(blocks), counts)
            np.testing.assert_allclose(actual, expected, atol=1.e-12)
        with self.assertRaises(ValueError):
            wp.interval(np.ones(2), np.array([2]))

    def test_label_and_role_isolation(self):
        rng = np.random.default_rng(255)
        n = 90
        event = np.repeat(np.arange(n//3), 3)
        station = np.tile(np.arange(3), n//3)
        y = np.repeat(rng.uniform(3., 6., n//3), 3)
        data = SimpleNamespace(y=y, threshold=5., event=event, station=station)
        old = rng.normal(size=(n, 57)).astype("f4")
        v = ws.View(1, old, rng.normal(size=(n, 6)).astype("f4"), {})
        s = wd.Sample(119, "full", np.arange(72), np.arange(72, 81), np.arange(81, 90),
                      np.ones(9), np.repeat(np.arange(3), 24))
        plan = wd.plan(data, s)
        for arm in wd.ARMS:
            cols, log = wp.encode(v, s, plan, arm, iterations=3)
            self.assertEqual(len(log), 3)
            np.testing.assert_allclose(cols[:, 0] + cols[:, 1], old[:, 32], atol=4.e-7)
            self.assertTrue((cols[:, 2:] >= 0.).all())
        baseline, _ = wp.encode(v, s, plan, "pair", iterations=3)
        old[0, 32] += 1.
        old[81:] += 1.e2
        y[:] = -111.
        updated, _ = wp.encode(v, s, wd.plan(data, s), "pair", iterations=3)
        np.testing.assert_array_equal(baseline[1:24], updated[1:24])
        self.assertAlmostEqual(float(updated[0, 1]-baseline[0, 1]), 1., places=5)
        np.testing.assert_array_equal(baseline[0, [0, 2, 3]], updated[0, [0, 2, 3]])

    def test_historical_roles_and_weights(self):
        from experiments import wave_fit
        from experiments.local_fit import digest_array
        role = SimpleNamespace(testfold=3, train=np.arange(3), panel=np.arange(4, 7),
                               weights=np.ones(3), test=np.arange(10, 15))
        ids = dict(fit=digest_array(role.train), cal=digest_array(role.panel),
                   weights=digest_array(role.weights), test=digest_array(role.test),
                   task="geofon", stage="earthquake", threshold=7., seconds=1, fold=3)
        wave_fit.check_history(ids, "geofon", role, 1)
        for key in ids:
            with self.assertRaises(ValueError):
                wave_fit.check_history({**ids, key: "changed"}, "geofon", role, 1)

    def test_readout(self):
        w = np.ones(1000)
        y = np.zeros_like(w)
        np.testing.assert_array_equal(wh.prices(y, w, 1.)[0], w)
        y[0] = 2.
        a, p, f = wh.prices(y, w, 1.)
        self.assertEqual(f, 16.)
        self.assertEqual(p, .001)
        self.assertAlmostEqual(a.mean(), 1.)
        v = wh.with_means(dict(mae=a, rmse=a, repeat=2*a, tilt=4*a))
        np.testing.assert_allclose(v["C"], a*4/3)
        np.testing.assert_allclose(v["D"], 2*a)


if __name__ == "__main__":
    unittest.main()
