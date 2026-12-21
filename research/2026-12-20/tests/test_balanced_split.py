import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.balanced_split import POOLED, OTHER, audit, draw, locks, plans
from experiments.ray_split import membership


def synthetic(n=160):
    group = np.repeat(np.arange(n), 3)
    seq = group//2
    # Denote a distinct magnitude for two sides. Every group gets one label.
    y = np.where(group % 2, 5.7, 5.3)
    x = np.tile([4.83, 4.89, 4.93], (len(y), 1))
    ctx = dict(y=y, ev=group, seq=seq, fold=seq % 5)
    return ctx, x, x+.25, group % 2, seq % 2


class BalancedSplitTests(unittest.TestCase):
    def test_totals(self):
        n = 256
        g = np.repeat(np.arange(n), 4)
        r = np.tile([2., 3.4, 4., 4.8], n)
        raw, policies = plans(r, r+.2, g, 5., .05, "pooled")
        self.assertEqual(set(policies), set(POOLED))
        a = policies["P117"].distance
        b = policies["within"].distance
        self.assertGreater(a.sum(), 0.)
        self.assertTrue((a <= raw).all())
        self.assertAlmostEqual(a.sum(), policies["uniform"].distance.sum())
        np.testing.assert_allclose(np.bincount(g, weights=a), np.bincount(g, weights=b))
        self.assertTrue(np.any(abs(b-a) > .0001))

    def test_acceptance_and_locks(self):
        ctx, r, v, a, b = synthetic()
        q, reports = audit(ctx, r, v, a, b, 5., .05/30)
        self.assertEqual(set(q), set((*POOLED, *OTHER)))
        self.assertTrue(np.all(q["P117"] > r))
        for name, point in q.items():
            if name == "unlocked":
                self.assertTrue((point == 5.).any())
            else:
                for c in locks(5.):
                    np.testing.assert_array_equal(point >= c, r >= c)
        self.assertEqual(sum(x["evaluated"] for x in reports if x["method"] == "P117"), 6)
        self.assertTrue(all(not x["unsafe"] for x in reports))

    def test_target_invariance(self):
        ctx, r, v, a, b = synthetic()
        q, _ = audit(ctx, r, v, a, b, 5., .05/30)
        ctx["y"][a == 0] = 1.
        p, _ = audit(ctx, r, v, a, b, 5., .05/30)
        for name in (*POOLED, "by_fold"):
            np.testing.assert_array_equal(p[name][a == 0], q[name][a == 0])
        np.testing.assert_array_equal(p["P117"][a == 1], r[a == 1])
        self.assertTrue(np.all(p["P117"][a == 0] > r[a == 0]))

    def test_abstain_and_single_side(self):
        ctx, r, v, a, b = synthetic(10)
        p, _ = audit(ctx, r, v, np.ones_like(a), b, 5., .05/30)
        np.testing.assert_array_equal(p["P117"], r)
        p, _ = audit(ctx, r, r-.3, a, b, 5., .05/30)
        for q in p.values():
            np.testing.assert_array_equal(q, r)

    def test_bad_partitions(self):
        for key in ("fold", "seq", "ev"):
            ctx, r, v, a, b = synthetic(16)
            ctx[key][0] = 8
            with self.assertRaises(ValueError):
                audit(ctx, r, v, a, b, 5., .05/30)
        ctx, r, v, a, b = synthetic()
        a[0] = 1
        with self.assertRaises(ValueError):
            audit(ctx, r, v, a, b, 5., .05/30)

    def test_draw_once(self):
        pack = (None, None, np.repeat(np.arange(16), 2), None)
        with tempfile.TemporaryDirectory() as target, \
                patch("experiments.balanced_split.metadata", return_value=pack), \
                patch("experiments.ray_split.os.urandom", return_value=bytes([170, 170])):
            path = Path(target)/"events.json"
            draw(path.parent, path)
            with self.assertRaises(FileExistsError):
                draw(path.parent, path)
            q = membership(pack[2], json.loads(path.read_text())["geofon"])
            np.testing.assert_array_equal(q, 1-pack[2] % 2)
