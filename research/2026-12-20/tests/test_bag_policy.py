import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.bag_audit import hindsight, procedure, restore
from experiments.bag_policy import ALL, POS, inputs, predict, teacher, train


class BagPolicy(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(27)
        self.r = r = rng.uniform(0., 6., 250)
        self.v = r+rng.uniform(-.1, .5, len(r))
        self.p = r+rng.uniform(.0, .2, len(r))
        self.p5 = r+rng.uniform(-.2, 1., len(r))
        self.y = r+rng.uniform(-.5, 1., len(r))
        self.w = rng.random(len(r))
        self.cal = r, self.v, self.p, self.p5, self.y, self.w
        self.obs = r, self.v

    def test_no_future_in_test(self):
        op, info = train(*self.cal, 5., 18)
        self.assertEqual(len(info), 8)
        self.assertEqual(len(POS.codes), 125)
        q = predict(*self.obs, 5., op)
        self.assertEqual(set(q), set(ALL))
        x = predict(self.r[:40], self.v[:40], 5., op)
        for k, z in q.items():
            np.testing.assert_array_equal(z[:40], x[k])
            for t in (3.95, 4., 4.95, 5.):
                np.testing.assert_array_equal(z >= t, self.r >= t)
        self.assertEqual(len(op["P127"]), 12)

    def test_training_information(self):
        a, _ = train(*self.cal, 5., 453)
        b, _ = train(self.r, self.v, self.p, self.p, self.y, self.w, 5., 453)
        for code in ("paired", "current", "ungrouped"):
            np.testing.assert_allclose(a[code], b[code], rtol=0., atol=1.e-10)
        np.testing.assert_array_equal(b["P127"], b["current"])

    def test_constants(self):
        r, v = np.full(4, 2.), np.full(4, 2.125)
        a, u, cells = inputs(r, v, 5.)
        np.testing.assert_array_equal(a, r)
        np.testing.assert_array_equal(u, np.full(4, 2.25))
        np.testing.assert_array_equal(cells, np.full(4, 5))
        np.testing.assert_array_equal(teacher([1.9, 2., 2.125, 2.25], r, u, 5.), [0, 5, 6, 7])

    def test_empty_and_missing(self):
        r = self.r
        op, records = train(r, r, r, r, self.y, self.w, 5., 18)
        self.assertTrue(all(z["status"] == "empty" for z in records))
        np.testing.assert_array_equal(predict(r, r, 5., op)["P127"], r)
        with self.assertRaises(ValueError):
            predict(r, r, 5., {})

    def test_roundtrip(self):
        identity = dict(fold=0, seconds=1, models=6)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/"op.json"
            forecasts, _ = procedure(p, identity, 5., self.cal, self.obs)
            with self.assertRaises(ValueError):
                restore(p, {**identity, "seconds": 5}, 5.)
        ctx = dict(y=self.y, fold=np.arange(len(self.r)) % 5)
        output = {k: np.column_stack([pred]*3) for k, pred in forecasts.items()}
        rows = list(hindsight(ctx, np.column_stack([self.r]*3), output, 5.))
        self.assertEqual(len(rows), 33)

    def test_edges(self):
        r = np.r_[3.95, 3.9999, 4.949, 5., 5.01, 9.9]
        _, u, _ = inputs(r, r+.1, 5.)
        self.assertTrue(np.all(u[:2] < 4.))
        self.assertTrue(u[2] < 4.95)
        np.testing.assert_array_equal(u[3:], r[3:])
