import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.five_audit import reload
from experiments.five_rule import MODES, Pair, fit, guard


def data(n=40):
    g = np.random.default_rng(93)
    m, u, v, y = g.uniform(1., 8., (4, n))
    return m, u, v, y, np.ones(n), np.arange(n)//3, 5.


class TestFive(unittest.TestCase):
    def test_pair(self):
        m, u, v, y, w, seq, t = data()
        with threadpool_limits(1):
            policy, rows = fit(m, u, v, y, w, seq, t)
        self.assertEqual([r["method"] for r in rows], list(MODES))
        for item in rows:
            self.assertLessEqual(item["upper"], 1.e-12)
            self.assertLessEqual(item["lower"], item["upper"]+1.e-7)
        out = policy.predict(m, u, v)
        np.testing.assert_array_equal(out["midpoint"], (m+v)*.5)
        np.testing.assert_array_equal(out["corrected_midpoint"], (u+v)*.5)
        restored = Pair.restore(json.loads(json.dumps(policy.export())))
        for name, values in restored.predict(m, u, v).items():
            np.testing.assert_array_equal(out[name], values)
            a = u if name == "corrected" else m
            if name in MODES:
                self.assertTrue((values <= np.maximum(a, v)).all())
                self.assertTrue((values >= np.minimum(a, v)).all())
        self.assertLessEqual(np.mean(abs(out["P93"]-y)-abs(m-y)), 1.e-10)
        self.assertLessEqual(np.mean((abs(out["P93"]-y)-abs(m-y))[y >= t]), 1.e-10)
        with self.assertRaises(ValueError):
            policy.predict(m, u[:-1], v)

    def test_guard(self):
        g = np.random.default_rng(5)
        x, r = g.uniform(-1., 10., (2, 20000))
        for t in (5., 6., 7.):
            point = guard(x, r, t)
            np.testing.assert_allclose(point, np.where(r >= t, r, np.clip(x, r, 2*t-r)),
                                       rtol=0., atol=3.e-15)
            for y in (t, np.nextafter(t, np.inf), t+1., 10.):
                self.assertTrue((abs(point-y) <= abs(r-y)).all())
        with self.assertRaises(ValueError):
            guard(x, r, -2.)

    def test_flat_and_owner(self):
        m = np.full(5, 2.)
        op, rows = fit(m, m, m, m, np.ones(5), np.arange(5), 5.)
        self.assertTrue(all(x["gap"] == 0. for x in rows))
        np.testing.assert_array_equal(op.predict(m, m, m)["P93"], m)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rule.json"
            ident = dict(catalogue="stead", scale="pilot", fold=2, seconds=3, owner="run", panel="abc")
            path.write_text(json.dumps(dict(identity=ident, pair=op.export())))
            test = reload(path, "stead", "pilot", 2, 3, "run", "abc")
            np.testing.assert_array_equal(test.predict(m, m, m)["P93"], m)
            with self.assertRaises(ValueError):
                reload(path, "stead", "pilot", 0, 3, "run", "abc")
        with self.assertRaises(ValueError):
            fit(m, m, m, m, np.zeros(5), np.arange(5), 5.)

    def test_report_inputs(self):
        r = {"mix": np.zeros((1, 3))}
        out = {"method": np.ones((1, 3))}
        for count in ({}, {"method": 0}):
            with self.assertRaises(ValueError):
                report("stead", "pilot", {}, r, out, count, None, ["method"])
        with self.assertRaises(ValueError):
            report("stead", "pilot", {}, r, r, {"mix": 1}, None, ["mix"])
