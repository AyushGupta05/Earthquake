from dataclasses import replace
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import decision_controls as c, decision_risk as r


def dummy():
    rng = np.random.default_rng(14)
    nf, nc, nt = 210, 161, 56
    a, b, d = (rng.normal(size=(n, 5)).astype("f4") for n in (nf, nc, nt))
    def points(n):
        z = {k:rng.normal(size=n) for k in (*c.REPORTS, *r.TILTS)}
        return z, ((z["pool"]+z["plain"])/2, rng.normal(size=(n, 50)).astype("f4"))
    cal, train = points(nc)
    test, held = points(nt)
    return c.Panel(a, a[:, 0].astype(float), b, b[:, 0].astype(float), d,
                   rng.uniform(.2, 1.5, nc), np.arange(nc)//3, .8, train, held, cal, test)


class Controls(unittest.TestCase):
    def test_domains(self):
        p = dummy()
        p.validate()
        for corrupt in (dict(fit_y=p.fit_y[:-1]), dict(cal_y=p.fit_y), dict(test_x=p.cal_x),
                        dict(w=p.w*0.), dict(held=(p.held[0], p.held[1][:, 1:]))):
            with self.assertRaises(ValueError):
                replace(p, **corrupt).validate()

    def test_inputs_and_residual(self):
        p = dummy()
        calls = []
        def train(x, y, w, obj, test, iterations):
            calls.append((x, y, w, obj))
            return [np.full(len(a), len(calls)*.01) for a in test]
        with patch.object(c, "cat", side_effect=train), patch.object(c.ms, "fit", wraps=c.ms.fit) as f:
            out, logs = c.trees(p)
        for j, mode in enumerate(c.CAT):
            raw, expanded, meta = calls[3*j:3*j+3]
            np.testing.assert_array_equal(raw[0], p.fit_x)
            np.testing.assert_array_equal(raw[1], p.fit_y)
            np.testing.assert_array_equal(expanded[1], np.r_[p.fit_y, p.cal_y])
            np.testing.assert_allclose(expanded[2], np.r_[np.ones(len(p.fit_x)), p.w/p.w.mean()])
            np.testing.assert_allclose(meta[1], p.cal_y-p.train[0])
            np.testing.assert_allclose(meta[2], p.w)
            np.testing.assert_allclose(out["catSummary"+mode], p.held[0]+(3*j+3)*.01)
        _, y, w = f.call_args.args
        high = p.cal_y >= p.t
        np.testing.assert_allclose(y, np.where(high, p.cal_y-p.cal["plain"], 0.))
        np.testing.assert_allclose(w, p.w*np.where(high, 16., 1.))
        self.assertEqual(tuple(v["method"] for v in logs), r.RULES)
        for selected in logs:
            key = selected["selected"]
            self.assertIn(key, r.MENU)
            np.testing.assert_array_equal(out[selected["method"]], {**p.test, **out}[key])

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "see final study CPU dependencies")
    def test_tiny_complete(self):
        p = dummy()
        old = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            out, logs = c.fit(p, epochs=1, iterations=2)
        finally:
            torch.set_num_threads(old)
        self.assertEqual(len(logs["neural"]), 36)
        self.assertEqual(set(out), set(c.NAMES))
        for k in c.NET_NAMES:
            np.testing.assert_array_equal(out[k], np.mean([out[k+"_"+str(seed)]
                                                         for seed in c.mlp.SEEDS], axis=0))
        for seed in c.mlp.SEEDS:
            self.assertEqual(len({v["rows"] for v in logs["neural"] if v["seed"] == seed
                                  and v["method"].startswith("summary_")}), 1)
