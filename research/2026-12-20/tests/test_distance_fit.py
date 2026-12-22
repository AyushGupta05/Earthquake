import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import distance_fit as fit, distance_evaluation as ev, distance_score as ds
from experiments.local_fit import digest_array


class DistanceFit(unittest.TestCase):
    def setUp(self):
        self.g = ds.Grid(5.)
        self.rng = np.random.default_rng(382)

    def test_proper_diagnostics(self):
        x = self.g.nodes
        y = np.array([1.22, 4.944, 5., 5.5])
        p = self.rng.dirichlet(np.ones(len(x)), len(y))
        w = np.arange(1., 5.)
        d = fit.diagnostics(self.g, p, y, w)
        self.assertAlmostEqual(d["prevalence"], .7)
        self.assertAlmostEqual(d["brier"], np.average((p[:, self.g.cut:].sum(1)-(y >= 5.))**2, weights=w))
        # Independent energy expression for CRPS, including the interior labels.
        base = (p*abs(y[:, None]-x)).sum(1)
        correct = .5*np.einsum("ij,jk,ik->i", p, abs(x[:, None]-x), p)
        self.assertAlmostEqual(d["crps"], np.average(base-correct, weights=w))
        parts = fit.combine([fit.diagnostics(self.g, p[s], y[s], w[s])
                             for s in (slice(2), slice(2, 4))])
        for key, value in parts.items():
            self.assertAlmostEqual(value, d[key])

    def test_storage_and_replay(self):
        n = 20
        ix, te, w = np.arange(n), np.arange(n, n*2), np.ones(n)
        train, held = (None, np.zeros((n, 4))), (None, np.ones((n, 4)))
        pins, decisions = [], []
        y = self.rng.uniform(3., 6., n)
        base = {k:y+self.rng.normal(size=n) for k in ev.ev.POINTS}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ds.MODES:
                path = fit.address(root, "test", 0, 1, mode)
                path.parent.mkdir(parents=True, exist_ok=True)
                choices = np.sort(self.rng.integers(0, len(self.g.nodes),
                                  (n*2, len(ds.RATIO)), dtype=np.uint8), axis=1)
                np.savez(path, actions=choices)
                pins.append(dict(fold=0, seconds=1, mode=mode, catalogue="test",
                                 cal_id=digest_array(ix), test_id=digest_array(te),
                                 weight_id=digest_array(w), features=digest_array(train[1]),
                                 held=digest_array(held[1]), sha256=fit.file_id(path)))
            table = pd.DataFrame(pins).set_index(["fold", "seconds", "mode"])
            jobs = list(fit.read(root, "test", self.g, 0, 0, ix, te, w, train, held, table))
            self.assertEqual(len(jobs), len(ds.MODES))
            for mode, cal, pred in jobs:
                plans, logs = ev.select(mode, base, cal, y, 5., w)
                decisions.extend(dict(catalogue="test", fold=0, seconds=1, **r) for r in logs)
                orders = ev.issued(mode, plans, base, pred)
                self.assertEqual(tuple(orders), ev.methods(mode))
                np.testing.assert_array_equal(orders[ev.name(mode)+"_fixed16"], pred[:, 8])
            path = root/"decisions.csv"
            pd.DataFrame(decisions).to_csv(path, index=False, float_format="%.17g")
            log = pd.read_csv(path, float_precision="round_trip").set_index(["fold", "seconds", "method"])
            for mode, cal, _ in jobs:
                plans = ev.replay(log, 0, 0, mode, "test")
                self.assertEqual(plans, ev.select(mode, base, cal, y, 5., w)[0])
            with self.assertRaises(ValueError):
                list(fit.read(root, "test", self.g, 0, 0, te, ix, w, train, held, table))


if __name__ == "__main__":
    unittest.main()
