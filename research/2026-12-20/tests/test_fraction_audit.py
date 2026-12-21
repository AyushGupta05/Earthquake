import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.fraction_audit import SOURCES, best_fraction, check, oracle, paired


class FractionTest(unittest.TestCase):
    def test_outside_and_empty(self):
        self.assertEqual(best_fraction([1, 2], [1, 2], [4, 5]), 0.)
        self.assertEqual(best_fraction([0, 0], [1, .5], [3, -1]), 1.)
        self.assertEqual(best_fraction([0, 0], [1, .5], [-1, 3]), 0.)
        r, u = np.array([2., 7.]), np.array([3., 7.])
        item, = list(oracle(r, u, [3.1, 6.], 5., {"a": r}))
        self.assertEqual(item["capacity"], 0.)
        self.assertEqual(item["chosen"], 1.)
        self.assertEqual(item["signed_gap"], .5)
        a, = list(oracle(r, r, [3.1, 6.], 5., {"a": r}))
        self.assertTrue(a["tie"])

    def test_fraction_advantage_and_invalid(self):
        r, u, y = np.zeros(4), np.ones(4), [0., 0., 0., 7.]
        rows = list(oracle(r, u, y, 5., {"best": np.array([0., 0., 0., 1.]), "full": u}))
        self.assertEqual(rows[0]["signed_gap"], -.75)
        self.assertTrue(rows[0]["advantage"])
        self.assertTrue(rows[1]["tie"])
        for rival in (-u, 1.1*u, np.nan*u, u[1:]):
            with self.assertRaises(ValueError):
                list(oracle(r, u, y, 5., {"x": rival}))
        with self.assertRaises(ValueError):
            list(oracle(r, 6.*u, y, 5., {"x": u}))
        with self.assertRaises(ValueError):
            list(oracle(r, u, y, 10., {"x": u}))

    def test_exhaustive_breakpoint_comparison(self):
        rng = np.random.default_rng(104)
        for _ in range(240):
            r, u = np.sort(rng.integers(0, 9, (2, 35)), axis=0).astype(float)
            u = np.minimum(u, np.maximum(r, 5.))
            y = rng.integers(-2, 10, 35)
            y[-1] = 5
            x = r+(u-r)*rng.uniform(size=len(r))
            score, = list(oracle(r, u, y, 5., {"x": x}))
            active = u > r
            grid = np.r_[0., 1., score["required"],
                         (y[active]-r[active])/(u[active]-r[active])].clip(0., 1.)
            losses = abs(r+grid[:, None]*(u-r)-y)
            ok = losses[:, y >= 5].mean(axis=1) <= abs(x-y)[y >= 5].mean()+1.e-12
            cost = losses[ok].mean(axis=1).min()
            self.assertAlmostEqual(score["signed_gap"], abs(x-y).mean()-cost)
            self.assertGreaterEqual(score["high_gap"], -1.e-12)

    def test_pairs_and_reconciliation(self):
        y = np.array([0., 1., 6., 6., 6.])
        ctx = dict(y=y, high=y >= 5., seq=np.array([1, 1, 1, 2, 3]), ev=np.arange(5))
        row, = list(paired(ctx, {"new": y}, {"mix": y-.5}))
        self.assertTrue(row["event_pass"] and row["family_pass"] and row["point_pass"])
        with self.assertRaises(ValueError):
            list(paired(ctx, {"mix": y}, {"mix": y}))
        with TemporaryDirectory() as folder:
            rows = []
            for name, stem in SOURCES.items():
                p = Path(folder)/stem/"5"/"archive"
                p.mkdir(parents=True)
                orig = []
                for d in (1, 3, 5):
                    for kind in (name, "locked"):
                        method = name if kind == name else name+"_locked"
                        rows.append({**row, "method": method, "seconds": d})
                        orig.append(dict(catalogue="chile", scale="archive", seconds=d, models=5,
                                         reference="mix", method=kind, point_pass=True,
                                         d_MAE=-.5, d_tail=-.5))
                pd.DataFrame(orig).to_csv(p/"chile_controls.csv", index=False)
            frame = pd.DataFrame(rows)
            check(Path(folder), "chile", "archive", 5, frame)
            frame.at[1, "high_mean"] = .5
            with self.assertRaises(AssertionError):
                check(Path(folder), "chile", "archive", 5, frame)
