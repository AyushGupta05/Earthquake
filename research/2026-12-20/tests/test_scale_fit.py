import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.boundary_audit import changes
from experiments.scale_audit import label_reports, restore_profiles, stage_name
from experiments.scale_fit import CONFIG, calibrate, fixed, forecast, restore, upper
from experiments.scale_risk import diagnostics, lengths


class TestChoice(unittest.TestCase):
    def test_alarms_limits(self):
        levels = (3.95, 4., 4.95, 5.)
        r = np.r_[1., [np.nextafter(v, -np.inf) for v in levels], levels, 6.]
        v = np.full_like(r, 9.)
        u = upper(r, v, 5.)
        np.testing.assert_array_equal(u, np.maximum(r, np.minimum(r+1., 5.)))
        self.assertEqual(u[-1], 6.)
        locked = upper(r, v, 5., True)
        for level in levels:
            np.testing.assert_array_equal(locked >= level, r >= level)
        z = fixed(r, v, 5.)
        np.testing.assert_allclose(z["half"], .5*(r+u))
        np.testing.assert_array_equal(z["full"], u)
        with self.assertRaises(ValueError):
            upper(r, v, 4.)

    def test_all_readouts(self):
        g = np.random.default_rng(95)
        r, v, y = g.uniform(-.5, 8., size=(3, 800))
        rules = {}
        for name in CONFIG:
            rule, stats, logs = calibrate(r, v, y, np.ones(len(y)), 5., name)
            self.assertLessEqual(stats["worst"], 1.e-11)
            self.assertLessEqual(stats["d_cal"], 1.e-11)
            self.assertEqual(stats["cells"], len(logs))
            x = forecast(rule, r, v, 5., name)
            self.assertTrue((x >= r).all())
            self.assertTrue((x <= np.maximum(5., r)).all())
            np.testing.assert_allclose(stats["d_cal"], (abs(x-y)-abs(r-y)).mean(), atol=1.e-12)
            rules[name] = rule.export()
        identity = {"tag": "example", "seconds": 3}
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"profiles.json"
            f.write_text(json.dumps(dict(cutoff=5., identity=identity, profiles=rules)))
            self.assertEqual(set(restore_profiles(f, identity, 5.)), set(CONFIG))
            with self.assertRaises(ValueError):
                restore_profiles(f, identity, 6.)
            with self.assertRaises(ValueError):
                restore_profiles(f, {**identity, "seconds": 5}, 5.)
        with self.assertRaises(ValueError):
            restore(rules["fine"], "P95", 5.)

    def test_stages(self):
        self.assertEqual(stage_name("ceed_local", "archive", 15), "archive")
        self.assertEqual(stage_name("stead", "archive", 15), "prefix")
        self.assertEqual(stage_name("stead", "full", 3), "three-full")
        with self.assertRaises(ValueError):
            stage_name("ceed_local", "pilot", 15)
        with self.assertRaises(ValueError):
            stage_name("ceed_local", "archive", 3)

    def test_locked_alerts_against_actual_incumbent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            old = np.tile([[3.9], [5.1]], (1, 3))
            mix = old-.2
            ctx = {"y": np.array([3.8, 5.5])}
            info = dict(catalogue="stead", method="locked", scale="pilot", seconds=1, models=3)
            stats = changes(old[:, 0], mix[:, 0], ctx["y"], 5., 5.)
            pd.DataFrame([{**info, **stats}]).to_csv(path/"stead_alerts.csv", index=False)
            pd.DataFrame([{**info, "historical": False}]).to_csv(path/"stead_ledger.csv", index=False)
            with patch("experiments.scale_audit.record", side_effect=lambda *args: {}):
                label_reports(path, "stead", "pilot", 3, ctx, old, {"locked": old})
            a = pd.read_csv(path/"stead_alerts.csv")
            self.assertEqual(a[a.reference == "mix"].flips.sum(), 1)
            self.assertEqual(len(a[a.reference == "pool"]), 6)
            self.assertEqual(a[a.reference == "pool"].flips.sum(), 0)
            b = pd.read_csv(path/"stead_ledger.csv")
            self.assertEqual(b.reference.tolist(), ["mix", "pool", "pool", "pool"])

    def test_interval_decomposition(self):
        g = np.random.default_rng(9021)
        for n in (1, 8, 1000):
            t = np.array([0., .25, .5, 1.25, 4., 5.])
            for j in range(3):
                a, b = g.uniform(0., 5., (2, n)) if j == 0 else g.choice(t, (2, n))
                if j == 2:
                    b = a.copy()
                y = g.uniform(-2., 6., n)
                stats, rows = diagnostics(a, b, y, t)
                diffs = []
                for l, h in zip(t[:-1], t[1:]):
                    x, z, v = (np.clip(q, l, h) for q in (a, b, y))
                    diffs.append((abs(z-v)-abs(x-v)).mean())
                np.testing.assert_allclose([v["change"] for v in rows], diffs, atol=1.e-12)
                self.assertAlmostEqual(stats["overall"], np.sum(diffs))
                self.assertAlmostEqual(stats["double"], sum(max(2.*x, x) for x in diffs))
                self.assertAlmostEqual(stats["five"], sum(max(5.*x, x) for x in diffs))
        with self.assertRaises(ValueError):
            lengths(np.array([0.]), np.array([6.]), t)
        with self.assertRaises(ValueError):
            diagnostics([0.], [1.], [2.], [1., 0.])
