import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import transport_inputs as ti
from experiments.label_panels import Panel


class InputTest(unittest.TestCase):
    def test_role(self):
        v = np.arange(9)
        f = v % 3
        ix, te = v[f == 1], v[f == 0]
        w = np.ones(len(ix))
        ti.check_roles(ix, te, f, v, v, 0, w)
        other = v.copy()
        other[1] = 0
        for args in ((ix, te, f, v, other, 0, w), (ix, te, f, other, v, 0, w),
                     (te, te, f, v, v, 0, w), (ix, te[1:], f, v, v, 0, w),
                     (ix, te, f, v, v, 0, -w), (ix, te, f, v, v, 0, np.zeros(2)),
                     (ix, [0, 3, 3], f, v, v, 0, w), (ix, te, f, v, v, 10, w)):
            with self.assertRaises(ValueError):
                ti.check_roles(*args)

    def test_rule(self):
        rng = np.random.default_rng(2911)
        mix, p, m, h = rng.uniform(size=(4, 500))
        for grid in (0., 10., 1000.):
            for coef in (np.ones(12), np.zeros(12), rng.random(12)):
                rule = ti.Rule(grid, .07, coef)
                points = rule.reports(mix, p, m, h)
                self.assertEqual(tuple(points), ti.NAMES)
                start = p+(h-p)*.25
                want = np.rint(start*grid)/grid if grid else start
                np.testing.assert_array_equal(points["quarter"], want)
                if not coef.any():
                    np.testing.assert_array_equal(points["prior"], want)
                if np.all(coef == 1.):
                    target = np.rint(h*grid)/grid if grid else h
                    np.testing.assert_allclose(points["prior"], target, rtol=0., atol=1.e-10)
                rows = np.arange(50)
                saved = {k:np.tile(x[:, None], (1, 3)) for k, x in points.items()}
                self.assertEqual(0., max(ti.verify_issued(rule, saved, rows, 1).values()))
                saved["prior"][1, 1] += .01
                with self.assertRaises(ArithmeticError):
                    ti.verify_issued(rule, saved, rows, 1)

    def test_gains(self):
        error = ti.gains(np.array([4., 6.]), 5., np.array([9., 1.]),
                         np.array([5., 5.]), np.array([3., 6.]))
        np.testing.assert_allclose(error, [.1, .1])
        for item in ([1., np.nan], [1.], []):
            with self.assertRaises(ValueError):
                ti.discrepancy(item, [1., 2.])

    def test_load(self):
        n = 15
        f = np.arange(n) % 5
        truth = np.arange(n)/10.
        bank = {name:np.tile((i+truth)[:, None], (1, 3)) for i, name in enumerate(ti.NAMES)}
        target = Panel("geofon", "pilot", truth, np.arange(n), np.arange(n), 7., {})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"transport_inputs/pilot/geofon"
            folder.mkdir(parents=True)
            pin = root/"pins"
            (pin/"pilot").mkdir(parents=True)
            rows = []
            for k in range(5):
                for j, sec in enumerate(ti.DURATIONS):
                    ix = np.flatnonzero(f == (k+1) % 5)
                    stem = f"f{k}_s{sec}"
                    ti.save(folder, stem, ix=ix, w=np.ones(len(ix)), grid=10.,
                            **{name:x[ix, j] for name, x in bank.items()})
                    rows.append(dict(fold=k, seconds=sec, scale="pilot", catalogue="geofon",
                                 issued=3, grid=10, calibration=3,
                                 sha256=ti.file_id(folder/(stem+".npz"))))
            pd.DataFrame(rows).to_csv(pin/"pilot/geofon.csv", index=False)
            with patch.object(ti, "PINS", pin), patch.object(ti, "metadata", return_value=(
                    None, f, None, None)), patch.object(ti, "reference", return_value=(target, bank)):
                def read():
                    return list(ti.studies(root, "geofon", "pilot")[1])
                values = read()
                self.assertEqual(len(values), 15)
                for k, j, ix, te, w, grid, cal, test in values:
                    np.testing.assert_array_equal(test["mix"], truth[te])
                    np.testing.assert_array_equal(cal["prior"], truth[ix]+5)
                    self.assertEqual(grid, 10.)
                (folder/"f4_s1.npz").write_bytes(b"invalid")
                with self.assertRaisesRegex(ValueError, "Unrecognized"):
                    read()
