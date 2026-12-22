from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import decision_earth as e


class EarthquakeControls(unittest.TestCase):
    def test_fold_predictions(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            y = np.arange(57).reshape(-1, 3)
            for k in e.store.WAVE:
                np.save(root/f"geofon_{k}_219_8_mps_model_0.npy", y)
            points, hashes = e.read_wave(root, "geofon", 0, 19)
            self.assertEqual(set(hashes), set(e.store.WAVE))
            np.testing.assert_array_equal(points["AMAG"], y)
            with self.assertRaises(ValueError):
                e.read_wave(root, "geofon", 0, 18)
            np.save(root/"geofon_AMAG_219_8_mps_other_0.npy", y)
            with self.assertRaises(ValueError):
                e.read_wave(root, "geofon", 0, 19)

    def test_alignment_and_labels(self):
        rng = np.random.default_rng(91)
        n = 60
        x = rng.normal(size=(n, 8))
        train, ix, te = np.arange(30), np.arange(30, 40), np.arange(40, 60)
        target = SimpleNamespace(y=rng.normal(size=n), group=np.arange(n), threshold=5.)
        target.y[te] = np.nan
        raw = {k:rng.uniform(0., 1., size=(n-len(train), 3, 101)).astype("f4") for k in e.HEADS}
        p = {k:np.zeros(len(ix)+len(te)) for k in e.controls.REPORTS}
        p["mix"] = e.median(raw["mix"][:, 1]).astype(float)
        p["pool"] = e.median(np.mean([raw[k][:, 1] for k in e.HEADS], axis=0, dtype=float)).astype(float)
        p["plain"] = p["pool"]
        c, h = ({k:v[sl] for k, v in p.items()} for sl in (slice(10), slice(10, None)))
        role = SimpleNamespace(testfold=2, panel=ix, test=te, train=train, weights=np.ones(len(ix)))
        block = (2, 1, ix, te, role.weights, 0., (c["pool"], np.zeros((10, 50))),
                 (h["pool"], np.zeros((20, 50))), c, h)
        panel = e.panel(raw, x, target, role, block)
        panel.validate()
        np.testing.assert_array_equal(panel.fit_y, target.y[train])
        np.testing.assert_array_equal(panel.cal_y, target.y[ix])
        self.assertEqual(len(panel.test[e.risk.TILTS[-1]]), len(te))
        with self.assertRaises(AssertionError):
            e.panel(raw, x, target, role, (2, 0, *block[2:]))
        with self.assertRaises(AssertionError):
            e.panel(raw, x, target, role, (2, 1, ix, te[::-1], *block[4:]))
