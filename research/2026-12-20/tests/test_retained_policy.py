import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.fresh_fit import read
from experiments.retained_audit import hindsight, procedure
from experiments.retained_policy import (CONFIG, FITTED, FIXED, apply, endpoint, restore, train)
from experiments.scale_fit import upper


class PolicyTests(unittest.TestCase):
    def test_fit_reload(self):
        rng = np.random.default_rng(153)
        n = 240
        r = rng.uniform(2., 5.5, n)
        v = np.clip(r+rng.normal(.25, .23, n), -1., 10.)
        y = r+.6*(v-r)+rng.normal(0., .12, n)
        w = rng.uniform(.1, 1., n)
        metadata = dict(fold=3, seconds=1, models=15, catalogue="test")
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"profile.json"
            out, receipts = procedure(file, metadata, 5., (r, v, y, w), (r, v))
            self.assertEqual(set(out), set(FITTED+FIXED))
            self.assertEqual(len(receipts), len(CONFIG))
            data = read(file)
            profiles = restore(data, metadata, 5.)
            with self.assertRaises(ValueError):
                restore(data, dict(metadata, seconds=5), 5.)
            with self.assertRaises(ValueError):
                restore(data, metadata, 6.)
            ratio = profiles["P122"].floor
            self.assertTrue(np.all(out["P122"]-r >= ratio*(out["whole"]-r)-2.e-12))
            repeat = lambda x: np.repeat(x[:, None], 3, axis=1)
            tests = list(hindsight({k: repeat(z) for k, z in out.items()},
                                   repeat(r), repeat(v), y, 5.))
            self.assertEqual(len(tests), len(out)*3)
            self.assertEqual({k["method"] for k in tests}, set(out))
            self.assertTrue(all(a["guaranteed"] >= a["fraction"]-1.e-12 for a in receipts))

    def test_every_boundary(self):
        for t in (5., 6., 7.):
            cuts = np.array([3.95, 4., t-.05, t])
            r = np.r_[np.nextafter(cuts, -np.inf), cuts, np.nextafter(cuts, np.inf),
                      -1., 10., .1, 1., 1.5]
            v = np.minimum(r+2., 10.)
            fitted, _ = train(r, v, r+.8, np.ones_like(r), t)
            varied = apply(fitted, r, v, t)
            np.testing.assert_array_equal(varied["whole"], upper(r, v, t, True))
            for key, z in varied.items():
                self.assertTrue(np.all(abs(t-z) <= abs(t-r)))
                if key != "unlocked":
                    for c in cuts:
                        np.testing.assert_array_equal(z >= c, r >= c)
            # For fixed references the decision is nondecreasing and nonexpansive in v.
            v0 = np.maximum(-1., v-.81)
            first = apply(fitted, r, v0, t)
            for name, z in varied.items():
                self.assertTrue(np.all(z >= first[name]-1.e-12))
                self.assertTrue(np.all(z-first[name] <= v-v0+1.e-12))

    def test_no_movement(self):
        r = np.array([1., 3., 5., 5.1])
        v = r-.5
        p, log = train(r, v, r+2., np.ones_like(r), 5.)
        self.assertTrue(all(row["degenerate"] for row in log))
        for value in apply(p, r, v, 5.).values():
            np.testing.assert_array_equal(value, r)
        with self.assertRaises(ValueError):
            apply({}, r, v, 5.)
        with self.assertRaises(ValueError):
            endpoint(r, v, 3., CONFIG["P122"])
