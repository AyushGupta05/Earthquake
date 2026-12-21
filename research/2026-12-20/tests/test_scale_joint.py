import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.coverage_scale_audit import MODES, fit_cell, restore_fit
from experiments.scale_joint import cells, check, extreme


def vertices(n):
    for v in itertools.product(*[(x/y, 1.) for x, y in zip(n[:-1], n[1:])]):
        yield np.cumprod([1., *v])


class TestJoint(unittest.TestCase):
    def test_vertices(self):
        g = np.random.default_rng(1998)
        for d in range(1, 6):
            size = g.integers(1, 5, d).cumsum()
            mass = g.integers(1, 40, d)
            for j in (1, 3, 6):
                for scale in (1., 2., 4.):
                    grid = g.normal(size=(j, d))
                    got = extreme(size, mass, grid, scale, batch=3)
                    best = max(np.sum(np.asarray(c)[:, None]*grid*q)
                               for q in vertices(size)
                               for c in itertools.product((1., scale), repeat=j))
                    self.assertAlmostEqual(got["max_charge"], best, places=10)
        flat = extreme([1., 3.], [4., 8.], np.zeros((2, 2)))
        self.assertTrue(flat["passed"])
        self.assertEqual(flat["vertices"], 1)

    def test_missed_weight(self):
        r = np.zeros(10)
        size = np.repeat([1, 2, 4], [2, 5, 3])
        y = (size != 2).astype(float)
        x = np.ones_like(y)
        z, rows = check(r, x, y, size, [0., 1.])
        self.assertTrue(rows[0]["missed"])
        self.assertFalse(z["passed"])
        self.assertGreater(z["worst_all"], 0.)
        self.assertAlmostEqual(z["max_charge"], 3.)
        with self.assertRaises(ValueError):
            cells(x, r, y, x, size, [0., 1.])

    def test_calibration_and_replay(self):
        g = np.random.default_rng(981)
        r = g.uniform(.5, 5., 1000)
        v = r+g.normal(.25, .35, 1000)
        y = r+g.normal(.1, .35, 1000)
        size = g.choice([1, 3, 10, 15, 101], len(r))
        w = g.uniform(1., 6., len(r))
        store = {}
        for name in MODES:
            op, stats, _ = fit_cell(r, v, y, w, size, 5., name)
            self.assertLessEqual(stats["charged"], 3.e-11)
            store[name] = op.export()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"profile.json"
            path.write_text(json.dumps(dict(identity="run", threshold=5., profiles=store)))
            loaded = restore_fit(path, "run", 5.)
            self.assertEqual(set(loaded), set(MODES))
            with self.assertRaises(ValueError):
                restore_fit(path, "different", 5.)
