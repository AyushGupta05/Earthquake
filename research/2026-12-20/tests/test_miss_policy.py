from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import miss_budget
from experiments.miss_audit import evaluate, member
from experiments.miss_policy import GRID, MODES, choose, direct, measure


def setUpModule():
    if not miss_budget.LIB.is_file() or miss_budget.LIB.stat().st_mtime < miss_budget.SOURCE.stat().st_mtime:
        miss_budget.build()


class TestAllowance(unittest.TestCase):
    def test_all_intervals_and_all_weights(self):
        gen = np.random.default_rng(135)
        for i in range(45):
            r = gen.integers(-4, 20, 28)/4.
            x = r+gen.integers(0, 5, len(r))/4.
            y = gen.integers(-4, 25, len(r))/4.
            w = gen.uniform(.5, 1.5, len(r))
            n = gen.choice([1, 2, 3, 7], len(r))
            eps = gen.choice([0., .05, .2])
            eta = gen.choice(GRID)
            z = np.unique(np.r_[r, x, y])
            points = z[1:]
            move = (r[:, None] < points) & (x[:, None] >= points)
            miss = (r[:, None] < points) & (y[:, None] >= points)
            change = np.where(move, np.where(y[:, None] < points, 1., 2*eps-1), 0.)
            charge = change-(1.-eps)*eta*miss
            support, inv = np.unique(n, return_inverse=True)
            choices = [(a/b, 1.) for a, b in zip(support, support[1:])]
            for name in ("row", "endpoints", "all"):
                rules = [np.ones(len(r))]
                if name != "row":
                    rules.append(support[0]/n)
                if name == "all":
                    rules.extend(np.cumprod([1., *v])[inv] for v in product(*choices))
                worst = np.max([np.sum(charge*(w*q/w.sum())[:, None], axis=0) for q in rules], axis=0)
                check = direct(r, x, y, w, n, eps, eta, name, 3)
                self.assertAlmostEqual(check["peak"], max(0., worst.max()))
                self.assertAlmostEqual(check["positive"], np.sum(np.maximum(worst, 0.)*np.diff(z)))
                loss = (1.-eps)*(abs(y-x)-abs(y-r))+eps*(x-r)
                target = max(np.sum(w*q*loss)/w.sum() for q in rules)
                self.assertAlmostEqual(measure(r, x, y, w, n, eps, name)[0], target)

    def test_empty_and_no_motion_rows(self):
        self.assertEqual(direct([0.], [0.], [0.], [1.], [1], .05, .1, "all")["count"], 0)
        x = direct([0., 0.], [1., 0.], [0., .5], [1., 4.], [1, 4], 0., .25, "row")
        self.assertEqual(x["span"], .5)
        self.assertAlmostEqual(x["positive"], .1)

    def test_holes_are_not_ignored(self):
        scores = {k: 1. for k in GRID}
        scores.update({0.: 1.e-15, .001: -.1, .025: -.01})
        self.assertEqual(choose(scores), .025)
        scores[0.] = 2.
        with self.assertRaises(ArithmeticError):
            choose(scores)
        with self.assertRaises(ValueError):
            choose({.01: 0.})

    def test_replay_without_held_labels(self):
        rng = np.random.default_rng(1124)
        r = rng.uniform(-.2, 5.1, 950)
        v = r+rng.uniform(-.5, 1.5, len(r))
        y = v+rng.normal(0., .7, len(v))
        w = rng.uniform(.5, 3., len(r))
        size = rng.integers(1, 19, len(r))
        x = rng.uniform(-.1, 6.4, 320)
        u = x+rng.uniform(-.25, 1.4, len(x))
        with TemporaryDirectory() as folder:
            out, design, logs = evaluate(r, v, y, w, size, 5., x, u, Path(folder),
                                          dict(fold=0, seconds=1))
        self.assertEqual(len(logs), len(GRID)*len(MODES))
        self.assertEqual(len(set(member(t) for t in GRID)), len(GRID))
        for row in design:
            self.assertEqual(row["visible"], 0)
            self.assertLessEqual(row["cost"], 1.e-11)
        for values in out.values():
            self.assertTrue(np.all((x <= values) & (values <= np.maximum(x, 5.))))
        for a in (3.95, 4., 4.95, 5.):
            np.testing.assert_array_equal(x >= a, out["locked"] >= a)
