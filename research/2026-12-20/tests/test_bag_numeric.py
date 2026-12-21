import unittest

import numpy as np
import pandas as pd

from experiments.bag_numeric import decisions, evaluate, paired, partition
from experiments.ird_split import REPEATS
from experiments.movement_numeric import aggregate
from experiments.scale_numeric import BANKS


class AlternateTeacher(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(770)
        self.r = r = rng.uniform(0., 3., 100)
        self.v = r+rng.random(len(r))
        self.y = r+rng.uniform(-.1, 1.3, len(r))
        self.extra = r+rng.random(len(r))

    def test_numeric(self):
        out, logs = decisions(self.r, self.v, self.y, 3.5, self.extra, self.r, self.v, 22)
        self.assertEqual(len(logs), 8)
        self.assertEqual(len(out), 12)
        np.testing.assert_array_equal(out["full"], np.minimum(3.5, self.v))
        self.assertTrue((out["P129"] >= self.r).all())
        other, _ = decisions(self.r, self.v, self.y, 3.5, self.r, self.r, self.v, 22)
        for key in ("current", "ungrouped", "paired"):
            np.testing.assert_array_equal(other[key], out[key])

    def test_matching(self):
        def feed():
            for seed in REPEATS:
                for side in ("high", "low"):
                    for k in range(5):
                        for j, key in enumerate(BANKS):
                            meta = dict(incumbent=key, seed=seed, fold=k, direction=side)
                            yield meta, dict(ix=[0], b=self.v, y=self.y, t=3., size=1, test_y=3., a=j)
        self.assertEqual(len(list(paired(feed()))), 60)
        for meta, _, a in paired(feed()):
            self.assertEqual(a, 0 if meta["incumbent"] == "homogeneous" else 2)
        with self.assertRaises(ValueError):
            list(paired(list(feed())[:-1]))

    def test_reconciliation(self):
        rows = []
        for k, seed in enumerate(REPEATS):
            q, _ = decisions(self.r, self.v, self.y, 3.5, self.extra, self.r, self.v, 27)
            j = np.arange(len(self.r))
            rows.append(pd.DataFrame(dict(r=self.r, v=self.v, y=self.y, t=3.5, ix=j, seed=seed,
                                           group=j % 5+5*k, **q)))
        frame = pd.concat(rows, ignore_index=True)
        ref = pd.DataFrame(aggregate(frame, tuple(q), len(self.y))).replace({"method": {"P129": "P124"}})
        data = list(evaluate(frame, ref, tuple(q), len(self.r)))
        self.assertEqual(len(data), 12)
        ref.loc[ref.method == "half", "d_MAE"] += .001
        with self.assertRaises(AssertionError):
            list(evaluate(frame, ref, tuple(q), len(self.r)))

    def test_bad_threshold(self):
        with self.assertRaises(ValueError):
            partition(self.r, self.v, -.1)
