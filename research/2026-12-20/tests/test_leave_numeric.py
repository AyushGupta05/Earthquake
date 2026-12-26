import unittest

import numpy as np
import pandas as pd

from experiments import exchange_numeric as base
from experiments import edge_numeric as past
from experiments.leave_numeric import diagnostics, aggregate, direct, leave_out, measure, trial


class Numeric(unittest.TestCase):
    def test_matching(self):
        rng = np.random.default_rng(1825)
        x = [rng.uniform(size=(128, 101)) for _ in range(3)]
        y = rng.normal(size=128)
        labels = np.arange(len(y))//2
        tr, va, te = np.split(np.arange(128), [44, 94])
        samples = list(base.panels(labels[va], 3911, 0))[:1]
        rows = []
        for sign in (-1, 1):
            for seed in base.REPEATS:
                args = x, sign, .95, y, tr, va, te, labels, samples, seed, 0
                prev = pd.DataFrame(next(past.trial(*args))[0]).set_index("method")
                score, logs = next(trial(*args))
                data = pd.DataFrame(score)
                self.assertEqual(len(logs), 2)
                self.assertEqual(len(diagnostics(pd.DataFrame(logs))), 4+2*(logs[0]["cal_high"] == 0))
                self.assertEqual(len(data), 31)
                self.assertEqual(data[data.method == "P177"].changed.iloc[0], 0.)
                for k, row in data.set_index("method").iterrows():
                    target = k.replace("P177_plugin", "P153_plugin").replace("P177_half", "P153_half")
                    if target.startswith("P177") or target=="P172":
                        continue
                    pd.testing.assert_series_equal(row.drop("changed"), prev.loc[target].drop("changed"),
                                                   check_names=False)
                rows.append(data.assign(seed=seed, dataset="one", family="one"))
        z = pd.concat(rows)
        a = aggregate(pd.concat([z, z.assign(dataset="two", family="two")], ignore_index=True))
        r = direct(a)
        self.assertEqual(r[r.reference == "P177"].pairs_high_delta.max(), 0.)
        self.assertEqual(len(leave_out(a)), 30)

    def test_all_pairs(self):
        rng = np.random.default_rng(1212)
        q = rng.normal(size=(15, 8))
        y = rng.normal(size=15)
        high = y > 1.
        a = rng.uniform(size=(2, 8))
        a[:, 0] = 0.
        scores = list(measure({"P177":a}, y, high, q))[0]
        for name, d in zip(("pairs", "pairs_high"), a-base.observed(y, high, q)):
            literal = (d[None, :]-d[:, None])/10.
            self.assertAlmostEqual(scores[name], np.mean(literal**2))
