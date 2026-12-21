import unittest
import numpy as np
import pandas as pd
from experiments import exchange_numeric as base
from experiments import predictable_numeric as past
from experiments.edge_numeric import ADDED, aggregate, direct, leave_out, measure, trial


class Numeric(unittest.TestCase):
    def test_matching(self):
        rng = np.random.default_rng(1525)
        x = [rng.uniform(size=(128,101)) for _ in range(3)]
        y = rng.normal(size=128)
        labels = np.arange(len(y))//2
        tr,va,te = np.split(np.arange(128),[44,94])
        samples = list(base.panels(labels[va],3911,0))[:1]
        rows = []
        for sign in (-1,1):
            for seed in base.REPEATS:
                args = x,sign,.95,y,tr,va,te,labels,samples,seed,0
                prev = pd.DataFrame(next(past.trial(*args))[0])
                score,logs = next(trial(*args))
                data = pd.DataFrame(score)
                self.assertEqual(len(logs),14)
                self.assertEqual(len(data),36)
                self.assertEqual(data[data.method=="P156"].changed.iloc[0],0.)
                old = data[~data.method.str.startswith("P156")].drop(columns=ADDED)
                pd.testing.assert_frame_equal(prev,old.reset_index(drop=True))
                rows.append(data.assign(seed=seed,dataset="one",family="one"))
        z = pd.concat(rows)
        a = aggregate(pd.concat([z,z.assign(dataset="two",family="two")],ignore_index=True))
        r = direct(a)
        self.assertEqual(r[r.reference=="P156"].pairs_high_delta.max(),0.)
        self.assertEqual(len(leave_out(a)),20)

    def test_all_pairs(self):
        rng = np.random.default_rng(1212)
        q = rng.normal(size=(15,8))
        y = rng.normal(size=15)
        high = y>1.
        a = rng.uniform(size=(2,8))
        a[:,0] = 0.
        scores = list(measure({"P156":a},y,high,q))[0]
        for name,d in zip(("pairs","pairs_high"),a-base.observed(y,high,q)):
            literal = (d[None,:]-d[:,None])/10.
            self.assertAlmostEqual(scores[name],np.mean(literal**2))
