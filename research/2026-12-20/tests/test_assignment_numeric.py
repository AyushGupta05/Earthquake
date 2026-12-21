import unittest
import numpy as np
import pandas as pd
from experiments import exchange_numeric as base
from experiments import menu_numeric as past
from experiments.assignment_numeric import ADDED, diagnostics, aggregate, direct, leave_out, measure, trial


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
                self.assertEqual(len(logs),1)
                self.assertEqual(len(diagnostics(pd.DataFrame(logs))),2+(logs[0]["cal_high"]==0))
                self.assertEqual(logs[0]["draws"],4)
                self.assertEqual(len(data),19)
                self.assertEqual(data[data.method=="P159"].changed.iloc[0],0.)
                old = data[~data.method.str.startswith("P159")].drop(columns=ADDED)
                pd.testing.assert_frame_equal(prev[~prev.method.str.startswith("P150")].reset_index(drop=True),
                                              old.reset_index(drop=True))
                ref = prev[prev.method=="P150_observed"].iloc[0]
                initial = data[data.method=="P159_initial"].iloc[0]
                main = data[data.method=="P159"].iloc[0]
                for name in ("mse","mse_high","loss","tail"):
                    self.assertAlmostEqual(ref[name],initial[name])
                for name in ("pairs","pairs_high"):
                    self.assertAlmostEqual(logs[0][name+"_observed"],initial[name]-main[name])
                rows.append(data.assign(seed=seed,dataset="one",family="one"))
        z = pd.concat(rows)
        a = aggregate(pd.concat([z,z.assign(dataset="two",family="two")],ignore_index=True))
        r = direct(a)
        self.assertEqual(r[r.reference=="P159"].pairs_high_delta.max(),0.)
        self.assertEqual(len(leave_out(a)),18)

    def test_all_pairs(self):
        rng = np.random.default_rng(1212)
        q = rng.normal(size=(15,8))
        y = rng.normal(size=15)
        high = y>1.
        a = rng.uniform(size=(2,8))
        a[:,0] = 0.
        scores = list(measure({"P159":a},y,high,q))[0]
        for name,d in zip(("pairs","pairs_high"),a-base.observed(y,high,q)):
            literal = (d[None,:]-d[:,None])/10.
            self.assertAlmostEqual(scores[name],np.mean(literal**2))
