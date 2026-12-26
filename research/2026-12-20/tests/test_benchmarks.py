import unittest

import numpy as np
import pandas as pd

from experiments.benchmarks import compare
from experiments.frontier import best
from experiments.head_panel import verify
from experiments.replay import median
from experiments.screen import HEADS


class Benchmarks(unittest.TestCase):
    def test_unsupported_pareto_point(self):
        b = pd.DataFrame({"family":["A","B","C","D"],"ratio":[.1,.2,.3,.4],
                          "d_MAE":[0.,1.,2.,1.],"d_tail":[2.,1.7,0.,1.8]})
        q = pd.DataFrame({"catalogue":["x"],"method":["new"],"seconds":[1],"models":[3],
                          "d_MAE":[1.],"d_tail":[1.55]})
        row = compare(q,b).iloc[0]
        self.assertTrue(row.wins_single)
        self.assertFalse(row.wins)
        self.assertAlmostEqual(row.interpolated_high,1.)
        self.assertEqual(row.best_family,"B")
        self.assertAlmostEqual(row.best_high,1.7)
        hull = compare(q,b.iloc[[0,2]],hull_only=True).iloc[0]
        self.assertFalse(hull.has_single)
        self.assertTrue(pd.isna(hull.wins_single))
        self.assertTrue(pd.isna(hull.best_high))
        self.assertFalse(hull.wins)

    def test_scan_against_full_search(self):
        rng = np.random.default_rng(911)
        for _ in range(8):
            b = pd.DataFrame({"family":np.arange(57),"ratio":1.,
                              "d_MAE":rng.normal(size=57),"d_tail":rng.normal(size=57)})
            q = pd.DataFrame({"catalogue":"x","method":"new","seconds":1,"models":3,
                              "d_MAE":rng.normal(size=51),"d_tail":rng.normal(size=51)})
            for row in compare(q,b).itertuples():
                ref = best(b,row.d_MAE+1.e-11)
                for key,v in (("deterministic",row.best_high),("relaxed",row.interpolated_high)):
                    if np.isnan(ref[key]):
                        self.assertTrue(np.isnan(v))
                    else:
                        self.assertAlmostEqual(ref[key],v)

    def test_restore_heads(self):
        rng = np.random.default_rng(409)
        heads = {k:rng.random((60,3,101)).astype("f2") for k in HEADS}
        p = np.mean(list(heads.values()),axis=0,dtype=float).astype("f4")
        mix = heads["mix"]
        r = median(mix)
        verify(heads,r,p,mix)
        heads[HEADS[-1]][3,1,10] = -5.
        with self.assertRaises(ValueError):
            verify(heads,r,p,mix)
        heads[HEADS[-1]][3,1,10] = 3.
        with self.assertRaises(AssertionError):
            verify(heads,r,p,mix)
