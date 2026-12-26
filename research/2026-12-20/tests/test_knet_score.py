import unittest

import numpy as np

from experiments.knet_score import (CUTOFF, THRESHOLDS, TAG, FOCUS, REFERENCES,
                                     context, features, register, summaries, networks)


class TestJapaneseScoring(unittest.TestCase):
    def test_scoped_key(self):
        with self.assertRaises(ValueError):
            with register(6):
                self.assertEqual(CUTOFF[TAG],6)
                self.assertEqual(THRESHOLDS[TAG],6)
                with register(5):
                    pass
        self.assertNotIn(TAG,CUTOFF)
        self.assertNotIn(TAG,THRESHOLDS)
        self.assertEqual([networks(k) for k in ("mix","P127_6","P127_6_paired","P58","free15")],
                         [3,6,6,15,15])

    def test_feature_bounds(self):
        raw = np.random.default_rng(93).normal(size=(10,3,500))
        for d in (1,3,5):
            altered = raw.copy()
            altered[:,:,d*100:] = np.nan
            for a,b in zip(features(raw,d),features(altered,d)):
                np.testing.assert_array_equal(a,b)
                self.assertTrue(np.isfinite(a).all())

    def test_fixed_predictions(self):
        m = np.repeat([3.,4.,5.,5.5,6.,6.2,7.,7.1],3)
        idx = np.arange(len(m))
        meta = dict(station=idx%5,event=idx//3,cluster=idx//3,mag=m)
        fold = np.zeros_like(idx)
        self.assertEqual(context(meta,fold,7)["high"].sum(),6)
        with self.assertRaises(ValueError):
            context(meta,fold,7.05)
        r = np.full((len(m),3),4.5)
        out = {k:r.copy() for k in dict.fromkeys((*FOCUS,*REFERENCES))}
        out["P58"] += .2
        out["P127_15"] += .05
        rows = summaries(meta,fold,out)
        v = [q for q in rows["ledger"] if q["method"]=="P58" and q["seconds"]==1]
        self.assertEqual({q["threshold"]:q["high_records"] for q in v},{5:18,6:12,7:6})
        for row in v:
            self.assertAlmostEqual(row["d_MAE"],-.1)
            self.assertAlmostEqual(row["d_tail"],-.2)
            self.assertTrue(row["point_pass"])
        self.assertEqual(len(rows["events"]),len(out)*3*4)
        out["P122"][:] = 3.9
        with self.assertRaises(ArithmeticError):
            summaries(meta,fold,out)
        self.assertNotIn(TAG,CUTOFF)


if __name__ == "__main__":
    unittest.main()
