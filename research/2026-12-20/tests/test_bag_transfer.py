import unittest

import numpy as np

from experiments.bag_policy import ALL, predict
from experiments.bag_transfer import changes, direct, issue


class Transfer(unittest.TestCase):
    def setUp(self):
        self.ops = {d: {k: np.full(12, .5 if k == "half" else 1. if k == "whole" else d*.1)
                        for k in ALL} for d in (1, 3, 5)}
        self.r = np.broadcast_to(np.r_[1., 3.94, 4.1, 5.][:, None], (4, 3))
        self.v = self.r+.2

    def test_issuance(self):
        out = issue(self.ops, self.r, self.v)
        self.assertEqual(set(out), set(ALL))
        for d, j in ((1, 0), (3, 1), (5, 2)):
            z = predict(self.r[:, j], self.v[:, j], 5., self.ops[d])
            np.testing.assert_equal(out["P127"][:, j], z["P127"])
        v = self.v.copy()
        v[:, 1:] -= .3
        alt = issue(self.ops, self.r, v)
        for key in out:
            np.testing.assert_array_equal(out[key][:, 0], alt[key][:, 0])

    def test_cutoffs(self):
        out = issue(self.ops, self.r, self.v)
        meta = dict(weight=np.r_[1., 2., 1., 1.], mag=np.r_[2., 4., 6., 2.],
                    shared=np.array([False, False, True, False]), identical=np.zeros((4, 3), bool),
                    zero=np.zeros((4, 3), bool), lag=np.ones(4), year=np.arange(4)+2010)
        rows = list(direct(meta, dict(out, P58=self.v)))
        self.assertEqual(len(rows), 84)
        for row in rows:
            if row["threshold"] == 5 and row["population"] == "clean":
                self.assertIsNone(row["point_pass"])
            elif row["reference"] == "current":
                self.assertAlmostEqual(row["high_d"], 0.)

    def test_alerts_by_population(self):
        meta = dict(weight=np.ones(4), mag=np.r_[5., 5., 6., 3.], year=np.arange(4)+2010,
                    cluster=np.arange(4), event=np.arange(4), lag=np.ones(4),
                    shared=np.array([False, False, True, False]), zero=np.zeros((4, 3), bool),
                    identical=np.zeros((4, 3), bool))
        values = {key: self.r for key in ("mix", "pool", "eqdgr", "P58")}
        events, alerts = changes("nc", 1, meta, dict(values, P127=self.v))
        self.assertEqual(len(events), 15)
        counts = alerts.query("threshold==4 and method=='P127' and seconds==1").set_index("population")
        self.assertEqual(counts.at["all", "records"], 4)
        self.assertEqual(counts.at["clean", "records"], 3)
        self.assertEqual(counts.at["all", "ref_true"], 1)
        self.assertEqual(counts.at["clean", "ref_true"], 0)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            issue(self.ops, self.r, self.v[:2])
        self.ops[5]["current"] = np.zeros(12)
        with self.assertRaises(AssertionError):
            issue(self.ops, self.r, self.v)
