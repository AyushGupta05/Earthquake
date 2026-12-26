"""P252. Window boundaries, duplicate events, group weights and point decisions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import earlier_data as data, earlier_windows as w
from experiments import earlier_forecast as forecast, earlier_score as score


class TestEarlier(unittest.TestCase):
    def test_date_bounds(self):
        prior = w.source.MONTHS
        with w.dates():
            self.assertEqual(len(w.MONTHS), 23)
            self.assertEqual(w.MONTHS[0], "201401")
            self.assertEqual(w.MONTHS[-1], "201511")
            self.assertNotIn("201512", w.source.MONTHS)
        self.assertIs(w.source.MONTHS, prior)

    def test_overlap(self):
        y = pd.DataFrame({
            "source_id":["a","a","b","c"], "time":[.1,.1,56.,200.],
            "source_latitude_deg":[1.]*4, "source_longitude_deg":[-179.7]*4,
            "source_depth_km":[4.]*4, "source_magnitude":[6.]*4,
            "source_magnitude_type":["mw"]*4})
        with tempfile.TemporaryDirectory() as d, patch.object(w, "PRIOR", ["previous"]):
            directory = Path(d)/"previous"
            directory.mkdir()
            pd.DataFrame(dict(t=[0.], lat=[1.], lon=[179.7])).to_csv(directory/"events.csv")
            x, _, totals = w.decontaminate(y, Path(d))
        self.assertEqual(totals, dict(candidates=3, common=1, broad=2))
        self.assertEqual(x.source_id.tolist(), ["b","c"])
        self.assertEqual(x.strict.tolist(), [False,True])

    def test_remove_whole_event_and_keep_signed_zero(self):
        rng = np.random.default_rng(5252)
        x = rng.integers(-10, 11, size=(5, 3, 200)).astype(float)
        q = rng.normal(size=(2, 3, 200))
        # Use exactly representable zero means before the offset.
        x[2, :, 20:40] = -x[2, :, :20]
        q[1, :, :40] = x[2, :, :40]+1.
        a = [rng.normal(size=(5, 3, 100*d)) for d in (1, 3, 5)]
        b = [rng.normal(size=(2, 3, 100*d)) for d in (1, 3, 5)]
        b[1][0] = a[1][1]
        ids = np.array([0,1,2,2,3])
        mask, stats = data.earlier_mask(ids, x, a, q, b)
        np.testing.assert_array_equal(mask, [True,False,False,False,True])
        self.assertEqual(stats[0]["centered"], 1)
        self.assertEqual(stats[0]["raw"], 0)
        self.assertEqual(stats[3]["raw"], 1)
        self.assertEqual(data.digest(np.array([0.])), data.digest(np.array([-0.])))

    def test_clock(self):
        x, s = np.zeros((2, 3, 500), "f4"), np.zeros((2, 5), "f4")
        with self.assertRaises(ValueError):
            forecast.forecast(x, s, 1, "cpu", {}, np.zeros(5), np.ones(5), None)

    def test_point_comparison(self):
        y = np.array([1., 2., 6., 6., 7.])
        ev = np.array([1, 2, 3, 3, 4])
        seq = np.array([1, 1, 2, 2, 3])
        old = np.array([1., 0., 3., 3., 7.])
        new = np.array([1., 0., 4., 4., 6.])
        r = score.compare(new, old, y, ev, seq, 6.)
        self.assertTrue(r["passed"])
        self.assertAlmostEqual(r["all_average"], -.2)
        self.assertAlmostEqual(r["high_average"], -1./3)
        self.assertAlmostEqual(r["high_event"], 0.)
        self.assertFalse(r["by_event"])
        self.assertFalse(r["delete_one"])
        self.assertEqual(r["harmed"], 1)
        self.assertFalse(score.compare(old, old, y, ev, seq, 6.)["passed"])

    def test_sparse(self):
        v = np.arange(4)
        z = score.compare(v, v+1., v, v, v, 7.)
        self.assertIsNone(z["passed"])
        self.assertTrue(np.isnan(z["high"]))
        self.assertTrue(np.isnan(z["high_sequence"]))
        one = score.compare(v, v+1., v, v, v, 3.)
        self.assertTrue(one["passed"])
        self.assertIsNone(one["limits"])
        self.assertIsNone(score.compare(v[:0], v[:0], v[:0], v[:0], v[:0], 7.)["passed"])

    def test_compare_anchors(self):
        n = 8
        x = np.arange(n)
        meta = dict(mag=x.astype(float), event=x, cluster=x, known=x < 4,
                    month=np.where(x < 4, 201401, 201510), strict=x > 2)
        out = {k:np.repeat(x[:, None], 3, axis=1).astype(float)+1. for k in forecast.NAMES}
        out["P248"] -= 1.
        out["pool"][:, 1] = x
        frame = pd.DataFrame(score.rows(meta, out))
        self.assertEqual(len(frame), 6*3*3*19)
        joint = score.gate(frame)
        z = joint[joint.method == "P248"]
        self.assertEqual(z.passed_both.tolist(), [True,False,True])
        with self.assertRaises(ValueError):
            score.gate(frame.iloc[1:])
        with self.assertRaises(ValueError):
            list(score.rows(meta, {k:v for k,v in out.items() if k != "P248_quarter"}))
