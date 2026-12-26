"""Synthetic phase tests. No waveform or observation archives."""
from fractions import Fraction
from unittest import TestCase, mock

import numpy as np
import pandas as pd

from experiments import wave_phase as w


def exact_loss(y, pred):
    return sum(abs(Fraction(a)-Fraction(b)) for a, b in zip(y, pred, strict=True))/len(y)


class PhaseTests(TestCase):
    def test_half_open_window_and_missing(self):
        p = np.full(10, 30)
        s = np.array([29., 30., 31., 130., 330., 530., 1200., np.nan, -1., np.inf])
        g = np.array([np.nan]*6+[250., np.nan, np.nan, np.nan])
        d = w.native_delays(p, np.full(10, 1200), s, g)
        np.testing.assert_equal(d, [np.nan, np.nan, 1, 100, 300, 500, 220, np.nan, np.nan, np.nan])
        for t, n in ((1, 1), (3, 3), (5, 4)):
            q = w.subsets(d, np.full_like(p, 100), t)
            self.assertEqual(q["inside"].sum(), n)
            self.assertEqual(q["later5"].sum(), 1)
            self.assertEqual(q["unknown"].sum(), 5)
            np.testing.assert_equal(q["inside"].astype(int)+q["later"]+q["unknown"], np.ones(10))
        for start in (p-31, p+1200):
            with self.assertRaises(ValueError):
                w.native_delays(start, np.full(10, 1200), s)

    def test_order_and_missing_indices(self):
        b = np.array([2, 2, 1])
        r = np.array([7, 5, 2])
        np.testing.assert_equal(w.instance_order(b, r, b[::-1], r[::-1]), [2, 1, 0])
        with self.assertRaises(ValueError):
            w.instance_order(b, r, b, r+1)
        with self.assertRaises(ValueError):
            w.instance_order(b, b, b, b)

    def test_native_phase_and_selection(self):
        f = pd.DataFrame([dict(source_latitude_deg=0., source_longitude_deg=30., station_latitude_deg=1.,
                               station_longitude_deg=32., trace_P_arrival_sample=12.2,
                               trace_sampling_rate_hz=40., trace_S_arrival_sample=200.,
                               trace_Sg_arrival_sample=180., station_sensitivity_counts_spm=8.,
                               trace_completeness=1., source_magnitude=2., trace_name="bucket4$1,:3,:300")]*4)
        f.loc[1, "trace_name"] = "bucket4$2,:3,:200"
        f.loc[2, "source_latitude_deg"] = 50.
        f.loc[3, "trace_completeness"] = .98
        f, delay, rate = w._geofon(f)
        self.assertEqual(len(f), 1)
        self.assertEqual((delay[0], rate[0]), (168., 40.))

    def test_exact_results_and_omissions(self):
        rng = np.random.default_rng(311)
        y = np.array([0., 1., 4., 6., 7., 4., 7., 8., 1., 1., 1.])
        seq = np.array([1, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7])
        g = w.sums._groups(y, 5., np.zeros_like(seq), seq)
        for _ in range(12):
            f, x = y+rng.normal(size=(2, len(y)))
            bits, powers = w.sums._layout(g, y, dict(f=f, x=x))
            targets = list(w.sums._digits(y, g.order, powers))
            r = w.paired(g, 1 << -powers[-1],
                         *(w.stress.losses(p, y, g, bits, powers, targets) for p in (f, x)))
            for extra, mask in (("", y >= 0), ("_tail", y >= 5)):
                def gap(on):
                    return exact_loss(y[on], f[on])-exact_loss(y[on], x[on])
                shifts = [gap(mask & (seq != j)) for j in np.unique(seq)]
                self.assertEqual(r["delta"+extra], float(gap(mask)))
                self.assertEqual(r["best_delta"+extra], float(min(shifts)))
                self.assertEqual(r["worst_delta"+extra], float(max(shifts)))
            self.assertEqual(r["robust"], int(r["passed"] and r["worst_delta"] <= 0
                                              and r["worst_delta_tail"] < 0))

    def test_data_withheld(self):
        y = np.full(20, 3.)
        raw = (y, 5, np.zeros(20, int), np.arange(20), np.arange(20), y > 0)
        with mock.patch.object(w, "complete"):
            rows = list(w.evaluate("instance", 1, raw, {}, np.full(20, 10.), np.full(20, 100.), {}))
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(row["status"], "insufficient")
            self.assertTrue(all(row[k] == "na" for k in w.VALUES))
        with mock.patch.object(w.audit, "verify", side_effect=ValueError("bad seal")):
            with self.assertRaisesRegex(ValueError, "bad seal"):
                w.run(seal_a="1"*64, aggregate_a="2"*64)
