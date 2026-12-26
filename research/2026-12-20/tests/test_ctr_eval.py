from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from experiments import ctr_eval as e


def data():
    # Opposite estimates in the two directions. The task is the resampling unit.
    rows = []
    for dataset, net in [("task1", -1.), ("task2", 3.), ("sarcos", -5.)]:
        family = "other" if dataset == "sarcos" else "first"
        for d, shift in [("low", -7.), ("high", 7.)]:
            for method in sorted(e.COMMON | set(e.BASELINES) | {e.PRIMARY, "P153", "P164"}):
                value = 20. + (net + shift if method == e.PRIMARY else 0.)
                rows.append(dict(dataset=dataset, direction=d, family=family, method=method,
                                 cut=.95, budget="32", calibration="all",
                                 mae=value, tail_mae=value, pairs_high=value, pairs=value,
                                 mse=value, mse_high=value, repeat_valid=True, repeat_pass=False,
                                 pass_both=value < 20., cal_groups=32, d_mae=value-20.,
                                 d_high=value-20., mean_3911=value, mean_4951=value,
                                 tail_3911=value, tail_4951=value))
    return pd.DataFrame(rows)


class ReportTests(unittest.TestCase):
    def test_cluster_resampling_and_sign(self):
        base = data()
        out, leave = e.paired(base, 500)
        ref = np.array([-5., -1., 3.])
        expected = np.random.default_rng(168).choice(ref, size=(500, 3)).mean(axis=1)
        self.assertTrue((out.wins == 2).all() and (out.losses == 1).all())
        self.assertEqual(len(out), 15)
        np.testing.assert_allclose(out.delta, -1.)
        np.testing.assert_allclose(out.q025, np.quantile(expected, .025))
        np.testing.assert_allclose(out.q99, np.quantile(expected, .99))
        self.assertAlmostEqual(leave[leave.dataset=="task1"].without.mean(), -1.)
        self.assertAlmostEqual(leave[leave.dataset=="sarcos"].without.mean(), 1.)
        with self.assertRaisesRegex(ValueError, "orientations"):
            e.paired(base[base.direction == "high"], 100)

    def test_intersection_and_corruption(self):
        base = data()
        a = base[base.method != "P164"]
        b = base[base.method.isin(e.COMMON | {"P164"})].iloc[::-1].copy()
        self.assertEqual(len(e.combine(a, b)), len(base))
        b.loc[b.method == "posterior", "mae"] += .01
        with self.assertRaises(AssertionError):
            e.combine(a, b)

    def test_paired_decisions_and_reduced_sources(self):
        frame = data()
        measures = e.direct(frame)
        a = measures[(measures.method == e.PRIMARY) & (measures.reference=="posterior")].iloc[0]
        self.assertEqual((a.wins, a.losses, a.valid), (3, 3, 6))
        self.assertAlmostEqual(a.d_mae, -1.)
        means = e.summarize(frame)
        b = means[means.method == e.PRIMARY].set_index("subset")
        self.assertAlmostEqual(b.loc["all", "family_mae"], 18.)
        self.assertAlmostEqual(b.loc["reduced", "mae"], 21.)
        self.assertEqual(b.loc["reduced", "directions"], 4)

    def test_primary_and_missing_direction(self):
        f = data()
        roster = [SimpleNamespace(dataset=d, family=g) for d, g in
                  f[["dataset", "family"]].drop_duplicates().itertuples(index=False)]
        v = pd.concat([f.assign(budget=k, cut=q) for k in ("32", "128", "full")
                       for q in (.95, .99)], ignore_index=True)
        self.assertEqual(len(e.validate(v, roster)), len(f))
        with self.assertRaisesRegex(ValueError, "orientations"):
            e.validate(v.iloc[1:], roster)
        v.loc[0, "tail_mae"] = np.nan
        with self.assertRaisesRegex(ValueError, "support"):
            e.validate(v, roster)
