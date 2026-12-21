import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import leave_policy, leave_numeric, switch_numeric as trial
from experiments.evidence_switch import combined
from experiments.leave_gains import mask_data
from experiments.menu_policy import gain_audit
from experiments.projection import UniformBins
from experiments.switch_audit import forecast, predict
from experiments.switch_gains import Panel, METHODS, products
from experiments.switch_policy import ALL, NEW, fit
from test_leave_policy import inputs


class SwitchGains(unittest.TestCase):
    def test_repeated_observations_and_control(self):
        rng = np.random.default_rng(184)
        f = UniformBins(rng.uniform(size=(37, 10)), lower=-1., width=.3)
        q = rng.normal(size=(37, 6))
        y = rng.normal(size=37)
        q[:, 3] = q[:, 0]
        w = rng.uniform(.2, 2., 37)
        group = np.arange(37)//3
        design = Panel.from_bins(f, q, y, .7)
        s = design.source
        prev, _ = s.apply(q, y, .7, group, w, 184)
        current, checks = design.apply(q, y, .7, group, w, 184)
        self.assertEqual(set(current), set(METHODS))
        for a, b in (("main", "P177"), ("product","P177_product"),
                     ("P153", "P153"), ("P172", "P172"), ("model", "model")):
            np.testing.assert_allclose(current[b], prev[a], atol=1.e-12)
        for i, high in enumerate((False, True)):
            args = (s.observed, s.supplied[:,i], y >= .7, s.prior.tail, group, w, high)
            z, full = products(*args)
            np.testing.assert_allclose(z, mask_data(*args), atol=1.e-13)
            np.testing.assert_allclose(z.sum(0)/12., full, atol=1.e-13)
            weight = combined(z)
            self.assertAlmostEqual(weight.mean(), checks[i]["P184_share"])
            diff = np.abs(y[:,None]-q[:,[0]])-np.abs(y[:,None]-q)
            h = s.prior.expected[:,i]
            obs = diff*(y >= .7)[:,None] if high else diff
            estimate = np.average(h+weight[group,None]*(obs-h), axis=0, weights=w)
            np.testing.assert_allclose(estimate, current["P184"][i], atol=1.e-12)

    def test_one_group_no_high(self):
        f = UniformBins(np.ones((3, 10)), lower=0., width=.1)
        y, q = np.ones(3), np.full((3, 6), 2.)
        ground = Panel.from_bins(f, q, y, 2.)
        g, checks = ground.apply(q, y, 2., np.ones(3), np.ones(3), 184)
        self.assertEqual(checks[0]["P184_share"], .5)
        self.assertFalse(np.asarray(list(g.values())).any())

    def test_control_and_measurement(self):
        rng = np.random.default_rng(1840)
        prob = [rng.uniform(size=(126, 101)) for _ in range(3)]
        y = rng.normal(size=126)
        g = np.arange(len(y))//2
        tr, cal, test = np.split(np.arange(len(y)), [40, 90])
        y[test[:2]] = [-10., 10.]  # Both orientations have held-out tail support.
        sample = [("32", 0, np.arange(len(cal)))]
        frames = []
        for sign in (1, -1):
            for seed in trial.REPEATS:
                args = prob, sign, .95, y, tr, cal, test, g, sample, seed, 0
                past = pd.DataFrame(next(leave_numeric.trial(*args))[0]).set_index("method")
                rows = pd.DataFrame(next(trial.trial(*args))[0])
                self.assertEqual(len(rows), 9+len(METHODS)-2)
                check = rows.set_index("method")
                self.assertEqual(check.loc["P184","absolute"], 0.)
                for k in trial.CHECK-{"P153_constant"}:
                    pd.testing.assert_series_equal(check.loc[k].drop(
                        ["changed","amount","absolute","fraction"]), past.loc[k].drop("changed"))
                frames.append(rows.assign(seed=seed, family="one", dataset="one"))
        data = pd.concat(frames)
        scores = trial.aggregate(pd.concat([data, data.assign(dataset="two", family="two")]))
        trial.aligned(scores, scores[scores.method.isin(trial.CHECK)].drop(columns="changed"))
        d = trial.differences(scores)
        self.assertTrue(((d.wins+d.losses+d.ties+d.other) == d.valid).all())
        complete = scores.query("calibration=='all'")
        with self.assertRaises(ValueError):
            trial.deletion(complete.assign(tail_mae=np.nan))
        rows = trial.deletion(complete)
        self.assertTrue((rows[rows.reference == "P184"].without == 0.).all())

    def test_earthquake_fold(self):
        b, x, y, w, seq = inputs()
        with threadpool_limits(1):
            op, report, checks = fit(b, x, y, w, seq, 5.)
            previous, _, _ = leave_policy.fit(b, x, y, w, seq, 5.)
            self.assertEqual({row["method"] for row in report}, set(ALL))
            self.assertEqual(len(checks), 12)
            self.assertEqual(NEW[0], "P184")
            q, issued = op.predict(b, x)
            _, prior = previous.predict(b, x)
            for name in set(issued) & set(prior):
                np.testing.assert_allclose(issued[name], prior[name], atol=1.e-10, rtol=0.)
            batch, single = op.predict(b.part([64]), {k:v[[64]] for k,v in x.items()})
            np.testing.assert_allclose(batch[0], q[64], atol=1.e-10, rtol=0.)
            for item in gain_audit(op, q, y):
                key = item["method"]
                self.assertAlmostEqual(issued[key][64], single[key][0], places=10)
                expected = np.abs(y-q[:,0])-np.abs(y-issued[key])
                self.assertAlmostEqual(item["actual_point_high"], (expected*(y >= 5.)).mean())

    def test_invalid_mapping(self):
        from types import SimpleNamespace
        role = SimpleNamespace(panel=np.array([0]), test=np.array([0]))
        with self.assertRaises(ValueError):
            predict("chile", role, None, None, None, [6.], [1], 0, {}, np.array([0]))
        with self.assertRaises(ArithmeticError):
            forecast("chile", "pilot", {"mix": np.zeros((3, 3))}, None, None, None, [], {})
