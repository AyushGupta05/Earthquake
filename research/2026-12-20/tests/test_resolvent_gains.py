import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import resolvent as reference
from experiments import resolvent_native as native
from experiments import resolvent_gains as gains
from experiments import switch_numeric as numeric
from experiments import switch_policy as policy
from experiments.leave_gains import mask_data
from experiments.projection import UniformBins
from test_leave_policy import inputs


class Native(unittest.TestCase):
    def test_product_integrals_and_omissions(self):
        rng = np.random.default_rng(188)
        for n in (1, 2, 5, 20, 127, 512):
            x = np.exp(rng.uniform(-2., 2., size=(n, 8)))
            x[:, :3] = np.array([1., 16., 1./16.])
            x[:, 3] = np.exp(rng.normal(size=n)*.1)
            x[:, 4] = np.where(np.arange(n) < n//2, 16., 1./16.)
            for mid in (False, True):
                a, full = native.integrate(x, midpoint=mid)
                if mid:
                    logs = np.log(.5+.5*x)
                    expected = np.vstack([logs.sum(0)-logs, logs.sum(0)])
                else:
                    # Adding a row of neutral factors recovers every deletion
                    # as well as the full product under the reference grid.
                    expected = reference.log_integrals(np.vstack([x, np.ones(x.shape[1])]))
                expected = np.exp(np.minimum(expected, np.log(native.CAP)))
                np.testing.assert_allclose(np.vstack([a, full]), expected, atol=1.e-13, rtol=2.e-11)

                i = n//3
                y = x.copy()
                y[i] = rng.uniform(.25, 4., x.shape[1])
                b, _ = native.integrate(y, midpoint=mid)
                np.testing.assert_array_equal(a[i], b[i])

    def test_range_and_grid(self):
        for x in (.01, 33., 0., np.inf, np.nan):
            with self.assertRaises(ValueError):
                native.integrate(np.array([[1., x]]))
        x = np.full((100, 20), 1.01)
        a, full = native.integrate(x, exact=True)
        np.testing.assert_allclose(a, (1.01**100-1.)/1.)
        np.testing.assert_allclose(full, (1.01**101-1.)/1.01)

    def test_weights_and_controls(self):
        rng = np.random.default_rng(1880)
        for n in (1, 3, 32, 161):
            f = np.exp(rng.uniform(-.25, .22, size=(n, 42)))
            cdf = rng.uniform(.5, 1.4, (n, 18))
            z = gains.shares(f, cdf, True)
            p = np.r_[np.full(36, .5/36), np.full(6, .5/6)]
            for label, x, eta, prior in (("P188", f, .25, None), ("P188_unit", f, 1., None),
                                         ("P188_small", f, .0625, None),
                                         ("P188_cdf", cdf, .25, None),
                                         ("P188_half_mask", f, .25, p),
                                         ("P188_mask", f[:, -6:], .25, None),
                                         ("P188_gain", f[:, :-6], .25, None)):
                np.testing.assert_allclose(z[label], reference.weights(x, eta, prior=prior),
                                           atol=2.e-12, rtol=2.e-12)
            self.assertTrue((z["P188_late"] <= z["P188"]+1.e-12).all())
            self.assertTrue((z["P188_norm"] <= z["P188"]+1.e-12).all())
            self.assertTrue((z["P188_small"] <= z["P188"]).all())
            neutral = gains.shares(np.ones_like(f), cdf, False)
            np.testing.assert_allclose(neutral["P188"], .25, atol=1.e-12)


class Gains(unittest.TestCase):
    def test_design(self):
        rng = np.random.default_rng(189)
        f = UniformBins(rng.random((39, 10)), lower=-1., width=.3)
        q, y = rng.normal(size=(39, 7)), rng.normal(size=39)
        w = rng.uniform(.2, 2., 39)
        labels = np.arange(39)//3
        design = gains.Panel.from_bins(f, q, y, .9)
        result, checks = design.apply(q, y, .9, labels, w, 100)
        self.assertEqual(set(result), set(gains.METHODS))
        for j, high in enumerate((False, True)):
            x = mask_data(design.source.observed, design.source.supplied[:, j], y >= .9,
                          design.prior.tail, labels, w, high, local=True)
            weight = reference.weights(x)
            self.assertAlmostEqual(weight.mean(), checks[j]["P188_share"])
            diff = np.abs(y[:,None]-q[:,[0]])-np.abs(y[:,None]-q)
            obs = diff*(y >= .9)[:,None] if high else diff
            h = design.prior.expected[:, j]
            expected = np.average(h+weight[labels, None]*(obs-h), axis=0, weights=w)
            np.testing.assert_allclose(result["P188"][j], expected, atol=1.e-12)

    def test_earthquake_control(self):
        b, x, y, w, seq = inputs()
        with threadpool_limits(1):
            op, report, checks = policy.fit(b, x, y, w, seq, 5., policy.INDIVIDUAL)
            past, _, _ = policy.fit(b, x, y, w, seq, 5.)
            np.testing.assert_array_equal(op.predict(b, x)[0], past.predict(b, x)[0])
            _, issued = op.predict(b, x)
            _, old = past.predict(b, x)
            target = set(policy.INDIVIDUAL.names) | set(policy.base.MAIN)
            self.assertEqual(target, {r["method"] for r in report})
            self.assertEqual(len(checks), 12)
            self.assertEqual(policy.INDIVIDUAL.names[0], "P188")
            self.assertIn("P188_pool_late", target)
            self.assertIn("P184", target)
            for k in set(issued) & set(old):
                np.testing.assert_array_equal(issued[k], old[k])
            np.testing.assert_array_equal(issued["P188_model"], old["P184_model"])
            np.testing.assert_array_equal(issued["P188_pool_model"], old["P184_pool_model"])

    def test_csv_group_average(self):
        names = list(numeric.CHECK)
        rows = pd.DataFrame(dict(dataset="synthetic", family="test", direction="low",
                                 cut=.99, budget="full", calibration="absent", method=names,
                                 draws=3, cal_groups=595/3, tail_mae=.125))
        old = rows.assign(cal_groups=198.333333333)
        new = rows.assign(changed=0.)
        numeric.aligned(new, old)
        with self.assertRaises(AssertionError):
            numeric.aligned(new, old.assign(cal_groups=198.33333393))
        with self.assertRaises(AssertionError):
            numeric.aligned(new, old.assign(cal_groups=596/3))
        with self.assertRaises(AssertionError):
            numeric.aligned(new, old.assign(tail_mae=.125001))

    def test_regression_comparison(self):
        rng = np.random.default_rng(1890)
        y = rng.normal(size=120)
        tr, cal, test = np.split(np.arange(len(y)), [40, 80])
        y[test[:2]] = [-12., 12.]
        f = [rng.uniform(size=(len(y), 101)) for _ in range(3)]
        for sign in (-1, 1):
            args = (f, sign, .95, y, tr, cal, test, np.arange(len(y))//2,
                    [("32", 0, np.arange(len(cal)))], numeric.REPEATS[0], 0)
            def rows(program):
                return pd.DataFrame(next(numeric.trial(*args, program))[0]).set_index("method")
            new, old = rows(policy.INDIVIDUAL), rows(policy.ORIGINAL)
            self.assertEqual(new.loc["P188","absolute"], 0.)
            common = new.index.intersection(old.index)
            cols = new.columns.difference(["amount","absolute","fraction","changed"])
            pd.testing.assert_frame_equal(new.loc[common, cols], old.loc[common, cols])
