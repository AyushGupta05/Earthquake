"""P251. Station export, role restrictions and the 15-comparison gate."""
import argparse
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments import grid_eval as evaluate, grid_model as model, grid_run as driver
from experiments.fresh_split import BUDGETS
from experiments.fresh_summary import DATASETS
from experiments.grid_projection import points
from experiments.spectral import NAMES


class TestCompactDecision(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(251)
        self.data = dict(plan=(0, 1, .5), grid=10., t=7, scale=.3,
                         coef=np.zeros(12).tolist(), tree=None)

    def inputs(self):
        return ({h:self.rng.dirichlet(np.ones(101), 160) for h in model.HEADS}, 7,
                self.rng.normal(size=(160, 8)), self.rng.normal(size=(160, len(NAMES))))

    def test_roundtrip(self):
        v = model.inputs(*self.inputs())
        x = v[-1]["P15"]
        tree = HistGradientBoostingRegressor(early_stopping=False, max_iter=5,
                                             random_state=251).fit(x, x[:, 0]*20.)
        a = model.Decision(7, tree, (2, 5, .55), 100., .25, self.rng.random(12))
        b = model.Decision.decode(a.encode(), 7)
        z = a.predict(*v)
        for k, value in b.predict(*v).items():
            np.testing.assert_allclose(value, z[k], atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(tree.predict(x), b.tree.predict(x), atol=1.e-12, rtol=0.)

    def test_quarter_on_grid(self):
        f, r, p, x = model.inputs(*self.inputs())
        small = model.Decision.decode(self.data, 7)
        pred = small.predict(f, r, p, x)
        expected = np.round((p+.125*(r-p))*10.)/10.
        np.testing.assert_array_equal(pred["P248"], expected)
        np.testing.assert_array_equal(pred["P248_quarter"], expected)
        r = np.array([.25, .75])
        np.testing.assert_array_equal(points(r, r, r, .25, 10.)[0], [.2, .8])

    def test_identity_check(self):
        meta = dict(version=251, tag="geofon", scale="smoke", fold=0, run="r",
                    weights=dict.fromkeys(model.state_names("smoke"), "unused"),
                    study=dict.fromkeys(model.FILES, "unused"), distance="3.4",
                    rules={str(d):self.data for d in model.DURATIONS}, mean=[0.], std=[1.])
        model.validate(meta, "geofon", "smoke", 0, "r")
        for problem in [dict(fold=1), dict(tag="chile"), dict(run="s"), dict(rules={}),
                        dict(weights={}), dict(std=[0.]), dict(distance="3.0")]:
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                model.validate({**meta, **problem}, "geofon", "smoke", 0, "r")
        self.assertEqual(len(model.state_names("full")), 15)
        self.assertEqual(len(model.state_names("smoke")), len(BUDGETS["smoke"].seeds)*5)

    def test_bad_rule(self):
        for changed in [dict(t=6), dict(plan=(0, 22, .1)), dict(coef=[1.1]*12),
                        dict(plan=(-2, 3, 0.)), dict(grid=1.), dict(scale=np.inf)]:
            with self.assertRaises(ValueError):
                model.Decision.decode(dict(self.data, **changed), 7)

    def test_heads_duration_and_roles(self):
        v = self.inputs()
        del v[0]["mix"]
        with self.assertRaises(ValueError):
            model.inputs(*v)
        with self.assertRaises(ValueError):
            model.check_input(np.ones((3, 500)), np.ones(3), np.ones(6), 6, 1)
        role = argparse.Namespace(panel=np.arange(2), test=np.arange(2))
        with self.assertRaises(ValueError):
            evaluate.issue({}, role, 7, None, None, np.ones(2), np.arange(2), 0, {})

    def test_agreement(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"f.npz"
            z = {k:self.rng.random((64, 3)) for k in model.TARGETS[:2]}
            np.savez(f, **z)
            self.assertEqual(len(evaluate.verify(z, f)), 6)
            z["P248"][0, 0] += 1.e-7
            with self.assertRaises(AssertionError):
                evaluate.verify(z, f)

    def test_direct_runner(self):
        x = argparse.Namespace(study="t", scale="full", root="z", work=Path("w"),
                               device="cuda", host=True, primary_only=True, trained=None,
                               threads=1, verify_from=None, samples=16)
        train, score = driver.jobs(x, "chile", Path("s"), Path("w/checkpoints"))
        self.assertEqual(train[2], "experiments.fresh_fit")
        self.assertIn("--host", train)
        self.assertIn("primary", train)
        self.assertEqual(score[2], "experiments.grid_eval")
        self.assertIn("--primary-only", score)
        x.trained = Path("a")
        self.assertEqual([score], list(driver.jobs(x, "chile", Path("s"), Path("w/checkpoints"))))

    def test_complete_panel(self):
        frame = pd.DataFrame([
            dict(catalogue=k, seconds=d, reference=b, method="P248", d_MAE=0., d_tail=-.01,
                 MAE=.5, tail_MAE=1., point_pass=True, family_pass=False, band_pass=False)
            for k in DATASETS for d in model.DURATIONS for b in (*model.BASES, "free15")])
        report = driver.summarize(frame, DATASETS, True)[1]
        self.assertTrue(report["all_five_pass"])
        with self.assertRaises(ValueError):
            driver.summarize(frame.iloc[1:], DATASETS, True)
        tags = DATASETS[1:]
        trimmed = frame[frame.catalogue.isin(tags)]
        self.assertFalse(driver.summarize(trimmed, tags, True)[1]["all_five_pass"])
        frame.loc[1, "d_MAE"] = 1.e-15
        with self.assertRaises(ValueError):
            driver.summarize(frame, DATASETS, True)
        frame.loc[1, "point_pass"] = False
        report = driver.summarize(frame, DATASETS, True)[1]
        self.assertEqual(report["passes"], 14)
        self.assertFalse(report["all_five_pass"])
