import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import tree_reference as tr, tree_comparison as tc
from experiments.label_panels import Panel


class TestTreeReference(unittest.TestCase):
    def test_weights(self):
        y = np.array([1., 1., 1., 1., 1., 1., 1.1, 1.2, 1.5, 3.])
        for mode in tr.MODELS:
            v = tr.weights(y, mode)
            self.assertTrue((v>0.).all())
            self.assertAlmostEqual(v.mean(), 1.)
            np.testing.assert_array_equal(v[:6], v[0])
            if mode != "plain":
                self.assertGreater(v[-1], v[0])
            np.testing.assert_array_equal(tr.weights(np.ones(3), mode), 1.)
        with self.assertRaises(ValueError):
            tr.weights(y, "other")

    def test_training_and_reader(self):
        rng = np.random.default_rng(266)
        x = rng.uniform(-1., 1., size=(260, 4)).astype("f4")
        y = 1.+.7*x[:, 1]
        ix, te, w = np.arange(140, 230), np.arange(230, 260), np.ones(90)
        values = {}
        for name in tr.MODELS:
            m = tr.fit(x[:140], y[:140], name)
            values[name] = tr.predict(m, x, np.r_[ix, te])
            np.testing.assert_array_equal(values[name], m.predict(x[140:]))
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/"tree_reference"/"toy"
            folder.mkdir(parents=True)
            tr.save(folder, "f1_s3", **values)
            df = pd.DataFrame([dict(fold=1, seconds=3, catalogue="toy",
                                    cal_id=tr.digest_array(ix), test_id=tr.digest_array(te),
                                    weight_id=tr.digest_array(w),
                                    sha256=tr.file_id(folder/"f1_s3.npz"))]).set_index(["fold", "seconds"])
            cal, test = tr.read(Path(d), "toy", 1, 3, ix, te, w, df)
            for key in values:
                np.testing.assert_array_equal(np.r_[cal[key], test[key]], values[key])
            with self.assertRaises(ValueError):
                tr.read(Path(d), "toy", 1, 3, ix, te[::-1], w, df)

    def test_comparisons(self):
        y = np.array([1., 2., 3., 4., 4., 4.])
        ev = np.array([0, 1, 2, 3, 4, 4])
        data = Panel("toy", "pilot", y, ev, ev, 3., {})
        a = np.column_stack([y, y-1., y+.5])
        b = np.column_stack([y+.5]*3)
        table = tc.compare(data, {"a":a, "b":b}, ["a"], ["b"])
        np.testing.assert_allclose(table.delta, [-.5, .5, 0.])
        np.testing.assert_allclose(table.event_high, table.delta)
        np.testing.assert_allclose(table.leave, table.delta)
        np.testing.assert_array_equal(table.paired, [True, False, False])
