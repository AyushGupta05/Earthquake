"""P108. Test a complete fitted fold, reporting and serialization."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.movement_audit import evaluate, restore, summary
from experiments.fresh_fit import read


class AuditTests(unittest.TestCase):
    def test_holdout_does_not_change_tables(self):
        rng = np.random.default_rng(741)
        a = rng.uniform(1., 6., 221)
        b = a+rng.normal(.22, .26, len(a))
        y = rng.normal(a+.3, .6)
        w = rng.uniform(.8, 1.2, len(a))
        r = rng.uniform(2., 6., 49)
        v = r+.6
        z = rng.uniform(4., 6., len(r))
        meta = dict(catalogue="toy", scale="pilot", models=5, fold=1, seconds=1, source="a")
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            left, info, steps = evaluate(a, b, y, w, 5., r, v, z, folder, meta)
            right, alt, _ = evaluate(a, b, y, w, 5., r, v, z[::-1], folder, meta)
            self.assertEqual(info[0]["sha256"], alt[0]["sha256"])
            for key in left:
                np.testing.assert_array_equal(left[key], right[key])
            self.assertFalse(((left["locked"] >= 5.) != (r >= 5.)).any())
            raw = read(folder/"f1_1.json")
            with self.assertRaises(ValueError):
                restore(raw, {**meta, "source": "b"}, 5.)
            with self.assertRaises(ValueError):
                restore(raw, meta, 6.)
            curves, areas = summary(steps+[{**row, "fold": 2} for row in steps])
            self.assertEqual(len(curves), 17)
            self.assertEqual(len(areas), 1)
            self.assertEqual(curves.high.iloc[0], 2*int((z >= 5.).sum()))
            self.assertAlmostEqual(areas.mean_area.iloc[0],
                                   np.trapezoid(curves.saving/curves.n, x=curves.level))
            self.assertAlmostEqual(areas.high_area.iloc[0],
                                   np.trapezoid(curves.transfer/curves.high, x=curves.level))
            with self.assertRaises(AssertionError):
                summary(steps[:-1])

    def test_empty_high_fold(self):
        rng = np.random.default_rng(414)
        a = rng.uniform(1., 3., 33)
        f = dict(catalogue="toy", scale="pilot", models=5, fold=3, seconds=5, source="x")
        with tempfile.TemporaryDirectory() as d:
            pred, _, steps = evaluate(a, a, a, np.ones_like(a), 5., a, a+.2, a, Path(d), f)
            np.testing.assert_array_equal(pred["P108"], pred["halfway"])
            self.assertTrue(all(row["high"] == 0 and row["transfer"] == 0. for row in steps))
            with self.assertRaises(ArithmeticError):
                summary(steps)
