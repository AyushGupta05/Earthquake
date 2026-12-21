import unittest

import numpy as np
import pandas as pd

from experiments import ctr_transfer as t


def frame(methods):
    rows = []
    for j, name in enumerate(("A", "B", "C")):
        for direction, h in (("high", -.25), ("low", .25)):
            for method in sorted(methods):
                value = 2.+((j+h) if method == t.PRIMARY else 0.)
                rows.append(dict(dataset=name, family="all", direction=direction, method=method,
                                 cut=.95, calibration="all", budget="32", mae=value,
                                 tail_mae=value, pairs_high=value))
    return pd.DataFrame(rows)


class ComparisonTests(unittest.TestCase):
    def test_paired_means_and_omissions(self):
        data = frame(set(t.REFS) | {t.PRIMARY})
        out = t.contrasts(data)
        self.assertEqual(len(out), 3*3*11)
        np.testing.assert_allclose(out["mean"], 1.)
        np.testing.assert_allclose(out.without, out.dataset.map({"A": 1.5, "B": 1., "C": .5}))
        with self.assertRaisesRegex(ValueError, "orientations"):
            t.contrasts(data.query("dataset != 'A' or direction == 'high'"))

    def test_checks_values_and_removes_duplicate_rows(self):
        def methods(prefix):
            return {prefix+"_"+s for s in ("half", "plugin", "quarter")}
        parts = (t.SHARED["sequential"] | methods("P153"),
                 t.SHARED["without"] | methods("P172"),
                 t.SHARED["without"] | methods("P177") | {"P177"})
        base, seq, omit = [frame(p) for p in parts]
        data = t.combine(base, seq, omit)
        self.assertEqual(len(data), 6*len(set.union(*parts)))
        omit.loc[omit.method == "P177_plugin", "mae"] = 3.
        with self.assertRaises(AssertionError):
            t.combine(base, seq, omit)

    def test_invalid_common_methods_and_support(self):
        data = frame(set(t.REFS) | {t.PRIMARY})
        with self.assertRaisesRegex(ValueError, "overlap"):
            t.combine(data, data, data)
        with self.assertRaisesRegex(ValueError, "support"):
            t.contrasts(data.iloc[1:])
        with self.assertRaisesRegex(ValueError, "Missing"):
            t.same(data, data, {"foo"})
