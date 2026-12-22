import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import decision_evaluate as e


class Score(unittest.TestCase):
    def test_comparison_coverage(self):
        for stage in e.store.MODES:
            names = e.store.names(stage)
            pairs = e.pairs(names)
            self.assertEqual(len(pairs), len(set(pairs)))
            for name in e.FINAL:
                self.assertEqual({v for k, v in pairs if k == name}, set(names)-{name})
                self.assertIn((name, e.ABLATE[name]), pairs)
            for name in e.BASES:
                self.assertEqual({v for v, k in pairs if k == name}, set(names)-{name})

    def test_seal_checked_before_scoring(self):
        with patch.object(e.store, "seal", side_effect=FileNotFoundError) as freeze, \
                patch.object(e.data, "load") as inputs:
            with self.assertRaises(FileNotFoundError):
                e.shift()
            freeze.assert_called_once_with("shuffle")
            inputs.assert_not_called()

    def test_consistency(self):
        rng = np.random.default_rng(12)
        n = 100
        y = rng.uniform(0., 1., n)
        a = {k:rng.uniform(0., 1., n) for k in e.store.names("time")}
        sample = e.Sample(y, .86, np.arange(n)//5, family=8)
        result = e.evaluate("time", "metro", 0, sample, a)
        scores = pd.DataFrame(result["scores"]).set_index("method", verify_integrity=True)
        self.assertEqual(len(scores), len(a))
        self.assertEqual(result["support"][0]["high"], int((y >= .86).sum()))
        for r in result["pairs"]:
            k, v = r["method"], r["reference"]
            self.assertAlmostEqual(r["delta"], scores.at[k,"mae"]-scores.at[v,"mae"])
            self.assertAlmostEqual(r["delta_high"], scores.at[k,"mae_high"]-scores.at[v,"mae_high"])
        del a["quarter"]
        with self.assertRaises(ValueError):
            e.evaluate("time", "metro", 0, sample, a)
