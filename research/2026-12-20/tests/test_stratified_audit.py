from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from experiments.stratified_audit import FAMILIES, evaluate, verify_reference


class AuditTests(unittest.TestCase):
    def setUp(self):
        n = 36
        rng = np.random.default_rng(118)
        self.g = np.arange(n) % 3
        self.y = rng.uniform(2., 7., n).round(1)
        self.a = np.array([[.4, .6], [.1, .9], [.55, .45]])
        bank = {k: rng.uniform(2., 7., size=(n, 3))
                for k in (*FAMILIES, "ordinary", "free15", "P58_unwarped", "P58_anchor", "P58_tilt")}
        left = self.a[self.g, 0, None]
        self.q = bank["P58_anchor"]*left+bank["P58_tilt"]*(1.-left)
        self.bank = bank

    def test_menu_and_signs(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            args = self.bank, self.q, self.y, self.g, np.ones(len(self.y)), self.g+100, self.a
            evaluate(args, "sample", "pilot", 5., "case", root)
            scores = pd.read_csv(root/"case_frontier.csv")
            baseline = scores[scores.scope == "records"]
            self.assertEqual(set(baseline.family), {"common", "folds", "contains", "post",
                                                    "shift", "all_heads", "extra"})
            self.assertTrue((baseline[baseline.family == "contains"].upper < 1.e-9).all())
            self.assertTrue((scores.lower <= scores.upper+1.e-9).all())
            by = baseline.pivot(index="seconds", columns="family", values="upper")
            self.assertTrue((by.extra <= by.all_heads+3.e-6).all())
            self.assertTrue((by.all_heads <= by["shift"]+3.e-6).all())
            self.assertTrue((by["shift"] <= by.folds+3.e-6).all())
            self.assertTrue((by.folds <= by.common+3.e-6).all())
            self.assertTrue((root/"case_certificate.csv").is_file())

    def test_inconsistent_receipt(self):
        with self.assertRaises(ValueError):
            verify_reference(self.bank, self.q, self.y, np.ones(len(self.y)),
                             5., pd.DataFrame({"seconds": [1, 5]}))
