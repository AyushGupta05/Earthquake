import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.oracle_replay import masses, replay
from experiments.stratified_audit import evaluate, POST, POSITIVE
from experiments.stratified_oracle import populations


class CheckWitness(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(970)
        n = 67
        y = r.normal(size=n)
        self.weights = r.uniform(.5, 1., n)
        self.event = np.arange(n)//3
        folds = self.event % 4
        bank = {k: r.normal(size=(n, 3)) for k in sorted(set(POST+POSITIVE))}
        g = r.uniform(.1, .95, 4)
        mix = np.stack([1.-g, g], axis=1)
        q = (1.-g[folds, None])*bank["P58_anchor"]+g[folds, None]*bank["P58_tilt"]
        self.args = (bank, q, y, folds, self.weights, self.event, mix)

    def test_masses(self):
        for scope in ("low", "records", "events"):
            y = self.args[2]
            expected = populations(y, .5, self.weights, scope == "low",
                                   self.event if scope == "events" else None)
            out = masses(y, .5, self.weights, self.event, scope)
            np.testing.assert_allclose(out, expected)

    def test_certificate(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args, "test", "pilot", .5, "toy", Path(tmp)
            evaluate(*args)
            replay(*args)
            report = pd.read_csv(Path(tmp)/"toy_replay.csv")
            self.assertLess(report.discrepancy.max(), 1.e-10)
            for suffix, col, value in (("certificate", "support", "0 0 0 0"),
                                       ("certificate", "mass", -1.),
                                       ("blends", "intercept", 4.),
                                       ("frontier", "upper", 8.),
                                       ("internal", "first", 8.)):
                f = Path(tmp)/f"toy_{suffix}.csv"
                old = f.read_bytes()
                x = pd.read_csv(f, float_precision="round_trip")
                x.loc[0, col] = value
                x.to_csv(f, index=False)
                with self.assertRaises((ArithmeticError, ValueError)):
                    replay(*args)
                f.write_bytes(old)
