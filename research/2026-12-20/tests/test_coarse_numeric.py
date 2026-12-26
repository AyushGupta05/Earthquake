import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import coarse_numeric as exp, cycle_numeric as old


class Transfer(unittest.TestCase):
    def test_equivalence(self):
        rng = np.random.default_rng(193)
        prob = [rng.uniform(size=(144, 101)) for _ in range(3)]
        y = rng.normal(size=144)
        g = np.arange(len(y))//2
        tr, cal, test = np.split(np.arange(len(y)), [44, 112])
        y[test[:2]] = [-10., 10.]
        samples = [("32", 0, np.arange(64))]
        frames, notes = [], []
        with threadpool_limits(1):
            for sign in (1, -1):
                for seed in exp.REPEATS:
                    args = prob, sign, .95, y, tr, cal, test, g, samples, seed, 0
                    past = pd.DataFrame(next(old.trial(*args))[0]).set_index("method")
                    raw, checks = next(exp.trial(*args))
                    rows = pd.DataFrame(raw)
                    check = rows.set_index("method")
                    self.assertEqual(set(check.index), exp.CHECK | exp.NEW)
                    self.assertEqual(check.loc[exp.PRIMARY, "absolute"], 0.)
                    for k in exp.CHECK:
                        ignore = ["changed", "fraction", "amount", "absolute"]
                        pd.testing.assert_series_equal(check.loc[k].drop(ignore),
                                                       past.loc[k].drop(ignore))
                    frames.append(rows.assign(seed=seed, family="one", dataset="one"))
                    notes.extend(checks)
        data = pd.concat(frames)
        raw = pd.concat([data, data.assign(dataset="two", family="two")])
        scores = exp.aggregate(raw)
        baseline = scores[scores.method.isin(exp.CHECK)]
        with TemporaryDirectory() as dirname, patch.object(exp, "Path", return_value=Path(dirname)):
            source = Path(dirname)/"cycle_numeric"/"ird"
            source.mkdir(parents=True)
            baseline.to_csv(source/"tasks_test.csv", index=False)
            exp.reconcile(scores, "ird")
            baseline.assign(mae=1.).to_csv(source/"tasks_test.csv", index=False)
            with self.assertRaises(AssertionError):
                exp.reconcile(scores, "ird")
        d = exp.differences(scores, exp.PROGRAM)
        self.assertTrue(((d.wins+d.losses+d.ties+d.other) == d.valid).all())
        complete = scores.query("calibration=='all'")
        with self.assertRaises(ValueError):
            exp.deletion(complete.assign(tail_mae=np.nan))
        delete = exp.deletion(complete)
        self.assertTrue((delete.loc[delete.reference == exp.PRIMARY, "without"] == 0.).all())
        self.assertEqual(len(exp.movement(raw)), len(scores))
        log = exp.bounds(pd.DataFrame(notes))
        self.assertLess(log.max_violation.max(), 1.e-8)
        self.assertEqual(log[log.calibration == "all"]["count"].sum(), len(notes))

    def test_cache(self):
        row = SimpleNamespace(dataset="deltaAirlerons", family="air", rows=2)
        with TemporaryDirectory() as dirname:
            root = Path(dirname)
            path = root/"delta_ailerons_final_neat.csv"
            path.write_text("a,b\n1,2\n")
            folder = root/"forecasts"/row.dataset
            folder.mkdir(parents=True)
            for seed in exp.REPEATS:
                for j in range(5):
                    np.savez(folder/f"r{seed}_f{j}.npz", x=[seed, j])
            data = pd.DataFrame([dict(metric=.25)])
            with (patch.object(exp, "run", return_value=(data, data)) as run,
                  patch.object(exp, "aggregate", return_value=data),
                  patch.object(exp, "movement", return_value=data)):
                exp.cached(row, root, root/"out", False)
                for result in exp.cached(row, root, root/"out", True):
                    pd.testing.assert_frame_equal(result, data)
                self.assertEqual(run.call_count, 1)
                path.write_text("a,b\n1,3\n")
                exp.cached(row, root, root/"out", True)
                self.assertEqual(run.call_count, 2)
