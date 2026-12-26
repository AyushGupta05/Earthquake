from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments import decision_verify as v, decision_evaluate as primary


class Independent(unittest.TestCase):
    def test_records(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"test.zip"
            with ZipFile(path, "w") as z:
                rows = ["url, timedelta, shares", "A, 1, 1", "A, 40, 49"]
                rows.extend(f"day{i}, {i}, {i}" for i in range(1, 21))
                z.writestr("OnlineNewsPopularity/OnlineNewsPopularity.csv", "\n".join(rows))
            data = list(v.records("news", path))
            self.assertEqual(data[0], (1, 49., 0, -40))
            self.assertEqual(len(data), 21)
            self.assertEqual(sorted({row[2] for row in data}), [0, 1, 2])

    def test_reconstruct(self):
        start = datetime(2012, 1, 1)
        rows = [(i, i*.3, i//28, start+timedelta(days=i)) for i in range(84)]
        for stage in ("time", "shuffle"):
            ids, y, g, role, t = v.reconstruct("metro", rows[::-1], stage)
            np.testing.assert_array_equal(ids, np.arange(84))
            np.testing.assert_array_equal(g, ids//7)
            self.assertAlmostEqual(t, np.percentile(y[role == 0], 99))
            self.assertEqual(np.bincount(role).tolist(), [28]*3)
            self.assertEqual(bool(np.array_equal(role, ids//28)), stage == "time")

    def test_delete(self):
        rng = np.random.default_rng(1654)
        d = rng.uniform(-1., 1., 173)
        g = (np.arange(len(d))//7)**2
        worst, _, equal = v.delete(d, g, 30)
        self.assertAlmostEqual(worst, max(d[g != k].mean() for k in set(g)))
        self.assertAlmostEqual(equal, np.mean([d[g == k].mean() for k in set(g)]))
        self.assertTrue(np.isnan(v.delete(d[:3], g[:3], 30)[0]))

    def test_independent_metrics(self):
        rng = np.random.default_rng(281)
        y = rng.normal(size=200)
        groups = np.arange(len(y))//6
        arrays = {k:rng.uniform(-1., 2., len(y)) for k in primary.store.names("time")}
        with TemporaryDirectory() as tmp, patch.object(v, "PUBLIC", Path(tmp)):
            folder = Path(tmp)/"time"
            folder.mkdir()
            for t in (1.1, 20.):
                s = primary.Sample(y, t, groups, family=8)
                result = primary.evaluate("time", "news", 0, s, arrays)
                for key in ("support", "pairs", "scores"):
                    primary.write(pd.DataFrame(result[key]), folder/f"news_{key}.csv")
                stats = v.independent(y, t, groups, arrays.items(), 8)
                detail = v.reconcile("time", "news", 0, y, t, groups, *stats)
                self.assertEqual(detail["changed"], 0)
                self.assertEqual(detail["comparisons"], 8)
                stats[1]["P248", "quarter"]["passed"] = not stats[1]["P248", "quarter"]["passed"]
                with self.assertRaises(ArithmeticError):
                    v.reconcile("time", "news", 0, y, t, groups, *stats)
