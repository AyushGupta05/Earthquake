import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import step_station as st
from experiments import step_run as run
from experiments.fresh_fit import write
from experiments.label_panels import Panel
from experiments.replay_identity import file_id


class TestStepStation(unittest.TestCase):
    def setUp(self):
        self.steps = st.Steps({d:dict(P264_direct=d/5., nominal=0.) for d in st.DURATIONS})

    def test_steps(self):
        header = self.steps.encode("geofon", "full", 1, "run", "file")
        loaded = st.Steps.decode(json.loads(json.dumps(header)), "geofon", "full", 1, "run", "file")
        for x, y in [(np.array([1.5, 4.3]), np.array([7., 4.1])), (1., 3.)]:
            for d in st.DURATIONS:
                a = loaded.apply({st.START:x, st.PROPOSAL:y}, d)
                np.testing.assert_array_equal(a["P264_direct"], x+(d/5.)*(y-x))
                np.testing.assert_array_equal(a["nominal"], x)
        with self.assertRaises(ValueError):
            st.Steps.decode(header, "geofon", "pilot", 1, "run", "file")
        with self.assertRaises(ValueError):
            st.Steps.decode(header, "geofon", "full", 1, "run", "different")
        header["values"]["5"]["nominal"] = np.nan
        with self.assertRaises(ValueError):
            st.Steps.decode(header, "geofon", "full", 1, "run", "file")

    def test_mismatched_rule(self):
        with self.assertRaises(ValueError):
            st.Steps({1:dict(P264_direct=.8, nominal=1.)})
        with self.assertRaises(ValueError):
            self.steps.apply({st.START:np.array([1.]), st.PROPOSAL:1.}, 1)
        with self.assertRaises(ValueError):
            self.steps.apply({st.START:1., st.PROPOSAL:2.}, 2)

    def test_scores(self):
        rng = np.random.default_rng(270)
        y = rng.uniform(1., 7., 64)
        group = np.arange(len(y))
        target = Panel("chile", "pilot", y, group, group, 6., {})
        bank = {k:y[:, None]+rng.normal(size=(len(y), 3))
                for k in (*run.gm.TARGETS, *run.gm.BASES, *st.RULES)}
        scores = run.compare(target, bank, 0.)
        self.assertEqual(len(scores), 45)
        for row in scores.itertuples():
            j = st.DURATIONS.index(row.seconds)
            d = abs(bank[row.method][:, j]-y)-abs(bank[row.reference][:, j]-y)
            self.assertAlmostEqual(row.delta, d.mean())
            self.assertAlmostEqual(row.delta_high, d[y >= 6.].mean())

    def test_source(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            bank = {k:np.ones((31, 3)) for k in (*run.gm.TARGETS, *run.gm.BASES)}
            np.savez(p/"points.npz", **bank)
            info = dict(complete=True, rows=31, tag="stead", scale="pilot", run="seed",
                        matched=False, predictions=file_id(p/"points.npz"))
            write(p/"status.json", info)
            _, points = run.load_points(p, "stead", "pilot", "seed", 31)
            self.assertEqual(set(bank), set(points))
            with self.assertRaises(ValueError):
                run.load_points(p, "stead", "pilot", "other", 31)
            with self.assertRaises(ValueError):
                run.load_points(p, "stead", "pilot", "seed", 32)
