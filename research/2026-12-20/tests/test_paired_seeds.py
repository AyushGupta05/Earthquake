from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.compact import write
from experiments.matched_replay import SOURCES
from experiments.matched_rule import inputs
from experiments.paired_seeds import deadlines, existing, layout, names, submit, verify_pairs
from experiments.replay_identity import file_id
from experiments.seed_audit import groups
from experiments.seed_station import validate
from experiments.triplet import ORDERS


class SeedChecks(unittest.TestCase):
    def test_all_assignments_and_deadlines(self):
        self.assertEqual(layout("012"), {s: SOURCES[s] for s in "ABE"})
        for bad in ("000", "free", "01"):
            with self.assertRaises(ValueError):
                layout(bad)
        out = {}
        for s in ORDERS:
            cfg = layout(s)
            self.assertEqual([x[0] for x in cfg.values()], ["mix", "mix", "eqdgr"])
            self.assertEqual([x[1] for x in cfg.values()], list(map(int, s)))
            a, p, avg = names(s)
            out[a] = np.ones((3, 3))
            out[p] = out[avg] = np.zeros((3, 3))
        verify_pairs(out, {"ABE": out["S012"], "ABE_pool": out["S012_pool"]})
        stepped = deadlines(out)
        np.testing.assert_array_equal(stepped["S201_half"], .5*np.ones((3, 3)))
        np.testing.assert_allclose(stepped["S021_time"][1], [np.sqrt(.2), np.sqrt(.6), 1.])
        out["S102_pool"][0, 1] += 1.e-12
        with self.assertRaises(AssertionError):
            verify_pairs(out, {"ABE": out["S012"], "ABE_pool": out["S012_pool"]})

    def test_one_role_has_no_test_labels_and_exact_checks(self):
        rng = np.random.default_rng(119)
        bank = {(h, i): rng.random((7, 3, 101), dtype="f4")
                for h in ("mix", "eqdgr") for i in range(3)}
        role = SimpleNamespace(testfold=1, panel=np.array([3, 4, 0]), test=np.array([1, 2, 6, 5]),
                               weights=np.ones(3))
        ctx = dict(y=np.array([4., np.nan, np.nan, 5., 6., np.nan, np.nan]),
                   seq=np.arange(7), ev=np.arange(7))
        features = (np.arange(7), np.ones((7, 2)), np.ones((7, 3, 1)), np.zeros((7, 3, 2)))
        def simple(mass, *_):
            p, r, _ = inputs("ABE", mass)
            return {"ABE": r, "ABE_pool": p[:, 0]}
        expected = [simple({a: bank[b][3:, j] for a, b in layout("012").items()}) for j in range(3)]
        prior = {k: np.column_stack([z[k] for z in expected]) for k in expected[0]}
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            write(folder/"original.gz", {"version": 99})
            info = dict(policy=file_id(folder/"original.gz"))
            with (patch("experiments.paired_seeds.fit", return_value={"version": 99}) as train,
                  patch("experiments.paired_seeds.Rule") as cls):
                cls.return_value.g = .5
                cls.return_value.predict.side_effect = simple
                submit("stead", role, bank, ctx, features, folder, info, prior)
                self.assertEqual(train.call_count, 6)
                for call, order in zip(train.call_args_list, ORDERS):
                    for key, ref in layout(order).items():
                        np.testing.assert_array_equal(call.args[3][key], bank[ref][:3])
                    np.testing.assert_array_equal(call.args[4], [5., 6., 4.])
            pts, _ = existing(folder, role, info, prior)
            self.assertEqual(len(pts), 18)
            (folder/"201.json.gz").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                existing(folder, role, info, prior)

    def test_counts_are_intersections(self):
        frame = pd.DataFrame(dict(seconds=1, method=["S"+s for s in ORDERS], reference="mix",
                             d_MAE=[0., -1., 1., 1., -1., -1.], d_tail=[-1., 0., -1., 1., 0., -1.]))
        row, = groups("stead", "archive", frame)
        self.assertEqual((row["joint"], row["all_safe"], row["high_better"]), (2, 4, 3))
        with self.assertRaises(ValueError):
            list(groups("stead", "archive", frame.iloc[:5]))

    def test_header_rejects_extra_or_duplicate_members(self):
        cfg = dict(version=111, tag="stead", scale="pilot", fold=0, policy="abcdef", mean=[1.],
                   std=[2.], states=[dict(head=h, j=j, sha256=str(i))
                   for i, (h, j) in enumerate(layout("012").values())])
        validate(cfg, "stead", "pilot", 0, "abcdef")
        cfg["states"].append(cfg["states"][0])
        with self.assertRaises(ValueError):
            validate(cfg, "stead", "pilot", 0, "abcdef")
        cfg["states"].pop()
        cfg["states"][1]["sha256"] = "0"
        with self.assertRaises(ValueError):
            validate(cfg, "stead", "pilot", 0, "abcdef")
