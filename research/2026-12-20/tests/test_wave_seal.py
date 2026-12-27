"""Score only an authenticated complete panel. Test decisions on artificial rows."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import numpy as np

from experiments import wave_design as wd, wave_seal as seal
from experiments import wave_store as ws, wave_score as score
from experiments.local_fit import digest_array
from experiments.replay_identity import file_id


def toy(route, seed=110):
    """A synthetic panel containing every comparator name, with no study inputs."""
    rng = np.random.default_rng(seed)
    y = np.tile([3., 6., 4., 1., 5., 7., 5.], 10)
    fold = np.repeat(np.arange(5), 14)
    data = y, 5., fold, np.arange(len(y)), np.arange(len(y))//2, y != 1.
    names = set(seal.OLD)
    for stage in (("A",) if route == "A" else ("A", "B")):
        for lane in seal.lanes(stage, 1):
            if "_fit_" in lane or lane.startswith("embed_"):
                continue
            fields = seal.outputs(lane)
            for key in fields:
                names.add(lane if key == "pilot" else lane+"_"+key)
            if "mae" in fields:
                names.add(lane+"_D")
            if "repeat" in fields:
                names.add(lane+"_C")
    return data, {key: y+rng.normal(size=len(y)) for key in sorted(names)}


class TestSeals(unittest.TestCase):
    def test_panel_size_and_comparators(self):
        for route, jobs in (("A", 102), ("B", 8)):
            self.assertEqual(sum(len(list(seal.lanes(route, s))) for s in (1, 3, 5)), jobs)
            data, pts = toy(route)
            args, shifts = score.comparisons(route)
            self.assertEqual(len(args), len(set(args)))
            self.assertTrue(all(i in pts and j in pts for i, j in args))
            self.assertEqual(len(shifts), 10 if route == "A" else 0)
            result = score.evaluate_case(data, pts, route, "chile")
            self.assertEqual(result["checks"][0]["changed_signs"], 0)
            self.assertEqual(len(result["pairs"]), len(args))
            for ref in (*score.references(route), *score.matched(route), *seal.REFERENCES):
                self.assertIn((score.MAIN[route], ref), args)

    def test_forecast_identity_and_means(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            rows = np.array([1, 6, 8, 10])
            who = dict(lane="A_pair", hashes=["", "", "", digest_array(rows)])
            arr = {k: np.full(len(rows), float(i+1)) for i, k in enumerate(seal.outputs("A_pair"))}
            ws.save(p, who, arr, {}, time.monotonic())
            pts, _ = score.unpack(p, rows, "A_pair")
            np.testing.assert_array_equal(pts["A_pair_D"], 7./3.)
            np.testing.assert_array_equal(pts["A_pair_C"], 2.)
            with self.assertRaises(ValueError):
                score.unpack(p, rows[::-1], "A_pair")
            with self.assertRaises(ValueError):
                score.unpack(p, rows, "A_shuffled")
            with self.assertRaises(ValueError):
                ws.load(p, dict(who, lane="other"))
            with (p/"arrays.npz").open("ab") as f:
                f.write(b"altered")
            with self.assertRaises(ValueError):
                score.unpack(p, rows, "A_pair")

    def test_seal_completeness(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/"seal_a.csv"
            items = [["tag", "fold", "seconds", "route"]]
            items.extend([[tag, f, sec, "A"] for tag in wd.SPLITS for f in range(5)
                          for sec in (1, 3, 5)])
            with p.open("w") as f:
                csv.writer(f).writerows(items)
            self.assertEqual(len(score.locks(root, "A", file_id(p))), 75)
            with self.assertRaises(ValueError):
                score.locks(root, "A", "0"*64)
            items[-1] = items[-2]
            with p.open("w") as f:
                csv.writer(f).writerows(items)
            with self.assertRaises(ValueError):
                score.locks(root, "A", file_id(p))

    def test_target_binding(self):
        data, _ = toy("A")
        y, threshold, fold, event, seq, clean = data
        expected = seal.target_binding(*data)
        for changed in ((y[::-1], threshold, fold, event, seq, clean),
                        (y, threshold+.1, fold, event, seq, clean),
                        (y, threshold, fold, event[::-1], seq, clean),
                        (y, threshold, fold, event, seq, ~clean)):
            self.assertNotEqual(expected, seal.target_binding(*changed))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"modified.json"
            path.write_text("{}")
            with self.assertRaises(ValueError):
                seal.input_inventory(path)

    def test_pairing_mismatch_rejected(self):
        from types import SimpleNamespace
        z = np.arange(18)
        data = SimpleNamespace(event=z//3, seq=z//3, station=z%3, y=z*0.+5., threshold=5.)
        s = wd.Sample(0, "half", z, z[:0], z[:0], np.empty(0), z//6)
        plan = wd.plan(data, s)
        grouping = {}
        for name, order in (("center", 2), ("distance", 3)):
            actual = seal.support.audit_plan(data, s, [plan[k, order] for k in range(3)])
            grouping[0, "half", name] = {k: str(v) for k, v in actual.items()}
        stub = SimpleNamespace(samples={"half": s}, data=data, f=0, plans={"half": plan},
                               source=SimpleNamespace(pairing=grouping))
        seal.Fold.check_pairs(stub)
        grouping[0, "half", "center"]["assignment"] = "wrong"
        with self.assertRaises(ValueError):
            seal.Fold.check_pairs(stub)

    def test_required_counts(self):
        s = wd.Sample(0, "full", np.arange(6), np.arange(6, 9), np.arange(9, 15), np.ones(3),
                      np.repeat(np.arange(3), 2))
        z = np.zeros((15, 4))
        seal.check_rows("embed_full_pair", {"z": z}, s)
        with self.assertRaises(ValueError):
            seal.check_rows("embed_full_pair", {"z": z[:-1]}, s)
        with self.assertRaises(ValueError):
            seal.check_rows("pilot_full_pair", {"pilot": np.zeros(6, dtype="f4")}, s)
        self.assertEqual(len(seal.model_files("A_X", 0, 1)), 4)
        self.assertEqual(len(seal.model_files("A_X", 1, 1)), 2)
        self.assertEqual(len(seal.model_files("B_fit_signed", 0, 1)), 3)
        self.assertEqual(len(seal.model_files("N_pair", 0, 1)), 1)


if __name__ == "__main__":
    unittest.main()
