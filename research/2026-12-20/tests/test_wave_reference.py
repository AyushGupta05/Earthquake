"""Synthetic checks of the fixed reading panel. No evaluation records are loaded."""
from pathlib import Path
import csv
import io
import tempfile
import unittest
from unittest.mock import patch

from experiments import wave_reference as reference

if __package__:
    from . import test_wave_public as fixture
else:
    import test_wave_public as fixture


class Reference(unittest.TestCase):
    def test_complete_method_sets(self):
        a = {"A_X_D", "A_F_D", "A_center_D", "A_ordinary_D", "A_pair_D", "A_shuffled_D",
             "A_F_mae", "A_pair_mae", "N_pair_direct", "N_pair_probe"}
        b = {"B_positive_D", "B_signed_D", "B_positive_direct",
             "B_positive_C", "B_positive_mae", "B_positive_rmse", "B_positive_tilt"}
        self.assertEqual(reference.methods("A"), sorted(a))
        self.assertEqual(reference.methods("B"), sorted(b))

    def test_reading_panel(self):
        files, prior = fixture.documents()
        with tempfile.TemporaryDirectory() as folder, patch.object(reference.audit, "manifests", return_value=prior):
            dest = Path(folder)/"wave"
            dest.mkdir()
            for name, rows in files.items():
                (dest/name).write_bytes(fixture.csv_bytes(rows))
            for route, count in (("A", 150), ("B", 105)):
                result = reference.build(route, Path(folder))
                table = list(csv.DictReader(io.StringIO(result.decode())))
                self.assertEqual(len(table), count)
                self.assertEqual(sum(int(r["primary"]) for r in table), 15)
                self.assertEqual(sum(int(r["overall_held"]) for r in table), count)
                self.assertEqual(sum(int(r["tail_lower"]) for r in table), 0)
                self.assertTrue(all(r["historical"] == r["material"] == r["deleted"] == "0" for r in table))
                self.assertEqual(len({(r["catalogue"], r["seconds"], r["method"]) for r in table}), count)
                self.assertTrue(all(r["miss_change"] == "0" for r in table))
            with self.assertRaises(ValueError):
                reference.build("B", Path(folder), aggregate_b="1"*64)

    def test_one_failure_prevents_a_joint_pass(self):
        files, _ = fixture.documents()
        c = ("chile", 1)
        method = "A_ordinary_D"
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/"wave"
            dest.mkdir()
            for ref in ("pool", "mix", "catExpandedMAE"):
                for r in files["a_chile_pairs.csv"]:
                    if r["method"] == method and r["seconds"] == 1 and r["reference"] == ref:
                        r.update(fixture.pair(method, ref, 0.02 if ref == "mix" else -0.01, 0.15))
            for r in files["a_chile_scores.csv"]:
                if r["method"] == method and r["seconds"] == 1:
                    r.update(miss=7, false_alarm=3)
            for name, rows in files.items():
                (dest/name).write_bytes(fixture.csv_bytes(rows))
            row = next(x for x in reference.rows("A", Path(folder))
                       if x["method"] == method and (x["catalogue"], x["seconds"]) == c)
            self.assertEqual((row["pass_mix"], row["pass_pool"], row["pass_tree"]), ("0", "1", "1"))
            self.assertEqual((row["overall_held"], row["tail_lower"], row["historical"]), (0, 1, 0))
            self.assertEqual((row["miss_change"], row["false_alarm_change"]), (-3, 3))
