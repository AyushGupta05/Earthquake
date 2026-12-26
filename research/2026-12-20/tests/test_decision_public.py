"""Tests of the check available to readers of the public aggregate files."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from experiments import decision_public as audit


class PublicCheck(TestCase):
    def setUp(self):
        self.base = dict(mae=2, mae_high=4, mae_below=1)
        self.left = dict(mae=2, mae_high=3, mae_below=1.5)
        self.row = dict(method="P248", reference="mix", mae=2, mae_high=3, base=2, base_high=4,
                        below=.5, percent=0, percent_high=-25, delta=0, delta_high=-1, paired="True", helped=1,
                        harmed=2, unchanged=3, survives="False", family_pass="False", leave=.1,
                        leave_high=-.7, family_upper=.2, family_upper_high=-.1)

    def test_overall_tie_allowed_and_high_tie_fails(self):
        check = audit.check_contrast
        self.assertEqual(check(self.row, self.left, self.base, 6), (True, False))
        row = dict(self.row, below=0, mae_high=4, percent_high=0, delta_high=0, paired="False")
        self.assertEqual(check(row, self.base, self.base, 6), (False, False))
        value = 2.000000000000001
        row = dict(self.row, mae=value, delta=value-2, percent=50*(value-2), paired="False")
        self.assertEqual(check(row, dict(self.left, mae=value), self.base, 6), (False, False))

    def test_reject_inconsistent_contrast(self):
        for k, v in (("mae_high", 2.9), ("delta", .001), ("percent_high", 25), ("below", 0), ("paired", "False"),
                     ("leave_high", "nan"), ("harmed", 3), ("survives", "True"), ("family_pass", "True")):
            with self.subTest(key=k), self.assertRaises(ValueError):
                audit.check_contrast(dict(self.row, **{k:v}), self.left, self.base, 6)

    def test_impossible_counts_and_reversed_comparisons(self):
        for bad in (dict(hit=-1, miss=7), dict(hit=7, miss=-1)):
            with self.assertRaises(ValueError):
                audit.require_count(bad, ("hit", "miss"), 6)
        with self.assertRaises(ValueError):
            audit.check_contrast(dict(self.row, helped=-1, harmed=4), self.left, self.base, 6)
        counts = dict(unchanged=3, changed=10, below=0, equal=0, equal_high=0, delta=0)
        a = dict(counts, helped=1, harmed=2, cross_up=1, cross_down=0, delta_high=-1)
        b = dict(counts, helped=2, harmed=1, cross_up=0, cross_down=1, delta_high=1)
        audit.reciprocal(a, b)
        for wrong in (dict(b, helped=1, harmed=2), dict(b, cross_up=2), dict(b, delta_high=-1)):
            with self.assertRaises(ValueError):
                audit.reciprocal(a, wrong)

    def test_counts_imply_direction_and_below_group_change(self):
        with self.assertRaisesRegex(ValueError, "direction"):
            audit.check_contrast(dict(self.row, helped=0, harmed=3), self.left, self.base, 6)
        changed = dict(self.row, cross_up=0, cross_down=0, changed=3)
        fixed = dict(hit=3, false_alarm=2)
        with self.assertRaisesRegex(ValueError, "below-cutoff"):
            audit.crossings(changed, fixed, fixed, 18, 6)
        audit.crossings(dict(changed, changed=4), fixed, fixed, 18, 6)

    def test_opposing_hit_and_false_alarm_changes_must_both_cross(self):
        a, b = dict(hit=2, false_alarm=1), dict(hit=1, false_alarm=2)
        row = dict(cross_up=1, cross_down=1, changed=2, helped=1, harmed=0, below=.5)
        audit.crossings(row, a, b, 6, 3)
        for bad in (dict(row, cross_up=0, cross_down=0), dict(row, helped=2),
                    dict(row, cross_up=2, cross_down=2, changed=4, helped=0, harmed=0)):
            with self.assertRaises(ValueError):
                audit.crossings(bad, a, b, 4, 2)

    def test_duplicate_key(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"support.csv"
            path.write_text("task,seconds\na,1\na,1\n")
            with self.assertRaises(ValueError):
                audit.indexed(path, "task", "seconds")

    def test_seals_require_prior_and_exact_file_hashes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for stage in ("time", "shuffle"):
                folder = root/stage
                folder.mkdir()
                seal = {}
                for task in audit.PUBLIC:
                    f = folder/(task+".json")
                    f.write_text(json.dumps([stage, task]))
                    seal[task] = hashlib.sha256(f.read_bytes()).hexdigest()
                if stage == "shuffle":
                    seal["prior"] = hashlib.sha256((root/"time"/"seal.json").read_bytes()).hexdigest()
                (folder/"seal.json").write_text(json.dumps(seal))
            audit.check_seals(root)
            (root/"time"/"seal.json").write_text(json.dumps({k:hashlib.sha256(
                (root/"time"/(k+".json")).read_bytes()).hexdigest() for k in audit.PUBLIC}, indent=4))
            with self.assertRaises(ValueError):
                audit.check_seals(root)
            (root/"time"/"news.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "time"):
                audit.check_seals(root)
