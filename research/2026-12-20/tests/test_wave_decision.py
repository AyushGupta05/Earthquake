"""Boundary and completeness tests for the fixed development decision."""
from copy import deepcopy
import unittest

from experiments import wave_decision as dec, wave_score as ds


def mock_case(route, tag):
    rows, shifts = ds.comparisons(route)
    models = set(k for pair in rows for k in pair)
    pairs = [dict(method=k, reference=r, passed=1, material=1, robust=1, protected_2pct=1,
                  delta=-.001, gain=.06) for k, r in rows]
    stats = [dict(method=m, overall=.1, tail=.4, miss=1, false_alarm=3) for m in models]
    change = [dict(**dict(zip(dec.SHIFT_KEY, keys, strict=True)), nondecreasing=1,
                   growth_2pt=1, gain_shift_lo=.03) for keys in shifts]
    check = dict(n=20, high=5, folds=5, comparisons=len(rows), methods=len(models),
                 contrasts=len(shifts), changed_signs=0)
    support = dict(n=20, high=5, high_sequences=3, draws=2000, seed=28310+list(dec.wd.SPLITS).index(tag))
    return dict(scores=stats, pairs=pairs, scarcity=change, checks=[check], support=[support])


def passing(route):
    return [dec.case(route, tag, sec, mock_case(route, tag)) for tag in dec.wd.SPLITS for sec in dec.TIMES]


class TestDecisions(unittest.TestCase):
    def test_one_failure_disqualifies(self):
        for route in ("A", "B"):
            rows = passing(route)
            result = dec.screen(rows, route)
            self.assertEqual(result["decision"], "replication_only")
            rows[-1]["historical"] = 0
            self.assertEqual(dec.screen(rows, route)["decision"],
                             "switch_to_B" if route == "A" else "stop_models")
            with self.assertRaises(ValueError):
                dec.screen(rows[:-1], route)
            with self.assertRaises(ValueError):
                dec.screen(rows[:-1]+[rows[0]], route)

    def test_strict_count_and_breadth(self):
        original = passing("A")
        for key, limit in (("matched", 9), ("material", 10), ("D_stable", 6)):
            rows = deepcopy(original)
            for row in rows[limit:]:
                row[key] = 0
            self.assertEqual(dec.screen(rows, "A")["advance"], 1)
            rows[limit-1][key] = 0
            self.assertEqual(dec.screen(rows, "A")["advance"], 0)
        for key in ("representation", "D_signal"):
            rows = deepcopy(original)
            for row in rows[9:]:
                row[key] = 0
            self.assertEqual(dec.screen(rows, "A")["advance"], 0)
            rows[8][key], rows[9][key] = 0, 1
            self.assertEqual(dec.screen(rows, "A")["advance"], 1)

    def test_joint_comparator_and_non_rescue(self):
        panel = mock_case("A", "chile")
        for row in panel["pairs"]:
            if row["method"] == ds.MAIN["A"] and row["reference"] == "A_ordinary_D":
                row.update(passed=0, protected_2pct=0)
        result = dec.case("A", "chile", 1, panel)
        self.assertEqual(result["D_signal"], 0)
        self.assertEqual(result["representation"], 0)
        self.assertEqual(result["historical"], 1)
        self.assertEqual(result["scarcity_trend"], 1)
        rows = passing("A")
        for row in rows:
            row["D_signal"] = 0
            row["D_stable"] = 0
        score = dec.screen(rows, "A")
        self.assertEqual(score["scarcity_qualifies"], 1)
        self.assertEqual(score["advance"], 0)

    def test_scarcity_checks(self):
        panel = mock_case("A", "stead")
        lower = next(r for r in panel["scarcity"] if r["thin_method"] == "pilot_quarter_pair"
                     and r["full_reference"] == "pilot_full_shuffled")
        lower["gain_shift_lo"] = 0.
        row = dec.case("A", "stead", 1, panel)
        self.assertEqual(row["scarcity_lower"], 0)
        self.assertEqual(row["scarcity_trend"], 1)
        lower["growth_2pt"] = 0
        self.assertEqual(dec.case("A", "stead", 1, panel)["scarcity_trend"], 0)
        panel["checks"][0]["changed_signs"] = 1
        with self.assertRaises(ArithmeticError):
            dec.case("A", "stead", 1, panel)


if __name__ == "__main__":
    unittest.main()
