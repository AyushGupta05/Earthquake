"""Test the offline bundle on synthetic releases with no local data dependencies."""
from contextlib import contextmanager
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from experiments import wave_bundle as b

if __package__:
    from . import test_wave_public as fixture
else:
    import test_wave_public as fixture


@contextmanager
def synthetic():
    data, prior = fixture.documents()
    pins = {}
    with TemporaryDirectory() as key, patch.object(b.audit, "manifests", return_value=prior):
        root = Path(key)
        for name in b.inventory("AB"):
            dest = root/name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(b"synthetic\n")
        rows = root/"results"/"wave"
        for name, items in data.items():
            (rows/name).write_bytes(fixture.csv_bytes(items))
        (rows/"splits.csv").write_bytes(fixture.csv_bytes([
            dict(tag=tag, fold=f, budget=budget, e_rows=5, p_rows=3)
            for tag in b.audit.CUT for f in b.audit.FOLD for budget in b.audit.SIZES]))
        for r in ("a", "b"):
            route = r.upper()
            pins["seal_"+r] = b.sha256((rows/f"seal_{r}.csv").read_bytes()).hexdigest()
            pins["aggregate_"+r] = b.audit.fingerprint(b.audit.output_files(route), rows)
            replay, recheck, stress = [], [], []
            _, pairs, shifts = b.audit.panel(route)
            refs = (b.audit.HIST | b.audit.matched(route) | b.audit.representations(route)
                    | {b.audit.RMSE, "A_X_D", "A_center_D" if r == "a" else "A_pair_D"})
            for q in data[f"seal_{r}.csv"]:
                reused = 40 if r == "a" and (q["fold"] or q["seconds"] != 1) else 0
                width = 105*23+48*28 if r == "a" else 8*28
                replay.append(dict(**q, features=width, reused=reused, forecasts=(820 if r == "a" else 200)-reused))
            for tag, sec in b.tables.CASES:
                c = dict(route=route, tag=tag, seconds=sec, n=100, high=10, high_sequences=2)
                recheck.append(dict(**c, sequences=10, draws=2000, empty_draws=0, pairs=len(pairs), shifts=len(shifts),
                                    exact_checks=10+12*len(pairs)+6*len(shifts), interval_checks=4*(len(pairs)+len(shifts)),
                                    omissions=10*len(pairs), rate_checks=3*len(pairs), max_point_error=0.,
                                    max_interval_error=0., max_omission_error=0.))
                for ref in sorted(refs):
                    stress.append(dict(**c, method=b.audit.MAIN[route], reference=ref, seq_improved=0,
                                       delta=0., delta_tail=0., seq_tied=2, seq_worse=0, original_both=0, original_high_ok=0,
                                       original_overall_ok=1, stress_both=0, stress_high_ok=0, stress_overall_ok=1,
                                       original_odds_floor="", stress_odds_floor="",
                                       repaired_misses=0, new_misses=0, repaired_false=0, new_false=0))
            for key, items in (("replay", replay), ("resample", recheck), ("stress", stress)):
                (rows/f"{key}_{r}.csv").write_bytes(fixture.csv_bytes(items))
            ref = list(b.reference.rows(route, root/"results"))
            (rows/f"reference_{r}.csv").write_bytes(b.reference.encode(ref))
        (rows/"favorable.csv").write_bytes(fixture.csv_bytes([
            dict(tag=k, seconds=t, readout=m, sequences=10, high_sequences=2,
                 high_minimum=1.8, high_possible_125=0, both_minimum="inf", both_possible_125=0,
                 nonempty=2000, ordinary_count=0, shuffled_count=0, intersection_upper=0)
            for k, t in b.tables.CASES for m in b.audit.TRACK]))
        missing = {name: "na" for name in
                   ("x_overall", "x_tail", "f_overall", "f_tail", "delta", "delta_tail", "gain", "best_delta",
                    "best_delta_tail", "worst_delta", "worst_delta_tail", "passed", "material", "robust")}
        (rows/"phase.csv").write_bytes(fixture.csv_bytes([
            dict(tag=k, seconds=t, subset=s, head=m, inside_n=0, inside_high=0, later_n=0, later_high=0,
                 unknown_n=100, unknown_high=10, n=100*int(s == "all"), high=10*int(s == "all"),
                 high_events=4*int(s == "all"), high_sequences=2*int(s == "all"), status="insufficient", **missing)
            for k, t in b.tables.CASES for s in ("all", "later5", "inside") for m in ("D", "mae")]))
        yield root, pins


class Bundle(unittest.TestCase):
    def test_round_trip(self):
        with synthetic() as (root, pins):
            (root/"private.csv").write_bytes(b"unlisted\n")
            payload = b.make(root, "B", "f"*40, pins)
            a, z = root/"a.zip", root/"b.zip"
            self.assertEqual(b.pack(payload, a), b.pack(payload, z))
            with self.assertRaises(FileExistsError):
                b.pack(payload, a)
            with ZipFile(a) as archive:
                self.assertEqual(set(archive.namelist()), {"earthquake-study/"+k for k in payload})
                archive.extractall(root)
            extracted = root/"earthquake-study"
            n, summary = b.check(extracted)
            self.assertEqual(n, len(b.inventory("AB"))+3)
            self.assertFalse((extracted/"private.csv").exists())
            self.assertEqual(summary["B"]["decision"], "stop_models")
            items = list(csv.DictReader(StringIO((extracted/"overview.csv").read_text())))
            self.assertEqual(len(items), 30)
            self.assertEqual([q["D_signal"] for q in items], ["0"]*15+[""]*15)
            for field in ("tree", "mix", "pool", "primary"):
                self.assertTrue(all(float(q[field+"_tail"]) == 1. for q in items))
            (extracted/"overview.csv").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "overview.csv"):
                b.check(extracted)

    def test_reading_table_must_match_release(self):
        with synthetic() as (root, pins):
            (root/"results"/"wave"/"reference_a.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Different control table"):
                b.make(root, "B", "f"*40, pins)

    def test_pin_and_privacy_checks(self):
        with synthetic() as (root, pins):
            a = {k: v for k, v in pins.items() if k.endswith("_a")}
            payload = b.make(root, "A", "1"*40, a)
            self.assertEqual(len(payload["overview.csv"].splitlines()), 16)
            self.assertNotIn("results/wave/b_cells.csv", payload)
            for changed in ({}, dict(a, seal_a="a"*64), dict(a, aggregate_a="a"*64)):
                with self.assertRaises(ValueError):
                    b.make(root, "A", "1"*40, changed)
            with self.assertRaises(ValueError):
                b.make(root, "A", "short", a)
            (root/"artifacts"/"hidden-links.pdf").write_bytes(b"/"+b"Users"+b"/someone/local")
            with self.assertRaisesRegex(ValueError, "Unexpected content"):
                b.make(root, "A", "1"*40, a)

    def test_incomplete_or_contradictory_diagnostics(self):
        with synthetic() as (root, _):
            results = root/"results"
            for table, key in (("resample", "omissions"), ("stress", "seq_tied"),
                               ("stress", "new_false"), ("replay", "features"), ("replay", "forecasts")):
                path = results/"wave"/f"{table}_a.csv"
                original = path.read_bytes()
                items = list(csv.DictReader(StringIO(original.decode())))
                idx = next(i for i, q in enumerate(items) if q.get("reference", b.audit.TREE) == b.audit.TREE)
                items[idx][key] = str(int(items[idx][key])+1)
                path.write_bytes(fixture.csv_bytes(items))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    b.supplement(results, "A")
                path.write_bytes(original)

    def test_tampered_favorable_mix(self):
        with synthetic() as (root, _):
            path = root/"results"/"wave"/"favorable.csv"
            rows = list(csv.DictReader(StringIO(path.read_text())))
            for change in (dict(high_minimum="nan"), dict(both_minimum=1.7), dict(high_possible_125=1),
                           dict(ordinary_count=1), dict(intersection_upper=1), dict(nonempty=1999)):
                with self.subTest(**change), patch.dict(rows[0], change), self.assertRaises(ValueError):
                    path.write_bytes(fixture.csv_bytes(rows))
                    b.supplement(root/"results", "A")

    def test_phase_coverage(self):
        with synthetic() as (root, _):
            path = root/"results"/"wave"/"phase.csv"
            rows = list(csv.DictReader(StringIO(path.read_text())))
            for change in (dict(high_sequences=4), dict(unknown_high=8), dict(gain=0), dict(n=95)):
                with self.subTest(**change), patch.dict(rows[0], change), self.assertRaises(ValueError):
                    path.write_bytes(fixture.csv_bytes(rows))
                    b.supplement(root/"results", "A")

    def test_floors_follow_strict_tail_condition(self):
        with synthetic() as (root, _):
            file = root/"results"/"wave"/"stress_a.csv"
            items = list(csv.DictReader(StringIO(file.read_text())))
            refs = {q["reference"] for q in items}
            first = items[0]
            first.update(original_high_ok="1", original_both="1", original_odds_floor="0.5")
            file.write_bytes(fixture.csv_bytes(items))
            b.stress_table(file, refs)
            for change in (dict(original_odds_floor=""), dict(original_odds_floor="1.1"),
                           dict(stress_odds_floor="0.7"), dict(method=""), dict(original_odds_floor="nan"),
                           dict(stress_odds_floor="0.1", stress_high_ok="1", stress_both="1")):
                with self.subTest(**change), patch.dict(first, change), self.assertRaises(ValueError):
                    file.write_bytes(fixture.csv_bytes(items))
                    b.stress_table(file, refs)
