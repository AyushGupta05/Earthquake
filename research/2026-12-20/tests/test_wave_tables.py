"""Exercise the reading tables with complete synthetic route releases only."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments import wave_tables as wt

if __package__:
    from . import test_wave_public as fixture
else:
    import test_wave_public as fixture


class Tables(unittest.TestCase):
    def test_formatting_preserves_direction(self):
        for value in (1e-11, 9.2e-6, 7.5e-4, .237, 1.7):
            for view in (wt.pct, wt.fmt):
                self.assertGreater(float(view(value)), 0.)
                self.assertLess(float(view(-value)), 0.)
        self.assertEqual(wt.pct(.03), "+3.00")
        self.assertEqual(wt.fmt(0), "0")
        self.assertEqual(wt.pct(float("nan")), "—")
        self.assertEqual(wt.interval({"x_lo": -1.e-4, "x_hi": 0.002}, "x", wt.pct),
                         "[-0.01, +0.20]")
        self.assertEqual(wt.losses({"overall": .17, "tail": .32}), "0.17000 / 0.32000")
        with self.assertRaises(ValueError):
            wt.flag(2)
        with self.assertRaises(ValueError):
            wt.md(["bad"], [("a", "b")])

    def test_public_audit_then_render(self):
        files, prior = fixture.documents()
        with tempfile.TemporaryDirectory() as folder, patch.object(wt.audit, "manifests", return_value=prior):
            dest = Path(folder)/"wave"
            dest.mkdir()
            for name, rows in files.items():
                (dest/name).write_bytes(fixture.csv_bytes(rows))
            for route in ("A", "B"):
                digest = wt.audit.fingerprint(wt.audit.output_files(route), dest)
                report = wt.build(route, root=Path(folder))
                self.assertIn(digest, report)
                self.assertIn("0/15", report)
                self.assertNotIn("nan", report)
                self.assertIn(wt.STATUS["switch_to_B" if route == "A" else "stop_models"], report)
                self.assertEqual("Paired versus shuffled" in report, route == "A")
                self.assertEqual("Positive D versus Signed D" in report, route == "B")
                grids = [block for block in report.split("\n\n") if block.startswith("| Catalogue | s |")]
                self.assertEqual(len(grids), 18 if route == "A" else 9)
                for block in grids:
                    fields = [line.split(" | ") for line in block.splitlines()]
                    self.assertEqual(len({len(r) for r in fields}), 1)
                    self.assertEqual([r[:2] for r in fields[2:]],
                                     [["| "+wt.NAMES[t], str(s)] for t, s in wt.CASES])
            with self.assertRaisesRegex(ValueError, "Changed A result files"):
                wt.build("A", root=Path(folder), aggregate_a="0"*64)
            damaged = files["a_chile_scores.csv"]
            damaged[0]["miss"] = 0
            (dest/"a_chile_scores.csv").write_bytes(fixture.csv_bytes(damaged))
            with self.assertRaises(ValueError):
                wt.build("B", root=Path(folder))

    def test_tables_retain_selected_denominators(self):
        files, prior = fixture.documents()
        d = fixture.run(files, prior, "A")["A"]
        c = "chile", 1
        subset = {(r["tag"], r["seconds"], r["method"]): r for r in files["a_chile_scores.csv"]}
        support = {c: files["a_chile_support.csv"][0]}
        view = wt.Tables("A", d, {c[0]: {"support": support, "scores": subset}}, {})
        view.score(c, view.name).update(miss=3, false_alarm=8)
        self.assertEqual(view.alarms(c), [10, 90, 10, 3, "-7", 0, 8, "+8"])
