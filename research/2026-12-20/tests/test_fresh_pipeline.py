import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.fresh_fit import token, write
from experiments.fresh_pipeline import commands, preflight, run, sources, validate_outputs
from experiments.manifest import fingerprint
from experiments.replay_identity import file_id


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = Path(self.tmp.name)
        self.a = SimpleNamespace(threads=1, samples=2, scale="smoke", device="cpu",
            tags=["geofon"], host=True, check_only=False, study=p/"source", root=p/"input",
            work=p/"work space")

    def test_cli(self):
        fit, score, serve = commands(self.a, "geofon")
        self.assertEqual([v[2] for v in (fit, score, serve)],
                         ["experiments.fresh_"+s for s in ("fit", "score", "station")])
        self.assertIn("--host", fit)
        self.assertIn("both", fit)
        self.assertIn("--samples", serve)
        for action in (fit, score, serve):
            self.assertEqual(action[:2], [sys.executable, "-m"])
            self.assertIn(str(self.a.work/"checkpoints"), action)
            self.assertNotIn("--primary-only", action)
        self.a.tags *= 2
        with self.assertRaises(ValueError):
            preflight(self.a)

    def test_reject_changed_sources_before_constants(self):
        p = self.a.study
        p.mkdir()
        with (p/"archive_manifest.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=("kind", "relative_path", "size", "sha256"))
            writer.writeheader()
            for name in ("models.py", "common.py"):
                (p/name).write_text("test")
                writer.writerow(dict(kind="implementation", relative_path=name, **fingerprint(p/name)))
        (p/"source_hashes.json").write_text("{}")
        with patch("experiments.fresh_pipeline.constants") as make:
            sources(p, p)
            (p/"common.py").write_text("more")
            with self.assertRaises(ValueError):
                sources(p, p)
            self.assertEqual(make.call_count, 1)

    def test_smoke_same_held_cases_everywhere(self):
        base = self.a.work
        base.mkdir()
        plan = [dict(test=1) for _ in range(5)]
        cfg = dict(tag="geofon", scale="smoke", assignment=plan, protocol=67)
        write(base/"run.json", cfg)
        for k in range(5):
            path = base/f"fold{k}"
            path.mkdir()
            rule = path/"compact.json.gz"
            rule.write_bytes(b"fit")
            write(path/"station.json", dict(run=token(cfg), fold=k, catalogue="geofon",
                  scale="smoke", rule=file_id(rule)))
        z = np.ones((9, 3))
        z[5:] = np.nan
        data = {key: z.copy() for key in "P58 P66 mix pool ordinary eqdgr mixdgr free15".split()}
        np.savez(base/"forecasts_matched.npz", **data)
        self.assertEqual(validate_outputs(base, "geofon", "smoke", plan)["rows"], 5)
        data["free15"][[4, 5]] = z[[5, 4]]
        np.savez(base/"forecasts_matched.npz", **data)
        with self.assertRaises(ValueError):
            validate_outputs(base, "geofon", "smoke", plan)

    def test_no_smoke_tables_and_check_only(self):
        with (patch("experiments.fresh_pipeline.preflight", return_value={"geofon": []}),
              patch("experiments.fresh_pipeline.validate_outputs", return_value={}),
              patch("experiments.fresh_pipeline.subprocess.run") as invoke,
              patch("experiments.fresh_pipeline.screen") as summary,
              patch("builtins.print")):
            self.a.check_only = True
            run(self.a)
            invoke.assert_not_called()
            self.a.check_only = False
            run(self.a)
            self.assertEqual(invoke.call_count, 3)
            summary.assert_not_called()
            self.assertFalse(list(self.a.work.rglob("*.csv")))
