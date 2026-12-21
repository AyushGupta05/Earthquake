import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import five_panel
from experiments.five_panel import batches, file_id, panel


class TestPanel(unittest.TestCase):
    def test_only_the_documented_guard_change(self):
        old = {"program": {"bin_repair.py": five_panel.BEFORE}, "tag": "stead"}
        new = {"program": {"bin_repair.py": five_panel.AFTER}, "tag": "stead"}
        self.assertTrue(five_panel.compatible(new, new))
        self.assertTrue(five_panel.compatible(old, new))
        self.assertFalse(five_panel.compatible(new, old))
        self.assertFalse(five_panel.compatible(old, {**new, "tag": "geofon"}))
        self.assertFalse(five_panel.compatible(old, {"program": {"bin_repair.py": "other"}}))

    def test_only_calibration_rows(self):
        ix = np.array([10, 13, 18, 19, 21, 23])
        for total, expected in ((6, 2), (7, 3), (10, 4)):
            rows = list(batches(ix, total, 4))
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(rows[1][1]), expected)
            self.assertEqual(rows[1][1][-1], 23)
            ids = np.concatenate([v[:s.stop-s.start] for s, v in rows])
            np.testing.assert_array_equal(ids, ix)
        for total, size in ((4, 2), (10, 0)):
            with self.assertRaises(ValueError):
                list(batches(ix, total, size))

    def test_panel_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            role = SimpleNamespace(testfold=0, panel=np.array([0, 3, 4]))
            x = np.arange(9).reshape(3, 3)
            np.savez(d/"f0.npz", ix=role.panel, m=x, u=x+1, v=x+2)
            info = dict(run="id", source=file_id(Path(five_panel.__file__)),
                        sha256=file_id(d/"f0.npz"), fold=0)
            (d/"f0.json").write_text(json.dumps(info))
            np.testing.assert_array_equal(panel(d, "id", role)[0][2], x+2)
            with self.assertRaises(ValueError):
                panel(d, "other", role)
            role.panel[1] = 5
            with self.assertRaises(AssertionError):
                panel(d, "id", role)
            (d/"f0.npz").write_bytes(b"mismatch")
            with self.assertRaises(ValueError):
                panel(d, "id", role)
