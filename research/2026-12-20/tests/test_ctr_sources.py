import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from experiments import ctr_sources as panel


def spec(source=999, ignore=""):
    return SimpleNamespace(source=source, target="y", ignore=ignore, dataset="task")


class SourceTests(unittest.TestCase):
    def test_no_role_leakage(self):
        raw = pd.DataFrame({"ignored": [4, 8, 1], "y": [1., 3., 5.],
                            "signal": [8., 9., 8.], "other": [1., 3., 5.]})
        data, _ = panel.transform(raw, spec(ignore="ignored|other"))
        self.assertEqual(list(data), ["target", "x0"])
        np.testing.assert_array_equal(data.x0, raw.signal)
        with self.assertRaisesRegex(ValueError, "copied target"):
            panel.transform(raw, spec(ignore="ignored"))

    def test_preserve_repeats_except_sarcos(self):
        raw = pd.DataFrame({"y": [1, 1, 2, 3], "x": [7, 7, 7, 9]})
        a, n = panel.transform(raw, spec(44976))
        self.assertEqual((len(a), n), (3, 1))
        _, labels = panel.split(a[["x0"]], k=2)
        self.assertEqual(labels[0], labels[1])
        b, n = panel.transform(raw, spec())
        self.assertEqual((len(b), n), (4, 0))

    def test_discard_all_component_powers(self):
        coords = {f"{k}{i}": [i, i+1] for k in "xy" for i in range(1, 17)}
        data = pd.DataFrame(dict(coords, energy14=[0., 1.], y=[3., 9.]))
        a, _ = panel.transform(data, spec(44975, "energy14"))
        self.assertEqual(a.shape, (2, 33))
        with self.assertRaisesRegex(ValueError, "coordinates"):
            panel.transform(data, spec(44975))

    def test_heldout_outcomes_cannot_change_subsample_or_features(self):
        n = panel.LIMIT + 111
        data = pd.DataFrame({"y": np.arange(n) + .25, "number": np.arange(n),
                             "kind": pd.Categorical(np.arange(n) % 8)})
        changed = data.assign(y=data.y[::-1].to_numpy())
        a, _ = panel.transform(data, spec())
        b, _ = panel.transform(changed, spec())
        self.assertEqual(a.shape, (panel.LIMIT, 10))
        np.testing.assert_array_equal(a.iloc[:, 1:], b.iloc[:, 1:])
        self.assertTrue(np.all(np.diff(a.x0) > 0))
        np.testing.assert_array_equal(a.target, a.x0 + .25)

    def test_missingness_and_unused_levels(self):
        d = pd.DataFrame({"first": [np.nan, 0., 3., 3.],
                          "second": pd.Categorical(["x", "x", None, "y"], categories=["y", "x", "z"])})
        x = panel.predictors(d)
        self.assertEqual(x.shape, (4, 5))
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(np.array_equal(x[0], x[1]))
        np.testing.assert_array_equal(x[:, 2:].sum(1), np.ones(4))

    def test_checksum_before_read(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "123.pq"
            path.write_bytes(b"abc")
            info = spec(123)
            info.bytes = 3
            info.sha256 = hashlib.sha256(b"abc").hexdigest()
            panel.check_file(path, info)
            path.write_bytes(b"xyz")
            with self.assertRaisesRegex(ValueError, "version"):
                panel.fetch(Path(root), info, False)
