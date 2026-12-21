from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from experiments.protected_transfer import check_parent, contrasts, issue, FILES, CUTS
from experiments.replay import median


class Fake:
    adaptive = 1.

    def predict(self, r, end, *other):
        return np.clip(.5*r+.5*end, r, end)


def model_dict():
    ops = {k+s: Fake() for k in FILES.values() for s in ("", "_locked")}
    ops["constant"] = .5
    return {k: ops for k in (1, 3, 5)}


class TransferTest(unittest.TestCase):
    def test_protected(self):
        x = np.repeat(np.array([-.25, .1, 3.92, 4.3, 4.94, 5., 6.])[:, None], 3, axis=1)
        y = x+np.array([-.2, .2, 1.])
        out, log = issue(model_dict(), x, y)
        self.assertEqual(len(out), 19)
        self.assertEqual(log.single.max(), 0.)
        for name, q in out.items():
            self.assertTrue(np.all((q >= x) & (q <= np.maximum(x, 5.))))
            if name.endswith("_locked"):
                for t in CUTS:
                    np.testing.assert_array_equal(q >= t, x >= t)
        np.testing.assert_allclose(out["cap25"][1], [.1, .3, .35])
        np.testing.assert_allclose(out["cap25_half"][1], [.1, .2, .225])
        np.testing.assert_allclose(out["quarter"][1], [.1, .15, .35])
        with self.assertRaises(ValueError):
            issue(model_dict(), x, y[:, :2])

    def test_predicate(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            z = np.ones((2, 3, 101))
            np.savez(dest/"test_heads.npz", mix=z, data="a", model="b")
            df = pd.DataFrame(dict(seconds=[1, 3, 5], region="sc", fold=1, data="a", model="b",
                                   n=2, max_replay=0.))
            df.to_csv(dest/"test_checks.csv", index=False)
            x = {"mix": median(z)}
            check_parent(dest, dest, "a", "b", "test", x, "sc", 1)
            with self.assertRaises(ValueError):
                check_parent(dest, dest, "a", "c", "test", x, "sc", 1)
            x["mix"][0, 0] += .1
            with self.assertRaises(AssertionError):
                check_parent(dest, dest, "a", "b", "test", x, "sc", 1)

    def test_weighted_comparison(self):
        from unittest.mock import patch

        meta = {"mag": np.array([2., 5.]), "weight": np.array([3., 1.])}
        mask = dict(all=np.array([True, True]), clean=np.array([True, False]))
        ref = np.array([[1., 1., 1.], [4., 4., 4.]])
        pred = ref+np.array([[-1.], [.5]])
        with patch("experiments.protected_transfer.masks", return_value=mask):
            table = pd.DataFrame(contrasts(meta, dict(P108=pred, half=ref,
                                                       adaptive=pred, adaptive_flat=ref)))
        self.assertEqual(len(table), 24)
        bulk = table[table.population == "all"]
        self.assertTrue((bulk.all_d == .625).all() and (bulk.high_d == -.5).all())
        self.assertFalse(bulk.point_pass.any())
        self.assertTrue(table[table.population == "clean"].point_pass.isna().all())
