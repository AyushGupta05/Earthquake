from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments import decision_shift as s


def table():
    rng = np.random.default_rng(295)
    x = rng.normal(size=(1360, 7)).astype("f4")
    y = 2.*x[:, 0]+rng.normal(size=len(x))
    train = np.arange(700)
    y[710], y[715] = y[train].max()+100., y[train].min()-100.
    return s.data.Table("metro", "time", np.arange(len(x)), x, y, np.arange(len(x))//10,
                        train, np.arange(700, 1200), np.arange(1200, len(x)),
                        np.quantile(y[train], .99))


class Transfer(unittest.TestCase):
    def test_inputs(self):
        a = table()
        b = replace(a, y=a.y.copy())
        b.y[b.test] = np.nan
        self.assertEqual(a.pins(), b.pins())
        for u, v in zip(s.inputs(a), s.inputs(b), strict=True):
            np.testing.assert_array_equal(u, v)

    def test_separation(self):
        with patch.object(s.store, "seal", side_effect=RuntimeError), \
                patch.object(s.data, "load") as loading:
            with self.assertRaises(RuntimeError):
                s.run("shuffle", "news")
            loading.assert_not_called()

    def test_restore(self):
        scale = s.forest.Scale(77., 70., 561.)
        v = np.array([100.321, 561., 755.])
        z = scale.shift(scale.units(v))
        np.testing.assert_array_equal(s.exact_restore(scale, z, {"u":z}, {"u":v}), v)

    def test_synthetic_predictions(self):
        a = table()
        old = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with threadpool_limits(limits=1):
                panel, out, info = s.construct(*s.inputs(a))
        finally:
            torch.set_num_threads(old)
        self.assertEqual(set(out), {*s.controls.POINTS, "leafMedian"})
        self.assertGreaterEqual(info["clipped"], 2)
        self.assertEqual(len(info["selection"]), 5)
        self.assertEqual(info["projection"]["method"], "P248")
        self.assertTrue(all(v.shape == a.test.shape for v in out.values()))
        self.assertTrue(np.isfinite(list(out.values())).all())
        np.testing.assert_array_equal(panel.cal_y, a.y[a.cal])
        np.testing.assert_array_equal(out["anchor"], panel.held[0])
        json.dumps(info, default=s.store.clean, allow_nan=False)
        self.assertTrue(np.isin(out["leafMedian"], a.y[a.fit]).all())
