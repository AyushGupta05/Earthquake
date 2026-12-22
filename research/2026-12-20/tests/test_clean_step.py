import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import clean_step as cs, clean_replay as cr
from experiments.grid_model import HEADS
from experiments.survival_tree import COL


class Clean(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(276)
        self.n = n = 120
        self.data = ({key:rng.dirichlet(np.ones(101), n) for key in HEADS},
                     rng.normal(size=(n, 6)), rng.normal(size=(n, 32)))
        self.source = cr.inputs(self.data, 6., slice(None))
        self.params = dict(plan=(0, 1, .5), grid=100., t=6., scale=.2,
                           coef=np.zeros(12).tolist(), tree=None)
        self.model = {v:dict(decision=self.params, alpha=dict(nominal=1., P264_direct=0.))
                      for v in cs.MODES}

    def test_feature(self):
        x = self.source[-1]["P15"].copy()
        for mode in cs.MODES:
            matrix = cs.modified(self.source, mode, 6.)[-1]["P15"]
            keep = np.arange(x.shape[1]) != COL
            np.testing.assert_array_equal(matrix[:, keep], x[:, keep])
            if mode == "omit":
                np.testing.assert_array_equal(matrix[:, COL], 0.)
        np.testing.assert_array_equal(self.source[-1]["P15"], x)

    def test_rule(self):
        op = cs.Bundle.decode(self.model, 6.)
        pred = op.predict(*self.source)
        self.assertEqual(set(pred), set(cr.NAMES))
        np.testing.assert_array_equal(pred["omit_P264_direct"], pred[cs.PRIMARY])
        np.testing.assert_allclose(pred["old_nominal"], pred["old_P248_plain"], atol=1.e-12)
        out = {v:np.zeros((self.n, 3)) for v in cr.NAMES}
        ids = np.arange(self.n)[::-1]
        self.assertLess(cr.issue(self.data, op, 0, ids, 1, out), 1.e-9)
        for v in cr.NAMES:
            np.testing.assert_array_equal(pred[v], out[v][ids, 1])
        self.model["omit"]["alpha"]["nominal"] = -1.
        with self.assertRaises(ValueError):
            cs.Bundle.decode(self.model, 6.)

    def test_fit(self):
        ids = np.arange(self.n)
        y = np.linspace(1., 7., self.n)
        with threadpool_limits(limits=1):
            codes, logs = cs.fit(self.source, y, ids, ids//2, np.ones(self.n), 6.)
        self.assertEqual(len(logs), 8)
        self.assertEqual(set(cs.Bundle.decode(codes, 6.).predict(*self.source)), set(cr.NAMES))

    def test_path_counts(self):
        rng = np.random.default_rng(280)
        meta = dict(features=9, root=[0, 5], base=0., nodes=[
            [8, .5, 1, 2], [0, .4, 3, 4], [-1, 1., 0, 0], [-1, 0., 0, 0],
            [-1, .5, 0, 0], [2, .1, 6, 7], [-1, 0., 0, 0], [-1, 1., 0, 0]])
        tree = cs.Forest(meta)
        a, b = rng.random((2, 100, 9))
        a[:4] = .5
        b[:4] = .51
        x, y = cr.branches(tree, a, b)
        want = [cs.sv.switches(tree, p, q) for p, q in zip(a, b, strict=True)]
        np.testing.assert_array_equal(np.column_stack([x, y]), want)
        op = cs.Bundle.decode(self.model, 6.)
        stats = cr.diagnostic(self.data, self.data, op, 3, 18)
        self.assertTrue(all(v["maximum"] == v["trees_cut"] == 0 and v["n"] == 15 for v in stats))

    def test_assembly(self):
        heads, sta, spec = self.data
        role = SimpleNamespace(output=lambda:np.arange(self.n))
        with patch.object(cr.solo, "retrieve", return_value=[(0, self.n, heads, sta, spec)]):
            result, _, _ = cr.single(None, role, 5)
        for key in HEADS:
            np.testing.assert_array_equal(result[key], heads[key].astype("f4"))
        with patch.object(cr.solo, "retrieve", return_value=[]):
            with self.assertRaises(ValueError):
                cr.single(None, role, 5)


if __name__ == "__main__":
    unittest.main()
