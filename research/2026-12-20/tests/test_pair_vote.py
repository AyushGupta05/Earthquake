import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.pair_vote import apply, fit, lengths, independent_kept
from experiments.pair_vote_audit import panel, score
from experiments.screen import HEADS


def example():
    # Both high labels are 5. Moving up helps the first and hurts the second.
    return dict(y=[5.,5.,4.], w=[7.,3.,100.], p=[[4.],[5.],[3.]], e=[[5.],[6.],[4.]],
                sequence=[0,1,2], station=["a","b","c"], event=[0,1,2])


class PairVoteTest(unittest.TestCase):
    def test_dominant_sequence(self):
        actions, stats = fit(t=5., **example())
        self.assertAlmostEqual(stats["mass"],10.)
        self.assertAlmostEqual(stats["P135_lo"],.3)
        self.assertAlmostEqual(stats["P135_hi"],.3)
        self.assertAlmostEqual(actions["P135"],1.)
        self.assertAlmostEqual(actions["iid"],49./67.)
        self.assertAlmostEqual(actions["single"],7./13.)
        self.assertLess(actions["unrestricted"],1.)
        self.assertTrue(stats["drop_fallback"])
        self.assertEqual(actions["drop"],actions["iid"])

    def test_one_repeated_site(self):
        data = example()
        data.update(station=[0,0,0])
        actions, stats = fit(t=5., **data)
        self.assertAlmostEqual(stats["site_only_lo"],0.)
        self.assertAlmostEqual(actions["site_only"],actions["unrestricted"])
        self.assertAlmostEqual(actions["seq_only"],actions["P135"])
        self.assertAlmostEqual(actions["P135"],1.)

    def test_useful_interval_and_swap(self):
        p, e = np.array([[4.,6.,5.]]), np.array([[7.,4.,5.]])
        forward, _ = lengths([5.],[2.],p,e,5.)
        reverse, _ = lengths([5.],[2.],e,p,5.)
        np.testing.assert_allclose(forward,[[4.],[6.]])
        np.testing.assert_allclose(reverse,forward[::-1])

    def test_drop_matches_cartesian_pairs(self):
        rng = np.random.default_rng(728)
        for r,c in [(7,4),(1,5),(9,1),(2,2)]:
            row, col = rng.integers(r,size=31), rng.integers(c,size=31)
            a = rng.random(31)
            a[::3] = 0.
            expected = sum(a[i]*a[j] for i in range(31) for j in range(31)
                           if row[i]!=row[j] and col[i]!=col[j])
            self.assertAlmostEqual(independent_kept(row,col,a),expected)

    def test_split_rows_and_rescale(self):
        base = example()
        a,_ = fit(t=5.,**base)
        repeated = {k:np.repeat(x,2,axis=0) for k,x in base.items()}
        b,_ = fit(t=5.,**repeated)
        self.assertEqual(set(a),set(b))
        np.testing.assert_allclose(list(a.values()),[b[k] for k in a],atol=1.e-10)

    def test_zero_and_errors(self):
        a, s = fit(t=6.,**example())
        self.assertTrue(s["empty"])
        self.assertEqual(a["P135"],0.)
        self.assertEqual(a["iid"],0.)
        self.assertEqual(a["half"],.5)
        with self.assertRaises(ValueError):
            fit(t=5.,**{**example(),"station":[1.]})
        with self.assertRaises(ValueError):
            apply([[2.]],[[0.]],1.1)
        with self.assertRaises(ValueError):
            apply([[2.]],[[np.nan]],.2)

    def test_reconstruction_and_coverage(self):
        u, v = np.ones((2,3)), np.full((2,3),5.)
        ctrl = dict(anchor=u,tilt=v)
        g = 49./67.
        refs = dict(P58=u+g*(v-u))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.json.gz"
            path.write_bytes(gzip.compress(json.dumps(dict(catalogue="a",fold=0,t=5.,g=g)).encode()))
            def run(held):
                return score("a","pilot",5.,refs,ctrl,[(0,np.array(held),example(),path)])
            out, rows = run([0,1])
            np.testing.assert_allclose(out["P135"],v)
            self.assertLess(rows[0]["rebuilt_error"],1.e-12)
            with self.assertRaises(ArithmeticError):
                run([0])
            with self.assertRaises(ValueError):
                run([0,0])
            refs["P58"][0,0] += 1.e-5
            with self.assertRaises(AssertionError):
                run([0,1])

    def test_no_held_outcomes_enter_panel(self):
        ctx = {key:np.array([9,1,4,2]) for key in ("y","ev","seq","station")}
        role = SimpleNamespace(panel=np.array([1,3]),weights=np.array([.4,.6]))
        scores = {key:np.ones((2,3,101))/101 for key in HEADS}
        p = panel(ctx,role,scores)
        np.testing.assert_allclose(p["p"],4.5,atol=1.e-10)
        np.testing.assert_array_equal(p["y"],[1,2])
        np.testing.assert_array_equal(p["event"],[1,2])
