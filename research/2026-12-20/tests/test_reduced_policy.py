from pathlib import Path
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.fresh_split import Assignment
from experiments.reduced_policy import members, solve, split_panel, compare_rules, REDUCED
from experiments.replay import median
from experiments.spectral import NAMES
from experiments.weak_motion import NAMES as MOTION


def task():
    rng = np.random.default_rng(104)
    n,m = 120,18
    ix = rng.permutation(n+m)
    bank = {(h,j):rng.random((n+m,3,101)).astype("f4") for h in ("mix","eqdgr")
            for j in range(3)}
    role = Assignment(0,1,np.arange(500,700),ix[:n],np.ones(n),ix[n:],n,100)
    obs = rng.uniform(2.,4.9,n),np.arange(n)//10,np.arange(n)//3
    sig = (np.array(["x","y","z"]*((n+m)//3)),
           rng.normal(size=(n+m,5)),rng.normal(size=(n+m,3,len(NAMES))),
           rng.normal(size=(n+m,3,len(MOTION))))
    return role,bank,obs,sig


class TestReduced(unittest.TestCase):
    def test_exact_triplet(self):
        role,bank,_,_ = task()
        orig = members(bank,"012")
        alt = members(bank,"102")
        self.assertIs(orig["A"],alt["B"])
        self.assertIs(orig["B"],alt["A"])
        self.assertIs(orig["E"],bank["eqdgr",2])
        base,te = split_panel(orig,len(role.panel))
        ref = np.mean([orig[k] for k in "ABE"],axis=0,dtype=float).astype("f4")
        for i,v in enumerate((ref,median(orig["A"]),median(orig["E"]))):
            np.testing.assert_array_equal(np.concatenate([base[i],te[i]]),v)
        with self.assertRaises(ValueError):
            split_panel({**orig,"C":orig["A"]},2)

    def test_zero_high(self):
        role,bank,obs,sig = task()
        a = members(bank,"012")
        with threadpool_limits(1),tempfile.TemporaryDirectory() as d:
            out,meta = solve("stead",role,a,obs,sig,"012",Path(d),False)
            self.assertEqual(meta["g"],0.)
            np.testing.assert_array_equal(out["S012"],out["S012_anchor"])
            np.testing.assert_allclose(out["S012_half"],.5*(out["S012_tilt"]+out["S012_anchor"]))
            q,log = compare_rules("stead",role,a,obs,sig)
            self.assertEqual(set(q),set(REDUCED))
            self.assertTrue(all(x["high_n"]==0 for x in log))
            with self.assertRaises(ValueError):
                solve("stead",role,a,(obs[0][:-1],*obs[1:]),sig,"012",Path(d))
