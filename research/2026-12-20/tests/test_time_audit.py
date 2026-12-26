from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.fresh_fit import write,token
from experiments.replay_identity import file_id
from experiments.stop_policy import build
from experiments.time_audit import fit,triplet,MODES,pool,pool_reference
from experiments.projection import UniformBins
from experiments.screen import HEADS
from experiments.replay import median


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_triplet(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root/"three"/"archive"/"geofon"/"fold2"
            f.mkdir(parents=True)
            write(f.parent/"run.json",dict(test=True))
            uid = token(dict(test=True))
            role = SimpleNamespace(testfold=2,panel=np.array([0,1]),test=np.array([2]))
            np.save(f/"pooled.npy",np.ones((3,3,101)))
            np.savez(f/"members.npz",r=np.ones((3,3)),e=np.zeros((3,3)))
            np.savez(f/"single_mix.npz",mass=np.ones((2,3,101)),run=uid,fold=2,ix=role.panel)
            write(f/"single_mix.json",dict(run=uid,k=2,sha256=file_id(f/"single_mix.npz")))
            cal,te = triplet(root,"geofon","archive",role)
            self.assertEqual((len(cal[0]),len(te[0])),(2,1))
            with (f/"single_mix.npz").open("ab") as h:
                h.write(b"bad")
            with self.assertRaises(ValueError):
                triplet(root,"geofon","archive",role)

    def test_ceed_comparator(self):
        x = np.random.default_rng(92).uniform(size=(2733,3,101))
        expected = UniformBins(x.reshape(-1,101)).quantile(.5).reshape(x.shape[:-1])
        self.assertTrue((median(x)!=expected).any())
        np.testing.assert_array_equal(pool_reference(x,"ceed_local"),expected)
        np.testing.assert_array_equal(pool_reference(x,"geofon"),median(x))

    def test_selection(self):
        rng = np.random.default_rng(74)
        x = {h:rng.uniform(size=(30,3,101)) for h in HEADS}
        y = rng.uniform(3.,7.,size=30)
        p = pool(x,slice(None))
        r,e = median(x["mix"]),median(x["eqdgr"])
        ctr = dict(eqdgr=e,pool=median(p))
        ctx = dict(y=y,fold=np.repeat(range(5),6),seq=np.arange(30))
        roles = []
        for k in range(5):
            test = np.flatnonzero(ctx["fold"]==k)
            ix = np.flatnonzero(ctx["fold"]!=k)
            roles.append(SimpleNamespace(panel=ix,test=test,testfold=k,weights=np.ones(len(ix))))
        def panel(root,k,local):
            ix = roles[k].panel
            return {h:v[ix] for h,v in x.items()},ix,roles[k].weights
        with TemporaryDirectory() as tmp, patch("experiments.time_audit.assignments",
                return_value=(roles,None)),patch("experiments.time_audit.read_heads",panel):
            root = Path(tmp)
            (root/"stead").mkdir()
            np.save(root/"stead"/"check_pool_prefix.npy",p)
            def run():
                return fit(root,"stead","prefix",ctx,5.,r,ctr,root)[0]
            initial = run()
            table = pd.read_csv(root/"stead_fits.csv")
            self.assertEqual(len(table),len(MODES)*5)
            self.assertEqual(set(initial),set(MODES))
            y[roles[2].test] += 10.
            repeat = run()
            for key in initial:
                np.testing.assert_array_equal(initial[key][12:18],repeat[key][12:18])
            ctx["seq"][roles[2].panel[0]] = ctx["seq"][roles[2].test[0]]
            with self.assertRaises(ValueError):
                run()
