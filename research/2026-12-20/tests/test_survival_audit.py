import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact,HEADS,MOTION,SPECTRAL,filename,keys,train,write
from experiments.replay import median
from experiments.survival_audit import refit,sample,design_stats
from experiments.survival_station import Revised,anchor


class TestRevision(unittest.TestCase):
    def test_fitted(self):
        rng = np.random.default_rng(2299)
        n = 120
        station = rng.normal(size=(n,3))
        spec = rng.normal(size=(n,3,len(SPECTRAL)))
        u = rng.normal(size=(n,3,len(MOTION)))
        seq,event = np.arange(n)//6,np.arange(n)//3
        sites = keys(np.arange(n)%8,["A"]*n)
        y = rng.uniform(1.,7.,n)
        heads = {k:rng.random((n,3,101)).astype("f4") for k in HEADS}
        p = np.mean(list(heads.values()),axis=0,dtype=float)
        r = median(heads["mix"])
        panel = p,heads["mix"],r,median(heads["eqdgr"])
        tag,k = "instance",3
        with threadpool_limits(limits=1),TemporaryDirectory() as tmp:
            folder = Path(tmp)
            old = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                meta = train(tag,k,heads,y,np.ones(n),seq,event,sites,station,spec,u)
                file = filename(folder,tag,k)
                write(file,meta)
                op = Compact(file,tag,k)
                refit(folder,tag,"prefix",k,op,5.,panel,y,np.ones(n),seq,station,spec)
                model = SimpleNamespace(rules=SimpleNamespace(tag=tag,fold=k))
                model.masses = lambda *args:{h:v[[0],0] for h,v in heads.items()}
                model.mean = np.zeros(3)
                rev = Revised(model,op,folder,tag,"prefix",k,"archive")
                for j,d in enumerate((1,3,5)):
                    self.assertEqual(len(design_stats(rev,d)),4)
                    item = p[:,j],r[:,j],station,spec[:,j],u[:,j],sites
                    a = anchor(op.epochs[d],*item)
                    baseline = op.epochs[d].estimate(*item,op.g,True)
                    np.testing.assert_allclose(a,baseline["P58_anchor"],rtol=0.,atol=1.e-11)
                    values,x,s = rev.epochs[d].apply(*item[:4],a,op.g)
                    np.testing.assert_allclose(values["old"],baseline["P58"],rtol=0.,atol=1.e-11)
                    self.assertEqual(values["P72"].shape,(n,))
                    self.assertTrue(np.isfinite(values["P72"]).all())
                signal = rng.normal(size=(3,100))
                result = rev.forecast(signal,np.ones(3),station[0],1,True)
                self.assertTrue(np.isfinite(result))
                with self.assertRaises(ValueError):
                    rev.forecast(signal,np.ones(3),station[0],5,True)
                with self.assertRaises(ValueError):
                    Revised(model,op,folder,tag,"archive",k,"archive")
            finally:
                torch.set_num_threads(old)

    def test_same_positions(self):
        role = SimpleNamespace(testfold=2,test=np.arange(1,90,2))
        for mode,seed in (("three",20169),("fresh",20167),("archive",20047)):
            rng = np.random.default_rng(20049)
            positions = sample(role,mode,rng,16)
            np.testing.assert_array_equal(role.test[positions],
                   np.random.default_rng(seed+2).choice(role.test,16,replace=False))
