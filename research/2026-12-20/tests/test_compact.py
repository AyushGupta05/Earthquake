import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import (Compact, HEADS, MOTION, SPECTRAL, costs, decision,
                                 filename, keys, preserve, train, write)
from experiments.price_core import Market
from experiments.projection import UniformBins


class CompactTest(unittest.TestCase):
    def test_costs(self):
        rng = np.random.default_rng(10459)
        law = UniformBins(rng.random((220,101)))
        outcomes = rng.uniform(2.,9.,220)
        w = rng.uniform(.1,2.,220)
        t = 5.
        a = np.column_stack([rng.uniform(-1.,10.,(220,8)),np.full(220,t),outcomes])
        z = costs(law,t,outcomes,w,a)
        np.testing.assert_allclose(z,Market(law,t,outcomes,w).costs(a),atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(z[:,8],0.)
        with self.assertRaises(ValueError):
            costs(law,t,outcomes,-w,a)

    def test_default_and_alarms(self):
        r = np.array([3.95,3.99,4.,4.98,5.01,1.])
        t = 5.
        f = UniformBins(np.ones((len(r),101)))
        np.testing.assert_array_equal(r,decision(f,r,t,[-1,0,.7]))
        for candidate in [r[::-1],r+3.,r-3.]:
            levels = [3.95,4.,4.95,t]
            out = preserve(candidate,r,levels)
            for v in levels:
                np.testing.assert_array_equal(out>=v,r>=v)
        with self.assertRaises(ValueError):
            decision(f,r,t,[1,20,.5])

    def test_fit_and_portable(self):
        rng = np.random.default_rng(899)
        n = 150
        station = rng.normal(size=(n,4))
        spec = rng.normal(size=(n,3,len(SPECTRAL)))
        u = rng.normal(size=(n,3,len(MOTION)))
        seq = np.arange(n)//6
        event = np.arange(n)//3
        sites = keys(np.arange(n)%7,["A"]*n)
        y = rng.uniform(2.,8.,n).round(2)
        heads = {k:rng.random((n,3,101)).astype("f4") for k in HEADS}
        args = ("instance",1,heads,y,np.ones(n),seq,event,sites,station,spec,u)
        with threadpool_limits(limits=1),tempfile.TemporaryDirectory() as tmp:
            current = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                fitted = train(*args)
                path = filename(Path(tmp),"instance",1)
                write(path,fitted)
                model = Compact(path,"instance",1)
                with self.assertRaises(ValueError):
                    Compact(path,"instance",2)
                for j,d in enumerate([1,3,5]):
                    def predict(ix,site=None):
                        inp = {k:v[ix,j] for k,v in heads.items()}
                        return model.correct(inp,d,station[ix],spec[ix,j],u[ix,j],site,True)
                    a = predict(slice(0,12),sites[:12])
                    expected = a["P58_anchor"]+model.g*(a["P58_tilt"]-a["P58_anchor"])
                    np.testing.assert_array_equal(a["P58"],expected)
                    it = slice(1,2)
                    np.testing.assert_allclose(predict(it,sites[it])["P58"],a["P58"][it])
                    np.testing.assert_array_equal(predict(it)["P58"],predict(it,["missing"])["P58"])
            finally:
                torch.set_num_threads(current)
