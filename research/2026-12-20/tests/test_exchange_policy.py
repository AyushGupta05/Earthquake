import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments import yardstick
from experiments.exchange_policy import (CHECKS, MAIN, NAMES, cross_tables, plan,
                                          price_design, train, view)
from experiments.projection import UniformBins
from experiments.spectral import NAMES as SPEC


def example(n=192):
    rng = np.random.default_rng(47)
    station,spec = rng.normal(size=(n,4)),rng.normal(size=(n,len(SPEC)))
    h = rng.random((n,101))
    p = UniformBins(h).quantile(.5)
    r = p+rng.normal(size=n)
    b = yardstick.block(h,r,p,p-.2,5.,station,spec,rng.normal(size=(n,7)))
    return b,view(b,5.,station,spec),p+.5*rng.normal(size=n),rng.uniform(.4,2.,n),np.arange(n)//6


class TestPolicy(unittest.TestCase):
    def test_reproduce_base(self):
        b,core,y,w,seq = example()
        with threadpool_limits(1):
            op,logs = train(b,core,y,w,seq,5.)
            self.assertEqual({row["method"] for row in logs}, set(MAIN))
            pred = op.predict(b,core)
            one = op.predict(b.part([4]),{k:v[[4]] for k,v in core.items()})
            self.assertEqual(set(pred),set((*CHECKS,*MAIN)))
            for k,v in one.items():
                np.testing.assert_allclose(v[0],pred[k][4],atol=1.e-10,rtol=0.)
            fit,rules,_ = yardstick.train(b,y,w,5.,seq)
            compare = yardstick.apply(fit,rules,b)
            for k in CHECKS:
                np.testing.assert_allclose(compare[k],pred[k],atol=1.e-10,rtol=0.)
            with self.assertRaises(ValueError):
                train(b,core,y,w*0.,seq,5.)

    def test_no_support(self):
        a = np.zeros((2,len(NAMES)))
        a[0,6:9] = 1.
        self.assertEqual(plan(a),(6,6,0.))
        a[1,7] = 1.
        self.assertEqual(plan(a)[0],7)
        a[0,0] = .1
        with self.assertRaises(ValueError):
            plan(a)
        h = UniformBins(np.ones((100,3)))
        s = price_design(h,h,np.zeros((100,2)),np.ones(100),np.ones(100),6.)
        np.testing.assert_array_equal(s,np.zeros_like(s))

    def test_weight_normalization(self):
        b,_,y,w,g = example()
        r = b.simple["mix"]
        q = np.column_stack((r,b.simple["pool"],r-.2,r+.4))
        args = g,q,5.
        a,st = cross_tables(b.dist,r,y,w,*args)
        c,_ = cross_tables(b.dist,r,y,w*37.,*args)
        self.assertEqual(st["min_block"],10)
        self.assertEqual(set(a),set(MAIN)-{"P145_law"})
        for k,v in a.items():
            np.testing.assert_allclose(v,c[k],atol=1.e-11,rtol=0.)
        np.testing.assert_allclose(a["P145_half"],(a["P145_observed"]+a["P145_crossed"])/2.)
