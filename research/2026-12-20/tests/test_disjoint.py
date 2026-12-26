import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.disjoint import COLUMNS,bank,calibrate,partition,single,split
from experiments.disjoint_audit import METHODS


class TestIndependent(unittest.TestCase):
    def test_partition(self):
        g = np.repeat(np.arange(60),2)
        f = g%5
        a,b,c = partition(f,g,4)
        self.assertTrue(np.all(f[b]==0) and np.all(f[c]==4))
        np.testing.assert_array_equal(np.sort(np.r_[a,b,c]),np.arange(len(f)))
        y = g/10.
        ctx = dict(seq=g,fold=f,y=y)
        i,w,j,v,h = split(ctx,5.,4)
        y[h] = 100.
        for old,new in zip((i,w,j,v,h),split(ctx,5.,4)):
            np.testing.assert_array_equal(old,new)
        for p,q in ((0,2),(0,8),(2,8)):
            wrong = g.copy()
            wrong[p] = wrong[q]
            with self.assertRaises(ValueError):
                partition(f,wrong,4)

    def test_selection(self):
        y = np.array([1.,1.,6.,8.])
        x = np.column_stack((y-1.,y,y+1.))
        self.assertEqual(single(x,y,5.,np.ones(4)),(1,1))
        self.assertEqual(single(x,y,9.,np.ones(4)),(1,0))
        self.assertEqual(single(x[:,[1,2,0]],y,5.,np.ones(4)),(0,0))

    def test_train_then_calibrate(self):
        rng = np.random.default_rng(40)
        x = rng.normal(size=(640,8)).astype("f4")
        y = (4.6+x[:520,0]+rng.normal(size=520)*.1).clip(-.4,9.)
        w = rng.uniform(1.,3.,len(y))
        with threadpool_limits(limits=1):
            z = bank(x[:400],y[:400],w[:400],x[400:],5.,21)
            self.assertEqual(z.shape,(240,len(COLUMNS)))
            self.assertTrue((z[:,COLUMNS.index("ET1")]<=z[:,COLUMNS.index("ET16")]).all())
            out,logs = calibrate(z[:120],y[400:],5.,w[400:],np.ones(120),
                                  np.arange(120),z[120:])
            self.assertEqual(set(out)|{"refit"},set(METHODS))
            self.assertEqual(len(logs),7)
            self.assertTrue(all(v.shape==(120,) for v in out.values()))
            np.testing.assert_array_equal(out["P48"]>=3.95,out["reference"]>=3.95)
