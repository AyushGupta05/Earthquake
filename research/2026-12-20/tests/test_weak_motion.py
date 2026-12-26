import unittest

import numpy as np

from experiments.motion_audit import match,comparisons
from experiments.weak_motion import (SHAPE,integrate,velocity,paired,describe,similarity,second)


class TestWeakMotion(unittest.TestCase):
    def test_maximal_coordinates(self):
        n = 100
        rng = np.random.default_rng(1212)
        a = rng.normal(size=(38,3,n))
        v = integrate(a)
        t = np.arange(n)
        b = rng.normal(size=(len(a),3,1))
        drift = rng.normal(size=b.shape)
        alias = (-1.)**t
        av = a+drift+b*alias
        vv = v+b+.01*t*drift
        is_a = np.ones(len(a),bool)
        p = velocity(av,is_a)
        q = velocity(vv,~is_a)
        np.testing.assert_allclose(p,q,atol=1.e-12)
        np.testing.assert_allclose(second(p),(a[:,:,2:]-a[:,:,:-2])*.005,atol=1.e-12)
        self.assertTrue((np.abs(p.mean(2))<1.e-14).all())
        self.assertTrue((np.abs(np.sum(p*t,axis=2))<1.e-10).all())
        y = describe(av,is_a)[:,:len(SHAPE)]
        z = describe(vv[:,[1,2,0]],~is_a)[:,:len(SHAPE)]
        np.testing.assert_allclose(y,z,atol=1.e-10)
        x = np.eye(n)[:,None,:].repeat(3,axis=1)
        for m in (False,True):
            matrix = velocity(x,np.full(n,m))[:,0]
            self.assertEqual(np.linalg.matrix_rank(matrix,tol=1.e-11),n-2)

    def test_alignment(self):
        rng = np.random.default_rng(9874)
        a = rng.normal(size=(5,3,311))
        v = integrate(a)
        for delta in (-5,-1,0,3,5):
            b = a[:,:,5+delta:305+delta]
            w = v[:,:,5:305]
            result = paired(b,w,delta)
            np.testing.assert_allclose(result[:,1:,:2],1.,atol=1.e-11)
            np.testing.assert_allclose(result[:,1:,2:],0.,atol=1.e-11)
        with self.assertRaises(ValueError):
            paired(b,w,6)
        self.assertTrue(np.isnan(similarity(w,w*0.)).all())
        self.assertTrue(np.isfinite(describe(w*0.,np.zeros(5,bool))).all())

    def test_controls(self):
        ev = np.repeat([0,1,2,3],3)
        s = np.zeros(len(ev),int)
        fam = np.tile(["a","v","y"],4)
        flags = fam=="a"
        t = np.tile([0,50_000_000,50_000_001],4)
        tab,total = match(ev,s,ev//3,fam,flags,t)
        self.assertEqual(total,8)
        self.assertEqual(len(tab),4)
        self.assertEqual((tab.other>=0).sum(),3)
        self.assertTrue((tab.offset==-5).all())
        rng = np.random.default_rng(516)
        data = rng.normal(size=(len(ev),3,100))
        arr = comparisons(tab,lambda ix,d:data[ix],1,2)
        self.assertTrue(np.isnan(arr[-1,1]).all())
        self.assertTrue(np.isfinite(arr[:-1]).all())
        none,num = match(ev,s,ev//3,fam,flags&False,t)
        self.assertTrue(none.empty)
        self.assertEqual(num,0)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            describe(np.ones((2,3,99)),np.zeros(2,bool))
        with self.assertRaises(ValueError):
            velocity(np.ones((2,3,100)),np.zeros(2,int))
