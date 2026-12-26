import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.peer import agreement,baselines,learn,assess
from experiments.weak_motion import similarity


class TestPeer(unittest.TestCase):
    def test_multiple_peers(self):
        rng = np.random.default_rng(50)
        a = rng.normal(size=(3,3,100))
        v = a*np.array([.4,2.,-.6])[:,None,None]
        metrics = similarity(a,v)
        left = np.array([0,0,3])
        right = np.array([1,2,4])
        event = np.array([0,0,0,1,1,2])
        station = np.array([0,0,0,1,1,1])
        flags = np.array([1,0,0,1,0,0],bool)
        target,log = agreement(left,right,metrics,event,station,flags)
        np.testing.assert_allclose(target[:5],[[.7,.7],[1.,1.],[.5,.5],[0.,.6],[0.,1.]])
        self.assertTrue(np.isnan(target[5]).all())
        self.assertEqual(len(log),4)
        with self.assertRaises(ValueError):
            agreement(left,right[::-1],metrics,event,station,flags)

    def test_blocks_and_unseen(self):
        rng = np.random.default_rng(644)
        n = 1100
        x = rng.normal(size=(n,5))
        y = rng.random((n,2))
        flags = x[:,0]>0.
        station = np.arange(n)//10
        seq = np.arange(n)//5
        ids,labels = np.arange(1000),np.arange(1000,n)
        base = baselines(ids,labels,flags,station,y)
        np.testing.assert_allclose(base[:,0],base[:,1])
        with threadpool_limits(limits=1):
            z1,z2,good = learn(1,ids[::2],ids,labels,seq,y,lambda ix:x[ix])
            b = y.copy()
            b[labels] = np.nan
            v,w,_ = learn(1,ids[::2],ids,labels,seq,b,lambda ix:x[ix])
        np.testing.assert_array_equal(z1,v)
        np.testing.assert_array_equal(z2,w)
        np.testing.assert_array_equal(good,ids)
        records = list(assess({},labels,z2,base,y,flags,x[:,0],1.5))
        self.assertEqual(sum(a["n"] for a in records if a["group"]=="all"),6*len(labels))
        with self.assertRaises(ValueError):
            learn(1,ids,ids,np.array([999]),seq,y,lambda ix:x[ix])
