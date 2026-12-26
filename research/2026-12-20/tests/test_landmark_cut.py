import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.landmark_cut import Problem,build,evidence
from experiments.lattice import SCALE,lower
from experiments.projection import UniformBins


def choices(shape):
    # Enumerate monotone states without looking at their objective values.
    states = list(np.ndindex(shape))
    table = np.zeros(shape,dtype=np.uint8)
    def fill(j):
        if j==len(states):
            yield table.copy()
            return
        x = states[j]
        pred = []
        for l,k in enumerate(x):
            if k:
                pred.append(table[x[:l]+(k-1,)+x[l+1:]])
        low = int(max(pred,default=0))
        if x[1:]==tuple(v-1 for v in shape[1:]):
            low = 1
        high = int(any(x[1:]))
        for code in range(low,high+1):
            table[x]=code
            yield from fill(j+1)
    yield from fill(0)


class TestLandmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_enumerated(self):
        rng = np.random.default_rng(1101)
        shape = (2,2,2,2)
        tables = list(choices(shape))
        self.assertGreater(len(tables),30)
        for factor in [0,1,10**13]:
            for _ in range(10):
                lo,hi = rng.integers(-3,4,size=(2,*shape))*factor
                lo[0] = abs(lo[0])
                hi[1] = -abs(hi[1])
                cost = Problem(lo,hi)
                all_ = [cost.score(t) for t in tables]
                optimal = lower(all_)
                self.assertEqual([x.pair for x in cost.envelope()],[x.pair for x in optimal])
                for a,b in [(1,0),(0,1),(3,11),(1,10**13)]:
                    p = cost.solve(a,b)
                    best = min(a*v.mean+b*v.high for v in all_)
                    votes = [v.rule.table for v in all_ if a*v.mean+b*v.high==best]
                    np.testing.assert_equal(p.rule.table,np.max(votes,axis=0))

    def test_lp(self):
        rng = np.random.default_rng(9371)
        shape = (2,2,4,5)
        size = int(np.prod(shape))
        labels = np.arange(size).reshape(shape)
        rows = np.vstack([np.diff(-np.eye(size)[labels],axis=i).reshape(-1,size)
                          for i in range(len(shape))])
        for _ in range(20):
            lo,hi = rng.integers(-20,21,size=(2,*shape))
            lo[0] = abs(lo[0])
            hi[1] = -abs(hi[1])
            z = Problem(lo,hi)
            hull = z.envelope()
            for a,b in [(1,0),(2,3),(1,10),(0,1)]:
                res = linprog((a*z.mean+b*z.high).ravel(),rows,np.zeros(len(rows)),
                              bounds=list(zip(z.lo.ravel(),z.hi.ravel())),method="highs")
                self.assertTrue(res.success)
                p = z.solve(a,b)
                self.assertAlmostEqual(p.mean*a+p.high*b,res.fun)
                self.assertAlmostEqual(min(v.mean*a+v.high*b for v in hull),res.fun)

    def test_predictions(self):
        rng = np.random.default_rng(223)
        y = rng.normal(size=113)
        r = rng.normal(size=113)
        f = UniformBins(rng.random(size=(len(y),101)))
        a,b = np.sort(rng.normal(size=(2,len(y),6)),axis=-1)
        w = rng.random(len(y))
        w /= w.sum()
        t = .25
        z = evidence(a,b,r,t,w,y,f,1.)
        left,right,original = z.candidates()
        np.testing.assert_equal(r,original.rule.predict(a,b,r,t))
        for series,grid in ((left,a),(right,b)):
            for col,p in enumerate(series):
                np.testing.assert_equal(grid[:,col],p.rule.predict(a,b,r,t))
        prev = np.full(len(y),-np.inf)
        for pt in z.envelope():
            v = pt.rule.predict(a,b,r,t)
            self.assertTrue((v>=prev).all())
            prev = v
            d = abs(y-v)-abs(y-r)
            self.assertAlmostEqual(w@d,(pt.mean-original.mean)/SCALE,places=10)
            self.assertAlmostEqual(w@(d*(y>=t)),(pt.high-original.high)/SCALE,places=10)
