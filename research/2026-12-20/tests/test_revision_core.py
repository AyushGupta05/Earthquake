import itertools
import unittest

import numpy as np

from experiments.revision_core import build, Revision
from experiments.revision_policy import fit, Envelope, SPECS
from experiments.revisions import sensitivity
from experiments.severity import Grid


def brute(y,event,w,sizes,t,a,r,d):
    """Explicit ratios over all subsets, size choices and every knot, both sides."""
    groups = np.unique(event)
    low,high = y-d,y+d
    fixed = np.r_[low,high,a,r,t]
    cuts = [(y.min()-d-1.,False),(t,False)]
    for c in np.unique(fixed[fixed<t]):
        cuts.extend([(c,False),(c,True)])
    s,k = np.unique(sizes,return_inverse=True)
    profiles = []
    for pick in itertools.product([True,False],repeat=len(s)-1):
        factors = np.cumprod(np.r_[1.,np.where(pick,s[:-1]/s[1:],1.)])
        profiles.append(factors[k]*w)
    peaks = []
    for c,strict in cuts:
        must,optional = [],[]
        for i in groups:
            j = np.flatnonzero(event==i)[0]
            if low[j]>c or (not strict and low[j]==c):
                must.append(i)
            elif high[j]>c or (not strict and high[j]==c):
                optional.append(i)
        if not (must or optional):
            continue
        top = -np.inf
        for weight in profiles:
            values = {}
            for i in [*must,*optional]:
                sel = event==i
                lo,hi = max(c,low[sel][0]),high[sel][0]
                x = np.unique(np.r_[a[sel],r[sel],lo,hi]).clip(lo,hi)
                diff = abs(a[sel,None]-x)-abs(r[sel,None]-x)
                values[i] = ((weight[sel]@diff).max(),weight[sel].sum())
            for mask in itertools.product([False,True],repeat=len(optional)):
                ids = must+[i for i,use in zip(optional,mask) if use]
                if ids:
                    cost,mass = np.sum([values[i] for i in ids],axis=0)
                    top = max(top,cost/mass)
        peaks.append(top)
    return np.array([peaks[0],peaks[1],max(peaks)])


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_exhaustive(self):
        rng = np.random.default_rng(77)
        ev = np.array([9,3,7,9,9,7,1,3,3])
        groups,idx,count = np.unique(ev,return_inverse=True,return_counts=True)
        n = count[idx]+np.array([0,3,3,0])[idx]
        for i in range(55):
            y = rng.integers(-1,5,len(groups))*.25
            y[0] = .5 if i%4 else 1.
            y = y[idx]
            a,r = rng.integers(-6,10,(2,len(ev)))*.125
            d = [0.,.25,.5,.23,.8][i%5]
            t = y.max()+d if i%3==1 else .5
            w = np.exp(rng.normal(size=len(y)))
            law = Revision(y,ev,w,n,t,d)
            out = law.evaluate(a,r)
            want = brute(y,ev,w,n,t,a,r,d)
            np.testing.assert_allclose(out.value,want,atol=1.e-12)
            for j,c in enumerate(out.cutoff):
                is_limit = c<t and np.isfinite(c)
                required = y-d>c if is_limit else y-d>=c
                possible = y+d>c if is_limit else y+d>=c
                included = out.weights[j]>0.
                self.assertTrue((required<=included).all())
                self.assertTrue((included<=possible).all())
                for v in groups:
                    z = out.labels[j][ev==v]
                    self.assertTrue((z==z[0]).all())
            two = Revision(y,ev,w,n,t,d,False).evaluate(a,r)
            np.testing.assert_allclose(two.value,want[[0,1,0]],atol=1.e-12)

    def test_right_limit_and_weak_ties(self):
        # The event at 0 must be dropped at 0+, while the high event
        # has a decreasing loss on its optional interval.
        y = np.array([.5,.5,1.5])
        ix = np.arange(3)
        u = np.ones(3)
        a,r = np.array([.4,1.,1.5]),np.array([-1.,0.,1.5])
        law = Revision(y,ix,u,u,.9,.5)
        result = law.evaluate(a,r)
        np.testing.assert_allclose(result.value,brute(y,ix,u,u,.9,a,r,.5))
        self.assertTrue(result.value[2]>max(result.value[:2]))
        self.assertEqual(result.cutoff[2],0.)
        # At T itself y+d=T is eligible, even if never mandatory.
        o = Revision(y,ix,u,u,2.,.5).evaluate(a,r)
        np.testing.assert_equal(o.weights[1],[0.,0.,1.])

    def test_zero_and_flat(self):
        rng = np.random.default_rng(501)
        for i in range(12):
            count = np.array([1,2,3,4,7,9,40])
            ev = np.repeat(np.arange(len(count)),count)
            y = np.array([3.,3.,3.5,3.75,3.75,4.,4.4])[ev]
            r,a = y+rng.normal(0,.26,(2,len(y)))
            if i%3==0:
                a = np.maximum(r,a)
            u = np.ones(len(y))
            t = 4.
            law = Revision(y,ev,u,count[ev],t,0.)
            z = law.evaluate(a,r)
            _,stats = Grid.make(y,ev,t).run(abs(a-y)-abs(r-y))
            np.testing.assert_allclose(z.value,[stats["worst_"+k] for k in ("all","high","peak")],
                                       atol=1.e-11)
            for s in sensitivity(y,ev,a,r,t,[0.,.1,.25,.4,.5]):
                z = Revision(y,ev,u,u,t,s["radius"]).evaluate(a,r)
                np.testing.assert_allclose(z.value[:2],[s["worst_all"],s["worst_high"]],atol=1.e-11)

    def test_tangents_and_optimization(self):
        rng = np.random.default_rng(718)
        n = 25
        y = np.linspace(2.,7.,n)
        r = y-.5
        x = np.column_stack([r,y+.02,y+rng.normal(size=n)])
        s = np.ones(n)
        e = np.arange(n)
        law = Revision(y,e,s,s,5.,.025)
        problem = Envelope(x,law,"open")
        for p in rng.dirichlet(np.ones(3),15):
            g,c = problem.support(p)
            np.testing.assert_allclose(c@p,g,atol=1.e-11)
            for q in rng.dirichlet(np.ones(3),10):
                self.assertTrue((c@q>=problem.support(q)[0]-1.e-10).all())
        for key in SPECS:
            p,z = fit(x,5.,y,s,s,e,key)
            self.assertTrue(z["score"]>0.)
            self.assertTrue(z["gap"]>=-1.e-8)
            self.assertAlmostEqual(p.sum(),1.)
            if key=="P41_open":
                self.assertGreaterEqual(z["upper"],.43)
        p,z = fit(x,10.,y,s,s,e,"P41")
        np.testing.assert_array_equal(p,[1.,0.,0.])
        self.assertTrue(z["abstain"])

    def test_invalid(self):
        for data in [
          ([1.,2.],[2,2],[1.,2.],[2.,2.],1.,0.),
          ([2.,2.],[2,2],[1.,2.],[1.,2.],1.,.1),
          ([1.,1.],[1,2],[0.,1.],[1.,1.],1.,.1),
          ([1.,1.],[1,2],[1.,1.],[1.,1.],1.,-.1),
          ([1.,1.],[1,2],[1.,1.],[1.,1.],np.nan,.1)]:
            with self.assertRaises(ValueError):
                Revision(*data)
        law = Revision([2.,3.],[1,2],[1.,2.],[1.,1.],3.,.1)
        with self.assertRaises(ValueError):
            law.evaluate([1.],[2.])
        with self.assertRaises(ValueError):
            law.evaluate([1.,np.inf],[2.,1.])


if __name__=="__main__":
    unittest.main()
