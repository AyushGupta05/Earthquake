import itertools
import unittest

import numpy as np

from experiments.profile_stops import build,Stops,Triple,geometry,optimize,rescaled
from experiments.projection import UniformBins
from experiments.robust_gain import Law
from experiments.stops_audit import basis,fit,SPECS


def profiles(s,w):
    grid,index = np.unique(s,return_inverse=True)
    for choices in itertools.product([False,True],repeat=len(grid)-1):
        f = np.cumprod(np.r_[1.,np.where(choices,grid[:-1]/grid[1:],1.)])
        m = f[index]*w
        yield m/m.sum()


def cvar(loss,w,q):
    ix = np.argsort(loss)[::-1]
    frac = 1.-q
    return np.dot(loss[ix],np.diff(np.r_[0.,np.minimum(frac,np.cumsum(w[ix]))]))/frac


class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build()

    def test_sweep_and_cvar(self):
        rng = np.random.default_rng(2804)
        for _ in range(32):
            n = int(rng.integers(8,100))
            w = np.exp(rng.normal(size=n))
            s = rng.choice([1,3,5,12,90],size=n)
            r = np.round(abs(rng.normal(size=n)),1)
            z = abs(rng.normal(size=n))
            if n%4==0:
                z = .6*r
            a,b = .63,.96
            band = Stops(r,w,s,a,b)
            val,up,h,weights = band.evaluate(z)
            knots = np.unique(np.r_[band.knots,z[(z>=band.lo)&(z<=band.hi)]])
            diff = np.maximum(z[:,None]-knots,0.)-np.maximum(r[:,None]-knots,0.)
            exact = -np.inf
            for p in profiles(s,w):
                exact = max(exact,float((diff*p[:,None]).sum(0).max()))
                for q in np.linspace(a,b,11):
                    index = np.argsort(r)
                    quant = r[index[np.searchsorted(np.cumsum(p[index]),q)]]
                    self.assertTrue(band.lo<=quant<=band.hi)
                    if val>=0.:
                        self.assertGreaterEqual(cvar(r,p,q)-cvar(z,p,q)+1.e-10,val)
            self.assertAlmostEqual(val,-exact/(1.-a),places=9)
            self.assertAlmostEqual(up,np.dot(weights,np.maximum(r-h,0.)-np.maximum(z-h,0.)))
            self.assertTrue(np.isclose(weights.sum()*(1.-a),1.))

    def test_zero_band_and_large_weights(self):
        s = np.array([1.,5.,6.,9.,900.])
        for val in (0.,1.,10.):
            r = np.ones(5)*val
            band = Stops(r,np.full(5,10.e3),s)
            self.assertEqual(len(band.knots),1)
            self.assertAlmostEqual(band.evaluate(r)[0],0.)
            self.assertAlmostEqual(band.evaluate(r+.5)[0],-10.)

    def test_subgradients(self):
        rng = np.random.default_rng(2807)
        n = 141
        y = rng.uniform(.5,8.,n)
        f = UniformBins(rng.random((n,101)))
        s = rng.integers(1,10,n)
        law = Law(f,5.,y,rng.random(n),s)
        ref = y+rng.normal(size=n)
        x = np.column_stack((ref,y,y+rng.normal(size=(3,n)).T[:,0],rng.uniform(1.,6.,n)))
        for mode in ("two","open","up"):
            prob = Triple(law,x,s,mode)
            plan = optimize(prob,limit=30)
            gain,_ = prob.support(plan.weights)
            np.testing.assert_allclose(gain,plan.gains,atol=1.e-9)
            for _ in range(12):
                p,q = rng.dirichlet(np.ones(4),2)
                v,plane = prob.support(p)
                test = prob.support(q)[0]
                np.testing.assert_allclose(np.sum(plane*p,axis=1),v,atol=1.e-9)
                self.assertTrue(np.all(np.sum(plane*q,axis=1)>=test-1.e-9))
                objective,coef = geometry(v,(.45,.45,.1))
                self.assertGreaterEqual(np.sum(np.sum(plane*q,axis=1)*coef)+1.e-9,
                                        geometry(test,(.45,.45,.1))[0] if test.min()>=0. else -np.inf)
                if v.min()>=0.:
                    self.assertLessEqual(geometry(v,(1/3,)*3)[0],plan.upper+1.e-9)
                    self.assertGreaterEqual(np.dot(coef,v)+1.e-10,objective)

    def test_nontrivial_optimum(self):
        rng = np.random.default_rng(7293)
        y = rng.uniform(1.,7.5,512)
        s = np.ones(len(y))
        f = UniformBins(np.ones((len(y),101)))
        law = Law(f,5.,y,np.ones(len(y)),s,1.)
        # The sufficient stop-loss requirement gives zero strict margin
        # if the reference errors have a mass of one at the upper endpoint.
        const = np.column_stack((y-1.,y-.75,y+.25))
        self.assertLess(optimize(Triple(law,const,s,"open")).score,1.e-7)
        err = np.linspace(.5,5.,len(y))
        x = np.column_stack((y-err,y-.75,y+.25))
        problem = Triple(law,x,s,"open")
        plan = optimize(problem)
        best_stop = np.maximum(err-problem.stops.hi,0.).mean()/.05
        exact = (np.mean(err)*np.mean(err[y>=5.])*best_stop)**(1/3)
        self.assertGreater(plan.score,.99*exact)
        self.assertGreaterEqual(plan.upper+1.e-10,exact)

    def test_reject(self):
        with self.assertRaises(ValueError):
            Stops([1.],[0.],[1])
        with self.assertRaises(ValueError):
            geometry([1,1,1],[.4,.3,.4])
        with self.assertRaises(ValueError):
            Stops([1.,2.],[1.,2.],[1,2]).evaluate([1.])

    def test_rescale(self):
        a = np.array([[0.,1.e5],[1.e-4,0.],[1.,1.]])
        p,upper = rescaled(a)
        exact = 1./(1.e-5+1.e4)
        self.assertAlmostEqual(p.sum(),1.)
        self.assertGreaterEqual(upper+1.e-12,exact)
        self.assertAlmostEqual(upper,exact,places=8)

    def test_references(self):
        rng = np.random.default_rng(4045)
        n = 512
        y = rng.uniform(.5,8.,n)
        f = UniformBins(rng.random((n,101)))
        x = np.column_stack((y+rng.normal(size=n),y+.1,y-.3,y+1.))
        s = rng.choice([1.,3.,8.],n)
        seen = set()
        for name,a,info in fit(x,f,5.,y,np.ones(n),s):
            seen.add(name)
            ref = basis(x,name)[:,0]
            np.testing.assert_array_equal(ref,x[:,-1] if name=="P32_pool" else x[:,0])
            self.assertAlmostEqual(a.sum(),1.)
            self.assertGreaterEqual(a.min(),0.)
            self.assertGreaterEqual(info["gap"],-1.e-8)
        self.assertEqual(seen,set(SPECS))
