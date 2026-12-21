import itertools
import unittest

import numpy as np

from experiments.exchange_risk import Table, profile, table


def direct(y,w,seq,p,d,r,q,t):
    levels = np.r_[-np.inf,t]
    labels = np.unique(seq)
    k = len(labels)
    dif = np.zeros((k,k,len(levels),q.shape[1]))
    a = np.zeros((k,len(levels),q.shape[1]))
    def score(i,z):
        h = np.r_[True, z>=(t-p[i])/d[i]]
        label = p[i]+d[i]*z
        return h[:,None]*(abs(r[i]-label)-abs(q[i]-label))
    for i,v in enumerate(y):
        c = np.searchsorted(labels,seq[i])
        g = (v>=levels)[:,None]*(abs(r[i]-v)-abs(q[i]-v))
        a[c] += w[i]*g
        for j,u in enumerate(y):
            b = np.searchsorted(labels,seq[j])
            if b!=c:
                dif[c,b] += w[i]*w[j]*(score(i,(u-p[j])/d[j])-g)
    u = a.mean(0)
    e = dif.sum((0,1))/(k*k)
    independent = np.zeros_like(u)
    for i,j in itertools.permutations(range(k),2):
        independent += (a.sum(0)-a[i]-a[j])*dif[i,j]/(k*k*(k-2))
    return u,e,u*e-independent


class TestExchange(unittest.TestCase):
    def test_pairs(self):
        rng = np.random.default_rng(1032)
        for n in (5,6,11,39):
            for _ in range(12):
                labels = rng.integers(-1,6,n).astype(float)
                ids = rng.integers(0,5,n)
                ids[:3] = [0,1,2]
                d = rng.choice([.2,.5,1.,2.],n)
                p = rng.integers(1,4,n)*.5
                r = rng.integers(-3,6,n)*.5
                q = np.column_stack((r,r+.3,r-.5,rng.normal(size=(n,4))))
                w = rng.random(n)*2+.001
                args = labels,w,ids,p,d,r,q,np.arange(-2.,7.)
                z = table(*args)
                np.testing.assert_allclose((z.raw,z.shift,z.covariance),direct(*args),
                                           rtol=2.e-11,atol=1.e-11)
                self.assertTrue(np.all(z.at(0.,1.)[:,0]==0))

    def test_population_identity(self):
        # Non-independent location and residual. The target is an expected
        # cluster total, with fixed weights and random cluster sizes.
        groups = [
            ([.5,3.],[.2,1.],[.3,.6]),
            ([1.],[2.],[.8]),
            ([4.,1.5],[2.,1.],[.9,.4])]
        mass = np.array([.2,.3,.5])
        samples = []
        for sample in itertools.product(range(3),repeat=4):
            seq = np.repeat(np.arange(4),[len(groups[i][0]) for i in sample])
            y,p,w = [np.concatenate([groups[i][a] for i in sample]) for a in range(3)]
            b = table(y,w,seq,p,np.ones(len(y)),p,np.column_stack((p+.4,p-.6)),[1.,2.])
            samples.append((mass[list(sample)].prod(),b))
        theta = sum(a*b.raw for a,b in samples)
        mean_d = sum(a*b.shift for a,b in samples)
        actual = sum(a*(b.raw-theta)*(b.shift-mean_d) for a,b in samples)
        self.assertGreater(np.linalg.norm(actual),1.e-4)
        np.testing.assert_allclose(actual,sum(a*b.covariance for a,b in samples),atol=1.e-14)
        for f in (0.,.1,.75,1.):
            left = sum(a*((b.raw+f*b.shift-theta)**2-(b.raw-theta)**2) for a,b in samples)
            right = sum(a*(2*f*b.covariance+f*f*b.shift**2) for a,b in samples)
            np.testing.assert_allclose(left,right,atol=1.e-14)

    def test_no_high_and_no_exchanges(self):
        y = np.array([2.,1.,1.,0.])
        p = np.array([0.,.5,1.,2.])
        inputs = p,np.ones(4),p,(p+.2)[:,None],[2.,3.]
        a = table(y,np.ones(4),np.arange(4),*inputs)
        self.assertEqual(a.raw[-1,0],0.)
        self.assertGreater(a.shift[-1,0],0.)
        self.assertEqual(profile([a],[2.,3.])["single"],0.)
        a = table(y,np.ones(4),np.arange(4)%2,*inputs)
        self.assertFalse(np.any(a.shift))
        self.assertEqual(profile([a],[2.,3.])["high"],0.)

    def test_profile(self):
        a = np.zeros((3,2))
        b = Table(a,np.ones_like(a),np.array([[-3.,-1.],[-.3,-.4],[.3,-.4]]),7)
        e = profile([b,b],[1.,2.])
        self.assertEqual(e["ordinary"],1.)
        self.assertAlmostEqual(e["high"],(.1+.007)/2.02)
        self.assertAlmostEqual(e["single"],.05)
        with self.assertRaises(ValueError):
            b.at(2.,.5)
        with self.assertRaises(ValueError):
            profile([b],[1.])
        with self.assertRaises(ValueError):
            table([1.],[1.],[0],[1.],[0.],[0.],[[1.]],[0.])
