import unittest
import numpy as np

from experiments.edge_oracle import MODES, estimate, radius
from experiments.predictable import permutations


def literal(actual, model, order, cap, mode, local=None):
    # Carry all inconsistent pair differences until an explicit least squares
    # fit at each step. Recompute the coefficient from the entire history.
    n,m = actual.shape
    i,j = np.triu_indices(m,1)
    B = (np.eye(m)[j]-np.eye(m)[i])/np.sqrt(m)
    if mode=="reference":
        B = np.eye(m)[1:]
        a = cap*np.sqrt(m-1)
    else:
        a = cap*np.sqrt(len(i)/m)
        if mode=="tight" and local is not None:
            a = np.linalg.norm(local)/np.sqrt(m)
    inv = np.linalg.lstsq(B,np.eye(len(B)),rcond=None)[0]
    y = np.einsum("ij,kj->ik",actual[order],B)
    h = np.einsum("ij,kj->ik",model[order],B)
    x = y-h
    D = np.zeros(len(B))
    if mode=="centered":
        drift = np.vstack([np.zeros(len(B)),y.cumsum(0)[:-1]/np.arange(1,n)[:,None]])
    else:
        drift = np.zeros_like(y)
    cost = y-drift
    old = h-drift
    decisions = []
    for step in range(n):
        t = np.ones(len(B))
        if step and mode!="model":
            if mode=="scalar":
                q = (x[:step]**2).sum()
                num = (x[:step]*cost[:step]).sum()
                m0 = np.maximum((cost[:step]**2).sum(1),(old[:step]**2).sum(1)).max()
            else:
                q = (x[:step]**2).sum(0)
                num = (x[:step]*cost[:step]).sum(0)
                m0 = np.maximum(cost[:step]**2,old[:step]**2).max(0)
            t = np.clip(np.divide(num+m0,q+m0,out=t,where=q+m0>0.),0.,1.)
        q = (x[:step]**2).sum()
        u = ((y[:step]**2).sum()+.25*q)*.5/(a*a) if a else 0.
        keep = mode=="unguarded" or np.linalg.norm(D)<=radius(n,a,q,u)
        if keep:
            delta = np.einsum("ij,j->i",inv,x[step]*t)
            D += np.einsum("ij,j->i",B,delta)
        decisions.append(keep)
    z = np.einsum("ij,j->i",inv,y.mean(0)-D/n)
    return z-z[0],np.array(decisions)


class Pairs(unittest.TestCase):
    def test_reference(self):
        rng = np.random.default_rng(1301)
        for n,m in ((1,2),(23,4),(98,6)):
            y,h = rng.uniform(-1.,1.,size=(2,n,m))
            y[:,0] = h[:,0] = 0.
            order = permutations(n,55,3)
            i,j = np.triu_indices(m,1)
            cap = np.max([np.abs(a[:,i]-a[:,j]) for a in (y,h)],axis=(0,1))+.001
            z,stats = estimate(y,h,order,2.1,cap)
            for mode in MODES:
                truth = [literal(y,h,a,2.1,mode,cap)[0] for a in order]
                np.testing.assert_allclose(z[mode],np.mean(truth,axis=0),atol=1.e-11)
                if mode=="pair":
                    np.testing.assert_allclose(z["first"],truth[0],atol=1.e-11)
            self.assertEqual(set(v["variant"] for v in stats),set(MODES))
            if n>1:
                self.assertGreater(stats[0]["pair_inconsistency"],1.e-6)

    def test_resume(self):
        n = 140
        raw = np.ones((n,3))
        raw[:,0] = 0.
        raw[59:,1:] = -.72
        order = np.arange(n)[None]
        v,stats = estimate(raw,0.*raw,order,1.1,np.array([1.,1.,0.]))
        for k,mode in enumerate(MODES):
            y,keep = literal(raw,0.*raw,order[0],1.1,mode,np.array([1.,1.,0.]))
            np.testing.assert_allclose(v[mode],y,atol=1.e-11)
            self.assertEqual(stats[k]["rejected"],(~keep).sum())
            if mode=="pair":
                self.assertTrue(np.any(~keep[:-1]&keep[1:]))

    def test_relabelling(self):
        rng = np.random.default_rng(936)
        y,h = rng.normal(size=(2,25,12))
        y -= y[:,[0]]
        h -= h[:,[0]]
        ix = rng.permutation(12)
        order = permutations(len(y),386)
        a,_ = estimate(y,h,order,10.)
        b,_ = estimate(y[:,ix]-y[:,ix[:1]],h[:,ix]-h[:,ix[:1]],order,10.)
        for key in set(a)-{"reference"}:
            np.testing.assert_allclose(b[key],a[key][ix]-a[key][ix[0]],atol=3.e-12)

    def test_bounds(self):
        y = np.zeros((2,3))
        v,_ = estimate(y,y,[[0,1]],1.,np.zeros(3))
        for arr in v.values():
            np.testing.assert_array_equal(arr,0.)
        z = np.array([[0.,1.,-1.],[0.,0.,0.]])
        for args in ((z,y,[[0,1]],1.),(y,y,[[1,1]],1.),(z,y,[[0,1]],2.,np.ones(3)),
                     (y,y,[[0.,1.]],2.),(z+1.,y,[[0,1]],3.),(y,y,[[0,1]],np.nan)):
            with self.assertRaises(ValueError):
                estimate(*args)
