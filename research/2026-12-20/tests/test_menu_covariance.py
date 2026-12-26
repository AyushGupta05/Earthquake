from itertools import permutations
import unittest
import numpy as np

from experiments.menu_covariance import (BETA, ETA, dense, estimate, outer_rows,
                                          product, spectral)
from experiments.menu_gains import Kernel


class MenuTest(unittest.TestCase):
    def test_permutations(self):
        rng = np.random.default_rng(375104)
        for n in range(2,7):
            g = rng.normal(size=(n,n,5))
            g[:,:,2] = g[:,:,0]+2.*g[:,:,1]
            g[:,:,4] = np.arange(n)[None,:]
            z = dense(g)
            perm = np.array(list(permutations(range(n))))
            a = g[np.arange(n),perm].mean(1)
            np.testing.assert_allclose(a.mean(0),z.product,atol=1.e-13)
            np.testing.assert_allclose(outer_rows(a-z.product)/len(a),z.k,atol=1.e-13)
            for index in perm[:2]:
                alt = dense(g[:,index])
                for name in ("k","w","product"):
                    np.testing.assert_allclose(getattr(z,name),getattr(alt,name),atol=1.e-13)

    def test_transport(self):
        rng = np.random.default_rng(4873)
        for p in (1,2,6,9):
            for a,b in ((1,0),(p,p),(p,1),(p//2,p//2),(p-1,p),(0,p)):
                k,w = (outer_rows(rng.normal(size=(d,p))) for d in (a,b))
                f = spectral(k,w)
                c = f.correction
                ev = np.linalg.eigvalsh(c)
                self.assertGreaterEqual(ev.min(),-1.e-10)
                self.assertLessEqual(ev.max(),1.+1.e-10)
                np.testing.assert_allclose(product(product(c,k),c),f.cap,atol=1.e-9)
                for top in (k,BETA**2*w):
                    self.assertGreaterEqual(np.linalg.eigvalsh(top-f.cap).min(),-1.e-9)
                # In the whitened coordinates each diagonal attains
                # the maximum allowed by both upper bounds.
                d,u = np.linalg.eigh(k+BETA**2*w)
                r = u[:,d>1.e-10]/np.sqrt(d[d>1.e-10])
                z = product(product(r.T,k),r)
                v,o = np.linalg.eigh(z)
                t = product(r,o)
                np.testing.assert_allclose(product(product(t.T,f.cap),t),
                                           np.diag(np.minimum(v,1.-v)),atol=1.e-9)

    def test_nearly_dependent_actions(self):
        # Small directions in the two covariances need not align.
        rng = np.random.default_rng(1171)
        for _ in range(75):
            p = 16
            basis = np.linalg.qr(rng.normal(size=(p,p)))[0]
            k = product(basis*np.geomspace(1.,1.e-13,p),basis.T)
            l = product(basis*np.geomspace(.42,1.e-6,p),rng.normal(size=(p,p)))
            w = product(l,l.T)
            f = spectral(k,w)
            self.assertLess(f.excess,1.e-8)
            self.assertLess(f.negative,1.e-9)

    def test_rotation(self):
        rng = np.random.default_rng(1710)
        x = rng.normal(size=(6,6,3))
        v,_ = np.linalg.qr(rng.normal(size=(3,3)))
        perm = rng.permutation(6)
        a,_ = estimate(x,perm)
        b,_ = estimate(product(x,v),perm)
        for method in ("P150","linear","centered","observed","product"):
            np.testing.assert_allclose(b[method],product(a[method],v),atol=1.e-10)

    def test_scalar_and_constant(self):
        rng = np.random.default_rng(2067)
        g = rng.normal(size=(14,14,1))
        a = dense(g)
        score,h = estimate(g,rng.permutation(14))
        weight = min(1.,BETA*np.sqrt(a.w.item()/a.k.item()))
        s = (1.-np.sqrt(2./14)*ETA)/(1.+np.sqrt(2./14)*ETA)
        np.testing.assert_allclose(score["separate"],score["linear"],atol=1.e-12)
        self.assertEqual(h["rejects"]+h["companion"],0)
        want = a.product+s*weight*(a.observed-a.product)
        np.testing.assert_allclose(score["P150"],want,atol=1.e-12)
        for g in (np.ones((4,4,2)),np.zeros((4,4,2)),np.arange(32.).reshape(4,4,2)):
            z,h = estimate(g,rng.permutation(4))
            self.assertEqual(h["rank"],0)
            for result in z.values():
                np.testing.assert_allclose(result,g.mean((0,1)),atol=1.e-12)

    def test_support_and_bad_input(self):
        for g in (np.ones(4),np.ones((4,3,1)),np.zeros((2,2,0)),np.full((2,2,1),np.inf)):
            with self.assertRaises(ValueError):
                dense(g)
        for p in ([0,0],[1],[.1,.2]):
            with self.assertRaises(ValueError):
                estimate(np.ones((2,2,1)),p)
        with self.assertRaises(ArithmeticError):
            spectral(-np.eye(3),np.eye(3))

    def test_distances_and_integrals(self):
        rng = np.random.default_rng(1903)
        for n in (2,5,9,19,67,103):
            for level in (-np.inf,0.,1.,10.,np.inf):
                y,p = rng.integers(-2,4,size=(2,n)).astype(float)
                d = rng.uniform(.04,1.25,size=n)
                q = rng.integers(-3,5,size=(n,8)).astype(float)
                q[:,[-1,-2]]=q[:,[0,2]]
                w = rng.uniform(0.,4.,n)
                w[0] = 0.
                f = Kernel.create(y,p,d,q,w,level)
                ix = rng.permutation(n)
                g = f.matrix()
                e,a = dense(g),f.margins()
                for key in ("k","w","product","observed"):
                    np.testing.assert_allclose(getattr(e,key),getattr(a,key),atol=1.e-11)
                direct = (np.abs(y[:,None]-q[:,[0]])-np.abs(y[:,None]-q[:,1:]))
                direct *= (w*(y>=level))[:,None]
                np.testing.assert_allclose(a.observed,direct.mean(0),atol=1.e-11)
                b,_ = f.solve(ix,small=0)
                c,_ = estimate(g,ix)
                for method in b:
                    np.testing.assert_allclose(b[method],c[method],atol=3.e-7,err_msg=method)
                np.testing.assert_allclose(b["P150"][-2:], [b["P150"][1],0.],atol=1.e-8)

    def test_power_and_companion(self):
        n = 2048
        rng = np.random.default_rng(488)
        x = rng.choice([-1.,1.],n)
        p = np.full(n,7.)
        q = np.column_stack((p,p+x,p-x))
        f = Kernel.create(p+x,p,np.ones(n),q,np.ones(n),6.)
        perm = rng.permutation(n)
        z,h = f.solve(perm)
        self.assertEqual((h["rank"],h["rejects"],h["companion"]),(1,1,0))
        np.testing.assert_allclose(z["P150"],[1.,-1.],atol=1.e-12)
        # Reverse the two assignments to force the companion to reject.
        f2 = Kernel.create(p+x[perm],p,np.ones(n),q,np.ones(n),6.)
        z2,h2 = f2.solve(np.argsort(perm))
        self.assertEqual((h2["rejects"],h2["companion"]),(0,1))
        np.testing.assert_allclose(z["centered"]+z2["centered"],2.*z["product"],atol=1.e-12)

    def test_large_chunk_boundaries(self):
        n,p = 412,26
        rng = np.random.default_rng(1804)
        y,r = rng.normal(size=(2,n))
        q = rng.uniform(-1,1,(n,p))
        f = Kernel.create(y,r,rng.uniform(.04,.93,n),q,rng.uniform(0,2,n),.32)
        a,b = f.margins(),dense(f.matrix())
        for k in ("observed","product","k","w"):
            np.testing.assert_allclose(getattr(a,k),getattr(b,k),atol=1.e-10)
