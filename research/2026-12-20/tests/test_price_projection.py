import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from experiments.price_projection import Family,closure,ordered_costs,projection
from experiments.order_repair import chain


def lp_value(x,edges,y,a,b):
    """Minimum over ordered real predictions of the worst excess at finitely many outcomes."""
    d,n = len(x),len(y)
    # z ordered, free epigraph for maximum loss per position and label,
    # common upper excess slack.
    m = d+n*d+1
    mat,rhs = [],[]
    for i,j in edges:
        v = np.zeros(m)
        v[i],v[j] = 1.,-1.
        mat.append(v)
        rhs.append(0.)
    for k,t in enumerate(y):
        v = np.zeros(m)
        v[d+k*d:d+(k+1)*d],v[-1] = 1.,-1.
        mat.append(v)
        rhs.append(np.maximum(a[k]*(x-t),b[k]*(t-x)).sum())
        for i in range(d):
            for mult in (a[k,i],-b[k,i]):
                v = np.zeros(m)
                v[i],v[d+k*d+i] = mult,-1.
                mat.append(v)
                rhs.append(mult*t)
    result = linprog(np.r_[np.zeros(m-1),1.],A_ub=np.array(mat),b_ub=np.array(rhs),
                     bounds=(None,None),method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    return result.fun


class PriceTest(unittest.TestCase):
    def test_chain_projection_identity(self):
        rng = np.random.default_rng(41)
        for size in (2,4,9):
            a = rng.normal(size=(99,size))
            v = np.exp(rng.normal(size=size))
            order = list(zip(range(size-1),range(1,size)))
            np.testing.assert_allclose(chain(a,v),projection(a,v,order),atol=1.e-10)
            w = v*np.sort(np.exp(rng.normal(size=size)))
            f = Family([.14],[v,w],[v,w],order)
            l,h = f.bounds(a)
            np.testing.assert_allclose(l,h,atol=1.e-10)
            np.testing.assert_allclose(l,ordered_costs(a,.14,v,w),atol=1.e-10)

    def test_poset_distortion(self):
        rng = np.random.default_rng(42235)
        for _ in range(20):
            d = rng.integers(3,7)
            edges = [(i,j) for i in range(d) for j in range(i+1,d) if rng.random()>.6]
            x = np.array(list(itertools.product([0.,1.],repeat=d)))
            x = np.vstack((x,rng.random(size=(30,d))))
            a,b = np.exp(rng.normal(size=(2,d)))
            i,j = np.where(closure(d,edges))
            gamma = np.max(a[j]*b[i]/(a[i]*b[j]),initial=1.)
            p,q = projection(x,a,edges),projection(x,b,edges)
            self.assertTrue((p>=q/(q+gamma*(1-q))-1.e-10).all())
            np.testing.assert_allclose(np.sum((p-x)*a,1),0.,atol=1.e-10)

    def test_diamond(self):
        rng = np.random.default_rng(888)
        edges = [(0,1),(0,2),(1,3),(2,3),(3,4)]
        rank = np.array([0,1,1,2,3])
        x = rng.normal(size=(80,len(rank)))*3.
        a = np.exp(np.outer([-.8,0.,.6],rank))
        b = np.exp(np.outer([-.5,.35,.75],rank))
        scale = np.exp(rng.normal(size=len(rank)))
        f = Family([-1.,1.],a,b,edges)
        z = f.repair(x,scale)
        for i,j in edges:
            self.assertTrue((z[:,i]<=z[:,j]+1.e-10).all())
        for y in np.linspace(-6,6,25):
            k = np.searchsorted(f.cut,y,"right")
            for sign,weights in ((1,a[k]),(-1,b[k])):
                for p in (1.,1.5,2.):
                    for t in (0.,.1,1.):
                        delta = np.maximum(0.,sign*(z-y)-t)**p-np.maximum(0.,sign*(x-y)-t)**p
                        self.assertLessEqual(np.max(np.sum(weights*scale*delta,axis=1)),1.e-8)
        ys = np.array([-1.5,-1.,0.,1.,1.5])
        ids = np.searchsorted(f.cut,ys,"right")
        for row in x[:20]:
            self.assertLessEqual(lp_value(row,edges,ys,a[ids]*scale,b[ids]*scale),1.e-8)

    def test_necessity(self):
        rng = np.random.default_rng(1886)
        edges = [(0,1),(0,2),(1,3),(2,3)]
        count = 0
        for _ in range(80):
            a,b = np.exp(rng.normal(size=(2,3,4)))
            f = Family([-1.,1.],a,b,edges)
            g,(s,t,i,j) = f.worst()
            if g<=1.e-6:
                continue
            left,right = [-2.,-1.,1.][s],[-1.25,.75,2.][t]
            ratio = np.sqrt((a[s,i]/b[t,i])*(a[s,j]/b[t,j]))
            x = np.where(a[s]<ratio*b[t],right,left)
            self.assertGreater(x[i],x[j])
            self.assertGreater(lp_value(x,edges,[left,right],a[[s,t]],b[[s,t]]),1.e-8)
            with self.assertRaises(ValueError):
                f.repair(x[None,:])
            count += 1
        self.assertGreater(count,60)

    def test_cycle_rejected(self):
        with self.assertRaises(ValueError):
            Family([],[[1.,1.]],[[1.,1.]],[(0,1),(1,0)])
        with self.assertRaises(ValueError):
            ordered_costs(np.ones((10,2)),0.,[1.,1.],[2.,1.])
